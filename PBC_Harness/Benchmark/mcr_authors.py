# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- a script for another environment, not part of a package
# ruff: file-ignore[import-outside-top-level] -- the package mcr exists only in the authors' environment

"""Run the MCR compiler and the circuit generator of Mori, Hakoshima, and Fujii.

The MCR compiler (arXiv:2509.20052) and the generator of circuits with a known
optimum, _circuit unoptimization_, are in the authors' repository
(github.com/yforest-osaka/mcr), whose package ``mcr`` needs Python 3.11, numpy
1.26, and Qiskit < 2. This script is the adapter of ``mcr_comparison.py``: it
runs in the authors' environment, which ``uv sync`` makes in their checkout,
and calls their functions. It imports only the standard library, numpy, and
the installed package ``mcr``. Start it with the authors' Python and ``-I``, so
that neither the current directory nor the directory of this script is on
``sys.path``, for example ``<mcr-root>/.venv/bin/python -I mcr_authors.py``
followed by one of these command lines:

    optimize --variant full --max-iter 4 --output result.json <file>...
    generate --qubits 4 --samples 100 --seed 0 [--iterations 16] [--swap with] --output-dir <dir>

Each circuit file has one signed Pauli product per line, such as ``-X_Z``, with
``_`` for ``I`` and letter ``i`` on qubit ``i``. Each line is one π/8 rotation:
``+P`` is ``exp(-iπ/8·P)``. In the authors' code, this rotation has the angle
``±π/4``.

``optimize`` reads each file with the authors' ``load_circuit_from_txt`` and
runs one variant of their compiler on it:

- ``loop``: ``optimize_data_loop``, one run of the sweep schedule (seven
  sweeps) without identity padding.
- ``full``: ``full_optimization`` with ``max_iter`` attempts of identity padding
  between runs of the schedule, as their ``mcr_compiler/benchmark.py`` does.

The time of a run is ``time.perf_counter()`` around this call alone. It does
not include reading the file, converting the rotations, or compiling the
Clifford part. The script writes the results as JSON to the file that
``--output`` names. The output of the authors' code goes to stderr, so it
cannot mix with the results.

``generate`` makes circuits with the authors' ``unoptimize_circuit`` from the
program ``+Z⋯Z``, as their ``main.py`` does, and saves them in the layout of
their published dataset, ``<dir>/<n>/<i>.txt``. Sample ``i`` seeds both
``random`` and ``numpy.random`` with ``seed + i``. ``<dir>/manifest.json``
records the parameters, the seeds, the start program, the authors' revision,
and the samples for which the generator found no identity to insert.

The exit status is 0 if the script ran, also if the compiler failed on a
circuit (the results record the failure), and 1 if it cannot run, for example
if a file is missing.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

# The angle of a π/8 rotation of the dataset in the authors' code.
PI_8_ANGLE = math.pi / 4
# The tolerance for the angles that the authors' compiler returns.
ANGLE_TOLERANCE = 1e-9


def authors_checkout() -> tuple[Path, str | None, bool | None]:
    """Find the authors' checkout and its revision.

    The installed package ``mcr`` is an editable install of the checkout, so
    the checkout is the directory above the package.

    Returns:
        The checkout, its revision, and whether the package directory has
        changes against that revision. The revision and the flag are ``None``
        if Git cannot read them.
    """
    import mcr  # ty: ignore[unresolved-import]

    package = Path(mcr.__file__).resolve().parent
    root = package.parent
    git = shutil.which("git")
    if git is None:
        return root, None, None
    try:
        revision = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] -- fixed arguments, no shell
            [git, "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] -- fixed arguments, no shell
            [git, "-C", str(root), "status", "--porcelain", "--", str(package)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return root, None, None
    # Python writes __pycache__ into the package, which is not a change of the code.
    modified = any("__pycache__" not in line for line in status.splitlines())
    return root, revision, modified


def environment() -> dict[str, Any]:
    """Return the versions of the authors' environment.

    Returns:
        The versions of Python, numpy, and Qiskit, and the checkout of the
        package ``mcr`` with its revision.
    """
    root, revision, modified = authors_checkout()
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "qiskit": metadata.version("qiskit"),
        "mcr_root": str(root),
        "mcr_revision": revision,
        "mcr_modified": modified,
    }


def to_pauli_bits(rotations: Sequence[str]) -> list[Any]:
    """Convert dataset rotations to the authors' ``PauliBit`` objects.

    The conversion is the one of ``full_optimization`` and ``benchmark.py``:
    ``+P`` becomes ``PauliBit(P, π/4)`` and ``-P`` becomes ``PauliBit(P, -π/4)``.

    Args:
        rotations: The rotations as the authors' loader prints them, such as ``-X_Z``.

    Returns:
        The rotations in the same order.
    """
    from mcr.gate_apply import PauliBit  # ty: ignore[unresolved-import]

    return [PauliBit(rotation[1:], PI_8_ANGLE if rotation[0] == "+" else -PI_8_ANGLE) for rotation in rotations]


def from_pauli_bits(pauli_bits: Sequence[Any]) -> list[str]:
    """Convert the authors' non-Clifford rotations back to signed products.

    Args:
        pauli_bits: The ``PauliBit`` objects that the compiler returned.

    Returns:
        The rotations as ``+P`` or ``-P`` with the letters ``I``, ``X``, ``Y``,
        and ``Z``, in the same order.

    Raises:
        ValueError: If a rotation does not have the angle ``±π/4``, so it is
            not a π/8 rotation.
    """
    rotations = []
    for pauli_bit in pauli_bits:
        angle = pauli_bit.get_angle()
        if not math.isclose(abs(angle), PI_8_ANGLE, abs_tol=ANGLE_TOLERANCE):
            msg = f"the compiler returned {pauli_bit.get_pauli_str()} with the angle {angle}, not ±π/4"
            raise ValueError(msg)
        rotations.append(("+" if angle > 0 else "-") + pauli_bit.get_pauli_str())
    return rotations


def run_variant(rotations: Sequence[str], variant: str, max_iter: int) -> tuple[list[str], float]:
    """Run one variant of the authors' compiler once.

    Args:
        rotations: The input rotations as the authors' loader prints them, such as ``-X_Z``.
        variant: ``loop`` for ``optimize_data_loop`` or ``full`` for ``full_optimization``.
        max_iter: The argument ``max_iter`` of ``full_optimization``.

    Returns:
        The output rotations and the time of the call in seconds.
    """
    from mcr.mcr_optimize import full_optimization, optimize_data_loop  # ty: ignore[unresolved-import]

    # A new list for each run, outside the timed call.
    data = to_pauli_bits(rotations)
    start = time.perf_counter()
    if variant == "loop":
        _, output = optimize_data_loop(data)
    else:
        _, output = full_optimization(data, max_iter=max_iter)
    seconds = time.perf_counter() - start
    return from_pauli_bits(output), seconds


def optimize_file(path: Path, variant: str, max_iter: int, repeat: int) -> dict[str, Any]:
    """Run one variant of the authors' compiler on one circuit file.

    Args:
        path: The circuit file.
        variant: ``loop`` for ``optimize_data_loop`` or ``full`` for ``full_optimization``.
        max_iter: The argument ``max_iter`` of ``full_optimization``.
        repeat: The number of runs.

    Returns:
        The file, the number of qubits and of input rotations, the output
        rotations of the first run, the number of output rotations and the
        time of each run, and the error, or ``None`` if every run succeeded.
    """
    from mcr.rotation_circuit import load_circuit_from_txt  # ty: ignore[unresolved-import]

    result: dict[str, Any] = {"file": str(path), "t_after": [], "seconds": [], "rotations": None, "error": None}
    circuit = load_circuit_from_txt(str(path))
    rotations = [str(gate) for _, gate in circuit.get_all()]
    result["qubits"] = circuit.get_qubit_count()
    result["t_before"] = len(rotations)
    for _ in range(repeat):
        try:
            output, seconds = run_variant(rotations, variant, max_iter)
        except Exception:  # ruff: ignore[blind-except] -- record each failure of the authors' code and continue
            result["error"] = traceback.format_exc(limit=3)
            break
        result["seconds"].append(seconds)
        result["t_after"].append(len(output))
        if result["rotations"] is None:
            result["rotations"] = output
    return result


def run_optimize(args: argparse.Namespace) -> int:
    """Run the subcommand ``optimize``.

    Args:
        args: The parsed command line.

    Returns:
        The exit status 0.
    """
    circuits = [optimize_file(path, args.variant, args.max_iter, args.repeat) for path in args.files]
    output = {
        "environment": environment(),
        "variant": args.variant,
        "max_iter": args.max_iter,
        "repeat": args.repeat,
        "circuits": circuits,
    }
    args.output.write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")
    return 0


def run_generate(args: argparse.Namespace) -> int:
    """Run the subcommand ``generate``.

    Args:
        args: The parsed command line.

    Returns:
        The exit status 0.
    """
    from mcr.rotation_circuit import PauliRotationSequence  # ty: ignore[unresolved-import]
    from mcr.unoptimize import unoptimize_circuit  # ty: ignore[unresolved-import]

    num_qubits = args.qubits
    iterations = num_qubits**2 if args.iterations is None else args.iterations
    start_program = ["+" + "Z" * num_qubits]
    directory = args.output_dir / str(num_qubits)
    directory.mkdir(parents=True, exist_ok=True)
    seeds = [args.seed + sample for sample in range(args.samples)]
    failed = []
    for sample, seed in enumerate(seeds):
        random.seed(seed)
        np.random.seed(seed)  # ruff: ignore[numpy-legacy-random] -- the generator draws from the global state
        sequence = PauliRotationSequence(num_qubits)
        sequence.add_gate((0,), start_program[0])
        circuit = unoptimize_circuit(sequence, iterations, args.swap == "with")
        # The generator returns "Nothing" if it finds no identity to insert in 1000 trials.
        if isinstance(circuit, str):
            failed.append(sample)
            continue
        circuit.save_circuit_using_txt(str(directory / f"{sample}.txt"))

    # One manifest for the directory, with an entry for each number of qubits.
    manifest_path = args.output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.setdefault("generator", "mcr.unoptimize.unoptimize_circuit")
    manifest.setdefault("qubits", {})[str(num_qubits)] = {
        "samples": args.samples,
        "seed": args.seed,
        "seeds": seeds,
        "iterations": iterations,
        "swap": args.swap,
        "start_program": start_program,
        "failed_samples": failed,
        "environment": environment(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: The command-line arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    optimize = commands.add_parser("optimize", help="run the MCR compiler on circuit files")
    optimize.add_argument("--variant", choices=("loop", "full"), required=True, help="the function to run")
    optimize.add_argument(
        "--max-iter", type=int, required=True, help="the argument max_iter of full_optimization (ignored by loop)"
    )
    optimize.add_argument("--repeat", type=int, default=1, help="runs for each circuit (default: %(default)s)")
    optimize.add_argument("--output", type=Path, required=True, help="the JSON file for the results")
    optimize.add_argument("files", nargs="+", type=Path, help="circuit files of the authors' format")

    generate = commands.add_parser("generate", help="make circuits with circuit unoptimization")
    generate.add_argument("--qubits", type=int, required=True, help="the number of qubits n (at least 2)")
    generate.add_argument("--samples", type=int, required=True, help="the number of circuits")
    generate.add_argument("--seed", type=int, required=True, help="the seed of sample 0; sample i uses seed + i")
    generate.add_argument("--iterations", type=int, help="the number of insertion steps (default: n²)")
    generate.add_argument(
        "--swap", choices=("with", "without"), default="with", help="use MCR-SWAP (default: %(default)s)"
    )
    generate.add_argument("--output-dir", type=Path, required=True, help="the dataset directory")

    args = parser.parse_args(argv)
    if args.command == "optimize" and args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if args.command == "generate" and args.qubits < 2:
        parser.error("--qubits must be at least 2")
    # The authors' code prints progress to stdout; keep it apart from any output of this script.
    with contextlib.redirect_stdout(sys.stderr):
        return run_optimize(args) if args.command == "optimize" else run_generate(args)


if __name__ == "__main__":
    sys.exit(main())
