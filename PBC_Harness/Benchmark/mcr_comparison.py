# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- the harness scripts are no package; run them with python -m

r"""Compare the MCR passes of the harness with the MCR compiler of Mori, Hakoshima, and Fujii.

The benchmark runs the passes ``pbc-mcr-sweep``, ``pbc-mcr-merge``, and
``pbc-reduce-layers`` of the harness and the authors' MCR compiler
(arXiv:2509.20052, github.com/yforest-osaka/mcr) on circuits of the authors'
_circuit unoptimization_. Such a circuit is the rotation ``+Z⋯Z`` with inserted
identities, so its optimal π/8 count (T count) is 1. The benchmark reports the
T count, the T depth, and the compile time of each compiler, and it checks each
result exactly against the program before unoptimization.

The harness runs in this process through ``run_rotation_pipeline`` of
``_pbc_harness``. The authors' compiler runs in their environment through
``mcr_authors.py``, one process for each variant, dataset, and number of
qubits. Run the script from the repository root with the Python of ``.venv``,
after building the target ``pbc-harness-python`` and running ``uv sync`` in the
authors' checkout (see ``PBC_Harness/LOCAL_BUILD.md``):

    .venv/bin/python -m PBC_Harness.Benchmark.mcr_comparison --mcr-root ../mcr \
      --dataset published --swap with --qubits 2-4 --samples 10

Variants (``--variants`` selects a subset):

- ``authors-loop``: ``optimize_data_loop``, the seven sweeps of the authors'
  schedule without identity padding.
- ``authors-full``: ``full_optimization`` with ``max_iter = n``, as the
  authors' ``mcr_compiler/benchmark.py`` runs it.
- ``pbc-sweep``: ``pbc-mcr-sweep{rounds=3}``, the same seven sweeps.
- ``pbc-sweep-padded``: ``pbc-mcr-sweep{rounds=3 padding-attempts=n}``.
- ``pbc-merge``: ``pbc-mcr-merge``.
- ``pbc-merge-padded``: ``pbc-mcr-merge{rewrites=standard,endpoint,padded}``.
- ``pbc-merge-sweep``: ``pbc-mcr-merge`` and then the pass of
  ``pbc-sweep-padded`` on its result.
- ``pbc-reduce``: ``pbc-reduce-layers``, merging without MCR.

The script writes ``results.csv`` (one row for each circuit and variant),
``summary.md``, and ``manifest.json`` to the output directory, by default
``PBC_Harness/benchmark_runs/<UTC time>``. The exit status is 0 if every row
passed its checks, 1 if a row failed, and 2 if the benchmark cannot start, for
example because ``_pbc_harness`` cannot be imported.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import qiskit
from PBC_Harness.harness_module import DEFAULT_MODULE_DIR, import_harness
from PBC_Harness.pbc_to_qiskit import Layer, Rotation, parse_program
from PBC_Harness.Verification.circuit_comparison import equal_up_to_clifford, rotation_list_circuit
from qiskit.quantum_info import Operator

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from types import ModuleType

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ADAPTER = Path(__file__).resolve().with_name("mcr_authors.py")
DEFAULT_MCR_ROOT = REPOSITORY_ROOT.parent / "mcr"
DEFAULT_OUTPUT_PARENT = REPOSITORY_ROOT / "PBC_Harness" / "benchmark_runs"

# The published dataset: <mcr-root>/mcr_compiler/circuit_data/<swap directory>/<n>/<i>.txt.
PUBLISHED_DIR = Path("mcr_compiler") / "circuit_data"
PUBLISHED_SWAP_DIRS = {"with": "with_swap", "without": "without_swap"}
PUBLISHED_QUBITS = tuple(range(2, 10))

# The angle exponent k of a π/8 rotation (angle π/2^k).
PI_8_EXPONENT = 3

# One EndpointMCR sweep and three rounds of StandardMCR and EndpointMCR: the
# seven sweeps of the authors' optimize_data_loop.
SWEEP_ROUNDS = 3

AUTHORS_VARIANTS = {"authors-loop": "loop", "authors-full": "full"}
HARNESS_VARIANTS = (
    "pbc-sweep",
    "pbc-sweep-padded",
    "pbc-merge",
    "pbc-merge-padded",
    "pbc-merge-sweep",
    "pbc-reduce",
)
VARIANTS = (*AUTHORS_VARIANTS, *HARNESS_VARIANTS)
MCR_VARIANTS = tuple(variant for variant in VARIANTS if variant != "pbc-reduce")

# The pairs of the summary, as (first, second). Each pair uses the same settings on both sides.
COMPARED_PAIRS = (
    ("pbc-sweep", "authors-loop"),
    ("pbc-sweep-padded", "authors-full"),
    ("pbc-merge", "pbc-sweep"),
    ("pbc-merge-padded", "pbc-merge"),
    ("pbc-merge-sweep", "authors-full"),
    ("pbc-merge-sweep", "pbc-merge"),
    ("pbc-merge-sweep", "pbc-sweep-padded"),
    *(("pbc-reduce", variant) for variant in MCR_VARIANTS),
)
# The pairs whose differences --dump-mismatches writes. The pairs with pbc-reduce differ on almost every
# circuit by construction, because pbc-reduce applies no MCR, so a dump of them would hold the whole dataset.
TRIAGE_PAIRS = tuple(pair for pair in COMPARED_PAIRS if "pbc-reduce" not in pair)

CSV_FIELDS = (
    "dataset",
    "qubits",
    "circuit",
    "variant",
    "status",
    "t_before",
    "t_after",
    "depth_after",
    "seconds",
    "verified",
    "input_verified",
    "statistics",
)

OK = "ok"


def padding_attempts(num_qubits: int) -> int:
    """Return the number of padding attempts for circuits on ``num_qubits`` qubits.

    The paper states no setting. The authors' ``mcr_compiler/benchmark.py``,
    which runs the published dataset, calls ``full_optimization`` with
    ``max_iter = n``. The harness variants with padding use the same number, so
    the two sides cannot differ.

    Args:
        num_qubits: The number of qubits ``n``.

    Returns:
        ``n``, the argument ``max_iter`` of ``full_optimization`` and the option
        ``padding-attempts`` of ``pbc-mcr-sweep``.
    """
    return num_qubits


def harness_pipeline(variant: str, num_qubits: int) -> str:
    """Return the pass pipeline of a harness variant.

    Args:
        variant: A variant of :data:`HARNESS_VARIANTS`.
        num_qubits: The number of qubits of the circuits.

    Returns:
        The textual pass pipeline for ``run_rotation_pipeline``.

    Raises:
        ValueError: If ``variant`` is not a harness variant.
    """
    padded_sweep = f"pbc-mcr-sweep{{rounds={SWEEP_ROUNDS} padding-attempts={padding_attempts(num_qubits)}}}"
    pipelines = {
        "pbc-sweep": f"pbc-mcr-sweep{{rounds={SWEEP_ROUNDS}}}",
        "pbc-sweep-padded": padded_sweep,
        "pbc-merge": "pbc-mcr-merge",
        "pbc-merge-padded": "pbc-mcr-merge{rewrites=standard,endpoint,padded}",
        "pbc-merge-sweep": f"pbc-mcr-merge,{padded_sweep}",
        "pbc-reduce": "pbc-reduce-layers",
    }
    if variant not in pipelines:
        msg = f"{variant!r} is not a harness variant; use one of: {', '.join(pipelines)}"
        raise ValueError(msg)
    return pipelines[variant]


def parse_dataset_line(line: str) -> str:
    """Convert one line of the authors' dataset into a rotation of ``run_rotation_pipeline``.

    A line is a signed Pauli product, such as ``-X_X``, with ``_`` for ``I``.
    The result has the letter ``I`` instead, such as ``-XIX``. Letter ``i``
    acts on qubit ``i`` in both forms, and ``+P`` is ``exp(-iπ/8·P)``.

    Args:
        line: The line, with or without surrounding white space.

    Returns:
        The rotation ``+P`` or ``-P`` with the letters ``I``, ``X``, ``Y``, and ``Z``.

    Raises:
        ValueError: If the line is not a signed product of these letters and ``_``.
    """
    text = line.strip()
    sign, product = text[:1], text[1:].replace("_", "I")
    if sign not in {"+", "-"} or not product or not set(product) <= set("IXYZ"):
        msg = f"{text!r} is not a signed Pauli product such as -X_Z"
        raise ValueError(msg)
    return sign + product


def read_dataset_file(path: Path, num_qubits: int) -> list[str]:
    """Read one circuit of the authors' dataset.

    Args:
        path: The file, with one rotation on each line.
        num_qubits: The number of qubits of the circuit.

    Returns:
        The rotations in the form of :func:`parse_dataset_line`, in file order.

    Raises:
        ValueError: If a line is not a rotation on ``num_qubits`` qubits, or
            the file has no rotation.
    """
    rotations = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rotation = parse_dataset_line(line)
        except ValueError as error:
            msg = f"{path}:{number}: {error}"
            raise ValueError(msg) from None
        if len(rotation) - 1 != num_qubits:
            msg = f"{path}:{number}: {line.strip()!r} has {len(rotation) - 1} letters, not {num_qubits}"
            raise ValueError(msg)
        rotations.append(rotation)
    if not rotations:
        msg = f"{path}: the file has no rotation"
        raise ValueError(msg)
    return rotations


def circuit_json_rotations(circuit_json: str, num_qubits: int) -> list[str]:
    """Return the π/8 rotations of a result of ``run_rotation_pipeline``.

    In the circuit JSON of the function, qubit ``i`` is the register ``q<i>``
    of size one. The rotations of layers count in program order.

    Args:
        circuit_json: The circuit JSON of the result.
        num_qubits: The number of qubits of the input.

    Returns:
        The rotations as ``+P`` or ``-P``, in program order.

    Raises:
        ValueError: If the circuit has other registers, a measurement, or a
            rotation that is not a π/8 rotation.
    """
    program = parse_program(json.loads(circuit_json))
    qubit_of_register = {}
    for name, size in program.qubit_registers.items():
        match = re.fullmatch(r"q(\d+)", name)
        if match is None or size != 1:
            msg = f"the result has the register {name}[{size}]; expected q0 to q{num_qubits - 1} of size one"
            raise ValueError(msg)
        qubit_of_register[name] = int(match[1])
    if sorted(qubit_of_register.values()) != list(range(num_qubits)):
        msg = f"the result has the registers {sorted(qubit_of_register)}, not q0 to q{num_qubits - 1}"
        raise ValueError(msg)
    rotations = []
    for operation in program.operations:
        for member in operation.rotations if isinstance(operation, Layer) else (operation,):
            if not isinstance(member, Rotation) or member.angle_exponent != PI_8_EXPONENT:
                msg = f"the result contains {member}, which is not a π/8 rotation"
                raise ValueError(msg)
            letters = ["I"] * num_qubits
            for letter, (register, _) in zip(member.paulis, member.qubits, strict=True):
                letters[qubit_of_register[register]] = letter
            rotations.append(("+" if member.sign > 0 else "-") + "".join(letters))
    return rotations


def parse_qubits(text: str) -> list[int]:
    """Parse a list of qubit numbers such as ``2-4,7``.

    Args:
        text: Numbers and inclusive ranges, separated by commas.

    Returns:
        The numbers in increasing order, without repetitions.

    Raises:
        argparse.ArgumentTypeError: If the text is not such a list or contains a number below 2.
    """
    numbers: set[int] = set()
    for part in text.split(","):
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        if match is None:
            msg = f"{text!r} is not a list of numbers and ranges such as 2-4,7"
            raise argparse.ArgumentTypeError(msg)
        first = int(match[1])
        last = int(match[2]) if match[2] else first
        numbers.update(range(first, last + 1))
    if not numbers or min(numbers) < 2:
        msg = f"{text!r} must name numbers of qubits of at least 2"
        raise argparse.ArgumentTypeError(msg)
    return sorted(numbers)


def parse_variants(text: str) -> list[str]:
    """Parse a comma-separated list of variants.

    Args:
        text: Names of :data:`VARIANTS`, separated by commas.

    Returns:
        The variants in the order of :data:`VARIANTS`.

    Raises:
        argparse.ArgumentTypeError: If a name is not a variant.
    """
    names = {name.strip() for name in text.split(",") if name.strip()}
    unknown = sorted(names - set(VARIANTS))
    if unknown or not names:
        msg = f"unknown variants {unknown}; use some of: {', '.join(VARIANTS)}"
        raise argparse.ArgumentTypeError(msg)
    return [variant for variant in VARIANTS if variant in names]


@dataclass(frozen=True)
class CircuitGroup:
    """The circuits of one dataset and number of qubits, which one adapter process runs."""

    dataset: str
    num_qubits: int
    files: tuple[Path, ...]
    # The program before unoptimization, R0.
    reference: tuple[str, ...]


def circuit_files(directory: Path, samples: int | None) -> tuple[Path, ...]:
    """Return the circuit files ``<i>.txt`` of a directory in the order of ``i``.

    Args:
        directory: The directory of one number of qubits.
        samples: The number of files to return, or ``None`` for all.

    Returns:
        The first ``samples`` files.
    """
    files = sorted(
        directory.glob("*.txt"),
        key=lambda path: (0, int(path.stem), "") if path.stem.isdigit() else (1, 0, path.stem),
    )
    return tuple(files if samples is None else files[:samples])


def published_groups(
    mcr_root: Path, swaps: Sequence[str], qubits: Sequence[int] | None, samples: int | None
) -> list[CircuitGroup]:
    """Return the circuit groups of the authors' published dataset.

    The program before unoptimization is ``+Z⋯Z``, as the dataset's ``info.txt`` states.

    Args:
        mcr_root: The authors' checkout.
        swaps: ``with``, ``without``, or both: the data of Table 1 and Table 2.
        qubits: The numbers of qubits, or ``None`` for 2 to 9.
        samples: The number of circuits for each number of qubits, or ``None`` for all.

    Returns:
        The groups.

    Raises:
        FileNotFoundError: If a directory of the dataset is missing.
    """
    groups = []
    for swap in swaps:
        dataset = PUBLISHED_SWAP_DIRS[swap]
        for num_qubits in qubits or PUBLISHED_QUBITS:
            directory = mcr_root / PUBLISHED_DIR / dataset / str(num_qubits)
            if not directory.is_dir():
                msg = f"the published dataset has no directory {directory}"
                raise FileNotFoundError(msg)
            files = circuit_files(directory, samples)
            groups.append(CircuitGroup(dataset, num_qubits, files, ("+" + "Z" * num_qubits,)))
    return groups


def generated_groups(directory: Path, qubits: Sequence[int] | None, samples: int | None) -> list[CircuitGroup]:
    """Return the circuit groups of a directory that ``mcr_authors.py generate`` wrote.

    The program before unoptimization comes from the directory's ``manifest.json``.

    Args:
        directory: The dataset directory.
        qubits: The numbers of qubits, or ``None`` for all in the manifest.
        samples: The number of circuits for each number of qubits, or ``None`` for all.

    Returns:
        The groups.

    Raises:
        FileNotFoundError: If the manifest is missing.
        ValueError: If the manifest has no entry for a requested number of qubits.
    """
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        msg = f"{manifest_path} is missing; make the dataset with mcr_authors.py generate"
        raise FileNotFoundError(msg)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))["qubits"]
    groups = []
    for num_qubits in qubits or sorted(map(int, entries)):
        if str(num_qubits) not in entries:
            msg = f"{manifest_path} has no circuits on {num_qubits} qubits"
            raise ValueError(msg)
        reference = tuple(parse_dataset_line(line) for line in entries[str(num_qubits)]["start_program"])
        files = circuit_files(directory / str(num_qubits), samples)
        groups.append(CircuitGroup(directory.name, num_qubits, files, reference))
    return groups


@dataclass
class Row:
    """The result of one variant on one circuit, one row of ``results.csv``."""

    dataset: str
    qubits: int
    circuit: str
    variant: str
    status: str = OK
    t_before: int | None = None
    t_after: int | None = None
    depth_after: int | None = None
    seconds: float | None = None
    verified: bool | None = None
    input_verified: bool | None = None
    statistics: dict[str, int] = field(default_factory=dict)
    # The output rotations in program order; not written to results.csv.
    output: list[str] | None = None

    @property
    def ok(self) -> bool:
        """Whether the row passed all checks."""
        return self.status == OK

    def fail(self, reason: str) -> None:
        """Mark the row as failed and add the reason to its status.

        Args:
            reason: The reason, on one line.
        """
        reason = " ".join(reason.split())
        self.status = reason if self.ok else f"{self.status}; {reason}"

    def csv_row(self) -> dict[str, object]:
        """Return the row for ``csv.DictWriter``.

        Returns:
            The values of :data:`CSV_FIELDS`; ``None`` becomes an empty cell.
        """
        values: dict[str, object] = {name: getattr(self, name) for name in CSV_FIELDS}
        values["statistics"] = json.dumps(self.statistics, sort_keys=True) if self.statistics else ""
        for name in ("verified", "input_verified"):
            values[name] = "" if values[name] is None else str(values[name]).lower()
        return {name: "" if value is None else value for name, value in values.items()}


def run_harness_variant(harness: ModuleType, rotations: list[str], row: Row, pipeline: str, repeat: int) -> None:
    """Run a harness variant on one circuit and fill its row.

    Args:
        harness: The module ``_pbc_harness``.
        rotations: The input rotations.
        row: The row to fill.
        pipeline: The pass pipeline of the variant.
        repeat: The number of runs; the row gets the median time.
    """
    results = []
    for _ in range(repeat):
        try:
            results.append(harness.run_rotation_pipeline(rotations, pipeline=pipeline))
        except (ValueError, RuntimeError) as error:
            row.fail(f"the harness failed: {error}")
            return
    first = results[0]
    counts = {(tuple(sorted(result.rotations_per_exponent.items())), result.num_layers) for result in results}
    if len(counts) > 1:
        row.fail(f"the counts differ between repeats: {sorted(counts)}")
    row.seconds = statistics.median(result.seconds for result in results)
    row.statistics = dict(first.statistics)
    row.depth_after = first.num_layers
    row.t_after = first.rotations_per_exponent.get(PI_8_EXPONENT, 0)
    try:
        row.output = circuit_json_rotations(first.circuit_json, row.qubits)
    except ValueError as error:
        row.fail(str(error))


def run_adapter(mcr_python: Path, variant: str, group: CircuitGroup, files: Sequence[Path], repeat: int) -> dict:
    """Run one variant of the authors' compiler on circuit files in their environment.

    Args:
        mcr_python: The Python of the authors' environment.
        variant: ``authors-loop`` or ``authors-full``.
        group: The group of the files.
        files: The files to run.
        repeat: The number of runs of each file.

    Returns:
        The JSON output of ``mcr_authors.py optimize``.

    Raises:
        RuntimeError: If the adapter fails or writes no output.
    """
    with tempfile.TemporaryDirectory(prefix="mcr-authors-") as directory:
        output = Path(directory) / "results.json"
        command = [
            str(mcr_python),
            "-I",
            str(ADAPTER),
            "optimize",
            "--variant",
            AUTHORS_VARIANTS[variant],
            "--max-iter",
            str(padding_attempts(group.num_qubits)),
            "--repeat",
            str(repeat),
            "--output",
            str(output),
            *(str(path.resolve()) for path in files),
        ]
        # The working directory is the temporary directory, so the authors' code cannot leave files elsewhere.
        try:
            process = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] -- fixed arguments, no shell
                command, cwd=directory, capture_output=True, text=True, check=False
            )
        except OSError as error:
            msg = f"cannot start mcr_authors.py with {mcr_python}: {error}"
            raise RuntimeError(msg) from error
        if process.returncode != 0 or not output.is_file():
            msg = f"mcr_authors.py failed with exit status {process.returncode}:\n{process.stderr.strip()[-4000:]}"
            raise RuntimeError(msg)
        return json.loads(output.read_text(encoding="utf-8"))


def fill_authors_row(harness: ModuleType, entry: dict[str, Any], rotations: list[str], row: Row) -> None:
    """Fill the row of an authors' variant from the adapter's result for one file.

    Args:
        harness: The module ``_pbc_harness``, which computes the T depth of the output.
        entry: The adapter's result for the file.
        rotations: The input rotations as this script reads them.
        row: The row to fill.
    """
    if entry["error"] is not None:
        row.fail(f"the authors' compiler failed: {entry['error'].strip().splitlines()[-1]}")
        return
    if entry["t_before"] != len(rotations):
        row.fail(f"the input counts differ: {len(rotations)} here, {entry['t_before']} in the authors' reader")
    if len(set(entry["t_after"])) > 1:
        row.fail(f"the counts differ between repeats: {entry['t_after']}")
    row.seconds = statistics.median(entry["seconds"])
    row.output = list(entry["rotations"])
    row.t_after = len(row.output)
    if not row.output:
        row.depth_after = 0
        return
    # The same layering as for the harness results.
    try:
        row.depth_after = harness.run_rotation_pipeline(row.output, pipeline="pbc-group-layers").num_layers
    except (ValueError, RuntimeError) as error:
        row.fail(f"the harness cannot layer the output: {error}")


@dataclass
class Settings:
    """The settings of a run that the steps share."""

    harness: ModuleType
    mcr_python: Path
    variants: list[str]
    repeat: int
    verify_max_qubits: int
    verify_input_max_qubits: int
    dump_dir: Path | None


def run_group(group: CircuitGroup, settings: Settings) -> list[Row]:
    """Run all selected variants on the circuits of one group and check the results.

    Args:
        group: The circuits.
        settings: The settings of the run.

    Returns:
        The rows, one for each circuit and variant.
    """
    num_qubits = group.num_qubits
    inputs: dict[Path, list[str]] = {}
    input_problems: dict[Path, str] = {}
    input_verified: dict[Path, bool | None] = {}
    check_inputs = num_qubits <= settings.verify_input_max_qubits
    expected = Operator(rotation_list_circuit(group.reference, num_qubits)) if check_inputs else None
    for path in group.files:
        try:
            inputs[path] = read_dataset_file(path, num_qubits)
        except ValueError as error:
            input_problems[path] = f"cannot read the circuit: {error}"
            continue
        input_verified[path] = None
        if expected is not None:
            input_verified[path] = Operator(rotation_list_circuit(inputs[path], num_qubits)).equiv(expected)

    rows = []
    readable = [path for path in group.files if path in inputs]
    for variant in settings.variants:
        start = time.perf_counter()
        variant_rows = {
            path: Row(group.dataset, num_qubits, path.stem, variant, input_verified=input_verified.get(path))
            for path in group.files
        }
        for path, problem in input_problems.items():
            variant_rows[path].fail(problem)
        if variant in AUTHORS_VARIANTS:
            try:
                output = run_adapter(settings.mcr_python, variant, group, readable, settings.repeat) if readable else {}
                entries = {Path(entry["file"]): entry for entry in output.get("circuits", [])}
            except RuntimeError as error:
                entries = {}
                for path in readable:
                    variant_rows[path].fail(str(error).splitlines()[0])
                sys.stderr.write(f"{error}\n")
            originals = {path.resolve(): path for path in readable}
            for path, entry in entries.items():
                original = originals[path]
                variant_rows[original].t_before = len(inputs[original])
                fill_authors_row(settings.harness, entry, inputs[original], variant_rows[original])
        else:
            pipeline = harness_pipeline(variant, num_qubits)
            for path in readable:
                variant_rows[path].t_before = len(inputs[path])
                run_harness_variant(settings.harness, inputs[path], variant_rows[path], pipeline, settings.repeat)

        for row in variant_rows.values():
            if row.input_verified is False:
                row.fail("the input differs from the program before unoptimization")
            if row.ok and row.output is None:
                row.fail("no result")
            if row.ok and row.output is not None and num_qubits <= settings.verify_max_qubits:
                side: Literal["after", "before"] = "before" if variant in AUTHORS_VARIANTS else "after"
                row.verified = equal_up_to_clifford(group.reference, row.output, num_qubits, clifford=side)
                if not row.verified:
                    row.fail("the result is not the program before unoptimization up to a Clifford operation")
        rows.extend(variant_rows.values())
        report_progress(group, variant, list(variant_rows.values()), time.perf_counter() - start)

    if settings.dump_dir is not None:
        dump_mismatches(group, rows, inputs, settings)
    return rows


def report_progress(group: CircuitGroup, variant: str, rows: Sequence[Row], seconds: float) -> None:
    """Print one line about the rows of a variant on a group.

    Args:
        group: The group.
        variant: The variant.
        rows: The rows of the variant on the group.
        seconds: The wall-clock time of the variant on the group.
    """
    done = [row.t_after for row in rows if row.ok and row.t_after is not None]
    mean = f"{statistics.mean(done):.2f}" if done else "-"
    failed = sum(not row.ok for row in rows)
    sys.stdout.write(
        f"{group.dataset} n={group.num_qubits} {variant}: {len(rows)} circuits, mean T count {mean}, "
        f"{failed} failed ({seconds:.1f} s)\n"
    )
    sys.stdout.flush()


def dump_mismatches(
    group: CircuitGroup, rows: Sequence[Row], inputs: dict[Path, list[str]], settings: Settings
) -> None:
    """Write the circuits where a pair of :data:`TRIAGE_PAIRS` has different T counts.

    For each such circuit, the function writes ``input.txt``, the output of each
    variant of a differing pair as ``<variant>.txt``, the IR of each harness
    variant among them as ``<variant>.mlir``, and ``pairs.json`` with the
    pairs and their T counts, to ``<dump dir>/<dataset>/<n>/<circuit>/``.

    Args:
        group: The group.
        rows: The rows of the group.
        inputs: The input rotations of each readable circuit.
        settings: The settings of the run, with the dump directory.
    """
    assert settings.dump_dir is not None
    by_circuit: dict[str, dict[str, Row]] = {}
    for row in rows:
        by_circuit.setdefault(row.circuit, {})[row.variant] = row
    paths = {path.stem: path for path in inputs}
    for circuit, variant_rows in by_circuit.items():
        differing = [
            (first, second)
            for first, second in TRIAGE_PAIRS
            if first in variant_rows
            and second in variant_rows
            and variant_rows[first].ok
            and variant_rows[second].ok
            and variant_rows[first].t_after != variant_rows[second].t_after
        ]
        if not differing:
            continue
        directory = settings.dump_dir / group.dataset / str(group.num_qubits) / circuit
        directory.mkdir(parents=True, exist_ok=True)
        rotations = inputs[paths[circuit]]
        (directory / "input.txt").write_text("\n".join(rotations) + "\n", encoding="utf-8")
        pairs = [
            {"first": first, "second": second, "t_after": [variant_rows[first].t_after, variant_rows[second].t_after]}
            for first, second in differing
        ]
        (directory / "pairs.json").write_text(json.dumps(pairs, indent=1) + "\n", encoding="utf-8")
        for variant in sorted({variant for pair in differing for variant in pair}):
            output = variant_rows[variant].output or []
            (directory / f"{variant}.txt").write_text("".join(f"{rotation}\n" for rotation in output), encoding="utf-8")
            if variant in HARNESS_VARIANTS:
                pipeline = harness_pipeline(variant, group.num_qubits)
                result = settings.harness.run_rotation_pipeline(rotations, pipeline=pipeline, emit_ir=True)
                (directory / f"{variant}.mlir").write_text(result.ir, encoding="utf-8")


def run_command(command: Sequence[str], cwd: Path | None = None) -> str | None:
    """Run a command and return its output.

    Args:
        command: The program and its arguments.
        cwd: The working directory, or ``None`` for the current one.

    Returns:
        The stripped stdout, or ``None`` if the program is missing or fails.
    """
    program = shutil.which(command[0])
    if program is None:
        return None
    try:
        return subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] -- fixed arguments, no shell
            [program, *command[1:]], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state(root: Path, *paths: str) -> dict[str, object]:
    """Return the revision of a Git checkout and whether its working tree has changes.

    Args:
        root: A directory of the checkout.
        paths: The paths whose changes count, or none for the whole working tree.

    Returns:
        ``revision`` and ``modified``, ``None`` if Git cannot read them.
    """
    status = run_command(["git", "-C", str(root), "status", "--porcelain", "--", *paths])
    return {
        "revision": run_command(["git", "-C", str(root), "rev-parse", "HEAD"]),
        "modified": None if status is None else bool(status),
    }


def build_settings(module_dir: Path) -> dict[str, object]:
    """Read the build type and the C++ flags of the build that holds the module.

    Args:
        module_dir: The directory of ``_pbc_harness``, inside a CMake build directory.

    Returns:
        The build directory, ``CMAKE_BUILD_TYPE``, the C++ flags for all builds
        and for the build type, the compiler, and whether LLVM was built with
        assertions. LLVM's CMake then compiles the harness with ``-UNDEBUG``,
        which keeps assertions and LLVM statistics on.
    """
    cache_path = next(
        (
            directory / "CMakeCache.txt"
            for directory in module_dir.resolve().parents
            if (directory / "CMakeCache.txt").is_file()
        ),
        None,
    )
    if cache_path is None:
        return {"build_dir": None}
    cache = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*):[A-Z]+=(.*)", line)
        if match:
            cache[match[1]] = match[2]
    build_type = cache.get("CMAKE_BUILD_TYPE", "")
    assertions = None
    llvm_config = Path(cache.get("LLVM_DIR", "")) / "LLVMConfig.cmake"
    if llvm_config.is_file():
        match = re.search(r"set\(LLVM_ENABLE_ASSERTIONS (\w+)\)", llvm_config.read_text(encoding="utf-8"))
        assertions = match is not None and match[1].upper() in {"ON", "TRUE", "1"}
    return {
        "build_dir": str(cache_path.parent),
        "CMAKE_BUILD_TYPE": build_type,
        "CMAKE_CXX_FLAGS": cache.get("CMAKE_CXX_FLAGS", ""),
        f"CMAKE_CXX_FLAGS_{build_type.upper()}": cache.get(f"CMAKE_CXX_FLAGS_{build_type.upper()}", ""),
        "CMAKE_CXX_COMPILER": cache.get("CMAKE_CXX_COMPILER", ""),
        "LLVM_ENABLE_ASSERTIONS": assertions,
    }


def authors_environment(mcr_python: Path) -> dict[str, object]:
    """Return the versions of the authors' environment.

    Args:
        mcr_python: The Python of the authors' environment.

    Returns:
        The versions of Python, numpy, and Qiskit, or an ``error``.
    """
    script = (
        "import json, platform\n"
        "from importlib import metadata\n"
        "print(json.dumps({'python': platform.python_version(), 'numpy': metadata.version('numpy'), "
        "'qiskit': metadata.version('qiskit')}))\n"
    )
    output = run_command([str(mcr_python), "-I", "-c", script])
    return {"error": f"cannot run {mcr_python}"} if output is None else json.loads(output)


def cpu_model() -> str:
    """Return the CPU model of this machine.

    Returns:
        The model name from ``/proc/cpuinfo``, or ``platform.processor()``.
    """
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def time_build_label(variant: str, manifest: dict[str, Any]) -> str:
    """Return the build that the times of a variant come from.

    Args:
        variant: The variant.
        manifest: The manifest of the run.

    Returns:
        The interpreter of the authors' variants, or the build of the harness.
    """
    if variant in AUTHORS_VARIANTS:
        return f"CPython {manifest['authors']['environment'].get('python', '?')}"
    build = manifest["harness"]["build"]
    build_type = build.get("CMAKE_BUILD_TYPE", "?")
    flags = " ".join(
        flag
        for flag in (build.get("CMAKE_CXX_FLAGS", ""), build.get(f"CMAKE_CXX_FLAGS_{build_type.upper()}", ""))
        if flag
    )
    # LLVM's CMake adds -UNDEBUG after these flags if LLVM has assertions.
    assertions = " and `-UNDEBUG` (assertions and LLVM statistics on)" if build.get("LLVM_ENABLE_ASSERTIONS") else ""
    return f"C++ {build_type} `{flags}`{assertions}"


def format_number(value: float | None, digits: int = 2) -> str:
    """Format a number for the summary.

    Args:
        value: The number, or ``None``.
        digits: The digits after the decimal point.

    Returns:
        The text, or ``-`` for ``None``.
    """
    return "-" if value is None else f"{value:.{digits}f}"


def reduction_rate(row: Row) -> float | None:
    """Return the reduction rate of a row in percent.

    The rate ``100·(t_before - t_after) / (t_before - 1)`` is the share of the
    rotations added by unoptimization that the compiler removed, as the
    authors' ``benchmark.py`` computes it.

    Args:
        row: A row with both counts.

    Returns:
        The rate, or ``None`` if the input has one rotation or fewer.
    """
    if row.t_before is None or row.t_after is None or row.t_before <= 1:
        return None
    return 100 * (row.t_before - row.t_after) / (row.t_before - 1)


def variant_table(rows: Sequence[Row], variants: Sequence[str], manifest: dict[str, Any]) -> list[str]:
    """Return the table of counts and times of one dataset in Markdown.

    Args:
        rows: The rows of the dataset.
        variants: The variants in table order.
        manifest: The manifest of the run.

    Returns:
        The lines of the table.
    """
    lines = [
        (
            "| n | variant | circuits | failed | verified | mean t_before | mean t_after | min | max "
            "| mean reduction % | at optimum | mean depth | median s | max s | build of the times |"
        ),
        "| -: | :- | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | :- |",
    ]
    for num_qubits in sorted({row.qubits for row in rows}):
        for variant in variants:
            selected = [row for row in rows if row.qubits == num_qubits and row.variant == variant]
            if not selected:
                continue
            good = [row for row in selected if row.ok]
            t_after = [row.t_after for row in good if row.t_after is not None]
            rates = [rate for rate in map(reduction_rate, good) if rate is not None]
            depths = [row.depth_after for row in good if row.depth_after is not None]
            seconds = [row.seconds for row in good if row.seconds is not None]
            t_before = [row.t_before for row in good if row.t_before is not None]
            lines.append(
                f"| {num_qubits} | {variant} | {len(selected)} | {len(selected) - len(good)} "
                f"| {sum(row.verified is True for row in selected)} "
                f"| {format_number(statistics.mean(t_before) if t_before else None)} "
                f"| {format_number(statistics.mean(t_after) if t_after else None)} "
                f"| {min(t_after, default='-')} | {max(t_after, default='-')} "
                f"| {format_number(statistics.mean(rates) if rates else None)} "
                f"| {sum(value == 1 for value in t_after)} "
                f"| {format_number(statistics.mean(depths) if depths else None)} "
                f"| {format_number(statistics.median(seconds) if seconds else None, 4)} "
                f"| {format_number(max(seconds) if seconds else None, 4)} "
                f"| {time_build_label(variant, manifest)} |"
            )
    return lines


def pair_counts(rows: Iterable[Row]) -> dict[tuple[int, str, str], list[int]]:
    """Count, for each compared pair, the circuits where the first variant is better, equal, or worse.

    Only circuits where both rows passed their checks count. Better means fewer
    π/8 rotations.

    Args:
        rows: The rows of one dataset.

    Returns:
        For each number of qubits and pair, the counts ``[better, equal, worse]``.
    """
    t_after: dict[tuple[int, str], dict[str, int]] = {}
    for row in rows:
        if row.ok and row.t_after is not None:
            t_after.setdefault((row.qubits, row.circuit), {})[row.variant] = row.t_after
    counts: dict[tuple[int, str, str], list[int]] = {}
    for (num_qubits, _), values in sorted(t_after.items()):
        for first, second in COMPARED_PAIRS:
            if first in values and second in values:
                entry = counts.setdefault((num_qubits, first, second), [0, 0, 0])
                entry[0 if values[first] < values[second] else 1 if values[first] == values[second] else 2] += 1
    return counts


def write_summary(path: Path, rows: Sequence[Row], variants: Sequence[str], manifest: dict[str, Any]) -> None:
    """Write ``summary.md``.

    Args:
        path: The file.
        rows: All rows of the run.
        variants: The selected variants.
        manifest: The manifest of the run.
    """
    harness, authors, run = manifest["harness"], manifest["authors"], manifest["settings"]
    lines = [
        "# MCR benchmark",
        "",
        f"- Started: {manifest['started_utc']}; command: `{' '.join(manifest['command'])}`",
        (
            f"- Harness: revision {harness['git']['revision']} (working tree modified: {harness['git']['modified']}), "
            f"Python {harness['python']}, Qiskit {harness['qiskit']}, build `{harness['build'].get('build_dir')}`"
        ),
        (
            f"- Authors: revision {authors['git']['revision']} (package `mcr` modified: {authors['git']['modified']}), "
            f"Python {authors['environment'].get('python')}, Qiskit {authors['environment'].get('qiskit')}, "
            f"numpy {authors['environment'].get('numpy')}"
        ),
        f"- CPU: {manifest['cpu']}",
        (
            f"- Settings: runs for each circuit and variant: {run['repeat']} (median time); "
            f"rounds of sweeps: {SWEEP_ROUNDS}; padding attempts and `max_iter`: n; output check for n ≤ "
            f"{run['verify_max_qubits']}, input check for n ≤ {run['verify_input_max_qubits']}"
        ),
        "",
        (
            "The times are those of the optimizer alone. The harness times come from the build above; the "
            "authors' times from CPython. Each row names its build."
        ),
    ]
    for dataset in dict.fromkeys(row.dataset for row in rows):
        dataset_rows = [row for row in rows if row.dataset == dataset]
        lines += ["", f"## {dataset}", "", *variant_table(dataset_rows, variants, manifest), ""]
        counts = pair_counts(dataset_rows)
        if counts:
            lines += [
                (
                    "Compared pairs: the circuits where the first variant leaves fewer, equally many, or more "
                    "π/8 rotations than the second."
                ),
                "",
                "| n | first | second | first better | equal | first worse |",
                "| -: | :- | :- | -: | -: | -: |",
            ]
            lines += [
                f"| {num_qubits} | {first} | {second} | {better} | {equal} | {worse} |"
                for (num_qubits, first, second), (better, equal, worse) in counts.items()
            ]
    failed = [row for row in rows if not row.ok]
    lines += ["", "## Failures", ""]
    if failed:
        reasons: dict[str, int] = {}
        for row in failed:
            reasons[row.status] = reasons.get(row.status, 0) + 1
        lines += [f"- {count} rows: {reason}" for reason, count in sorted(reasons.items(), key=lambda item: -item[1])]
        lines.append("")
        lines.append("`results.csv` lists the rows.")
    else:
        lines.append("None.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: The command-line arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        The exit status: 0 if every row passed its checks, 1 if a row failed,
        and 2 if the benchmark cannot start.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--mcr-root", type=Path, default=DEFAULT_MCR_ROOT, help="the authors' checkout (default: %(default)s)"
    )
    parser.add_argument(
        "--mcr-python", type=Path, help="the Python of the authors' environment (default: <mcr-root>/.venv/bin/python)"
    )
    parser.add_argument(
        "--module-dir",
        type=Path,
        default=DEFAULT_MODULE_DIR,
        help="directory of the module _pbc_harness (default: %(default)s)",
    )
    parser.add_argument(
        "--dataset",
        default="published",
        help="'published' for the authors' dataset, or a directory of mcr_authors.py generate (default: %(default)s)",
    )
    parser.add_argument(
        "--swap",
        choices=("with", "without", "both"),
        default="both",
        help="the published data with MCR-SWAP (Table 1), without (Table 2), or both (default: %(default)s)",
    )
    parser.add_argument(
        "--qubits", type=parse_qubits, help="numbers of qubits such as 2-4,7 (default: all of the dataset)"
    )
    parser.add_argument("--samples", type=int, help="circuits for each number of qubits, in file order (default: all)")
    parser.add_argument(
        "--variants",
        type=parse_variants,
        default=list(VARIANTS),
        help=f"comma-separated variants (default: all): {', '.join(VARIANTS)}",
    )
    parser.add_argument(
        "--repeat", type=int, default=1, help="runs of each variant on each circuit (default: %(default)s)"
    )
    parser.add_argument(
        "--verify-max-qubits",
        type=int,
        default=8,
        help="check the results exactly up to this number of qubits (default: %(default)s)",
    )
    parser.add_argument(
        "--verify-input-max-qubits",
        type=int,
        default=6,
        help="check the inputs exactly up to this number of qubits (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="the output directory (default: PBC_Harness/benchmark_runs/<UTC time>)"
    )
    parser.add_argument(
        "--dump-mismatches",
        action="store_true",
        help="write the circuits where a compared pair without pbc-reduce differs to <output dir>/mismatches",
    )
    args = parser.parse_args(argv)
    if args.repeat < 1 or (args.samples is not None and args.samples < 1):
        parser.error("--repeat and --samples must be at least 1")
    # absolute(), not resolve(): the Python of a virtual environment is a symbolic link, and the
    # environment applies only if the program is started through that link.
    mcr_python = (args.mcr_python or args.mcr_root / ".venv" / "bin" / "python").absolute()

    try:
        harness = import_harness(args.module_dir)
    except ImportError as error:
        sys.stderr.write(f"{error}\n")
        return 2
    if any(variant in AUTHORS_VARIANTS for variant in args.variants) and not mcr_python.is_file():
        sys.stderr.write(f"The authors' Python {mcr_python} is missing; run uv sync in {args.mcr_root}.\n")
        return 2
    try:
        if args.dataset == "published":
            swaps = ("with", "without") if args.swap == "both" else (args.swap,)
            groups = published_groups(args.mcr_root, swaps, args.qubits, args.samples)
        else:
            groups = generated_groups(Path(args.dataset), args.qubits, args.samples)
    except (OSError, ValueError, KeyError) as error:
        sys.stderr.write(f"Cannot read the dataset: {error}\n")
        return 2

    started = datetime.now(tz=UTC)
    output_dir = args.output_dir or DEFAULT_OUTPUT_PARENT / started.strftime("%Y%m%dT%H%M%SZ")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "command": [Path(sys.executable).name, "-m", "PBC_Harness.Benchmark.mcr_comparison", *(argv or sys.argv[1:])],
        "started_utc": started.isoformat(timespec="seconds"),
        "harness": {
            "git": git_state(REPOSITORY_ROOT),
            "module": harness.__file__,
            "build": build_settings(args.module_dir),
            "python": platform.python_version(),
            "qiskit": qiskit.__version__,
        },
        "authors": {
            "root": str(args.mcr_root.resolve()),
            # Only the package mcr runs; the checkout has other files, such as notebooks and build products.
            "git": git_state(args.mcr_root, "mcr"),
            "python_executable": str(mcr_python),
            "environment": authors_environment(mcr_python) if mcr_python.is_file() else {},
        },
        "cpu": cpu_model(),
        "settings": {
            "dataset": args.dataset,
            "swap": args.swap,
            "qubits": sorted({group.num_qubits for group in groups}),
            "samples": args.samples,
            "variants": args.variants,
            "repeat": args.repeat,
            "verify_max_qubits": args.verify_max_qubits,
            "verify_input_max_qubits": args.verify_input_max_qubits,
            "sweep_rounds": SWEEP_ROUNDS,
            "max_iter_and_padding_attempts": "n",
            "pipelines": {
                str(num_qubits): {variant: harness_pipeline(variant, num_qubits) for variant in HARNESS_VARIANTS}
                for num_qubits in sorted({group.num_qubits for group in groups})
            },
        },
        "cpu_count": os.cpu_count(),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")

    settings = Settings(
        harness=harness,
        mcr_python=mcr_python,
        variants=args.variants,
        repeat=args.repeat,
        verify_max_qubits=args.verify_max_qubits,
        verify_input_max_qubits=args.verify_input_max_qubits,
        dump_dir=output_dir / "mismatches" if args.dump_mismatches else None,
    )
    rows: list[Row] = []
    with (output_dir / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for group in groups:
            group_rows = run_group(group, settings)
            writer.writerows(row.csv_row() for row in group_rows)
            file.flush()
            rows.extend(group_rows)

    exit_status = 0 if all(row.ok for row in rows) else 1
    manifest["finished_utc"] = datetime.now(tz=UTC).isoformat(timespec="seconds")
    manifest["rows"] = len(rows)
    manifest["failed_rows"] = sum(not row.ok for row in rows)
    manifest["exit_status"] = exit_status
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    write_summary(output_dir / "summary.md", rows, args.variants, manifest)
    sys.stdout.write(f"Wrote {output_dir}; {manifest['failed_rows']} of {len(rows)} rows failed.\n")
    return exit_status


if __name__ == "__main__":
    sys.exit(main())
