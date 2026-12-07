# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- the harness scripts are no package; run them with python -m

"""Check the pbc stage of the PBC harness against Qiskit.

For each OpenQASM program, the script transpiles the program to Clifford+T with
``synthesize_clifford_t.py``, which writes ``inputs/<name>-synthesized.qasm``.
Then it runs the harness stages up to ``pbc`` on that file in this process,
through the Python module ``_pbc_harness``, and compares three circuits
pairwise with ``circuit_comparison.py``:

- ``reference``: the synthesized program, as Qiskit reads it.
- ``json``: the circuit JSON export of the stage, read with ``pbc_to_qiskit.py``.
- ``qasm``: the OpenQASM 3 export of the stage, which ``pbc-to-qco`` lowers to
  standard gates.

The pattern of failures shows where a defect is. If both pairs with the
reference fail and ``json/qasm`` passes, the defect is before both exports. If
only the pairs with one export fail, the defect is in that export.

Only the ``pbc`` stage keeps the unitary of the program, so the script checks
only that stage. Programs with resets, classical control, or physical qubits
such as ``$0`` fail with the diagnostic of the harness.

Run the script from the repository root with the Python of ``.venv``, after
building the target ``pbc-harness-python`` (see ``PBC_Harness/LOCAL_BUILD.md``):

    .venv/bin/python -m PBC_Harness.Verification.circuit_creation [-O 0] [--seed 0] [<file>...]

The exit status is 0 if all pairs of all programs are equivalent, 1 if a pair
differs or the harness fails, and 2 if the module ``_pbc_harness`` cannot be
imported.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

from PBC_Harness.pbc_to_qiskit import load_circuit as load_json_circuit
from PBC_Harness.synthesize_clifford_t import load, synthesize_to_clifford_t
from PBC_Harness.Verification.circuit_comparison import compare_circuits
from qiskit import QuantumCircuit, qasm3
from qiskit.exceptions import ExperimentalWarning

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

# The build directory of the module _pbc_harness in the release preset.
DEFAULT_MODULE_DIR = Path(__file__).resolve().parents[2] / "build" / "release" / "PBC_Harness" / "Python"
STAGE = "pbc"
PAIRS = (("reference", "json"), ("reference", "qasm"), ("json", "qasm"))

# Where a defect is, for each set of failing pairs that points to one place.
DEFECT_LOCATIONS = {
    frozenset({("reference", "json"), ("reference", "qasm")}): (
        "before both exports: the OpenQASM import, qc-to-qco, qco-to-pbc, or normalize-global-phases"
    ),
    frozenset({("reference", "json"), ("json", "qasm")}): "in the circuit JSON export or pbc_to_qiskit.py",
    frozenset({("reference", "qasm"), ("json", "qasm")}): (
        "in the OpenQASM export: pbc-to-qco, qco-to-qc, or the translation to OpenQASM 3"
    ),
}

# A top-level gphase statement of the OpenQASM export, on its own line.
GPHASE_STATEMENT = re.compile(r"^gphase\((?P<angle>[^)]*)\);\n", re.MULTILINE)


def load_lowered_qasm(text: str) -> QuantumCircuit:
    """Read the OpenQASM 3 export of the harness into Qiskit.

    Qiskit 2.6.2 ``qasm3.loads_experimental`` rejects two valid statements of
    the export: the header ``OPENQASM 3;`` (it expects ``OPENQASM 3.0;``) and
    the global phase as a top-level ``gphase(θ);`` statement. The alternative
    importer ``qasm3.loads`` needs ``qiskit_qasm3_import``, which ``.venv`` does
    not install. Thus the function replaces the header, removes the ``gphase``
    statements, and adds their angles to ``QuantumCircuit.global_phase``.

    Reproducer: ``qasm3.loads_experimental('OPENQASM 3; include "stdgates.inc";
    qubit[1] q; gphase(0.5);')`` fails, and succeeds after both changes. Remove
    this workaround when ``loads_experimental`` accepts both statements.

    Args:
        text: The OpenQASM 3 text, the content of ``<stage>-output.qasm``.

    Returns:
        The circuit, with the global phase of the program.
    """
    angles = [float(match["angle"]) for match in GPHASE_STATEMENT.finditer(text)]
    text = GPHASE_STATEMENT.sub("", text)
    text = re.sub(r"^OPENQASM 3;", "OPENQASM 3.0;", text, count=1, flags=re.MULTILINE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        circuit = qasm3.loads_experimental(text)
    circuit.global_phase += sum(angles)
    return circuit


def verify(path: Path, harness: ModuleType, save_dir: Path | None = None) -> bool:
    """Compare the reference, JSON, and OpenQASM circuits of one program.

    Prints the verdict of each pair and, if the failing pairs point to one
    place, where the defect is.

    Args:
        path: The synthesized program.
        harness: The module ``_pbc_harness``.
        save_dir: The directory for the exported circuits, or ``None`` to not
            save them.

    Returns:
        True if all pairs are equivalent.
    """
    sys.stdout.write(f"{path.name}, stage {STAGE}:\n")
    try:
        export = harness.export_stage(path.read_text(encoding="utf-8"), stage=STAGE)
    except RuntimeError as error:
        sys.stdout.write(f"  FAIL: the harness failed: {error}\n")
        return False
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / f"{path.stem}-{STAGE}.pbc.json").write_text(export.circuit_json, encoding="utf-8")
        (save_dir / f"{path.stem}-{STAGE}.qasm").write_text(export.qasm, encoding="utf-8")

    circuits = {
        "reference": load(path),
        "json": load_json_circuit(json.loads(export.circuit_json), layers="inline"),
        "qasm": load_lowered_qasm(export.qasm),
    }
    failed = set()
    for first, second in PAIRS:
        try:
            equivalent, message = compare_circuits(circuits[first], circuits[second])
        # ValueError: a mid-circuit measurement. RuntimeError: QCEC ran and failed.
        except (ValueError, RuntimeError) as error:
            equivalent, message = False, " ".join(str(error).split())
        sys.stdout.write(f"  {first}/{second}: {'pass' if equivalent else 'FAIL'} ({message})\n")
        if not equivalent:
            failed.add((first, second))
    location = DEFECT_LOCATIONS.get(frozenset(failed))
    if location is not None:
        sys.stdout.write(f"  The defect is {location}.\n")
    return not failed


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: The command-line arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        The exit status: 0 if all pairs are equivalent, 1 if not, and 2 if the
        module ``_pbc_harness`` cannot be imported.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="OpenQASM files. A relative path is relative to PBC_Harness/inputs. Default: all inputs.",
    )
    parser.add_argument(
        "-O",
        "--optimization-level",
        type=int,
        choices=range(4),
        default=0,
        help="Qiskit preset optimization level of the synthesis (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=0, help="transpiler seed (default: %(default)s)")
    parser.add_argument(
        "--module-dir",
        type=Path,
        default=DEFAULT_MODULE_DIR,
        help="directory of the module _pbc_harness (default: %(default)s)",
    )
    parser.add_argument("--save", type=Path, metavar="DIR", help="also write the exported circuits to DIR")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(args.module_dir))
    try:
        harness = importlib.import_module("_pbc_harness")
    except ImportError as error:
        sys.stderr.write(
            f"Cannot import _pbc_harness from {args.module_dir}: {error}\n"
            "Build the target pbc-harness-python; see PBC_Harness/LOCAL_BUILD.md.\n"
        )
        return 2

    paths = synthesize_to_clifford_t(args.files, args.optimization_level, args.seed)
    # Check every program, also after a failure.
    results = [verify(path, harness, args.save) for path in paths]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
