# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- a standalone script, not part of a package

"""Transpile OpenQASM programs to the Clifford+T basis for the PBC harness.

The script reads each program from ``PBC_Harness/inputs``, transpiles it with
Qiskit to the basis {X, Y, Z, I, H, S, T, CNOT, measure} and writes the result
as OpenQASM 3 to ``<name>-synthesized.qasm`` next to the input. Qiskit
approximates rotations that are not Clifford+T with the Solovay-Kitaev
algorithm, so the output can contain many T gates. ``pbc-simple-setup
--input=<name>-synthesized.qasm`` then reads the result.

Without arguments, the script transpiles every ``*.qasm`` file in the inputs
directory except earlier results.
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

from qiskit import QuantumCircuit, qasm2, qasm3, transpile
from qiskit.exceptions import ExperimentalWarning

INPUT_DIR = Path(__file__).resolve().parent / "inputs"
SUFFIX = "-synthesized"
BASIS_GATES = ["x", "y", "z", "id", "h", "s", "t", "cx", "measure"]


def load(path: Path) -> QuantumCircuit:
    """Read an OpenQASM 2 or 3 program.

    Args:
        path: The program file. The version statement selects the parser.

    Returns:
        The circuit of the program.
    """
    source = path.read_text(encoding="utf-8")
    if re.match(r"\s*(//[^\n]*\s*)*OPENQASM\s+2", source):
        return qasm2.loads(source, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    # Qiskit's own OpenQASM 3 parser. qasm3.loads needs the extra package
    # qiskit_qasm3_import.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return qasm3.loads_experimental(source)


def synthesize(path: Path, optimization_level: int, seed: int) -> Path:
    """Transpile one program to the Clifford+T basis and write the result.

    Args:
        path: The program file.
        optimization_level: The Qiskit preset optimization level, 0 to 3.
        seed: The seed of the stochastic transpiler passes, for reproducible output.

    Returns:
        The path of the written file.
    """
    circuit = transpile(
        load(path),
        basis_gates=BASIS_GATES,
        optimization_level=optimization_level,
        seed_transpiler=seed,
    )
    output = path.with_name(path.stem + SUFFIX + ".qasm")
    output.write_text(qasm3.dumps(circuit), encoding="utf-8")
    counts = ", ".join(f"{name}: {count}" for name, count in circuit.count_ops().items())
    sys.stdout.write(f"{path.name} -> {output.name} ({counts or 'no operations'})\n")
    return output


def main() -> int:
    """Run the command-line interface.

    Returns:
        The exit code: 0 on success, 1 if a program cannot be read or transpiled.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="OpenQASM files. A relative path is relative to PBC_Harness/inputs.",
    )
    parser.add_argument(
        "-O",
        "--optimization-level",
        type=int,
        choices=range(4),
        default=2,
        help="Qiskit preset optimization level (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=0, help="transpiler seed (default: %(default)s)")
    args = parser.parse_args()

    files = [INPUT_DIR / file for file in args.files] or sorted(
        path for path in INPUT_DIR.glob("*.qasm") if not path.stem.endswith(SUFFIX)
    )
    if not files:
        sys.stderr.write(f"No OpenQASM files in {INPUT_DIR}\n")
    succeeded = True
    for path in files:
        try:
            synthesize(path, args.optimization_level, args.seed)
        except Exception as error:  # ruff: ignore[blind-except] -- report the file and continue with the others
            sys.stderr.write(f"Cannot synthesize {path}: {error}\n")
            succeeded = False
    return 0 if succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
