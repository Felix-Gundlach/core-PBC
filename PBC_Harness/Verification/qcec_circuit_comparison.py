# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# /// script
# requires-python = ">=3.11"
# dependencies = ["mqt.qcec>=3.12", "qiskit[qasm3-import]>=2.6.2"]
# ///

"""Check two quantum circuits for equivalence with MQT QCEC.

The released ``mqt.qcec`` package needs the released ``mqt-core``. That
version conflicts with the development build of ``mqt-core`` in the
repository's ``.venv``. Thus QCEC runs in a separate process, in an
environment that ``uv`` makes from the inline metadata at the top of this
file (PEP 723):

.. code-block:: bash

    uv run PBC_Harness/Verification/qcec_circuit_comparison.py a.qpy b.qasm

The command prints a JSON object such as
``{"equivalence": "equivalent", "equivalent": true}``, or
``{"error": "<message>"}`` if the check failed. The exit status is 0 if the
circuits are equivalent (up to global phase), 1 if they are not, and 2 if the
check failed. Input files can be QPY (``.qpy``, first circuit of the
file) or OpenQASM 2 or 3 (``.qasm``).

From the ``.venv`` environment, call :func:`compare_circuits`. It needs only
Qiskit: it writes the circuits to QPY files and runs this file with
``uv run``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from qiskit import QuantumCircuit, qasm2, qasm3, qpy

if TYPE_CHECKING:
    from collections.abc import Sequence

# QCEC equivalence criteria that prove equivalence.
EQUIVALENT_CRITERIA = frozenset({"equivalent", "equivalent_up_to_global_phase"})


class QCECUnavailableError(RuntimeError):
    """QCEC cannot run, because ``uv`` is missing or cannot install the packages."""


def compare_circuits(qc1: QuantumCircuit, qc2: QuantumCircuit, *, timeout: float | None = None) -> str:
    """Check two circuits for equivalence with QCEC in a separate process.

    Use this function from an environment that does not contain QCEC.

    Args:
        qc1: The first circuit.
        qc2: The second circuit.
        timeout: The maximum time in seconds for the check, or ``None`` for no limit.
            If the check takes longer, ``subprocess.TimeoutExpired`` is raised.

    Returns:
        The QCEC equivalence criterion, for example ``"equivalent"``,
        ``"equivalent_up_to_global_phase"``, ``"not_equivalent"`` or
        ``"probably_equivalent"``. Compare it with :data:`EQUIVALENT_CRITERIA`.

    Raises:
        QCECUnavailableError: If ``uv`` is not on ``PATH`` or cannot make the
            environment of this script, for example offline.
        RuntimeError: If QCEC or reading the circuits fails.
    """
    uv = shutil.which("uv")
    if uv is None:
        msg = "uv is not on PATH; it is necessary to run QCEC in its own environment"
        raise QCECUnavailableError(msg)
    with tempfile.TemporaryDirectory() as directory:
        paths = [Path(directory) / "circuit1.qpy", Path(directory) / "circuit2.qpy"]
        for circuit, path in zip((qc1, qc2), paths, strict=True):
            with path.open("wb") as file:
                qpy.dump(circuit, file)
        result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] -- fixed arguments, no shell
            [uv, "run", "--quiet", "--script", str(Path(__file__).resolve()), *map(str, paths)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    # The script prints a JSON object whenever it runs. No JSON means that uv
    # could not make its environment.
    try:
        output = json.loads(result.stdout)
    except json.JSONDecodeError:
        msg = f"uv cannot run the QCEC script (exit status {result.returncode}):\n{result.stderr.strip()}"
        raise QCECUnavailableError(msg) from None
    if "equivalence" not in output:
        msg = f"QCEC check failed: {output.get('error', result.stderr.strip())}"
        raise RuntimeError(msg)
    return str(output["equivalence"])


def load_circuit(path: Path) -> QuantumCircuit:
    """Read a circuit from a QPY or OpenQASM file.

    Args:
        path: A ``.qpy`` file, or a ``.qasm`` file in OpenQASM 2 or 3.

    Returns:
        The circuit. For QPY, the first circuit of the file.

    Raises:
        ValueError: If the file extension is not ``.qpy`` or ``.qasm``, or the QPY file is empty.
    """
    if path.suffix == ".qpy":
        with path.open("rb") as file:
            circuits = qpy.load(file)
        if not circuits:
            msg = f"{path}: the QPY file contains no circuit"
            raise ValueError(msg)
        return circuits[0]
    if path.suffix == ".qasm":
        text = path.read_text(encoding="utf-8")
        if "OPENQASM 3" in text:
            return qasm3.loads(text)
        return qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    msg = f"{path}: use a .qpy or .qasm file"
    raise ValueError(msg)


def main(argv: Sequence[str] | None = None) -> int:
    """Check the two circuits given on the command line and print the result as JSON.

    Args:
        argv: The command-line arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        0 if the circuits are equivalent (up to global phase), 1 if not.
    """
    # QCEC exists only in the environment of the script, not in the project environment that ty checks.
    from mqt import qcec  # ruff: ignore[import-outside-top-level]  # ty: ignore[unresolved-import]

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("circuit1", type=Path, help="first circuit (.qpy or .qasm)")
    parser.add_argument("circuit2", type=Path, help="second circuit (.qpy or .qasm)")
    args = parser.parse_args(argv)

    result = qcec.verify(load_circuit(args.circuit1), load_circuit(args.circuit2))
    equivalence = result.equivalence.name
    equivalent = equivalence in EQUIVALENT_CRITERIA
    sys.stdout.write(json.dumps({"equivalence": equivalence, "equivalent": equivalent}) + "\n")
    return 0 if equivalent else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # ruff: ignore[blind-except] -- report every failure with exit status 2
        sys.stdout.write(json.dumps({"error": f"{type(error).__name__}: {error}"}) + "\n")
        sys.stderr.write(f"error: {error}\n")
        sys.exit(2)
