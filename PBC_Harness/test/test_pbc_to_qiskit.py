# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- tests of standalone scripts, not part of a package

"""Tests for the import of exported PBC programs into Qiskit circuits."""

from __future__ import annotations

import copy
import json
import math
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from pbc_to_qiskit import FormatError, load_circuit, main, parse_program, summarize
from qiskit import qpy, transpile
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import Operator

if TYPE_CHECKING:
    from pathlib import Path

PAULI_MATRICES = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def make_file(
    operations: list[dict[str, Any]],
    *,
    num_qubits: int = 3,
    num_clbits: int = 0,
    global_phase: float = 0.0,
) -> dict[str, Any]:
    """Return the content of a file with one register ``q`` and, optionally, one register ``c``."""
    return {
        "format": "pbc-harness-circuit",
        "version": 1,
        "stage": "test",
        "qubit_registers": [{"name": "q", "size": num_qubits}],
        "clbit_registers": [{"name": "c", "size": num_clbits}] if num_clbits else [],
        "global_phase": global_phase,
        "operations": operations,
    }


def ppr(paulis: str, qubits: list[int], sign: int = 1, angle_exponent: int = 3) -> dict[str, Any]:
    """Return a rotation entry on slots of the register ``q``."""
    return {
        "kind": "ppr",
        "paulis": paulis,
        "qubits": [["q", qubit] for qubit in qubits],
        "sign": sign,
        "angle_exponent": angle_exponent,
    }


def ppm(paulis: str, qubits: list[int], sign: int = 1, clbit: int = 0) -> dict[str, Any]:
    """Return a measurement entry on slots of ``q`` that writes to ``c[clbit]``."""
    return {
        "kind": "ppm",
        "paulis": paulis,
        "qubits": [["q", qubit] for qubit in qubits],
        "sign": sign,
        "clbit": ["c", clbit],
    }


def pauli_matrix(paulis: str, qubits: list[int], num_qubits: int) -> np.ndarray:
    """Return the matrix of the product, with letter ``i`` on qubit ``qubits[i]``.

    Qiskit's qubit 0 is the least significant bit of a basis index, so the
    factor of the highest qubit comes first in the Kronecker product.
    """
    letters = ["I"] * num_qubits
    for letter, qubit in zip(paulis, qubits, strict=True):
        letters[qubit] = letter
    matrix = np.eye(1, dtype=complex)
    for letter in reversed(letters):
        matrix = np.kron(matrix, PAULI_MATRICES[letter])
    return matrix


@pytest.mark.parametrize(
    ("paulis", "qubits"),
    [
        ("ZX", [0, 1]),
        ("ZX", [1, 0]),
        ("XYZ", [0, 1, 2]),
        ("XIY", [2, 0, 1]),
    ],
)
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("angle_exponent", [1, 3, 4])
def test_rotation_is_exp_of_product(paulis: str, qubits: list[int], sign: int, angle_exponent: int) -> None:
    """A rotation is ``exp(-iPφ) = cos φ·I - i·sin φ·P`` with ``φ = sign·π/2^k``, including global phase."""
    circuit = load_circuit(make_file([ppr(paulis, qubits, sign, angle_exponent)]))

    angle = sign * math.pi / 2**angle_exponent
    product = pauli_matrix(paulis, qubits, 3)
    expected = math.cos(angle) * np.eye(8) - 1j * math.sin(angle) * product
    np.testing.assert_allclose(Operator(circuit).data, expected, atol=1e-12)


@pytest.mark.parametrize(
    ("operations", "outcomes"),
    [
        # On |0⟩, Z has the eigenvalue +1 and -Z the eigenvalue -1.
        pytest.param([ppm("Z", [0])], {"0"}, id="Z"),
        pytest.param([ppm("Z", [0], sign=-1)], {"1"}, id="-Z"),
        # exp(-iπ/4·Y) prepares |+⟩ on q[0], so the state is an eigenstate of X
        # on q[0] and Z on q[1]. The product with the letters in the other
        # order has no definite value, so this catches a reversed label.
        pytest.param([ppr("Y", [0], angle_exponent=2), ppm("XZ", [0, 1])], {"0"}, id="XZ"),
        pytest.param([ppr("Y", [0], angle_exponent=2), ppm("XZ", [0, 1], sign=-1)], {"1"}, id="-XZ"),
        pytest.param([ppr("Y", [0], angle_exponent=2), ppm("ZX", [0, 1])], {"0", "1"}, id="ZX"),
    ],
)
def test_measurement_outcomes(operations: list[dict[str, Any]], outcomes: set[str]) -> None:
    """A measurement of ``sign·P`` gives 0 for the eigenvalue +1 and 1 for -1."""
    circuit = load_circuit(make_file(operations, num_qubits=2, num_clbits=1))
    backend = BasicSimulator()
    # With 256 shots, a random outcome misses one value with probability 2^-255.
    counts = backend.run(transpile(circuit, backend), shots=256, seed_simulator=7).result().get_counts()
    assert set(counts) == outcomes


def two_layer_file() -> dict[str, Any]:
    """Return a file with a rotation, two layers, and a global phase."""
    return make_file(
        [
            ppr("Y", [1], angle_exponent=2),
            {"kind": "layer", "operations": [ppr("ZX", [1, 0]), ppr("Z", [2], sign=-1)]},
            {"kind": "layer", "operations": [ppr("X", [1]), ppr("X", [2], angle_exponent=4)]},
        ],
        global_phase=0.3,
    )


def test_global_phase_and_layers() -> None:
    """The circuit keeps the global phase, and both layer modes give the same operator."""
    with_barriers = load_circuit(two_layer_file(), layers="barrier")
    inline = load_circuit(two_layer_file(), layers="inline")

    assert with_barriers.global_phase == pytest.approx(0.3)
    assert with_barriers.metadata == {"stage": "test"}
    # One barrier before the first layer, one between the layers, and one after the second.
    assert with_barriers.count_ops()["barrier"] == 3
    assert "barrier" not in inline.count_ops()
    assert Operator(with_barriers) == Operator(inline)


def test_summary_and_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command prints the counts and saves a QPY file that loads to the same circuit."""
    data = two_layer_file()
    data["operations"].append(ppm("X", [0]))
    data["clbit_registers"] = [{"name": "c", "size": 1}]
    summary = summarize(parse_program(data))
    assert summary.rotations_by_exponent == {2: 1, 3: 3, 4: 1}
    assert summary.measurements == 1
    assert summary.layers == 2

    path = tmp_path / "test-output.pbc.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    qpy_path = tmp_path / "test.qpy"
    assert main([str(path), "--qpy", str(qpy_path)]) == 0
    output = capsys.readouterr().out
    assert summary.format() in output
    assert "k = 3: 3 (T count)" in output
    with qpy_path.open("rb") as file:
        assert qpy.load(file)[0] == load_circuit(path)


def test_command_reports_invalid_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command exits with status 1 and names the problem for an invalid file."""
    path = tmp_path / "invalid.pbc.json"
    path.write_text(json.dumps({"format": "other"}), encoding="utf-8")
    assert main([str(path)]) == 1
    assert "$.format" in capsys.readouterr().err


def replace(data: dict[str, Any], path: tuple[str | int, ...], value: object) -> dict[str, Any]:
    """Return a deep copy of ``data`` with the member at ``path`` set to ``value``."""
    result = copy.deepcopy(data)
    target: Any = result
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return result


VALID = make_file([ppr("ZX", [1, 0]), ppm("Z", [2])], num_clbits=1)


@pytest.mark.parametrize(
    ("data", "json_path"),
    [
        pytest.param(replace(VALID, ("format",), "other"), "$.format", id="format"),
        pytest.param(replace(VALID, ("version",), 2), "$.version", id="version"),
        pytest.param(replace(VALID, ("operations", 0, "kind"), "cnot"), "$.operations[0].kind", id="kind"),
        pytest.param(replace(VALID, ("operations", 0, "paulis"), "ZA"), "$.operations[0].paulis", id="letter"),
        pytest.param(replace(VALID, ("operations", 0, "paulis"), "ZXZ"), "$.operations[0].qubits", id="length"),
        pytest.param(
            replace(VALID, ("operations", 1, "qubits", 0, 0), "r"), "$.operations[1].qubits[0][0]", id="register"
        ),
        pytest.param(replace(VALID, ("operations", 0, "qubits", 1, 1), 3), "$.operations[0].qubits[1][1]", id="index"),
        pytest.param(replace(VALID, ("operations", 1, "clbit", 1), 1), "$.operations[1].clbit[1]", id="clbit"),
    ],
)
def test_rejects_invalid_content(data: dict[str, Any], json_path: str) -> None:
    """Content that does not follow the format raises ``ValueError`` with the JSON path of the problem."""
    with pytest.raises(FormatError, match=re.escape(json_path) + ":"):
        load_circuit(data)
    assert issubclass(FormatError, ValueError)


def test_accepts_the_valid_reference() -> None:
    """The content that the rejection cases change is valid."""
    circuit = load_circuit(VALID)
    assert circuit.count_ops() == {"pauli_product_rotation": 1, "pauli_product_measurement": 1}
