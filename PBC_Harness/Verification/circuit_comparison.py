# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- the harness scripts are no package; run them with python -m

"""Compare two measured circuits by their unitary part and final measurements.

Two circuits that end with measurements are equivalent here if they have the
same registers, measure the same qubits into the same classical bits at the
end, and apply the same unitary before these measurements, up to global phase.
Two independent checks compare the unitaries: MQT QCEC, which runs in its own
environment (see ``qcec_circuit_comparison.py``), and Qiskit's ``Operator``.
Both must accept. If QCEC cannot run, for example because ``uv`` is missing or
cannot install QCEC, the verdict reports this and Qiskit decides alone.

A circuit that measures a qubit before a later operation on it has no unitary
part, so the comparison does not apply to it. The ``absorbed``, ``layers``,
``reduced``, and ``mcr-merge`` stages of the harness are such circuits: they keep the
outcome distribution of the program, not its unitary.

:func:`equal_up_to_clifford` checks a weaker relation for lists of π/8
rotations without measurements, such as the results of ``run_rotation_pipeline``
and of the MCR compiler of Mori, Hakoshima, and Fujii: the two lists must be
equal up to a Clifford operation before or after the second list.

Run the importing script with ``python -m`` from the repository root, so that
``PBC_Harness`` is importable.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
from PBC_Harness.Verification.qcec_circuit_comparison import EQUIVALENT_CRITERIA, QCECUnavailableError
from PBC_Harness.Verification.qcec_circuit_comparison import compare_circuits as qcec_compare_circuits
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliProductRotationGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli

if TYPE_CHECKING:
    from collections.abc import Sequence

# The name of Qiskit's PauliProductMeasurement instruction.
PAULI_PRODUCT_MEASUREMENT = "pauli_product_measurement"
PAULI_LETTERS = frozenset("IXYZ")


def split_final_measurements(circuit: QuantumCircuit) -> tuple[QuantumCircuit, frozenset[tuple[int, int]]]:
    """Split a circuit into its unitary part and its final measurements.

    The function first decomposes each ``PauliProductMeasurement``. A
    measurement of ``+Z`` on one qubit becomes a plain ``measure``; every other
    product changes the basis back after the ``measure``, so that ``measure`` is
    not final. A ``measure`` is final if no later operation other than a
    barrier acts on its qubit or its classical bit.

    Args:
        circuit: The circuit.

    Returns:
        The circuit without its final measurements, with the registers and the
        global phase of ``circuit``, and the final measurements as pairs of
        qubit index and classical bit index.

    Raises:
        ValueError: If a ``measure`` is not final (a mid-circuit measurement).
    """
    decomposed = circuit.decompose(gates_to_decompose=[PAULI_PRODUCT_MEASUREMENT])
    # Scan backwards: a measure is final if no operation after it used its bits.
    used_qubits: set[int] = set()
    used_clbits: set[int] = set()
    measurements: set[tuple[int, int]] = set()
    kept = []
    for instruction in reversed(decomposed.data):
        qubits = [decomposed.find_bit(qubit).index for qubit in instruction.qubits]
        clbits = [decomposed.find_bit(clbit).index for clbit in instruction.clbits]
        name = instruction.operation.name
        if name == "measure":
            if qubits[0] in used_qubits or clbits[0] in used_clbits:
                msg = (
                    f"mid-circuit measurement of qubit {qubits[0]} into bit {clbits[0]}: "
                    "the circuit does not keep the unitary of the program"
                )
                raise ValueError(msg)
            measurements.add((qubits[0], clbits[0]))
        else:
            kept.append(instruction)
        if name != "barrier":
            used_qubits.update(qubits)
            used_clbits.update(clbits)
    unitary = decomposed.copy_empty_like()
    for instruction in reversed(kept):
        unitary.append(instruction)
    return unitary, frozenset(measurements)


def _register_layout(circuit: QuantumCircuit) -> str:
    """Return the registers of a circuit as text, such as ``q[2], c[2]``.

    Args:
        circuit: The circuit.

    Returns:
        The quantum registers and then the classical registers, each in order.
    """
    return ", ".join(f"{register.name}[{register.size}]" for register in [*circuit.qregs, *circuit.cregs])


def compare_circuits(qc1: QuantumCircuit, qc2: QuantumCircuit) -> tuple[bool, str]:
    """Check two circuits for equal registers, final measurements, and unitary.

    The function compares the registers and the final measurements first,
    because the unitary comparison removes the measurements. Then QCEC and
    Qiskit's ``Operator`` compare the unitary parts. Both must find them equal
    up to global phase. Qiskit also reports if the global phases are equal. If
    QCEC is not available (``QCECUnavailableError``), the message gives the
    reason, and the result is the Qiskit verdict alone.

    A mid-circuit measurement in either circuit raises the ``ValueError`` of
    :func:`split_final_measurements`. If the QCEC check runs and fails,
    ``qcec_circuit_comparison.compare_circuits`` raises its ``RuntimeError``.

    Args:
        qc1: The first circuit.
        qc2: The second circuit.

    Returns:
        True if the circuits are equivalent, and a message with the verdicts.
    """
    unitary1, measurements1 = split_final_measurements(qc1)
    unitary2, measurements2 = split_final_measurements(qc2)
    layout1, layout2 = _register_layout(qc1), _register_layout(qc2)
    if layout1 != layout2:
        return False, f"the registers differ: {layout1} and {layout2}"
    if measurements1 != measurements2:
        return False, (
            f"the final measurements (qubit, bit) differ: {sorted(measurements1)} and {sorted(measurements2)}"
        )

    # Only a missing QCEC lets Qiskit decide alone. A failing QCEC check raises.
    try:
        qcec_result = qcec_compare_circuits(unitary1, unitary2)
        qcec_accepts = qcec_result in EQUIVALENT_CRITERIA
    except QCECUnavailableError as error:
        # The verdict is one line of the report.
        reason = " ".join(str(error).split())
        qcec_result = f"not run: {reason}"
        qcec_accepts = True
    operator1, operator2 = Operator(unitary1), Operator(unitary2)
    if operator1 == operator2:
        qiskit_result = "equal, including global phase"
    elif operator1.equiv(operator2):
        qiskit_result = "equal up to global phase"
    else:
        qiskit_result = "not equal"
    equivalent = qcec_accepts and operator1.equiv(operator2)
    return equivalent, f"QCEC: {qcec_result}; Qiskit Operator: {qiskit_result}"


def _check_rotation(rotation: str, num_qubits: int) -> None:
    """Check one rotation of a rotation list.

    Args:
        rotation: The rotation.
        num_qubits: The number of qubits.

    Raises:
        ValueError: If the rotation is not ``+P`` or ``-P``, has another
            length, or has only the letter ``I``.
    """
    sign, product = rotation[:1], rotation[1:]
    if sign not in {"+", "-"} or len(product) != num_qubits or not set(product) <= PAULI_LETTERS:
        msg = f"{rotation!r} is not a rotation +P or -P with {num_qubits} letters I, X, Y, or Z"
        raise ValueError(msg)
    if set(product) <= {"I"}:
        msg = f"{rotation!r} has no letter other than I"
        raise ValueError(msg)


def rotation_list_circuit(rotations: Sequence[str], num_qubits: int) -> QuantumCircuit:
    """Build the circuit of a list of π/8 rotations.

    The list has the form of ``run_rotation_pipeline`` in ``_pbc_harness``. Each
    rotation is ``+P`` or ``-P``, where ``P`` has one letter ``I``, ``X``,
    ``Y``, or ``Z`` for each qubit, and letter ``i`` acts on qubit ``i``.
    ``+P`` is the rotation ``exp(-iπ/8·P)`` and ``-P`` is ``exp(iπ/8·P)``. Each
    rotation becomes a ``PauliProductRotationGate`` with the angle ``±π/4`` on
    the qubits whose letter is not ``I``. Qiskit Pauli labels are little-endian,
    so the label is the product on these qubits reversed.

    Args:
        rotations: The rotations in program order.
        num_qubits: The number of qubits, the length of each product.

    Returns:
        The circuit, with global phase 0. A rotation that is not ``+P`` or
        ``-P``, has another length, or has only the letter ``I`` raises
        ``ValueError``.
    """
    circuit = QuantumCircuit(num_qubits)
    for rotation in rotations:
        _check_rotation(rotation, num_qubits)
        sign, product = rotation[:1], rotation[1:]
        support = [qubit for qubit, letter in enumerate(product) if letter != "I"]
        label = "".join(product[qubit] for qubit in reversed(support))
        angle = math.pi / 4 if sign == "+" else -math.pi / 4
        circuit.append(PauliProductRotationGate(Pauli(label), angle), support)
    return circuit


def rotation_list_operator(rotations: Sequence[str], num_qubits: int) -> Operator:
    """Return the operator of a list of π/8 rotations.

    The result equals ``Operator(rotation_list_circuit(rotations, num_qubits))``
    up to rounding, including global phase. That call simulates the gates that
    define each ``PauliProductRotationGate``. This function instead multiplies
    the matrix ``M`` of the rotations so far with the next rotation ``±P``:
    ``exp(∓iπ/8·P)·M = cos(π/8)·M ∓ i·sin(π/8)·P·M``. The matrix of ``P`` has
    one entry in each row, so a rotation costs ``O(4^n)`` for ``n`` qubits.

    Args:
        rotations: The rotations in program order, in the form of
            :func:`rotation_list_circuit`.
        num_qubits: The number of qubits, the length of each product.

    Returns:
        The operator, a dense matrix with ``2^n`` rows and columns. A rotation
        that is not valid raises the ``ValueError`` of
        :func:`rotation_list_circuit`.
    """
    cosine, sine = math.cos(math.pi / 8), math.sin(math.pi / 8)
    matrix = np.eye(2**num_qubits, dtype=complex)
    for rotation in rotations:
        _check_rotation(rotation, num_qubits)
        # Letter i acts on qubit i, and Qiskit labels are little-endian.
        pauli = Pauli(rotation[:0:-1]).to_matrix(sparse=True)
        factor = -1j * sine if rotation[0] == "+" else 1j * sine
        matrix = cosine * matrix + factor * (pauli @ matrix)
    return Operator(matrix)


def equal_up_to_clifford(
    reference: Sequence[str],
    result: Sequence[str],
    num_qubits: int,
    *,
    clifford: Literal["after", "before"],
) -> bool:
    """Check that two rotation lists are equal up to a Clifford operation.

    Let ``U`` be the operator of ``reference`` and ``V`` that of ``result``, both
    built with :func:`rotation_list_operator`. With ``clifford="after"``, the
    function checks that ``U = C·V`` for a Clifford operator ``C``, that is
    ``result`` followed by ``C`` in program order, which holds if ``U·V⁻¹`` is
    Clifford. The rotation pipelines of the harness give this form: they move
    the Clifford rotations behind the π/8 rotations and remove them at the end.
    With ``clifford="before"``, it checks ``U = V·C``, that is ``C`` followed by
    ``result``, which holds if ``V⁻¹·U`` is Clifford. The MCR compiler of the
    authors gives this form: it moves the Clifford rotations to the front.

    The check ignores global phase. It builds dense matrices with ``2^n`` rows
    and columns, so its time and memory grow as ``4^n`` for ``n`` qubits. A
    rotation of either list that is not valid raises the ``ValueError`` of
    :func:`rotation_list_operator`.

    Args:
        reference: The rotations of the expected program in program order.
        result: The rotations of the result in program order.
        num_qubits: The number of qubits of both lists.
        clifford: Where the Clifford operation stands relative to ``result``
            in program order.

    Returns:
        True if the lists are equal up to a Clifford operation on that side.
    """
    expected = rotation_list_operator(reference, num_qubits)
    actual = rotation_list_operator(result, num_qubits)
    # Operator.dot is the matrix product: a.dot(b) applies b first.
    remainder = expected.dot(actual.adjoint()) if clifford == "after" else actual.adjoint().dot(expected)
    try:
        # Raises QiskitError for an operator that is not Clifford.
        Clifford.from_operator(remainder)
    except QiskitError:
        return False
    return True
