# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- tests of standalone scripts, not part of a package

"""Tests for the Python module ``_pbc_harness`` and the verification of its exports.

The module is optional (``-DMQT_BUILD_PBC_HARNESS_PYTHON=ON``). The tests look
for it where ``circuit_creation.py`` does, in ``build/release``, and are skipped
if it is not there. The tests compare circuits with Qiskit only: the QCEC check
of ``compare_circuits`` needs ``uv`` and can download packages. The C++ tests of
the harness own the semantics of the passes; the tests of
``run_rotation_pipeline`` check the rotation convention, the result, and the
failures of the binding.
"""

from __future__ import annotations

import json
import math
import warnings
from typing import TYPE_CHECKING

import pytest
from PBC_Harness.harness_module import DEFAULT_MODULE_DIR
from PBC_Harness.pbc_to_qiskit import load_circuit
from PBC_Harness.Verification.circuit_comparison import split_final_measurements
from PBC_Harness.Verification.circuit_creation import load_lowered_qasm
from qiskit import QuantumCircuit, qasm3
from qiskit.circuit.library import PauliProductRotationGate
from qiskit.exceptions import ExperimentalWarning
from qiskit.quantum_info import Clifford, Operator, Pauli

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

# A Clifford+T program with a global phase in its PBC form and a measurement map
# that a wrong clbit index would change.
PROGRAM = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
t q[0];
h q[0];
s q[1];
cx q[0], q[1];
c[0] = measure q[1];
c[1] = measure q[0];
"""

# The rotation `XIX`, then an MCR identity on three qubits: four rotations and
# their inverses (`makeMCRIdentityAfterRotation` in `PBCTestSupport.h`).
MCR_IDENTITY = ["+ZZI", "+IZZ", "+IXI", "-ZXZ"]
INVERSE_SIGN = {"+": "-", "-": "+"}
MCR_IDENTITY_AFTER_ROTATION = [
    "+XIX",
    *MCR_IDENTITY,
    *(INVERSE_SIGN[rotation[0]] + rotation[1:] for rotation in MCR_IDENTITY),
]


@pytest.fixture(scope="module")
def harness() -> Iterator[ModuleType]:
    """Import ``_pbc_harness`` from the build directory, or skip if it is not built.

    Yields:
        The module.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(DEFAULT_MODULE_DIR)
        # A module that exists but cannot be loaded raises ImportError, which is not skipped.
        yield pytest.importorskip(
            "_pbc_harness", reason=f"build the target pbc-harness-python into {DEFAULT_MODULE_DIR}"
        )


def test_exports_keep_the_program(harness: ModuleType) -> None:
    """Both exports of the pbc stage have the measurements and the unitary of the program."""
    export = harness.export_stage(PROGRAM)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        reference = qasm3.loads_experimental(PROGRAM)
    via_json = load_circuit(json.loads(export.circuit_json), layers="inline")
    via_qasm = load_lowered_qasm(export.qasm)

    reference_unitary, reference_measurements = split_final_measurements(reference)
    assert reference_measurements == {(1, 0), (0, 1)}
    for circuit in (via_json, via_qasm):
        unitary, measurements = split_final_measurements(circuit)
        assert measurements == reference_measurements
        # Equal, including global phase.
        assert Operator(unitary) == Operator(reference_unitary)


def test_later_stages_have_no_unitary_part(harness: ModuleType) -> None:
    """After Clifford absorption, the measurements are not final, so the comparison refuses the circuit."""
    export = harness.export_stage(PROGRAM, stage="absorbed")
    with pytest.raises(ValueError, match="mid-circuit measurement"):
        split_final_measurements(load_circuit(json.loads(export.circuit_json)))


@pytest.mark.parametrize("stage", ["qco", "unknown"])
def test_rejects_stages_without_json_export(harness: ModuleType, stage: str) -> None:
    """Only PBC stages have a circuit JSON export."""
    with pytest.raises(ValueError, match=f"'{stage}' is not a PBC stage; use one of: pbc, absorbed"):
        harness.export_stage(PROGRAM, stage=stage)


def test_reports_diagnostics(harness: ModuleType) -> None:
    """A failing pass raises RuntimeError with its diagnostic and the source line."""
    program = PROGRAM.replace("s q[1];", "rx(0.5) q[1];")
    with pytest.raises(
        RuntimeError, match=r"(?s)<input>:7:1: error: 'qco\.rx' op cannot be converted.*rx\(0\.5\) q\[1\];"
    ):
        harness.export_stage(program)


def rotation_list_circuit(rotations: list[str]) -> QuantumCircuit:
    """Build the circuit of a rotation list with Qiskit alone.

    ``±P`` is ``exp(∓iπ/8·P)`` with letter ``i`` on qubit ``i``. Qiskit's gate
    applies ``exp(-iθ/2·P)`` and reads its label little-endian.

    Args:
        rotations: The rotations ``±P`` in program order.

    Returns:
        The circuit.
    """
    circuit = QuantumCircuit(len(rotations[0]) - 1)
    for rotation in rotations:
        angle = math.pi / 4 if rotation[0] == "+" else -math.pi / 4
        circuit.append(PauliProductRotationGate(Pauli(rotation[:0:-1]), angle), circuit.qubits)
    return circuit


def test_rotation_list_keeps_letter_order_and_sign(harness: ModuleType) -> None:
    """Without a pass, the circuit JSON has the operator of the rotation list, including global phase."""
    rotations = ["+XIZ", "-YXI", "+ZZY", "-IXX"]
    result = harness.run_rotation_pipeline(rotations, pipeline="")
    assert result.rotations_per_exponent == {3: len(rotations)}
    assert result.num_layer_ops == 0
    assert not result.ir
    circuit = load_circuit(json.loads(result.circuit_json))
    assert Operator(circuit) == Operator(rotation_list_circuit(rotations))


def test_rotation_pipeline_removes_mcr_identity(harness: ModuleType) -> None:
    """The MCR sweep leaves one rotation, in layers, up to a Clifford operation after it."""
    result = harness.run_rotation_pipeline(MCR_IDENTITY_AFTER_ROTATION, pipeline="pbc-mcr-sweep", emit_ir=True)
    assert result.rotations_per_exponent == {3: 1}
    assert result.num_layer_ops == result.num_layers
    assert "pbc.layer" in result.ir
    assert result.seconds > 0
    assert set(result.statistics) >= {"pbc-mcr-sweep.num-rotations-after", "pbc-mcr-sweep.num-sweeps"}
    output = Operator(load_circuit(json.loads(result.circuit_json), layers="inline"))
    remainder = Operator(rotation_list_circuit(MCR_IDENTITY_AFTER_ROTATION)).dot(output.adjoint())
    # Raises QiskitError if the remainder is not a Clifford operator.
    Clifford.from_operator(remainder)


@pytest.mark.parametrize(
    ("rotations", "message"),
    [
        (["+XQ"], r"rotation 1 \('\+XQ'\) has the letter 'Q'"),
        (["+XX", "-X"], r"rotation 2 \('-X'\) has 1 letters, but rotation 1 has 2"),
        ([], "the rotation list is empty"),
    ],
)
def test_rotation_pipeline_rejects_invalid_rotations(harness: ModuleType, rotations: list[str], message: str) -> None:
    """An invalid rotation list raises ValueError with the reason."""
    with pytest.raises(ValueError, match=message):
        harness.run_rotation_pipeline(rotations, pipeline="")


def test_rotation_pipeline_rejects_unknown_pass(harness: ModuleType) -> None:
    """An unknown pass name raises ValueError that names the pass."""
    with pytest.raises(ValueError, match="'pbc-unknown' does not refer to a registered pass"):
        harness.run_rotation_pipeline(["+XX"], pipeline="pbc-unknown")


def test_rotation_pipeline_reports_pass_failure(harness: ModuleType) -> None:
    """A failing pass raises RuntimeError with its diagnostic and the rotation of its location."""
    with pytest.raises(RuntimeError, match=r"(?s)<rotations>:1:1: error: 'pbc\.layer' op cannot be lowered.*\+XX"):
        harness.run_rotation_pipeline(["+XX"], pipeline="pbc-group-layers,pbc-to-qco")
