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
of ``compare_circuits`` needs ``uv`` and can download packages.
"""

from __future__ import annotations

import json
import warnings
from typing import TYPE_CHECKING

import pytest
from PBC_Harness.pbc_to_qiskit import load_circuit
from PBC_Harness.Verification.circuit_comparison import split_final_measurements
from PBC_Harness.Verification.circuit_creation import DEFAULT_MODULE_DIR, load_lowered_qasm
from qiskit import qasm3
from qiskit.exceptions import ExperimentalWarning
from qiskit.quantum_info import Operator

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
