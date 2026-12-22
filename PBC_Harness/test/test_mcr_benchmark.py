# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- tests of standalone scripts, not part of a package

"""Tests for the MCR benchmark driver and its exact check.

The tests use rotation lists written for them, not files of the authors'
dataset, which has no license. The adapter ``mcr_authors.py`` needs the
authors' environment and has no test here; experiment E1 of
``.agent/plans/pbc-mcr-benchmark.md`` validates it. The tests that run
pipelines need ``_pbc_harness`` and are skipped like those of
``test_pbc_harness_python.py`` if it is not built.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
from PBC_Harness.Benchmark.mcr_comparison import (
    HARNESS_VARIANTS,
    circuit_json_rotations,
    harness_pipeline,
    parse_dataset_line,
    read_dataset_file,
)
from PBC_Harness.harness_module import DEFAULT_MODULE_DIR
from PBC_Harness.Verification.circuit_comparison import (
    equal_up_to_clifford,
    rotation_list_circuit,
    rotation_list_operator,
)
from qiskit.quantum_info import Operator, Pauli

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from types import ModuleType

# A π/8 rotation and the Clifford rotation XX_{π/4}, written as two π/8 rotations, in both orders.
ROTATION_THEN_CLIFFORD = ["+ZI", "+XX", "+XX"]
CLIFFORD_THEN_ROTATION = ["+XX", "+XX", "+ZI"]

# The rotation XIX, then an MCR identity on three qubits (makeMCRIdentityAfterRotation in PBCTestSupport.h).
MCR_IDENTITY_AFTER_ROTATION = ["+XIX", "+ZZI", "+IZZ", "+IXI", "-ZXZ", "-ZZI", "-IZZ", "-IXI", "+ZXZ"]


@pytest.fixture(scope="module")
def harness() -> Iterator[ModuleType]:
    """Import ``_pbc_harness`` from the build directory, or skip if it is not built.

    Yields:
        The module.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(DEFAULT_MODULE_DIR)
        yield pytest.importorskip(
            "_pbc_harness", reason=f"build the target pbc-harness-python into {DEFAULT_MODULE_DIR}"
        )


@pytest.mark.parametrize(
    ("line", "rotation"),
    [("-X_X", "-XIX"), ("+Z_Y\n", "+ZIY"), ("  +XYZ  ", "+XYZ"), ("+__X", "+IIX")],
)
def test_dataset_line_becomes_rotation(line: str, rotation: str) -> None:
    """A dataset line keeps its sign and letter order, with I for _."""
    assert parse_dataset_line(line) == rotation


@pytest.mark.parametrize("line", ["X_X", "+", "+XQ", "*XX", ""])
def test_dataset_line_rejects_other_text(line: str) -> None:
    """A line that is not a signed Pauli product raises ValueError."""
    with pytest.raises(ValueError, match="is not a signed Pauli product"):
        parse_dataset_line(line)


def test_dataset_file_needs_products_of_its_qubit_count(tmp_path: Path) -> None:
    """A file reads in line order, and a product of another length names its line."""
    path = tmp_path / "0.txt"
    path.write_text("-X_X\n+ZZY", encoding="utf-8")
    assert read_dataset_file(path, 3) == ["-XIX", "+ZZY"]
    with pytest.raises(ValueError, match=r"0\.txt:1: '-X_X' has 3 letters, not 4"):
        read_dataset_file(path, 4)


def test_variant_pipelines_use_the_authors_settings() -> None:
    """The sweep runs seven sweeps, and both padded sweeps follow full_optimization(max_iter=n)."""
    assert {variant: harness_pipeline(variant, 5) for variant in HARNESS_VARIANTS} == {
        "pbc-sweep": "pbc-mcr-sweep{rounds=3}",
        "pbc-sweep-padded": "pbc-mcr-sweep{rounds=3 padding-attempts=5}",
        "pbc-merge": "pbc-mcr-merge",
        "pbc-merge-padded": "pbc-mcr-merge{rewrites=standard,endpoint,padded}",
        "pbc-merge-sweep": "pbc-mcr-merge,pbc-mcr-sweep{rounds=3 padding-attempts=5}",
        "pbc-reduce": "pbc-reduce-layers",
    }
    with pytest.raises(ValueError, match="'authors-loop' is not a harness variant"):
        harness_pipeline("authors-loop", 5)


@pytest.mark.parametrize("variant", HARNESS_VARIANTS)
def test_variant_pipelines_run(harness: ModuleType, variant: str) -> None:
    """Each pipeline parses, and its result is the input up to a Clifford operation after it."""
    result = harness.run_rotation_pipeline(MCR_IDENTITY_AFTER_ROTATION, pipeline=harness_pipeline(variant, 3))
    output = circuit_json_rotations(result.circuit_json, 3)
    assert len(output) == result.rotations_per_exponent.get(3, 0)
    assert equal_up_to_clifford(MCR_IDENTITY_AFTER_ROTATION, output, 3, clifford="after")


def test_circuit_json_keeps_the_rotation_list(harness: ModuleType) -> None:
    """Without a pass, the rotations of the circuit JSON are the input list, with sign and letter order."""
    rotations = ["+XIZ", "-YXI", "+ZZY", "-IIX"]
    result = harness.run_rotation_pipeline(rotations, pipeline="")
    assert circuit_json_rotations(result.circuit_json, 3) == rotations


def test_rotation_list_circuit_follows_the_convention() -> None:
    """``+P`` is exp(-iπ/8·P), and letter i acts on qubit i (Qiskit labels are little-endian)."""
    c, s = math.cos(math.pi / 8), math.sin(math.pi / 8)
    identity = np.eye(4)
    x_on_qubit_0 = Pauli("IX").to_matrix()
    z_on_qubit_1 = Pauli("ZI").to_matrix()
    expected = (c * identity + 1j * s * z_on_qubit_1) @ (c * identity - 1j * s * x_on_qubit_0)
    assert Operator(rotation_list_circuit(["+XI", "-IZ"], 2)) == Operator(expected)  # spellchecker:disable-line


def test_rotation_list_operator_equals_the_circuit_operator() -> None:
    """The matrix products give Qiskit's operator of the circuit, including global phase, and depend on each sign."""
    rotations = ["+XYZI", "-ZIXY", "+IIYX", "-YYII", "+ZXIZ", "-IZXY", "+XYZI"]
    expected = Operator(rotation_list_circuit(rotations, 4))
    assert rotation_list_operator(rotations, 4) == expected
    flipped = [*rotations[:3], "+YYII", *rotations[4:]]
    assert rotation_list_operator(flipped, 4) != expected


@pytest.mark.parametrize("rotation", ["XYZ", "+XY", "+XQZ", "-III"])
def test_rotation_list_operator_rejects_invalid_rotations(rotation: str) -> None:
    """A rotation without a sign, of another length, with another letter, or with only I raises ValueError."""
    with pytest.raises(ValueError, match=r"is not a rotation|has no letter other than I"):
        rotation_list_operator([rotation], 3)


@pytest.mark.parametrize(
    ("reference", "clifford", "equal"),
    [
        (ROTATION_THEN_CLIFFORD, "after", True),
        (CLIFFORD_THEN_ROTATION, "after", False),
        (CLIFFORD_THEN_ROTATION, "before", True),
        (ROTATION_THEN_CLIFFORD, "before", False),
    ],
)
def test_equal_up_to_clifford_on_one_side(
    reference: list[str], clifford: Literal["after", "before"], *, equal: bool
) -> None:
    """The result ZI matches only the program whose Clifford rotation stands on the named side.

    XX anticommutes with ZI, so the Clifford rotation does not commute past it,
    and the other side fails.
    """
    assert equal_up_to_clifford(reference, ["+ZI"], 2, clifford=clifford) is equal
