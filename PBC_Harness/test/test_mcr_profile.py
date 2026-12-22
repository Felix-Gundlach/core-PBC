# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- tests of standalone scripts, not part of a package

"""Tests for the instruction counts of the MCR passes.

The test of the command ``count`` needs ``_pbc_harness`` and a ``perf`` that
can count instructions, and is skipped without them.
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from PBC_Harness.Benchmark.mcr_profile import (
    CountRow,
    compare,
    comparison_section,
    count_command,
    find_perf,
    fit_growth,
    main,
)
from PBC_Harness.harness_module import DEFAULT_MODULE_DIR

if TYPE_CHECKING:
    from pathlib import Path

ROW = CountRow(
    dataset="with_swap",
    qubits=6,
    circuit="0",
    variant="pbc-sweep",
    rotations=400,
    instructions=1_000_000,
    t_after=1,
    depth_after=1,
    circuit_sha256="a",
    statistics={"pbc-mcr-sweep.num-exchanges": 7},
)
MANIFEST = {
    "started_utc": "2026-01-01T00:00:00+00:00",
    "baseline": "before",
    "cpu": "CPU",
    "harness": {"git": {"revision": "r", "modified": False}, "python": "3.14", "build": {"build_dir": "build"}},
}


def test_fit_recovers_the_exponent() -> None:
    """The fit returns the factor and the exponent of an exact power law, and nothing for one input size."""
    fit = fit_growth([(size, 3 * size**2) for size in (100, 200, 500)])
    assert fit == pytest.approx((3, 2))
    assert fit_growth([(100, 5), (100, 6)]) is None


def test_comparison_of_equal_results() -> None:
    """A change below 1 % is not reported as a change, and rows of only one run are counted."""
    comparison = compare([ROW, replace(ROW, circuit="1")], [replace(ROW, instructions=1_009_000)])
    assert (len(comparison.pairs), comparison.only_before, comparison.only_after) == (1, 1, 0)
    assert not comparison.changed_circuits
    assert not comparison.differences
    text = "\n".join(comparison_section(comparison, MANIFEST, MANIFEST))
    assert "| with_swap | 6 | pbc-sweep | 1 | 1.0 | 1.0 | 0.99 | < 1 % | 0 | 0 |" in text
    assert "Not comparable" not in text


def test_comparison_of_a_costlier_run() -> None:
    """A higher cost is reported, and so is another processor, but the results stay equal."""
    comparison = compare([ROW], [replace(ROW, instructions=1_500_000)])
    assert not comparison.changed_circuits
    text = "\n".join(comparison_section(comparison, MANIFEST, MANIFEST | {"cpu": "other"}))
    assert "| 0.67 | +50.0 % | 0 | 1 |" in text
    assert "**Not comparable:** CPU was 'CPU' and is now 'other'" in text


def test_comparison_of_different_results() -> None:
    """A different T count, statistic, and circuit are listed; failed runs are not compared."""
    changed = replace(ROW, t_after=3, circuit_sha256="b", statistics={"pbc-mcr-sweep.num-exchanges": 8})
    comparison = compare([ROW], [changed])
    assert comparison.changed_circuits == [(ROW, changed)]
    assert comparison.differences == [
        "with_swap/6/0 pbc-sweep: T count 1 → 3, `pbc-mcr-sweep.num-exchanges` 7 → 8, other circuit"
    ]
    failed = compare([ROW], [replace(ROW, status="failed")])
    assert (failed.failed, failed.pairs) == (1, [])


def test_find_perf_rejects_a_failing_program() -> None:
    """A requested program that fails or is missing is an error, without a search for another one."""
    for program in ("false", "/nonexistent/perf"):
        with pytest.raises(FileNotFoundError, match=rf"No working perf \(tried \S*{program}\)"):
            find_perf(program)


def test_count_and_compare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The command counts a two-qubit circuit, repeats the count, and fails on a different baseline circuit."""
    monkeypatch.syspath_prepend(DEFAULT_MODULE_DIR)
    pytest.importorskip("_pbc_harness", reason=f"build the target pbc-harness-python into {DEFAULT_MODULE_DIR}")
    try:
        count_command(find_perf(), ["true"], controlled=False)
    except (FileNotFoundError, RuntimeError) as error:
        pytest.skip(str(error))

    dataset = tmp_path / "dataset"
    (dataset / "2").mkdir(parents=True)
    (dataset / "2" / "0.txt").write_text("+ZZ\n+X_\n-X_\n", encoding="utf-8")
    (dataset / "manifest.json").write_text(json.dumps({"qubits": {"2": {"start_program": ["+ZZ"]}}}), encoding="utf-8")
    before, after = tmp_path / "before", tmp_path / "after"
    options = ["count", "--dataset", str(dataset), "--variants", "pbc-merge"]
    assert main([*options, "--output-dir", str(before)]) == 0
    with (before / "counts.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(row["status"], row["rotations"], row["t_after"]) for row in rows] == [("ok", "3", "1")]
    assert int(rows[0]["instructions"]) > 0

    options += ["--baseline", str(before), "--output-dir", str(after)]
    assert main(options) == 0
    assert "| < 1 % | 0 | 0 |" in (after / "summary.md").read_text(encoding="utf-8")

    # A baseline with another circuit stands for a pass that changed its result.
    counts = before / "counts.csv"
    counts.write_text(counts.read_text(encoding="utf-8").replace(rows[0]["circuit_sha256"], "0"), encoding="utf-8")
    assert main(options) == 1
    assert main([*options, "--allow-result-changes"]) == 0
