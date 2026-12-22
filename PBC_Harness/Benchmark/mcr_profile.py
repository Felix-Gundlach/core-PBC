# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# ruff: file-ignore[implicit-namespace-package] -- the harness scripts are no package; run them with python -m

r"""Count the instructions of the MCR passes, and run one circuit for a profiler.

The time of a pass on a desktop machine varies by several percent or more. The
number of instructions that it executes repeats almost exactly, so it shows
small changes. This script has two commands:

- ``count`` runs harness variants of ``mcr_comparison.py`` on its circuits, each
  run in its own process under ``perf stat``. It reports the instructions, how
  they grow with the input, and, with ``--baseline``, the differences from an
  earlier ``count``.
- ``run`` runs one variant on one circuit file and does nothing else. Start it
  under ``perf record`` or Valgrind to profile a pass.

Run the script from the repository root with the Python of ``.venv``, after
building the target ``pbc-harness-python`` (see "Performance" in
``PBC_Harness/LOCAL_BUILD.md``):

    .venv/bin/python -m PBC_Harness.Benchmark.mcr_profile count --output-dir <before>
    .venv/bin/python -m PBC_Harness.Benchmark.mcr_profile count --baseline <before>

The count covers the call of ``run_rotation_pipeline``: building the program,
the passes, the checks of the result, and the export. It does not cover the
start of Python. ``count`` turns off address space layout randomization, because
hash tables with pointer keys collide differently at other addresses.

``count`` writes ``counts.csv`` (one row for each circuit and variant),
``summary.md``, and ``manifest.json`` to the output directory, by default
``PBC_Harness/benchmark_runs/<UTC time>``. Its exit status is 0 on success, 1 if
a run failed or a circuit differs from the baseline without
``--allow-result-changes``, and 2 if it cannot start, for example without a
working ``perf``. Higher costs do not change the exit status.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from PBC_Harness.Benchmark.mcr_comparison import (
    DEFAULT_MCR_ROOT,
    DEFAULT_OUTPUT_PARENT,
    HARNESS_VARIANTS,
    OK,
    PI_8_EXPONENT,
    REPOSITORY_ROOT,
    build_settings,
    cpu_model,
    generated_groups,
    git_state,
    harness_pipeline,
    parse_qubits,
    parse_variants,
    published_groups,
    read_dataset_file,
)
from PBC_Harness.harness_module import DEFAULT_MODULE_DIR, import_harness

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Sequence

    from PBC_Harness.Benchmark.mcr_comparison import CircuitGroup

MODULE_NAME = "PBC_Harness.Benchmark.mcr_profile"

# The default selection of count, which keeps a run short.
DEFAULT_PUBLISHED_QUBITS = [6, 7, 8, 9]
DEFAULT_SAMPLES = 5
DEFAULT_VARIANTS = ["pbc-sweep", "pbc-merge", "pbc-reduce"]

# Instructions in user mode, which perf can count without special rights.
EVENT = "instructions:u"

# A code change moves addresses, which alone can change a count by a few tenths of a percent. The
# comparison reports only changes of at least this share.
CHANGE_THRESHOLD = 0.01

# The runs that count starts at the same time. Other processes do not change the instructions of a run, only its time.
PARALLEL_RUNS = min(4, os.cpu_count() or 1)

# The environment of the measured process, the same for each caller. Other variables move the heap, which alone changed
# counts by up to 0.7 %, so a VS Code task and a terminal would differ.
RUN_ENVIRONMENT = {"PATH": os.defpath, "PYTHONHASHSEED": "0"}

LINUX_TOOLS = Path("/usr/lib/linux-tools")


@dataclass
class CountRow:
    """The result of one variant on one circuit, one row of ``counts.csv``."""

    dataset: str
    qubits: int
    circuit: str
    variant: str
    status: str = OK
    # The number of rotations of the input.
    rotations: int | None = None
    instructions: int | None = None
    t_after: int | None = None
    depth_after: int | None = None
    circuit_sha256: str | None = None
    statistics: dict[str, int] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, int, str, str]:
        """The circuit and variant, which identify the row in a run."""
        return self.dataset, self.qubits, self.circuit, self.variant

    @property
    def ok(self) -> bool:
        """Whether the run succeeded."""
        return self.status == OK

    def csv_row(self) -> dict[str, object]:
        """Return the row for ``csv.DictWriter``.

        Returns:
            The values of :data:`CSV_FIELDS`; ``None`` becomes an empty cell.
        """
        values = {name: getattr(self, name) for name in CSV_FIELDS}
        values["statistics"] = json.dumps(self.statistics, sort_keys=True)
        return {name: "" if value is None else value for name, value in values.items()}

    @classmethod
    def from_csv_row(cls, values: dict[str, str]) -> CountRow:
        """Read a row that :meth:`csv_row` wrote.

        Args:
            values: The cells by column name.

        Returns:
            The row.
        """

        def number(name: str) -> int | None:
            return int(values[name]) if values[name] else None

        return cls(
            dataset=values["dataset"],
            qubits=int(values["qubits"]),
            circuit=values["circuit"],
            variant=values["variant"],
            status=values["status"],
            rotations=number("rotations"),
            instructions=number("instructions"),
            t_after=number("t_after"),
            depth_after=number("depth_after"),
            circuit_sha256=values["circuit_sha256"] or None,
            statistics=json.loads(values["statistics"]),
        )


CSV_FIELDS = tuple(CountRow.__dataclass_fields__)


def control_counter(control: tuple[int, int], command: str) -> None:
    """Enable or disable the counter of the surrounding ``perf stat``.

    Args:
        control: The file descriptors to write commands to and to read
            acknowledgments from, the other ends of those that ``perf stat``
            got with ``--control fd:``.
        command: ``enable`` or ``disable``.

    Raises:
        RuntimeError: If ``perf`` does not acknowledge the command.
    """
    os.write(control[0], f"{command}\n".encode())
    if not os.read(control[1], 16).startswith(b"ack"):
        msg = f"perf did not acknowledge the command {command}"
        raise RuntimeError(msg)


def run_circuit(
    path: Path, variant: str, repeat: int, module_dir: Path, control: tuple[int, int] | None = None
) -> dict[str, Any]:
    """Run a harness variant on one circuit file in this process.

    Args:
        path: The circuit file in the format of the authors' dataset. Its first rotation sets the number of qubits.
        variant: The harness variant.
        repeat: The number of runs.
        module_dir: The directory of ``_pbc_harness``.
        control: The descriptors for :func:`control_counter`, to count only
            the runs, or ``None`` without ``perf stat``.

    Returns:
        The number of qubits and rotations of the input, and the T count, the
        T depth, the pass statistics, and the hash of the circuit JSON of the
        last run.
    """
    harness = import_harness(module_dir)
    lines = path.read_text(encoding="utf-8").split()
    num_qubits = len(lines[0]) - 1 if lines else 0
    rotations = read_dataset_file(path, num_qubits)
    pipeline = harness_pipeline(variant, num_qubits)
    if control is not None:
        control_counter(control, "enable")
    for _ in range(repeat):
        result = harness.run_rotation_pipeline(rotations, pipeline=pipeline)
    if control is not None:
        control_counter(control, "disable")
    return {
        "qubits": num_qubits,
        "rotations": len(rotations),
        "t_after": result.rotations_per_exponent.get(PI_8_EXPONENT, 0),
        "depth_after": result.num_layers,
        "circuit_sha256": hashlib.sha256(result.circuit_json.encode()).hexdigest(),
        "statistics": dict(result.statistics),
    }


def perf_works(program: str) -> bool:
    """Return whether ``perf version`` succeeds.

    Args:
        program: The ``perf`` program.

    Returns:
        False if the program is missing or fails, as the wrapper of
        ``linux-tools`` does if it has no package for the running kernel.
    """
    try:
        return (
            subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] -- fixed arguments, no shell
                [program, "version"], capture_output=True, check=False
            ).returncode
            == 0
        )
    except OSError:
        return False


def find_perf(requested: str | None = None) -> str:
    """Find a ``perf`` that runs on this machine.

    Args:
        requested: The program that the user named, or ``None`` to search
            ``PATH`` and then ``/usr/lib/linux-tools``, newest version first.

    Returns:
        The program.

    Raises:
        FileNotFoundError: If the requested program does not run, or the search finds none that does.
    """
    if requested is not None:
        candidates = [shutil.which(requested) or requested]
    else:
        installed = sorted(
            LINUX_TOOLS.glob("*/perf"),
            key=lambda path: [int(number) for number in re.findall(r"\d+", path.parent.name)],
            reverse=True,
        )
        on_path = shutil.which("perf")
        candidates = [*([on_path] if on_path else []), *map(str, installed)]
    for candidate in candidates:
        if perf_works(candidate):
            return candidate
    tried = ", ".join(candidates) or f"perf on PATH and {LINUX_TOOLS}/*/perf"
    msg = f"No working perf (tried {tried}). Install linux-tools-generic or name the program with --perf."
    raise FileNotFoundError(msg)


def parse_instructions(text: str) -> int:
    """Read the count from the output of ``perf stat -x,`` with the event :data:`EVENT`.

    Args:
        text: The output.

    Returns:
        The number of instructions.

    Raises:
        RuntimeError: If ``perf`` did not count the event.
    """
    for line in text.splitlines():
        cells = line.split(",")
        if len(cells) > 2 and cells[2] == EVENT and cells[0].isdigit():
            return int(cells[0])
    msg = f"perf did not count {EVENT}: {text.strip() or 'no output'}"
    raise RuntimeError(msg)


class ControlPipes(NamedTuple):
    """The file descriptors of the pipes between ``perf stat`` and the process that it measures."""

    control_read: int
    control_write: int
    ack_read: int
    ack_write: int


@contextmanager
def control_pipes() -> Generator[ControlPipes]:
    """Open the pipes for the commands to ``perf stat`` and for its acknowledgments.

    Yields:
        The descriptors, which are closed after the ``with`` statement.
    """
    pipes = ControlPipes(*os.pipe(), *os.pipe())
    try:
        yield pipes
    finally:
        for descriptor in pipes:
            os.close(descriptor)


def count_command(perf: str, command: Sequence[str], *, controlled: bool) -> tuple[int, str]:
    """Run a command under ``perf stat`` without address space layout randomization.

    Args:
        perf: The ``perf`` program.
        command: The command.
        controlled: True to start with a disabled counter and to append the
            option ``--perf-control`` to the command, with the descriptors for
            :func:`control_counter`.

    Returns:
        The number of instructions and the stdout of the command.

    Raises:
        RuntimeError: If the command fails, or ``perf`` does not count.
    """
    with tempfile.TemporaryDirectory(prefix="mcr-profile-") as directory, control_pipes() as pipes:
        output = Path(directory) / "perf.csv"
        prefix = ["setarch", "-R", perf, "stat", "-x,", "-e", EVENT, "-o", str(output)]
        if controlled:
            prefix += ["-D", "-1", "--control", f"fd:{pipes.control_read},{pipes.ack_write}"]
            command = [*command, "--perf-control", f"{pipes.control_write},{pipes.ack_read}"]
        try:
            process = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] -- fixed arguments, no shell
                [*prefix, "--", *command],
                cwd=REPOSITORY_ROOT,
                env=RUN_ENVIRONMENT,
                pass_fds=pipes,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as error:
            msg = f"cannot start perf through setarch: {error}"
            raise RuntimeError(msg) from error
        if process.returncode != 0:
            msg = f"exit status {process.returncode}: {process.stderr.strip()[-4000:]}"
            raise RuntimeError(msg)
        return parse_instructions(output.read_text(encoding="utf-8")), process.stdout


def count_circuit(perf: str, path: Path, row: CountRow, module_dir: Path) -> CountRow:
    """Run the command ``run`` once under ``perf stat`` and fill the row.

    Args:
        perf: The ``perf`` program.
        path: The circuit file.
        row: The row to fill, with the circuit and the variant.
        module_dir: The directory of ``_pbc_harness``.

    Returns:
        The row.
    """
    command = [
        sys.executable,
        "-m",
        MODULE_NAME,
        "run",
        str(path.resolve()),
        "--variant",
        row.variant,
        "--module-dir",
        str(module_dir.resolve()),
    ]
    try:
        row.instructions, stdout = count_command(perf, command, controlled=True)
        result = json.loads(stdout)
    except (RuntimeError, ValueError) as error:
        row.status = " ".join(str(error).split())
        return row
    row.rotations = result["rotations"]
    row.t_after = result["t_after"]
    row.depth_after = result["depth_after"]
    row.circuit_sha256 = result["circuit_sha256"]
    row.statistics = result["statistics"]
    if result["qubits"] != row.qubits:
        row.status = f"the circuit has {result['qubits']} qubits, not {row.qubits}"
    return row


def fit_growth(points: Iterable[tuple[int, int]]) -> tuple[float, float] | None:
    """Fit ``instructions ≈ a·N^b`` by least squares on the logarithms.

    Args:
        points: The pairs of the number of input rotations ``N`` and the
            instructions, all positive.

    Returns:
        The factor ``a`` and the exponent ``b``, or ``None`` if the points have
        fewer than two different ``N``.
    """
    pairs = list(points)
    if len({size for size, _ in pairs}) < 2:
        return None
    slope, intercept = statistics.linear_regression(
        [math.log(size) for size, _ in pairs], [math.log(cost) for _, cost in pairs]
    )
    return math.exp(intercept), slope


@dataclass
class Comparison:
    """The differences between a baseline and a run, over the circuits and variants that both have."""

    # The rows that succeeded in both runs, as (before, after).
    pairs: list[tuple[CountRow, CountRow]]
    # The rows that only one run has, or that failed in either run.
    only_before: int
    only_after: int
    failed: int

    @property
    def changed_circuits(self) -> list[tuple[CountRow, CountRow]]:
        """The pairs whose circuit JSON differs."""
        return [(before, after) for before, after in self.pairs if before.circuit_sha256 != after.circuit_sha256]

    @property
    def differences(self) -> list[str]:
        """One line for each pair with a different T count, T depth, statistic, or circuit."""
        lines = []
        for before, after in self.pairs:
            changes = [
                f"{label} {old} → {new}"
                for label, old, new in (
                    ("T count", before.t_after, after.t_after),
                    ("T depth", before.depth_after, after.depth_after),
                )
                if old != new
            ]
            changes += [
                f"`{name}` {before.statistics.get(name, '-')} → {after.statistics.get(name, '-')}"
                for name in sorted(before.statistics.keys() | after.statistics.keys())
                if before.statistics.get(name) != after.statistics.get(name)
            ]
            if before.circuit_sha256 != after.circuit_sha256:
                changes.append("other circuit")
            if changes:
                lines.append(f"{after.dataset}/{after.qubits}/{after.circuit} {after.variant}: {', '.join(changes)}")
        return lines


def compare(before: Sequence[CountRow], after: Sequence[CountRow]) -> Comparison:
    """Match the rows of two runs by circuit and variant.

    Args:
        before: The rows of the baseline.
        after: The rows of the new run.

    Returns:
        The comparison.
    """
    old = {row.key: row for row in before}
    common = [(old[row.key], row) for row in after if row.key in old]
    pairs = [(first, second) for first, second in common if first.ok and second.ok]
    return Comparison(
        pairs=pairs,
        only_before=len(old) - len(common),
        only_after=len(after) - len(common),
        failed=len(common) - len(pairs),
    )


def instructions_of(rows: Iterable[CountRow]) -> list[int]:
    """Return the instruction counts of rows.

    Args:
        rows: The rows.

    Returns:
        The counts of the rows that have one.
    """
    return [row.instructions for row in rows if row.instructions is not None]


def format_change(before: int, after: int) -> str:
    """Format the relative change of an instruction count.

    Args:
        before: The count of the baseline.
        after: The new count.

    Returns:
        The change in percent, or ``< 1 %`` below :data:`CHANGE_THRESHOLD`.
    """
    change = after / before - 1
    return f"< {100 * CHANGE_THRESHOLD:.0f} %" if abs(change) < CHANGE_THRESHOLD else f"{100 * change:+.1f} %"


def count_tables(rows: Sequence[CountRow]) -> list[str]:
    """Return the tables of the counts and of their growth for one dataset in Markdown.

    Args:
        rows: The rows of the dataset.

    Returns:
        The lines.
    """
    good = [row for row in rows if row.ok]
    lines = [
        "| n | variant | circuits | failed | mean N | mean instructions (10⁶) | mean T count | mean T depth |",
        "| -: | :- | -: | -: | -: | -: | -: | -: |",
    ]
    for num_qubits, variant in dict.fromkeys((row.qubits, row.variant) for row in rows):
        total = sum((row.qubits, row.variant) == (num_qubits, variant) for row in rows)
        selected = [row for row in good if (row.qubits, row.variant) == (num_qubits, variant)]
        cells = ["-"] * 4
        if selected:
            cells = [
                f"{statistics.mean(row.rotations or 0 for row in selected):.1f}",
                f"{statistics.mean(instructions_of(selected)) / 1e6:.1f}",
                f"{statistics.mean(row.t_after or 0 for row in selected):.2f}",
                f"{statistics.mean(row.depth_after or 0 for row in selected):.2f}",
            ]
        lines.append(f"| {num_qubits} | {variant} | {total} | {total - len(selected)} | {' | '.join(cells)} |")
    lines += [
        "",
        "Growth: the fit `instructions ≈ a·N^b` over all circuits of the dataset, with `N` input rotations.",
        "",
        "| variant | circuits | N | a | b |",
        "| :- | -: | :- | -: | -: |",
    ]
    for variant in dict.fromkeys(row.variant for row in rows):
        points = [
            (row.rotations, row.instructions)
            for row in good
            if row.variant == variant and row.rotations and row.instructions
        ]
        fit = fit_growth(points)
        sizes = [size for size, _ in points]
        extent = f"{min(sizes)} to {max(sizes)}" if sizes else "-"
        factor, exponent = ("-", "-") if fit is None else (f"{fit[0]:.3g}", f"{fit[1]:.2f}")
        lines.append(f"| {variant} | {len(points)} | {extent} | {factor} | {exponent} |")
    return lines


def comparison_section(comparison: Comparison, before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Return the section about the baseline in Markdown.

    Args:
        comparison: The comparison.
        before: The manifest of the baseline.
        after: The manifest of the run.

    Returns:
        The lines.
    """
    git = before["harness"]["git"]
    lines = [
        "## Comparison with the baseline",
        "",
        (
            f"- Baseline: `{after['baseline']}`, revision {git['revision']} (working tree modified: "
            f"{git['modified']}), started {before['started_utc']}"
        ),
        (
            f"- Compared runs: {len(comparison.pairs)}; only in the baseline: {comparison.only_before}; only in this "
            f"run: {comparison.only_after}; failed in one of them: {comparison.failed}"
        ),
    ]
    lines += [f"- **Not comparable:** {text}" for text in environment_differences(before, after)]
    lines += [
        "",
        f"A change counts from {100 * CHANGE_THRESHOLD:.0f} %, because a new build alone moves addresses.",
        "",
        (
            "| dataset | n | variant | circuits | before (10⁶) | after (10⁶) | before / after | change "
            "| circuits cheaper | circuits costlier |"
        ),
        "| :- | -: | :- | -: | -: | -: | -: | -: | -: | -: |",
    ]
    groups: dict[tuple[str, int, str], list[tuple[int, int]]] = {}
    for old, new in comparison.pairs:
        if old.instructions and new.instructions:
            key = (new.dataset, new.qubits, new.variant)
            groups.setdefault(key, []).append((old.instructions, new.instructions))
    for (dataset, num_qubits, variant), counts in groups.items():
        old_sum, new_sum = (sum(values) for values in zip(*counts, strict=True))
        cheaper = sum(new / old - 1 <= -CHANGE_THRESHOLD for old, new in counts)
        costlier = sum(new / old - 1 >= CHANGE_THRESHOLD for old, new in counts)
        lines.append(
            f"| {dataset} | {num_qubits} | {variant} | {len(counts)} | {old_sum / 1e6:.1f} | {new_sum / 1e6:.1f} "
            f"| {old_sum / new_sum:.2f} | {format_change(old_sum, new_sum)} | {cheaper} | {costlier} |"
        )
    differences = comparison.differences
    lines += ["", f"Different results: {len(differences)} (other circuit: {len(comparison.changed_circuits)})."]
    if differences:
        lines += ["", *(f"- {line}" for line in differences)]
    return lines


def environment_differences(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Return why the counts of two runs are not comparable.

    Args:
        before: The manifest of the baseline.
        after: The manifest of the run.

    Returns:
        One text for each of the processor, the Python version, and the build settings that differs.
    """

    def environment(manifest: dict[str, Any]) -> dict[str, object]:
        harness = manifest["harness"]
        build = {name: value for name, value in harness["build"].items() if name != "build_dir"}
        return {"CPU": manifest["cpu"], "Python": harness["python"], **build}

    old, new = environment(before), environment(after)
    return [
        f"{name} was {old.get(name)!r} and is now {new.get(name)!r}"
        for name in {**old, **new}
        if old.get(name) != new.get(name)
    ]


def write_summary(
    path: Path, rows: Sequence[CountRow], manifest: dict[str, Any], comparison_lines: Sequence[str]
) -> None:
    """Write ``summary.md``.

    Args:
        path: The file.
        rows: The rows of the run.
        manifest: The manifest of the run.
        comparison_lines: The section about the baseline, or no line.
    """
    harness = manifest["harness"]
    lines = [
        "# Instruction counts of the MCR passes",
        "",
        f"- Started: {manifest['started_utc']}; command: `{' '.join(manifest['command'])}`",
        (
            f"- Harness: revision {harness['git']['revision']} (working tree modified: {harness['git']['modified']}), "
            f"module `{harness['module']}`"
        ),
        f"- CPU: {manifest['cpu']}; {manifest['perf']['version']}",
        "",
        (
            "Each count is one call of `run_rotation_pipeline`: building the program, the passes, the checks, and the "
            "export. Fewer instructions do not prove less time."
        ),
    ]
    if comparison_lines:
        lines += ["", *comparison_lines]
    for dataset in dict.fromkeys(row.dataset for row in rows):
        lines += ["", f"## {dataset}", "", *count_tables([row for row in rows if row.dataset == dataset])]
    failed = [row for row in rows if not row.ok]
    lines += ["", "## Failures", ""]
    lines += [f"- {row.dataset}/{row.qubits}/{row.circuit} {row.variant}: {row.status}" for row in failed] or ["None."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_run(directory: Path) -> tuple[list[CountRow], dict[str, Any]]:
    """Read the output directory of an earlier ``count``.

    Args:
        directory: The directory.

    Returns:
        The rows and the manifest.
    """
    with (directory / "counts.csv").open(encoding="utf-8", newline="") as file:
        rows = [CountRow.from_csv_row(values) for values in csv.DictReader(file)]
    return rows, json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def parse_harness_variants(text: str) -> list[str]:
    """Parse a comma-separated list of harness variants.

    Args:
        text: Names of :data:`HARNESS_VARIANTS`, separated by commas.

    Returns:
        The variants in the order of :data:`HARNESS_VARIANTS`.

    Raises:
        argparse.ArgumentTypeError: If a name is not a harness variant.
    """
    variants = parse_variants(text)
    if not set(variants) <= set(HARNESS_VARIANTS):
        msg = f"only variants of the harness can run here; use some of: {', '.join(HARNESS_VARIANTS)}"
        raise argparse.ArgumentTypeError(msg)
    return variants


def parse_control(text: str) -> tuple[int, int]:
    """Parse the option ``--perf-control``.

    Args:
        text: Two file descriptors, separated by a comma.

    Returns:
        The descriptors.
    """
    control, ack = text.split(",")
    return int(control), int(ack)


def circuit_groups(args: argparse.Namespace) -> list[CircuitGroup]:
    """Return the circuits that the arguments of ``count`` select.

    Args:
        args: The parsed arguments.

    Returns:
        The groups of circuits.
    """
    if args.dataset == "published":
        return published_groups(args.mcr_root, ("with",), args.qubits or DEFAULT_PUBLISHED_QUBITS, args.samples)
    return generated_groups(Path(args.dataset), args.qubits, args.samples)


def count(args: argparse.Namespace, command: Sequence[str]) -> int:
    """Run the command ``count``.

    Args:
        args: The parsed arguments.
        command: The command-line arguments, for the manifest.

    Returns:
        The exit status.
    """
    try:
        harness = import_harness(args.module_dir)
        perf = find_perf(args.perf)
        # A virtual machine or the kernel settings can forbid the counter although perf itself runs.
        count_command(perf, ["true"], controlled=False)
        groups = circuit_groups(args)
        baseline = None if args.baseline is None else read_run(args.baseline)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
        sys.stderr.write(f"Cannot start: {error}\n")
        return 2
    jobs = [
        (path, CountRow(group.dataset, group.num_qubits, path.stem, variant))
        for group in groups
        for variant in args.variants
        for path in group.files
    ]
    if baseline is not None and not {row.key for row in baseline[0]} & {row.key for _, row in jobs}:
        sys.stderr.write(f"Cannot start: {args.baseline} has none of the selected circuits and variants.\n")
        return 2

    started = datetime.now(tz=UTC)
    output_dir = args.output_dir or DEFAULT_OUTPUT_PARENT / started.strftime("%Y%m%dT%H%M%SZ")
    if args.baseline is not None and output_dir.resolve() == args.baseline.resolve():
        sys.stderr.write("Cannot start: the run would overwrite its baseline; name another --output-dir.\n")
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)
    qubits = sorted({group.num_qubits for group in groups})
    manifest: dict[str, Any] = {
        "command": [Path(sys.executable).name, "-m", MODULE_NAME, *command],
        "started_utc": started.isoformat(timespec="seconds"),
        "harness": {
            # The checkout of the build, which --module-dir can place outside this one.
            "git": git_state(args.module_dir),
            "module": harness.__file__,
            "build": build_settings(args.module_dir),
            "python": platform.python_version(),
        },
        "perf": {
            "program": perf,
            "version": subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] -- fixed arguments, no shell
                [perf, "version"], capture_output=True, text=True, check=True
            ).stdout.strip(),
            "event": EVENT,
        },
        "cpu": cpu_model(),
        "kernel": platform.release(),
        "baseline": None if args.baseline is None else str(args.baseline),
        "settings": {
            "dataset": args.dataset,
            "qubits": qubits,
            "samples": args.samples,
            "variants": args.variants,
            "pipelines": {
                str(num_qubits): {variant: harness_pipeline(variant, num_qubits) for variant in args.variants}
                for num_qubits in qubits
            },
        },
    }

    rows = []
    with (
        (output_dir / "counts.csv").open("w", encoding="utf-8", newline="") as file,
        ThreadPoolExecutor(PARALLEL_RUNS) as executor,
    ):
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        # map() returns the rows in the order of the jobs.
        for row in executor.map(lambda job: count_circuit(perf, *job, args.module_dir), jobs):
            writer.writerow(row.csv_row())
            file.flush()
            rows.append(row)
            cost = f"{row.instructions / 1e6:.1f}e6 instructions" if row.ok and row.instructions else row.status
            sys.stdout.write(f"{row.dataset}/{row.qubits}/{row.circuit} {row.variant}: {cost}\n")
            sys.stdout.flush()

    failed = sum(not row.ok for row in rows)
    exit_status = 1 if failed else 0
    comparison_lines: list[str] = []
    if baseline is not None:
        comparison = compare(baseline[0], rows)
        comparison_lines = comparison_section(comparison, baseline[1], manifest)
        sys.stdout.write("\n".join(comparison_lines) + "\n\n")
        if comparison.changed_circuits and not args.allow_result_changes:
            exit_status = 1
    manifest |= {"rows": len(rows), "failed_rows": failed, "exit_status": exit_status}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    write_summary(output_dir / "summary.md", rows, manifest, comparison_lines)
    sys.stdout.write(f"Wrote {output_dir}; {failed} of {len(rows)} runs failed.\n")
    return exit_status


def run(args: argparse.Namespace) -> int:
    """Run the command ``run`` and print the result as one line of JSON.

    Args:
        args: The parsed arguments.

    Returns:
        The exit status: 0 on success, 1 if the run fails, and 2 if the module cannot be imported.
    """
    try:
        result = run_circuit(args.file, args.variant, args.repeat, args.module_dir, args.perf_control)
    except ImportError as error:
        sys.stderr.write(f"{error}\n")
        return 2
    except (OSError, RuntimeError, ValueError) as error:
        sys.stderr.write(f"{args.file}: {error}\n")
        return 1
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
    return 0


def positive(text: str) -> int:
    """Parse a positive number.

    Args:
        text: The number.

    Returns:
        The number.

    Raises:
        argparse.ArgumentTypeError: If the text is not a number of at least 1.
    """
    if not text.isdecimal() or int(text) < 1:
        msg = f"{text!r} is not a number of at least 1"
        raise argparse.ArgumentTypeError(msg)
    return int(text)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: The command-line arguments without the program name, or ``None`` for ``sys.argv``.

    Returns:
        The exit status; see :func:`run` and the module description.
    """
    command = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--module-dir",
        type=Path,
        default=DEFAULT_MODULE_DIR,
        help="directory of the module _pbc_harness (default: %(default)s)",
    )

    run_parser = commands.add_parser("run", parents=[common], help="run one variant on one circuit, for a profiler")
    run_parser.add_argument("file", type=Path, help="the circuit file, such as <mcr-root>/…/with_swap/9/1.txt")
    run_parser.add_argument("--variant", choices=HARNESS_VARIANTS, required=True, help="the variant to run")
    run_parser.add_argument("--repeat", type=positive, default=1, help="the number of runs (default: %(default)s)")
    # For count: the descriptors that control the counter of perf stat.
    run_parser.add_argument("--perf-control", type=parse_control, help=argparse.SUPPRESS)

    count_parser = commands.add_parser("count", parents=[common], help="count the instructions of each run")
    count_parser.add_argument(
        "--mcr-root", type=Path, default=DEFAULT_MCR_ROOT, help="the authors' checkout (default: %(default)s)"
    )
    count_parser.add_argument(
        "--dataset",
        default="published",
        help="'published' for the authors' circuits with MCR-SWAP, or a directory of mcr_authors.py generate "
        "(default: %(default)s)",
    )
    count_parser.add_argument(
        "--qubits",
        type=parse_qubits,
        help="numbers of qubits such as 2-4,7 (default: 6-9 for 'published', else all of the dataset)",
    )
    count_parser.add_argument(
        "--samples",
        type=positive,
        default=DEFAULT_SAMPLES,
        help="circuits for each number of qubits, in file order (default: %(default)s)",
    )
    count_parser.add_argument(
        "--variants",
        type=parse_harness_variants,
        default=DEFAULT_VARIANTS,
        help=f"comma-separated variants (default: {','.join(DEFAULT_VARIANTS)}): {', '.join(HARNESS_VARIANTS)}",
    )
    count_parser.add_argument("--perf", help="the perf program (default: search PATH and /usr/lib/linux-tools)")
    count_parser.add_argument("--baseline", type=Path, help="the output directory of an earlier count to compare with")
    count_parser.add_argument(
        "--allow-result-changes",
        action="store_true",
        help="exit with status 0 although circuits differ from the baseline",
    )
    count_parser.add_argument(
        "--output-dir", type=Path, help="the output directory (default: PBC_Harness/benchmark_runs/<UTC time>)"
    )
    args = parser.parse_args(argv)
    return run(args) if args.command == "run" else count(args, command)


if __name__ == "__main__":
    sys.exit(main())
