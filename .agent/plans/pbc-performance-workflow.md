# Performance workflow for the PBC harness

Status: implemented and validated locally. Builds on
[pbc-mcr-benchmark.md](pbc-mcr-benchmark.md), whose driver and datasets it
reuses, and on [pbc-mcr-performance.md](pbc-mcr-performance.md), whose
follow-ups it helps to evaluate.

## Goal and scope

`Benchmark/mcr_comparison.py` reports how long a pass takes. It does not say
which function costs the time, how often it runs, or whether a small change
helped, because times on a desktop machine vary by several percent or more. This
plan adds a repeatable procedure that answers four questions:

| Question                                                 | Tool                                                     |
| -------------------------------------------------------- | -------------------------------------------------------- |
| Did a change make a pass cheaper or costlier?            | Instruction counts (`perf stat`), new script             |
| Which function costs the most, and who calls it?         | `perf record` for large inputs, callgrind for small ones |
| Which code allocates memory?                             | DHAT                                                     |
| How long does a pass take next to the authors' compiler? | `mcr_comparison.py`, unchanged (E5)                      |

The work adds one script, one build setting, tests, and a section in
`PBC_Harness/LOCAL_BUILD.md`. It changes no pass and no result.

Not in scope: hosted CI, which does not build the harness; a build without
assertions, which needs another LLVM installation (see
[Limitations](#limitations)); profiles of the authors' Python code; and the
optimizations themselves.

## The procedure

1. **Record a baseline** before the change:
   `mcr_profile count --output-dir <before>`.
2. **Find the cost.** Look at the growth with the input size in the summary of
   step 1. Then profile a large circuit with `perf record` for the functions
   with the highest own cost, and a small one with callgrind for callers and
   call counts. Use DHAT if allocation shows up in either profile.
3. **Change one thing,** build, and run the harness tests.
4. **Compare:** `mcr_profile count --baseline <before>`. The results must be
   identical unless the change is meant to alter them, and the instruction count
   must fall.
5. **Confirm the time** with the E5 command of
   [pbc-mcr-benchmark.md](pbc-mcr-benchmark.md#e5-time) on an idle machine.
   Fewer instructions do not prove less time: a change can add cache misses.
6. **Record** the outcome in `pbc-mcr-performance.md`: workload, revision, both
   numbers, and limits. Raw data stays in `PBC_Harness/benchmark_runs/`, which
   Git ignores locally.

Steps 1 and 4 suit every change to a pass. Steps 2 and 5 are for changes that
aim at performance.

## Decisions

1. **Instruction counts decide, seconds confirm.** Without address space layout
   randomization (`setarch -R`), five runs of `pbc-mcr-merge` on one circuit
   with `n = 9` differed by less than 1 in 10⁶. With randomization they differed
   by 0.4 %, because hash tables with pointer keys then collide differently. The
   times of the same module varied by up to 40 % between repeated measurements
   on one day.

   A code change also moves addresses, so two builds can differ by a similar
   amount without a real cause. The comparison therefore reports a change only
   from 1 %.

2. **Only the pipeline call is counted.** `perf stat -D -1 --control fd:…`
   starts disabled, and the measured process enables the counter around
   `run_rotation_pipeline`. The count includes building the program, the final
   verification, and the JSON export, but not the start of Python. In callgrind,
   the pass took 97 % of that call at `n = 6`. Rejected: subtracting the count
   of an empty run, which adds a second source of error, and a wrapper of our
   own for the kernel's counter interface, because `perf` already has this.

3. **One new script with two commands,** `Benchmark/mcr_profile.py`:

   - `run <file> --variant <variant> --repeat <r>` runs one circuit and does
     nothing else. `perf record` and Valgrind start this command.
   - `count` starts `run` once for each circuit and variant under `perf stat`,
     and writes `counts.csv`, `manifest.json`, and `summary.md`. `--baseline`
     adds the comparison.

   The script reuses `published_groups`, `generated_groups`, `harness_pipeline`,
   `git_state`, and `build_settings` of `mcr_comparison.py`, so both use the
   same circuits and settings. Rejected: commands that wrap `perf record`,
   callgrind, and DHAT. Their own commands are short, their viewers are better
   than a summary of ours, and `LOCAL_BUILD.md` can document them.

4. **The module keeps its symbols.** nanobind strips release modules, and then
   no profiler can name a function. `nanobind_add_module` gets `NOSTRIP`,
   without an option: the module is only used locally and grows from 20 to 31
   MB. The stripped and the unstripped module ran the same number of
   instructions, so one build serves timing and profiling.

5. **Callgrind gives the call graph, not `perf`.** In a test with
   `--call-graph dwarf`, `perf` could not follow the calls in this module: the
   inclusive cost of each function equalled its own cost. So `perf` is used only
   for own cost, and callgrind for inclusive cost, callers, and call counts.
   Callgrind slows the program down so much that `n = 10` is a practical limit:
   `pbc-mcr-merge` on one such circuit takes one to three minutes.

6. **The script finds a working `perf` itself.** On WSL2, `/usr/bin/perf` is a
   wrapper that fails if no package matches the kernel. An entry in `.bashrc`
   does not reach VS Code tasks, scripts, or other non-interactive shells. The
   script takes `--perf`, else the first of `perf` on `PATH` and the newest
   `/usr/lib/linux-tools/*/perf` that runs `perf version` successfully, and
   otherwise stops with exit status 2.

7. **The default set is small.** `count` runs the first five circuits of
   `with_swap` for `n = 6` to 9 with `pbc-sweep`, `pbc-merge`, and `pbc-reduce`.
   This should take about half a minute. `--dataset`, `--qubits`, `--samples`,
   and `--variants` select more, with the meaning they have in
   `mcr_comparison.py`; the generated circuits for `n = 10` to 12 show the
   growth better and are the set for performance work.

8. **Growth is a number in the summary.** For each variant, the summary gives
   the exponent `b` of a fit `instructions ≈ a·N^b` over all circuits of one
   dataset, where `N` is the number of input rotations. The published and the
   generated circuits get separate fits. A fit over several circuits is needed:
   between single circuits of neighboring sizes, the exponent ranged from 0.8 to
   2.7.

9. **A comparison also checks the results.** For each circuit, `count` stores
   the T count, the T depth, the pass statistics, and a hash of the circuit
   JSON. The comparison lists differences in each. A different hash makes the
   exit status 1 unless `--allow-result-changes` is given. A cost increase is
   reported but does not fail, because it can be intended.

## Commands

Build the target `pbc-harness-python` first. `<perf>` is the program of decision
6, and `<circuit>` a dataset file. The commands for steps 1, 2, and 4:

```bash
# Baseline and comparison
.venv/bin/python -m PBC_Harness.Benchmark.mcr_profile count --output-dir <before>
.venv/bin/python -m PBC_Harness.Benchmark.mcr_profile count --baseline <before>

# Own cost of each function, for large circuits
<perf> record -F 999 -o perf.data .venv/bin/python -m \
  PBC_Harness.Benchmark.mcr_profile run <circuit> --variant pbc-merge
<perf> report -i perf.data --no-children

# Callers, call counts, and inclusive cost, for n up to about 10
PYTHONMALLOC=malloc valgrind --tool=callgrind --callgrind-out-file=callgrind.out \
  --toggle-collect='mlir::PassManager::run(*' .venv/bin/python -m \
  PBC_Harness.Benchmark.mcr_profile run <circuit> --variant pbc-merge
kcachegrind callgrind.out

# Allocations; open the file in Valgrind's dh_view.html
PYTHONMALLOC=malloc valgrind --tool=dhat --dhat-out-file=dhat.json .venv/bin/python -m \
  PBC_Harness.Benchmark.mcr_profile run <circuit> --variant pbc-merge
```

## Reading a profile

- A high share alone is not a defect. Look for work that repeats without need: a
  call count that grows with the number of steps although its input barely
  changes, or a computed field that no caller reads. Both causes in
  `pbc-mcr-performance.md` had this form.
- Check whether an expensive call sits inside an `assert`. The release build has
  assertions on, so their cost is part of every number.
- Before writing the full change, estimate its gain with a prototype that skips
  the suspected work.

## Starting point

The first baseline, on revision `41baa86dd` with the default `count` for each
dataset: five circuits for each `n`, `N` input rotations, and the fit
`instructions ≈ a·N^b`. The raw data is in `profile-baseline-published` and
`profile-baseline-fresh-large` in `PBC_Harness/benchmark_runs/`.

| Dataset                 | `n`      | `N`            | `b`, `pbc-sweep` | `b`, `pbc-merge` | `b`, `pbc-reduce` |
| ----------------------- | -------- | -------------- | ---------------: | ---------------: | ----------------: |
| `with_swap`             | 6 to 9   | 431 to 971     |             1.87 |             2.12 |              1.69 |
| `fresh_large_with_swap` | 10 to 12 | 2 397 to 3 455 |             2.35 |             2.36 |              2.10 |

| Mean instructions (10⁶) | `n = 6` |   `n = 9` | `n = 10` | `n = 12` |
| ----------------------- | ------: | --------: | -------: | -------: |
| `pbc-sweep`             |     326 |     1 448 |    8 179 |   19 239 |
| `pbc-merge`             |     274 |     1 531 |   10 301 |   24 348 |
| `pbc-reduce`            |     101 |       393 |    2 002 |    4 310 |

The shares of the functions come from callgrind on one circuit for each pass, so
they are indications only:

| Pass            | Circuit                      | Largest inclusive shares                                                |
| --------------- | ---------------------------- | ----------------------------------------------------------------------- |
| `pbc-mcr-sweep` | `with_swap/9/1`              | `regroupLayers` 60 %, `applyMCRExchange` 26 %                           |
| `pbc-mcr-merge` | `fresh_large_with_swap/10/0` | `mergeWithinLayers` 53 %, `findMCRMergeStep` 30 %, `regroupLayers` 10 % |

Most of `mergeWithinLayers` is one explicit layering after each merge step.
Inclusive shares overlap and do not add up to 100 %. Memory is no concern: a run
of `pbc-mcr-merge` at `n = 12` peaked at 37 MB, Python included.

These shares name the first candidates for the procedure: the layering after
each merge step, then the window search, for `pbc-mcr-merge`; and the pairwise
scan in `regroupLayers` for `pbc-mcr-sweep`.

## Work items

- [x] **Symbols.** `NOSTRIP` in `PBC_Harness/Python/CMakeLists.txt`. Accepted
      when `nm -C` on the module lists `mlir::pbc` functions.
- [x] **`run` and `count`** in `Benchmark/mcr_profile.py`. Accepted when two
      runs on the same build give counts within 0.01 %, and every T count equals
      that of `mcr_comparison.py`.
- [x] **Comparison.** Accepted when the module of revision `1c4bbb9a6` against
      the current one shows identical circuit hashes and 8 to 9 times fewer
      instructions for `pbc-sweep` at `n = 9`, and a deliberately changed result
      gives exit status 1.
- [x] **Tests** in `test/test_mcr_profile.py`: the fit on synthetic data, the
      comparison with equal, costlier, and different results, and one `count` on
      a two-qubit circuit, skipped without the module or a working `perf`.
- [x] **Documentation.** A section "Performance" in `LOCAL_BUILD.md` with the
      procedure and the commands above, tested as written.
- [x] **First baseline.** `count` on both datasets; its fits replace the
      single-circuit numbers under [Starting point](#starting-point).

## Validation

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-harness-python
ctest --preset release -L pbc-harness
.venv/bin/python -m pytest PBC_Harness/test
```

Local results:

- **Symbols.** `nm -C` lists 719 symbols of `mlir::pbc`; the module has 31 MB.
- **Repeatability.** Runs of the default set on one build agree within 0.003 %
  for each circuit, also with other environment variables in the calling shell.
  Runs one after the other and four at a time agree as well, so `count` starts
  four at a time; the default set takes 13 s.
- **Same results as the benchmark.** T count and T depth equal those of
  `mcr_comparison.py` on all 105 runs of the two baselines.
- **Known speedup.** The module of revision `1c4bbb9a6` gives the same circuit
  hashes on the default set. For `pbc-sweep` at `n = 9` it needs 9.6 times the
  instructions of the current one, and 8.9 to 10.9 times on single circuits.
  This is more than the 8 to 9 times expected above.
- **Changed result.** A module whose `pbc-mcr-sweep` runs fewer sweeps gives
  exit status 1 and a list of the differences.
- **Commands.** The `perf record`, callgrind, and DHAT commands run as written.

## Limitations

- **Noise near the threshold.** Moving the heap alone, through an edit of the
  script, changed single circuits by up to 1.3 % and the sum of two circuits by
  1.1 %. So a reported change of 1 to 2 % can have no real cause.
- **Rebuilding shifts `pbc-sweep`.** Relinking the same code changed its count
  by up to 7 % and its time by 2 to 5 %, because MLIR hashes addresses. For this
  variant, decide by alternating time measurements and expect a clearly larger
  gain. `pbc-merge` and `pbc-reduce` change by about 1 %.
- **Assertions.** LLVM is installed with assertions, and the harness inherits
  them. Defining `NDEBUG` for the harness alone made the module crash. Numbers
  without assertions need an LLVM build without them.
- **One machine.** Instruction counts depend on the compiler, the build, and the
  processor's instruction set. Compare only runs from the same machine and
  toolchain; the manifest records both.
- **Planted optimum.** All circuits come from the authors' unoptimization, so
  the profile of other programs can differ.
