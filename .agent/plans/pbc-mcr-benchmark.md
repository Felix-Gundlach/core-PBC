# Benchmark of the harness MCR passes against the authors' MCR compiler

Status: complete. Validated locally; no hosted CI builds the harness. Builds on
[pbc-rotation-pipeline.md](pbc-rotation-pipeline.md) and closes the comparison
with the paper that [pbc-mcr-merge.md](pbc-mcr-merge.md) and
[pbc-mcr-sweep.md](pbc-mcr-sweep.md) deferred. The items under
[Limitations and follow-ups](#limitations-and-follow-ups) are open.

## Outcome and scope

The harness has two passes for the multi-product commutation relation (MCR) of
Mori, Hakoshima, and Fujii (arXiv:2509.20052): `pbc-mcr-sweep` follows the sweep
schedule of the authors' MCR compiler, and `pbc-mcr-merge` applies an exchange
only together with the merges that it enables. The benchmark runs both passes
and the authors' compiler on the same rotation lists, checks every result
exactly, and answers two questions:

1. How do the passes compare with the authors' compiler in π/8 count (T count),
   T depth, and compile time? On the data of the paper's Table 1,
   `pbc-mcr-merge` reaches the optimum on every circuit from `n = 6` qubits on,
   where the authors' compiler misses it on 1 to 4 circuits for each `n`, but it
   leaves more rotations for `n ≤ 5`. Running the padded `pbc-mcr-sweep` after
   it reaches the optimum on every published circuit. The harness passes are
   faster on all measured circuits, up to `n = 12`, and their time grows faster
   with the input ([E3](#e3-strategies), [E5](#e5-time),
   [E6](#e6-merging-and-then-the-padded-sweep)).
2. Does `pbc-mcr-sweep` give the authors' T count on each circuit? No. It
   differs on 360 of the 1 600 published circuits, and on 15 with identity
   padding. Without padding, 245 of the differences come from the authors' code
   alone, and 113 involve two harness behaviors that the decisions of
   [pbc-mcr-sweep.md](pbc-mcr-sweep.md) do not list
   ([E2](#e2-faithfulness-of-the-sweep)).

The section "MCR benchmark" of `PBC_Harness/LOCAL_BUILD.md` describes the setup
of the authors' environment, the commands and options, the output files, and the
check.

| Path                                             | Contents                                                                          |
| ------------------------------------------------ | --------------------------------------------------------------------------------- |
| `PBC_Harness/Benchmark/mcr_authors.py`           | Adapter in the authors' environment, subcommands `optimize` and `generate`        |
| `PBC_Harness/Benchmark/mcr_comparison.py`        | Driver in `.venv`: variants, checks, `results.csv`, `summary.md`, `manifest.json` |
| `PBC_Harness/harness_module.py`                  | `import_harness`, also used by `Verification/circuit_creation.py`                 |
| `PBC_Harness/Verification/circuit_comparison.py` | `rotation_list_circuit` and `equal_up_to_clifford`                                |
| `PBC_Harness/test/test_mcr_benchmark.py`         | Parser, variant pipelines, circuit JSON reading, convention, and check tests      |
| `PBC_Harness/LOCAL_BUILD.md`                     | Section "MCR benchmark"                                                           |

### Background

_Circuit unoptimization_ (Mori et al., Phys. Rev. Research 7, 023139, 2025;
Algorithm 4 of the MCR paper) makes benchmark circuits with a known optimum. It
starts from the single rotation `R_{Z⋯Z}` on `n` qubits and repeats a step `n²`
times: it picks a rotation and its right neighbour and puts an MCR identity
between them, which adds eight π/8 rotations. With _MCR-SWAP_, the step also
exchanges rotation pairs by the MCR, so that the identity is harder to find, and
adds ten rotations at the end of the program and twelve elsewhere. The result
equals the input, so the optimal T count is 1, and the _reduction rate_
`(t_unopt − t_opt) / (t_unopt − 1)` measures how much of the added redundancy a
compiler removes.

The authors' code (github.com/yforest-osaka/mcr, revision `4ab1e75` for all
results below) has these entry points:

- `mcr.unoptimize.unoptimize_circuit(seq, iteration, with_swap_option)`: the
  generator. It draws from both `random` and `numpy.random`.
- `mcr.mcr_optimize.optimize_data_loop(data)`: one run of the schedule, seven
  sweeps of EndpointMCR (`three_layer_nontrivial_swap`) and StandardMCR
  (`mcr_swap`), each followed by merging (`loop_optimization`).
- `mcr.mcr_optimize.full_optimization(circuit, max_iter=k)`: the schedule with
  up to `k` identity padding attempts (`attempt_mcr_retry`) between runs.
  `mcr_compiler/benchmark.py` uses `max_iter = n`.

Their dataset format has one signed Pauli product per line, `_` for `I`, and
letter `i` on qubit `i`. Each line is one π/8 rotation, `+P` = `exp(−iπ/8·P)`.
The published dataset,
`<mcr-root>/mcr_compiler/circuit_data/{with_swap,without_swap}/<n>/<i>.txt`, has
100 circuits for each `n = 2, …, 9`; `with_swap` is the data of Table 1 and
`without_swap` that of Table 2. The paper's mean T count after the MCR compiler
is, for `n = 2, …, 9`: 1.00, 1.10, 1.00, 1.16, 1.20, 1.14, 1.80, 1.70 (Table 1,
mean input 46.78 to 969.90), and 1.00 for every `n` (Table 2, input `1 + 8n²`).
The paper reports neither a compile time for the MCR compiler nor its settings.

### Not in scope

- The other compilers of the authors' benchmark: Pytket, PyZX, TMerge, and
  FastTODD.
- Clifford synthesis. The authors' `output_opt_qasm_file` compiles the Clifford
  part with PyZX; the harness absorbs it. Neither is part of the comparison.
- Changes to the passes. A defect that the benchmark finds gets its own change
  with a C++ regression test in `PBC_Harness/test/test_pbc_mcr_sweep.cpp` or
  `test_pbc_mcr_merge.cpp`.

## Decisions

1. **Two processes in two environments.** The authors' code needs Python 3.11,
   numpy 1.26, Qiskit < 2, qulacs, and stim, as their `uv.lock` pins them. The
   harness module is built for `.venv`, with Python 3.14 and Qiskit 2.6. The
   driver runs in `.venv` and calls `_pbc_harness` in its own process. It starts
   `mcr_authors.py` with the authors' interpreter (`--mcr-python`, default
   `<mcr-root>/.venv/bin/python`) and `python -I`, which keeps the directory of
   the adapter and the working directory off `sys.path` and ignores the
   `PYTHON*` environment variables, so no module of the harness can shadow one
   of the authors' environment. The adapter imports only the standard library,
   numpy, and the package `mcr`, which the editable install of their checkout
   puts on `sys.path`. The driver starts the adapter in a temporary working
   directory, so files that the authors' code writes stay out of the repository.
   The driver makes the interpreter path absolute without resolving it: the
   Python of a virtual environment is a symbolic link, and the resolved path
   starts the base interpreter without the environment. The adapter writes its
   results as JSON to the file that `--output` names and sends the output of the
   authors' code to stderr, so their `print` calls cannot corrupt the results.
   The driver starts one adapter process for each variant, dataset, and `n`, so
   the imports cost once per batch.

2. **Nothing from the authors' repository enters this one.** Their repository
   has no license. The adapter calls their functions; the driver reads their
   dataset from `--mcr-root`; generated circuits and results go to the output
   directory, outside Git. Tests use rotation lists written for the test, not
   dataset files. The copies of their schedule that the triage of E2 used stay
   outside the repository for the same reason. The benchmark tooling itself
   lives in the harness by explicit request, which the
   [performance evidence guidance](../../AGENTS.md#performance-evidence) allows.

3. **Both compilers get the same rotation list.** The adapter reads each file
   with the authors' `load_circuit_from_txt`. The driver reads it with its own
   parser, converts `_` to `I`, and passes the list to `run_rotation_pipeline`.
   Both report the input T count, and the driver fails a row if the counts
   differ. Rejected: running the OpenQASM files that the authors' `main.py`
   writes through `pbc-simple-setup`; the published dataset has none for the
   unoptimized circuits. They use `sdg` and `tdg`, which `qco-to-pbc` rejects,
   so they would need a translation first, and then `qco-to-pbc` and Clifford
   absorption would only recover the same list, at extra cost and with more
   places to fail.

4. **Variants.** Each harness variant is one pipeline string for
   `run_rotation_pipeline`:

   | Variant            | Runs                                                   | Compared with      |
   | ------------------ | ------------------------------------------------------ | ------------------ |
   | `authors-loop`     | `optimize_data_loop` once: seven sweeps, no padding    | `pbc-sweep`        |
   | `authors-full`     | `full_optimization(circuit, max_iter=n)`               | `pbc-sweep-padded` |
   | `pbc-sweep`        | `pbc-mcr-sweep{rounds=3}`                              | `authors-loop`     |
   | `pbc-sweep-padded` | `pbc-mcr-sweep{rounds=3 padding-attempts=n}`           | `authors-full`     |
   | `pbc-merge`        | `pbc-mcr-merge`                                        | `pbc-sweep`        |
   | `pbc-merge-padded` | `pbc-mcr-merge{rewrites=standard,endpoint,padded}`     | `pbc-merge`        |
   | `pbc-merge-sweep`  | `pbc-mcr-merge`, then the pass of `pbc-sweep-padded`   | see below          |
   | `pbc-reduce`       | `pbc-reduce-layers`, merging without MCR               | every MCR variant  |

   `pbc-merge-sweep` is compared with `authors-full`, `pbc-merge`, and
   `pbc-sweep-padded`. It is a variant and not a pass of its own, because MLIR
   pipelines already chain passes.

   Both sides of each pair use the settings of the authors' tables. The paper
   states none, so they come from `mcr_compiler/benchmark.py`, which runs the
   published dataset: the seven sweeps of `optimize_data_loop`, which `rounds=3`
   reproduces, and `full_optimization` with `max_iter = n`, which
   `padding-attempts=n` follows ([pbc-mcr-sweep.md](pbc-mcr-sweep.md), decision
   10). The driver has no option to change these settings, so the two sides
   cannot drift apart. `--variants` selects a subset.

5. **Metrics.** For each circuit and variant, `results.csv` records:

   - `t_before` and `t_after`: the π/8 rotations of the input and the output.
     For the authors, `t_after` is the length of the returned non-Clifford list.
     The adapter checks that each of these rotations has the angle `±π/4` in
     their convention, which is `±π/8` in harness terms, and otherwise records
     an error for the circuit, which fails its row.
   - `depth_after`: the number of fixed-point T layers of the output, which
     `run_rotation_pipeline` counts with `pbc::summarizeLayers` for every
     result, so both compilers use the same layering. The driver runs the
     authors' output through `run_rotation_pipeline` with `pbc-group-layers`;
     the count does not depend on `pbc.layer` operations, so that pass does not
     change it.
   - `seconds`: the time of the optimizer alone. For the harness, this is the
     timed pass run of `run_rotation_pipeline`. For the authors, it is
     `time.perf_counter()` around `optimize_data_loop` or `full_optimization`,
     without file reading, list conversion, and the PyZX Clifford compilation
     that the timing of their `benchmark.py` includes. The harness times come
     from the ordinary `release` build, which keeps assertions (`-UNDEBUG` from
     LLVM's CMake) and LLVM statistics on. There is no separate timing build;
     each row of `summary.md` names the build of its times.
   - `verified` and `input_verified`: the results of the checks of decision 6.
   - `status`: `ok`, or the reasons of a failure.
   - The harness pass statistics, as one JSON column.

   `summary.md` gives, for each dataset, `n`, and variant: the mean, minimum,
   and maximum of `t_after`; the mean reduction rate, computed for each circuit
   and then averaged, as `benchmark.py` does; the circuits at the optimum
   (`t_after = 1`); the mean T depth; the number of checked rows; and the median
   and maximum time. For each compared pair, it counts the circuits where the
   first variant is better, equal, or worse. These counts matter more than the
   means: when the authors' compiler misses the optimum on the published
   dataset, it leaves 11 to 27 rotations, not 2 or 3, so a few circuits decide
   the means.

6. **Exact correctness check.** Every result must equal the program before
   unoptimization up to a Clifford operation. Let `R0` be that program (`+Z⋯Z`
   for the published dataset, as its `info.txt` states; the generator's manifest
   for fresh circuits) and `R` the product of the output rotations in program
   order. The harness moves the Clifford rotations behind the non-Clifford
   rotations and removes them at the sinks, so its output must satisfy
   `R0·R⁻¹ ∈ Clifford`. The authors' `loop_optimization` moves them to the
   front, so their output must satisfy `R⁻¹·R0 ∈ Clifford`. On the 11 published
   circuits where the authors' compiler misses the optimum, their side holds on
   all, and the other side fails on 7 and holds on 4, so the side matters for
   most results but not for all. `equal_up_to_clifford` builds both operators
   with `rotation_list_operator`, which multiplies sparse Pauli matrices, and
   calls Qiskit's `Clifford.from_operator`, which raises for an operator that is
   not Clifford. A test compares `rotation_list_operator` with the operator of
   Qiskit's `PauliProductRotationGate` circuit. Global phase does not matter. In
   Qiskit, `a.compose(b)` applies `a` first, which is the matrix product `b·a`.

   The check needs dense matrices, and its cost grows as `4^n`. For a result
   with one rotation, one check took 0.1 to 0.3 s for `n = 8`, 1 to 2 s for
   `n = 9`, and 7 to 10 s for `n = 10`, depending on the load of the machine, so
   `--verify-max-qubits` defaults to 8. Long results cost more: 1.2 s for 767
   rotations and `n = 8`, where building the operator from the Qiskit circuit
   took 10.8 s. Separately, for `n` up to `--verify-input-max-qubits` (default
   6), the driver checks that the input list equals `R0` up to global phase
   (`Operator.equiv`). This validates the reading of the dataset and the sign
   and letter-order convention. Above that limit, the output check relies on the
   generator's guarantee that the input equals `R0`; the authors check this with
   QCEC only for `n ≤ 4`. A failed check marks the row; the driver continues and
   exits with status 1.

7. **Determinism.** Both compilers are deterministic: the harness by policy, and
   the authors' optimizer draws no random numbers. `--repeat r` runs each
   variant `r` times, reports the median time, and fails a row whose counts
   differ between the runs.

8. **Fresh circuits.** `mcr_authors.py generate` seeds both `random` and
   `numpy.random` with `seed + i` for sample `i`, builds the start program
   `+Z⋯Z` as the authors' `main.py` does, calls
   `unoptimize_circuit(seq, k, with_swap)` with default `k = n²`, and saves the
   result with `save_circuit_using_txt` as `<dir>/<n>/<i>.txt`, the layout of
   the published dataset. `<dir>/manifest.json` has one entry for each `n`
   generated into the directory, with the parameters, the seeds, the start
   program, the authors' revision, and the samples for which
   `unoptimize_circuit` returned `"Nothing"` (no identity placed in 1000
   trials). The seeds of the published dataset are unknown, so fresh circuits
   differ from it but come from the same distribution.

9. **Records.** `manifest.json` holds the command line, the harness revision and
   whether its working tree had changes, `CMAKE_BUILD_TYPE`, the C++ flags, and
   the compiler from the `CMakeCache.txt` of the build that holds the module (by
   default `build/release`), `LLVM_ENABLE_ASSERTIONS` from the LLVM CMake
   configuration, the authors' revision and whether their package `mcr` had
   changes, the Python and Qiskit versions of both environments, and the CPU
   model. The C++ flags show `-DNDEBUG` but not the `-UNDEBUG` that LLVM's CMake
   adds, so only `LLVM_ENABLE_ASSERTIONS` tells whether assertions were on. The
   authors' change flag covers only `mcr`, because their checkout also holds a
   notebook and Rust build output that the benchmark does not use. The default
   output directory is `PBC_Harness/benchmark_runs/<UTC time>/`, excluded from
   Git locally through `.git/info/exclude`. It is not under `outputs`, because
   `pbc-simple-setup` empties that directory on each run.

10. **Triage.** `--dump-mismatches` writes, for each circuit where a compared
    pair differs, the input list, both output lists, and the harness IR
    (`emit_ir=True`) to `<output dir>/mismatches/`. It skips the pairs with
    `pbc-reduce`: that pass applies no MCR, so these pairs differ on almost
    every circuit, and their dump would hold the whole dataset.

### Departures from the accepted plan

- **Dump.** The plan dumped every compared pair. With the `pbc-reduce` pairs,
  the dump of E1 took 317 MB, so decision 10 now skips them.
- **Extra columns.** The plan listed neither `status` nor `input_verified` in
  `results.csv`, nor the mean T depth and the number of checked rows in
  `summary.md`. Decision 6 requires failed rows to be marked, and the input
  check needs its own column.
- **Manifest.** `LLVM_ENABLE_ASSERTIONS`, the change flag scoped to `mcr`, and
  one generator manifest for each directory with an entry for each `n` were not
  in the plan (decisions 8 and 9 give the reasons).
- **Check time.** The prototype measured 0.1 s for `n = 8`, 0.9 s for `n = 9`,
  and 7 s for `n = 10`. Under the load of parallel runs, the checks took up to
  three times as long; decision 6 gives the measured range. The default limit
  stays 8.
- **E2 expectation.** The plan expected equal T counts on each circuit apart
  from the two documented differences. That does not hold
  ([E2](#e2-faithfulness-of-the-sweep)).
- **E5 workload.** E5 timed the first 30 circuits of each `n`, not all 100, and
  checked outputs only up to `n = 6`, so that three repeats of seven variants
  fit into one run on an otherwise idle machine.

## Validation

Historical result of the completed change:

```bash
.venv/bin/python -m pytest PBC_Harness/test                # 81 passed
.venv/bin/python -m PBC_Harness.Benchmark.mcr_comparison --mcr-root ../mcr \
  --dataset published --swap with --qubits 2-4 --samples 10 --dump-mismatches
```

- The smoke run exercised both environments, the seven variants of that time
  (all except `pbc-merge-sweep`), both checks, and the dump on 210 rows; it
  exited with status 0.
- `test_mcr_benchmark.py` checks the dataset line parser (`-X_X` becomes `-XIX`)
  and its errors, the length check of dataset files, the pipeline strings of the
  variants, a run of each harness pipeline on the program of
  `makeMCRIdentityAfterRotation` with the check, the reading of circuit JSON
  back into the rotation list, the convention of `rotation_list_circuit` against
  a matrix built by hand, and `equal_up_to_clifford` with a positive and a
  negative case on two qubits for each side. The tests that need `_pbc_harness`
  are skipped if the module is not built. The adapter has no unit test, because
  it needs the authors' environment; E1 validates it.
- Checked once by hand: the adapter's `optimize` gives 967 → 1 on
  `with_swap/9/0.txt` with `max_iter=9`, as the authors' code called directly
  does, and `generate` gives the same files for the same seed.
- The pre-commit hooks pass on the changed files (`prek run --files …`). The
  `typos` hook takes the two-letter Pauli strings of the letter I followed by Z
  or Y for misspelled words and rewrites them, so the convention test, which
  needs one, carries `# spellchecker:disable-line`. `uvx nox -s lint` runs on
  all files and was not run.

## Results

All runs used harness revision `da531859e` with the uncommitted changes of
[pbc-rotation-pipeline.md](pbc-rotation-pipeline.md) and of this record, the
`release` build (Clang 23, `-O3 -DNDEBUG`, then `-UNDEBUG` from LLVM's CMake, so
assertions and LLVM statistics are on), except that E5 and E6 use the revision
that E5 names; Python 3.14.5, and Qiskit 2.6.2; and the authors' code at
`4ab1e75` (package `mcr` unchanged) with Python 3.11.6, Qiskit 1.4.2, and numpy
1.26.4; on an AMD Ryzen 5 4500U under WSL2. E1 to E4 ran with up to four jobs at
once and E6 with five, so only the times of E5 are measurements. The raw results
are not kept in Git.

### E1, reproduce the authors

```bash
.venv/bin/python -m PBC_Harness.Benchmark.mcr_comparison --mcr-root ../mcr \
  --dataset published --swap both --dump-mismatches
```

`authors-full` reproduces the paper exactly: on `with_swap`, the mean T counts
for `n = 2, …, 9` are 1.00, 1.10, 1.00, 1.16, 1.20, 1.14, 1.80, and 1.70 (Table
1), and on `without_swap` 1.00 for every `n` (Table 2). The mean inputs agree as
well. All 11 200 rows pass: each of the 9 800 results with `n ≤ 8` passes the
check of decision 6, and each of the 1 000 inputs with `n ≤ 6` equals `+Z⋯Z` up
to global phase. `pbc-reduce` gives 32.68 for `n = 2` and 295.96 for `n = 5`,
the TMerge values of Table 1.

### E2, faithfulness of the sweep

Circuits where the first variant leaves fewer, equally many, or more π/8
rotations (`with_swap`; on `without_swap`, `pbc-sweep` differs on two circuits,
both better, and `pbc-sweep-padded` on none):

| `n`                                  | 2       | 3       | 4       | 5        | 6        | 7        | 8        | 9        |
| ------------------------------------ | ------- | ------- | ------- | -------- | -------- | -------- | -------- | -------- |
| `pbc-sweep` vs `authors-loop`        | 0/98/2  | 7/83/10 | 5/75/20 | 14/62/24 | 30/40/30 | 30/36/34 | 38/28/34 | 36/20/44 |
| `pbc-sweep-padded` vs `authors-full` | 0/100/0 | 0/100/0 | 0/97/3  | 1/98/1   | 1/97/2   | 0/99/1   | 4/96/0   | 2/98/0   |

The pass description in `Transforms/Passes.td` (`SweepWithMCR`) lists two
differences from the authors' code. Windows of π/8 rotations only have no effect
here, because every non-Clifford rotation of this workload stays a π/8 rotation.
The triage found four causes:

- **R, documented:** the harness requires two different axes for `A` and `B`. In
  the first sweep, before any merge, a middle layer of an EndpointMCR window can
  hold two rotations with one axis; the authors exchange them, which moves no
  rotation but reorders their lists.
- **O, property of the authors' code:** `synthesize_sequence` sorts each layer
  by its Pauli labels when `loop_optimization` merges, and the window search
  follows that order. The labels are those of the authors' Clifford frame
  (Clifford rotations moved to the front), which the harness, which moves them
  to the end, does not have. The harness keeps program order.
- **M, harness:** after a sweep, `mergeToFixedPoint` merges within the layers
  that the placement of decision 6 of [pbc-mcr-sweep.md](pbc-mcr-sweep.md) left,
  and regroups afterwards; the authors' `loop_optimization` regroups first.
  Example (`with_swap/2/1.txt`, first sweep): a layer `-IX, +ZI, +ZI, -IX`
  receives `D = +IX` as a new layer. The harness merges the two `-IX` into a
  Clifford rotation and keeps `+IX`; the authors merge all three into `-IX`.
  Both are correct, but the Clifford frames then differ.
- **N, harness:** `sumAngles` writes a sum in non-adjacent form, so three equal
  π/8 rotations become `P_{π/2}·P_{−π/8}`; the authors' code writes
  `P_{π/4}·P_{π/8}`. The two Clifford rotations change the later axes
  differently.

Method: a local copy of the authors' schedule could emulate each cause (R and
the π/8 restriction in the window search, O as merging in program order, M as
the harness's layers with a merge before the regroup, N as the non-adjacent
form, and, for the padded pair, the split of padded layers of decision 10 of
[pbc-mcr-sweep.md](pbc-mcr-sweep.md), P). Each mismatch got the smallest set of
emulated causes with which the copy gives the harness count. On
`with_swap/2/1.txt` and `with_swap/3/45.txt`, the harness states after each
sweep and merge located the first divergence and showed M and N. A count match
is evidence, not proof, that the states agree. Counts for both datasets:

| Smallest set of causes        | `pbc-sweep` vs `authors-loop` | `pbc-sweep-padded` vs `authors-full` |
| ----------------------------- | ----------------------------: | -----------------------------------: |
| documented only (R, P)        |                             2 |                                    2 |
| authors' code only (O)        |                           245 |                                    5 |
| documented and authors' (R+O) |                             0 |                                    1 |
| with a harness cause (M or N) |                           113 |                                    6 |
| unexplained                   |                             0 |                                    1 |
| total (harness better)        |                     360 (162) |                               15 (8) |

The 113 with a harness cause are M alone 4, R+M 27, O+M 22, R+O+M 59, and M+N 1;
the padded 6 are R+M 1, O+M 2, and R+O+M 3. The unexplained circuit,
`with_swap/4/70.txt` (harness 33, authors 1), already differs without padding
(35 against 7, explained by R+O+M). From the harness's 35-rotation result, the
emulating copy pads to 33 as the harness does; from its own result, with the
same layer sizes and commutation relations, it reaches 1 after three padding
attempts. A different order of two members of one layer, on which the first
member `a` of a padding position depends, would explain this; it was not traced
further.

M and N are defects in the sense of question 2, because the pass claims the
authors' schedule (see
[Limitations and follow-ups](#limitations-and-follow-ups)).

### E3, strategies

Mean T count and circuits at the optimum (`t_after = 1`) on `with_swap`:

|  `n` | `authors-full` | `pbc-sweep-padded` | `pbc-merge` | `pbc-merge-padded` | `pbc-reduce` |
| ---: | -------------: | -----------------: | ----------: | -----------------: | -----------: |
|    2 |     1.00 (100) |         1.00 (100) |   2.36 (88) |          2.36 (88) |    32.68 (0) |
|    3 |      1.10 (99) |          1.10 (99) |   6.10 (75) |          5.94 (76) |    94.84 (0) |
|    4 |     1.00 (100) |          1.52 (97) |   3.44 (93) |          3.24 (94) |   185.50 (0) |
|    5 |      1.16 (99) |          1.36 (99) |   1.44 (98) |          1.44 (98) |   295.96 (0) |
|    6 |      1.20 (99) |          1.46 (98) |  1.00 (100) |         1.00 (100) |   429.74 (0) |
|    7 |      1.14 (99) |          1.46 (98) |  1.00 (100) |         1.00 (100) |   586.06 (0) |
|    8 |      1.80 (96) |         1.00 (100) |  1.00 (100) |         1.00 (100) |   766.12 (0) |
|    9 |      1.70 (97) |          1.18 (99) |  1.00 (100) |         1.00 (100) |   969.74 (0) |

Merging alone removes 2.6 % of the added rotations for `n = 4` and 0.02 % for
`n = 9`. The authors' padding closes most of the gap of their seven sweeps
(`authors-loop` leaves 31.42 for `n = 9`). Padded steps add little to
`pbc-merge`: they lower three circuits for `n = 3` and one for `n = 4`. On
`without_swap`, every MCR variant leaves 1.00 to 1.34 on average. The T depth
follows the T count: the mean number of fixed-point layers on `with_swap` ranges
from 1.00 to 1.40 for `authors-full`, 1.00 to 1.27 for `pbc-sweep-padded`, 1.00
to 3.46 for `pbc-merge` (1.00 from `n = 6`), 1.00 to 16.7 for the unpadded
sweeps of both compilers, and 19.1 to 458.7 for `pbc-reduce`.

### E4, fresh circuits

```bash
../mcr/.venv/bin/python -I PBC_Harness/Benchmark/mcr_authors.py generate \
  --qubits <n> --samples 100 --seed 0 --swap {with,without} --output-dir <dir>
```

100 circuits for each `n = 2, …, 9` and both swap modes. The generator found an
identity for every sample. The fresh circuits match the published ones: mean
inputs 46.64 against 46.78 (`n = 2`) and 970.18 against 969.90 (`n = 9`), and
`authors-full` leaves 1.00, 1.00, 1.00, 1.26, 1.38, 1.14, 1.28, and 1.98 on
average with MCR-SWAP, against the published 1.00 to 1.80, and 1.00 for every
`n` without it. All 11 200 rows pass, including the input check for `n ≤ 6`.

Then 20 circuits for each `n = 10, 11, 12` with `--iterations 2n²` and MCR-SWAP,
2 398 to 3 454 rotations on average. `authors-full` leaves 4.40, 4.30, and 1.90
on average (2, 2, and 1 circuits above the optimum); `pbc-sweep-padded` 6.20,
3.20, and 3.20 (3, 1, and 1); `pbc-merge` and `pbc-merge-padded` reach the
optimum on all 60. Without padding, both sweeps leave 88 to 134. The check does
not run above `n = 8`, so these results rest on the code that passed it on the
smaller circuits.

### E5, time

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m PBC_Harness.Benchmark.mcr_comparison \
  --mcr-root ../mcr --dataset published --swap with --samples 30 --repeat 3 \
  --verify-max-qubits 6
```

The first 30 circuits of each `n` of `with_swap`, three runs of each variant, on
an otherwise idle machine; the checks run between the timed calls on one BLAS
thread. No count differed between the runs. These times are from revision
`be3a59ae8` with the changes of
[pbc-mcr-performance.md](pbc-mcr-performance.md), which make the passes faster
without a change to their results. Median time in seconds:

|  `n` | mean input | `authors-loop` | `authors-full` | `pbc-sweep` | `pbc-sweep-padded` | `pbc-merge` | `pbc-merge-padded` | `pbc-merge-sweep` | `pbc-reduce` |
| ---: | ---------: | -------------: | -------------: | ----------: | -----------------: | ----------: | -----------------: | ----------------: | -----------: |
|    2 |         47 |         0.0207 |         0.0217 |      0.0015 |             0.0016 |      0.0010 |             0.0009 |            0.0010 |       0.0007 |
|    3 |        106 |         0.0816 |         0.0801 |      0.0048 |             0.0049 |      0.0033 |             0.0032 |            0.0032 |       0.0015 |
|    4 |        190 |         0.1564 |         0.1616 |      0.0096 |             0.0100 |      0.0079 |             0.0082 |            0.0077 |       0.0022 |
|    5 |        298 |         0.2690 |         0.2862 |      0.0229 |             0.0239 |      0.0179 |             0.0161 |            0.0178 |       0.0036 |
|    6 |        430 |         0.3917 |         0.4105 |      0.0395 |             0.0409 |      0.0369 |             0.0371 |            0.0375 |       0.0071 |
|    7 |        586 |         0.6219 |         0.6545 |      0.0682 |             0.0726 |      0.0714 |             0.0720 |            0.0703 |       0.0126 |
|    8 |        766 |         0.8487 |         0.9389 |      0.1181 |             0.1233 |      0.1262 |             0.1264 |            0.1281 |       0.0204 |
|    9 |        970 |         1.0679 |         1.1591 |      0.1952 |             0.1978 |      0.2254 |             0.2210 |            0.2219 |       0.0322 |

The large circuits of E4, 20 for each `n`, one run each, also alone on the
machine:

|  `n` | mean input | `authors-loop` | `authors-full` | `pbc-sweep` | `pbc-sweep-padded` | `pbc-merge` | `pbc-merge-padded` | `pbc-merge-sweep` | `pbc-reduce` |
| ---: | ---------: | -------------: | -------------: | ----------: | -----------------: | ----------: | -----------------: | ----------------: | -----------: |
|   10 |      2 398 |           3.34 |           3.68 |        1.15 |               1.22 |        1.71 |               1.72 |              1.73 |         0.18 |
|   11 |      2 902 |           4.35 |           4.53 |        1.70 |               1.76 |        2.88 |               2.92 |              2.87 |         0.28 |
|   12 |      3 454 |           5.39 |           5.94 |        2.53 |               2.52 |        4.50 |               4.53 |              4.55 |         0.41 |

Per circuit (median of the ratios), `pbc-mcr-sweep` is 14 times faster than
`optimize_data_loop` for `n = 2`, 5.6 times for `n = 9`, and 2.1 times for
`n = 12`; `pbc-mcr-merge` is 20, 5.2, and 1.3 times faster than
`full_optimization`. Both are faster on every circuit measured. The lead shrinks
as the input grows: from `n = 11` to 12, the input grows by 19 %, the time of
the sweep by 49 %, that of `pbc-mcr-merge` by 56 %, and those of the authors'
code by 24 and 31 %. So `pbc-mcr-merge` can become slower than
`full_optimization` on larger inputs, which were not measured.

Before the change (revision `da531859e`), the medians for `n = 9` were 1.43 s
for `pbc-mcr-sweep` and 0.88 s for `pbc-mcr-merge`, and for `n = 12` 54.6 and
34.2 s, so the change makes the sweep about 7 and 22 times faster and the
merging about 4 and 8 times. All 2 100 rows of both runs that the earlier runs
also have give the same T count, T depth, and pass statistics.

Limits: one machine; C++ with assertions and LLVM statistics on against CPython
3.11; the optimizers alone, without Clifford synthesis. The numbers support no
claim beyond this workload.

### E6, merging and then the padded sweep

The variant `pbc-merge-sweep` runs `pbc-mcr-merge` and then `pbc-mcr-sweep` with
`padding-attempts=n`. Circuits at the optimum over `n = 2, …, 9`, of 800 for
each dataset:

| Dataset                   | `authors-full` | `pbc-sweep-padded` | `pbc-merge` | `pbc-merge-sweep` |
| ------------------------- | -------------: | -----------------: | ----------: | ----------------: |
| published, `with_swap`    |            789 |                790 |         754 |               800 |
| published, `without_swap` |            800 |                800 |         795 |               800 |
| fresh, with MCR-SWAP      |            790 |                790 |         755 |               799 |
| fresh, without MCR-SWAP   |            800 |                799 |         791 |               800 |

It also reaches the optimum on the 60 large circuits of E4. The one miss is
sample 32 of the fresh circuits for `n = 6` with MCR-SWAP, which keeps 27
rotations; `pbc-merge` also misses it, and `authors-full` and `pbc-sweep-padded`
reach 1. The variant takes as long as `pbc-merge` alone (E5), because the sweep
starts from few rotations. The programs have a planted optimum of 1, so the gain
need not carry over to other programs.

This run repeated all eight variants for `n ≤ 8` on the four datasets with the
faster check of decision 6. All 22 400 results pass it. Together with the
harness variants for `n = 9`, 21 600 rows also exist in the runs of E1 and E4,
and all of them have the same T count, T depth, and pass statistics.

## Limitations and follow-ups

- **Undocumented differences of `pbc-mcr-sweep`** (M and N of E2). Either make
  the pass regroup before it merges after a sweep and sum angles as the authors
  do, or document both as deliberate differences in `SweepWithMCR` and
  [pbc-mcr-sweep.md](pbc-mcr-sweep.md). A change needs a regression test in
  `test/test_pbc_mcr_sweep.cpp`, with the small examples of E2. `sumAngles`
  (`Transforms/ReduceLayers.h`) serves the merging of every layer optimization,
  so a change of the sum affects `pbc-reduce-layers` and `pbc-mcr-merge` too.
- **One unexplained padded mismatch,** `with_swap/4/70.txt` (E2).
- **Time growth of the harness passes.** Both passes are faster than the
  authors' code up to `n = 12`, but their time grows faster with the input (E5).
  [pbc-mcr-performance.md](pbc-mcr-performance.md#limitations-and-follow-ups)
  lists the remaining costs: the window search of `pbc-mcr-merge`, and the
  pairwise scan of `regroupLayers`.
- **Small programs.** `pbc-mcr-merge` stays above the optimum on 7 to 25 of the
  100 programs for each `n = 2, 3, 4`. Speculative padding would target these;
  the decision is open in [pbc-mcr-padding.md](pbc-mcr-padding.md). Running the
  padded `pbc-mcr-sweep` afterwards closes the gap on all but one of the 1 600
  circuits with MCR-SWAP (E6). The default of `padding-attempts` is open in
  [pbc-mcr-sweep.md](pbc-mcr-sweep.md).
- **Check limits.** Outputs are checked only up to `n = 8` and inputs up to
  `n = 6`, so all results for `n = 9` and those of E4 for `n = 10, 11, 12` are
  unchecked.
- **Reused dataset directories.** The driver reads every `*.txt` file in
  `<dir>/<n>/`, not the sample count of the manifest, so a second `generate`
  with fewer samples into the same directory leaves older files that the driver
  then reads. The datasets of E4 hold exactly the counts of their manifests.
- **Timing build.** The harness times include assertions and LLVM statistics. A
  build without them would give lower times; none was measured.
- **Interface to the authors' code.** The adapter calls internal functions of
  revision `4ab1e75` (`optimize_data_loop`, `full_optimization`,
  `load_circuit_from_txt`, `save_circuit_using_txt`, `unoptimize_circuit`). A
  later revision may change them; the manifest records the revision of each run.
- **`pbc.yield` builder.** `IR/PBCOps.td` declares a builder of `pbc.yield`
  without operands (`OpBuilder<(ins), [{}]>`; ODS only declares a builder with
  an empty body), and no file defines it. A scratch C++ program for the triage
  of E2, linked with the libraries of `pbc-simple-setup`, failed to link on this
  symbol and needed its own definition. Which use pulls in the symbol was not
  traced.
