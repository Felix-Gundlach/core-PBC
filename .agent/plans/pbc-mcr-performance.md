# Faster MCR passes and a combined MCR pipeline

Status: proposed. None of the steps below is implemented. Each was prototyped
outside the repository, except where a step says otherwise. Builds on
[pbc-mcr-benchmark.md](pbc-mcr-benchmark.md).

## Goal and scope

The benchmark compares `pbc-mcr-sweep` and `pbc-mcr-merge` with the authors' MCR
compiler (arXiv:2509.20052). It shows two weaknesses:

- **Time.** The time of both passes grows almost with the cube of the number of
  rotations. With 3 453 rotations (`n = 12`), the sweep takes 55 s and the
  authors' Python code 5 s.
- **T count.** `pbc-mcr-merge` misses the optimum mostly on programs with few
  qubits, and the padded sweep misses it on a few programs of most sizes.

After this change:

1. both passes give the same programs and statistics as before, in a fraction of
   the time;
2. the benchmark has a variant that runs `pbc-mcr-merge` and then the padded
   `pbc-mcr-sweep`;
3. the exact check of long results no longer dominates the benchmark's own run
   time.

Not in scope:

- The differences M and N between the sweep and the authors' schedule
  ([E2](pbc-mcr-benchmark.md#e2-faithfulness-of-the-sweep)). They change the
  results, and this change is accepted by identical results. Make them
  separately.
- New rewrites, new pass options, other defaults, and new harness stages.
- A timing build without assertions.

## Findings

Both passes call `computeRotationLayering(func, LayeringKind::Explicit)`
(`PBC_Harness/Analysis/Layering.cpp`) after each step or exchange. The number of
steps grows with the number of rotations `N`, so the cost of this call decides
the total time. A sampling profile and one prototype for each cause gave:

| Cause                                                                                                                               | Affects | Cost                   |
| ----------------------------------------------------------------------------------------------------------------------------------- | ------- | ---------------------- |
| The explicit kind also computes the naive partition, a pairwise scan. No pass reads it.                                             | both    | up to `O(N²)` per call |
| An `assert` in `applyMCRExchange` computes the layering again. The benchmark build has assertions on.                               | sweep   | one call per exchange  |
| `mergeWithMCR` computes the layering that `mergeWithinLayers` has just computed.                                                    | merge   | one call per step      |
| `runMCRSweep` computes the whole layering after each exchange, although about 91 to 93 % of the exchanges change only their window. | sweep   | `O(N)` per exchange    |

Time in seconds for circuit 0 of the fresh MCR-SWAP datasets of
[E4](pbc-mcr-benchmark.md#e4-fresh-circuits), with the ordinary release build
(assertions on). "Steps 1 to 3" and "step 4" refer to
[Work remaining](#work-remaining):

|  `n` |   `N` | sweep now | steps 1 to 3 | and step 4 | merge now | steps 1 to 3 | `authors-loop` | `authors-full` |
| ---: | ----: | --------: | -----------: | ---------: | --------: | -----------: | -------------: | -------------: |
|    9 |   971 |      1.49 |         0.33 |       0.17 |      0.94 |         0.19 |          1.03¹ |          1.08¹ |
|   10 | 2 397 |      17.5 |          2.5 |       0.95 |      11.1 |          1.8 |           7.8² |           5.9² |
|   11 | 2 901 |     31.6³ |          4.2 |        1.5 |     19.6³ |          2.6 |           4.4³ |           4.7³ |
|   12 | 3 453 |     55.4³ |          6.3 |        2.1 |     34.9³ |          4.3 |           5.4³ |           5.7³ |

¹ Median of E5, not this circuit. ² Recorded in E4 while other jobs ran, so too
high. ³ Recorded in E4, without other jobs.

Limits: one machine (AMD Ryzen 5 4500U, WSL2), one circuit for each `n`, and one
run for `n ≥ 10`. The prototypes gave the same circuit JSON and the same pass
statistics as the current code on 616 programs with five pipelines each (3 080
runs, `n ≤ 8`, with and without MCR-SWAP). The C++ tests were not run on them.

## Decisions

1. **The explicit layering has no naive partition.** For
   `LayeringKind::Explicit`, `computeRotationLayering` returns after
   `collectRotations`. `naiveLayerOf` and `rotationsOnWire` are then empty and
   `numNaiveLayers` is 0, as `layerOps` is already empty for the fixed point.
   Only `reorderRotations`, `summarizeLayers`, and `pbc-group-layers` read these
   fields, and all three use the fixed point. Rejected: an option that requests
   the fields, because it has no user.

2. **The merge pass reuses the last layering.** The last round of
   `mergeWithinLayers` finds no merge, so its layering describes the final IR,
   if pruning has already happened. `mergeWithinLayers` therefore calls
   `pruneLayers` after the absorption of each round instead of once at the end,
   and returns the layering (`FailureOr<RotationLayering>`). `mergeWithMCR` uses
   it; `mergeToFixedPoint` ignores it. The `qco.gphase` that the function can
   insert afterwards touches no rotation or layer.

3. **`applyMCRExchange` updates the layering.** It takes `RotationLayering &`
   and guarantees on success that the argument is the explicit layering of the
   changed function. `runMCRSweep` then computes the layering once for each
   sweep.

   - _No split._ The exchange permutes the rotations of the window layers and
     changes signs. It changes no axis, no rotation outside the window layers,
     and no number of rotations. So only the range of the window layers is read
     again from the IR, and the later layer numbers shift. The products of the
     four new rotations come from the `MCRRunRotation` list that the placement
     receives, so no wire analysis is needed.
   - _Split._ The absorbed Clifford rotation conjugates later rotations, so the
     function computes the layering again. This is 7 to 9 % of the exchanges for
     `n ≥ 8`.

   Wire numbers follow the first use of each wire. An exchange at the start of
   the program can change that order, so an updated layering can number the
   wires differently from a new one. No consumer depends on the numbers: they
   compare, multiply, and look up products only within one layering.

4. **The sweep prunes once, at its start.** Now `applyMCRWindow` calls
   `pruneLayers` after every exchange, which scans all layers and can replace
   layers outside the window, whose handles the updated layering keeps.
   `runMCRSweep` calls `pruneLayers` before it computes the layering, and
   `applyMCRWindow` calls it only after a merge or an absorption. An exchange
   without either builds its layers from the qubits of their members, so it
   leaves no idle wire. The one change in the output: a sweep without an
   exchange now also removes idle wires of layered input.

5. **A test replaces the assertion in `applyMCRExchange`.** The assertion checks
   the predicted trailing layer against a new layering. That check moves to a
   test, which also checks decision 3. Rejected: `EXPENSIVE_CHECKS`, which no
   build of the harness enables.

6. **The combined pipeline is a benchmark variant, not a pass.** MLIR pipelines
   already chain passes. The variant `pbc-merge-sweep` runs
   `pbc-mcr-merge,pbc-mcr-sweep{rounds=3 padding-attempts=n}`. Programs of the
   datasets with MCR-SWAP at the optimum, of 800 each:

   | Pipeline                 | published | fresh |
   | ------------------------ | --------: | ----: |
   | merge                    |       754 |   755 |
   | padded sweep             |       790 |   790 |
   | merge, then padded sweep |       800 |   799 |
   | padded sweep, then merge |       791 |   790 |

   The variant takes about as long as merge alone, because the sweep starts from
   few rotations. All 230 of its results that were checked exactly are correct
   (`n ≤ 6`, including every program there that merge alone leaves above the
   optimum). `fresh_with_swap/6/32` keeps 27 rotations. The programs have a
   planted optimum of 1, so the gain need not carry over to other programs.

7. **The exact check multiplies sparse Pauli matrices.** `equal_up_to_clifford`
   (`PBC_Harness/Verification/circuit_comparison.py`) builds the operator of
   each list with `Operator(rotation_list_circuit(...))`. For `n = 8`, one check
   takes 0.27 s for one rotation but 10.8 s for 767 rotations, and `pbc-reduce`
   returns lists of that length. Applying
   `exp(∓iπ/8·P)·M = cos(π/8)·M ∓ i·sin(π/8)·P·M` with
   `Pauli.to_matrix(sparse=True)` builds the operator of the 767 rotations in
   0.9 s. It equals Qiskit's `Operator` on prefixes of 1, 5, 60, and 431
   rotations for `n = 6`, and one flipped sign gives a deviation of at least
   0.4. The final `Clifford.from_operator` stays. `rotation_list_circuit` stays
   as the reference of a test. Rejected: caching the checks of equal results,
   because short results are cheap to check.

8. **The harness stage stays merge only.** The last stage of `pbc-simple-setup`,
   `mcr-merge` (`PBC_Harness/Runtime/stages.h`), runs only `pbc-mcr-merge`, as
   its name says, not the combined pipeline of decision 6. Each stage shows one
   pass, and `padding-attempts=n` needs the number of qubits, which the stage
   list does not have.

## Work remaining

Steps 1 to 4 must not change a result ([Validation](#validation)). Steps 5 and 6
do not depend on them.

- [ ] **0. Baseline.** Record the outputs of the current build with the script
      under [Validation](#validation), before any change.
- [ ] **1. Explicit layering without the naive partition** (decision 1).
      `Analysis/Layering.{h,cpp}`. Also reserve the value map of `WireNumbering`
      from the operand count of the rotations. Update the comments on the
      fields, the kinds, and the cost. In `test/test_pbc_layers.cpp`,
      `ExplicitLayeringReadsLayersAndRegroupRestoresFixedPoint` expects the
      naive partition of the explicit layering; expect empty fields and check
      the naive partition on the fixed point.
- [ ] **2. No layering in the assertion** (decision 5).
      `Transforms/MCRSweep.cpp`. Add the test of step 4 in this step, with the
      placement check only.
- [ ] **3. One layering for each merge step** (decision 2).
      `Transforms/ReduceLayers.{h,cpp}`, `Transforms/MCRMerge.cpp`, and the call
      in `test/test_pbc_mcr_merge.cpp`.
- [ ] **4. Local update after an exchange** (decisions 3 and 4).
      `Transforms/MCRSweep.{h,cpp}`, `Transforms/MCRWindows.{h,cpp}`. The test
      in `test/test_pbc_mcr_sweep.cpp` applies exchanges of both rewrites to
      random programs, with and without splits, and compares the updated
      layering with a new one after each: equal `rotations`, `layerOf`,
      `layers`, `layerOps`, and, for every pair of rotations, equal axis
      equality and commutation. Include a window at the first layer, one at the
      last layer, and layered input with an idle wire.
- [ ] **5. Benchmark variant** (decision 6). `Benchmark/mcr_comparison.py`: the
      variant and the pairs with `authors-full`, `pbc-merge`, and
      `pbc-sweep-padded`. Extend the pipeline test in
      `test/test_mcr_benchmark.py` and the variant table of `LOCAL_BUILD.md`.
- [ ] **6. Faster check** (decision 7). `Verification/circuit_comparison.py`.
      The test compares the operator with that of `rotation_list_circuit` on a
      program with signs and all four letters. The positive and negative cases
      of `equal_up_to_clifford` stay.
- [ ] **7. Measurements and records.** Rerun E5 and the large circuits of E4,
      one job at a time, and run the new variant on all datasets. T counts of
      the other variants stay valid. Update the results and follow-ups of
      [pbc-mcr-benchmark.md](pbc-mcr-benchmark.md), decision 6 and the cost
      limitation of [pbc-mcr-sweep.md](pbc-mcr-sweep.md), and the limitation
      "Reading the layering costs a full scan for each step" of
      [pbc-layered-optimization.md](pbc-layered-optimization.md). Then compact
      this plan.

## Validation

After each of steps 1 to 4, build and run the tests:

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-harness-python
ctest --preset release -L pbc-harness
.venv/bin/python -m pytest PBC_Harness/test
```

Then compare the results with the baseline. Save this script outside the
repository, run it once before step 1 and once after each step, and compare the
two files with `cmp`:

```python
import hashlib
import sys
from pathlib import Path

from PBC_Harness.Benchmark.mcr_comparison import (
    HARNESS_VARIANTS,
    harness_pipeline,
    read_dataset_file,
)
from PBC_Harness.harness_module import import_harness

harness = import_harness()
for name in ("fresh_with_swap", "fresh_without_swap"):
    for n, samples in ((2, 60), (3, 60), (4, 60), (5, 60), (6, 60), (7, 8), (8, 8)):
        for i in range(samples):
            file = Path(sys.argv[1]) / name / str(n) / f"{i}.txt"
            rotations = read_dataset_file(file, n)
            for variant in HARNESS_VARIANTS:
                result = harness.run_rotation_pipeline(rotations, pipeline=harness_pipeline(variant, n))
                text = result.circuit_json + str(result.statistics)
                digest = hashlib.sha256(text.encode()).hexdigest()
                print(name, n, i, variant, digest)
```

The argument is the directory with the datasets of E4
(`PBC_Harness/benchmark_runs/datasets`, not in Git;
[E4](pbc-mcr-benchmark.md#e4-fresh-circuits) gives the command that makes them).
If step 5 comes first, leave the new variant out of the comparison.

Accept the change if:

- the two files are equal after each of steps 1 to 4;
- for `n = 12`, `pbc-mcr-sweep` takes less time than `authors-loop` and
  `pbc-mcr-merge` less than `authors-full`, both measured without other jobs;
- every row of the benchmark for `n ≤ 8` passes the exact check, including the
  new variant.

Run the per-file clang-tidy of `LOCAL_BUILD.md` ("Editor and lint setup") and
the pre-commit hooks on the changed files.

## Risks

- **A stale layering in the sweep** would give wrong exchanges, not a crash. The
  test of step 4 compares every field that a consumer reads, and the exact check
  of the benchmark covers whole results.
- **Handles of replaced layers.** Pruning replaces `pbc.layer` operations. The
  rule of decision 4 is that nothing prunes between two exchanges without a
  split.

## Later improvements

These need their own measurement. The shares are from the profile of the
prototype after steps 1 to 3 at `n = 10`.

- `findMCRMergeStep` takes about 19 % of the merge time. `matchMCRMergeStep`
  lists all rotations for each candidate window although the scans usually stop
  early, and each search starts again at the first layer.
- `regroupLayers` takes about 19 % of the sweep time, much of it the pairwise
  scan of the fixed point.
- `beginLayerOptimization` and the regroup after it compute the same layering
  several times, about 5 % of the time.
- A merge step cannot use the local update of decision 3 as it is, because its
  merges remove rotations and can absorb Clifford rotations.
