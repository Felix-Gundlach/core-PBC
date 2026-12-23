# Faster MCR passes and a combined MCR pipeline

Status: complete. Validated locally; no hosted CI builds the harness. The items
under [Limitations and follow-ups](#limitations-and-follow-ups) are open. Builds
on [pbc-mcr-benchmark.md](pbc-mcr-benchmark.md), which holds the measurements.

## Outcome and scope

The benchmark compares `pbc-mcr-sweep` and `pbc-mcr-merge` with the authors' MCR
compiler (arXiv:2509.20052). It showed two weaknesses. The time of both passes
grew almost with the cube of the number of rotations, and `pbc-mcr-merge` missed
the optimal T count mostly on programs with few qubits. Now:

- **Both passes are faster and give the same results.** Median time in seconds
  per circuit, each run alone on the machine ([E5](pbc-mcr-benchmark.md#e5-time)
  has all sizes and the limits):

  |  `n` | mean input | sweep before | sweep | `authors-loop` | merge before | merge | `authors-full` |
  | ---: | ---------: | -----------: | ----: | -------------: | -----------: | ----: | -------------: |
  |    9 |        970 |         1.43 |  0.20 |           1.07 |         0.88 |  0.23 |           1.16 |
  |   12 |      3 454 |         54.6 |   2.5 |            5.4 |         34.2 |   4.5 |            5.9 |

- **The benchmark variant `pbc-merge-sweep`** runs `pbc-mcr-merge` and then the
  padded `pbc-mcr-sweep`. It reaches the optimum on all 1 600 published circuits
  and on 1 599 of the 1 600 fresh ones, and takes as long as merging alone
  ([E6](pbc-mcr-benchmark.md#e6-merging-and-then-the-padded-sweep)).
- **The exact check** of a result with 767 rotations on 8 qubits takes 1.2 s
  instead of 10.8 s, so long results no longer dominate the run time of the
  benchmark.

| Path                                             | Contents                                                                     |
| ------------------------------------------------ | ---------------------------------------------------------------------------- |
| `PBC_Harness/Analysis/Layering.{h,cpp}`          | The explicit layering without the pairwise scan (decision 1)                 |
| `PBC_Harness/Transforms/ReduceLayers.{h,cpp}`    | `mergeWithinLayers` returns the layering of its result (decision 2)          |
| `PBC_Harness/Transforms/MCRSweep.{h,cpp}`        | `applyMCRExchange` updates the layering, `runMCRSweep` prunes once (3 and 4) |
| `PBC_Harness/Transforms/MCRWindows.{h,cpp}`      | `applyMCRWindow` prunes only after a merge or an absorption (decision 4)     |
| `PBC_Harness/Benchmark/mcr_comparison.py`        | The variant `pbc-merge-sweep` and its compared pairs (decision 6)            |
| `PBC_Harness/Verification/circuit_comparison.py` | `rotation_list_operator`, used by `equal_up_to_clifford` (decision 7)        |

Not in scope: the differences M and N between the sweep and the authors'
schedule ([E2](pbc-mcr-benchmark.md#e2-faithfulness-of-the-sweep)), because they
change results and this change was accepted by identical results; new rewrites,
pass options, defaults, and harness stages; and a timing build without
assertions.

## Findings

Both passes called `computeRotationLayering(func, LayeringKind::Explicit)` after
each step or exchange. The number of steps grows with the number of rotations
`N`, so the cost of this call decided the total time. A sampling profile and one
prototype for each cause gave:

| Cause                                                                                                                       | Affected | Cost                   |
| --------------------------------------------------------------------------------------------------------------------------- | -------- | ---------------------- |
| The explicit kind also computed the naive partition, a pairwise scan that no pass reads.                                    | both     | up to `O(N²)` per call |
| An `assert` in `applyMCRExchange` computed the layering again. The benchmark build has assertions on.                       | sweep    | one call per exchange  |
| `mergeWithMCR` computed the layering that `mergeWithinLayers` had just computed.                                            | merge    | one call per step      |
| `runMCRSweep` computed the whole layering after each exchange, although 91 to 93 % of the exchanges change only the window. | sweep    | `O(N)` per exchange    |

## Decisions

1. **The explicit layering has no naive partition.** For
   `LayeringKind::Explicit`, `naiveLayerOf` and `rotationsOnWire` are empty and
   `numNaiveLayers` is 0, as `layerOps` is empty for the fixed point. Only
   `reorderRotations`, `summarizeLayers`, and `pbc-group-layers` read these
   fields, and all three use the fixed point. `computeRotationLayering` also
   reserves the value map of `WireNumbering` from the operand count of the
   rotations. Rejected: an option that requests the fields, because it has no
   user.

2. **The merge pass reuses the last layering.** The last round of
   `mergeWithinLayers` finds no merge, so its layering describes the final IR if
   pruning has already happened. The function therefore calls `pruneLayers` in
   each round instead of once at the end, and returns the layering.
   `mergeWithMCR` uses it; `mergeToFixedPoint` ignores it. The `qco.gphase` that
   the function can insert afterwards touches no rotation or layer.

3. **`applyMCRExchange` updates the layering.** It takes `RotationLayering &`
   and guarantees on success that the argument is the explicit layering of the
   changed function. `runMCRSweep` computes the layering once for each sweep.
   - _No split._ The exchange permutes the rotations of the window layers and
     changes signs. It changes no axis, no rotation outside these layers, and no
     number of rotations. So the function reads only the window layers again and
     shifts the later layer numbers. The products of the new rotations come from
     the `MCRRunRotation` list that the placement receives.
   - _Split._ The absorbed Clifford rotation conjugates later rotations, so the
     function computes the layering again. This is 7 to 9 % of the exchanges for
     `n ≥ 8`.

   Wire numbers follow the first use of each wire, and an exchange at the start
   of the program can change that order. An updated layering keeps the old
   numbers, so they can differ from those of a new one. No consumer depends on
   them: products are compared and multiplied only within one layering.

4. **The sweep prunes once, at its start.** `pruneLayers` scans all layers and
   can replace layers outside the window, whose handles the updated layering
   keeps. So `applyMCRWindow` calls it only after a merge or an absorption, and
   nothing prunes between two exchanges without a split. Such an exchange leaves
   no idle wire, because `groupLayer` builds its layers from the qubits of their
   members. The one change in the output: a sweep without an exchange now also
   removes the idle wires of layered input.

5. **A test replaces the assertion in `applyMCRExchange`.** The assertion
   checked the predicted trailing layer against a new layering.
   `MCRSweepTest.ExchangesMatchTheLayersOfTheIR` now checks this and decision 3.
   Rejected: `EXPENSIVE_CHECKS`, which no build of the harness enables.

6. **The combined pipeline is a benchmark variant, not a pass.** MLIR pipelines
   already chain passes. The order matters: on the 800 published circuits with
   MCR-SWAP, merging and then the padded sweep reaches the optimum on 800, but
   the reverse order only on 791, against 790 for the padded sweep alone (the
   reverse order was measured on a prototype).

7. **The exact check multiplies sparse Pauli matrices.**
   `rotation_list_operator` applies
   `exp(∓iπ/8·P)·M = cos(π/8)·M ∓ i·sin(π/8)·P·M` for each rotation. A test
   compares it with Qiskit's operator of `rotation_list_circuit`, which stays
   for this test and for the input check of the benchmark. Rejected: caching the
   checks of equal results, because short results are cheap to check.

8. **The harness stage stays merge only.** The last stage of `pbc-simple-setup`,
   `mcr-merge`, runs only `pbc-mcr-merge`, as its name says. Each stage shows
   one pass, and `padding-attempts=n` needs the number of qubits, which the
   stage list does not have.

## Validation

Latest local results:

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-harness-python
ctest --preset release -L pbc-harness             # passes
.venv/bin/python -m pytest PBC_Harness/test       # 81 passed
```

- **Identical results.** The circuit JSON and the pass statistics equal those of
  the code before the change, compared after each of decisions 1, 5, 2, and 3
  with 4: 3 160 runs, which are the five pipelines of that time on 632 fresh
  circuits with `n ≤ 8`, with and without MCR-SWAP. The printed IR is also
  identical on 2 430 of these runs with `n ≤ 7`. In the benchmark, 21 600 rows
  up to `n = 9` and all 2 100 timed rows, which reach `n = 12`, have the
  recorded T count, T depth, and statistics.
- **Exact check.** All 22 400 results of the eight variants for `n ≤ 8` pass.
  Results for larger `n` are not checked.
- **Time.** For `n = 12`, `pbc-mcr-sweep` takes less time than `authors-loop`,
  and `pbc-mcr-merge` less than `authors-full`, on each of the 20 circuits.
- **Stale layerings.** A stale layering would give wrong exchanges, not a crash.
  `ExchangesMatchTheLayersOfTheIR` compares each updated layering with a new
  one, `StepsKeepLayeredNormalForm` does so for the result of
  `mergeWithinLayers`, and `SweepRemovesIdleWires` covers decision 4. Each of
  these mutations makes at least one of them fail: keep the later layer numbers,
  keep the old products, keep the old products after a split, omit the pruning
  at the start of a sweep, and prune only after the last round of
  `mergeWithinLayers`.
- `clang-tidy` with `mlir/.clang-tidy` reports nothing in the changed harness
  files, and the pre-commit hooks pass on them.

## Limitations and follow-ups

- **`pbc-mcr-merge` grows faster than the authors' code.** It is 5.2 times
  faster than `full_optimization` for `n = 9`, but only 1.3 times for `n = 12`.
  It can become slower on larger inputs, which were not measured.
- **One circuit above the optimum.** `fresh_with_swap/6/32` keeps 27 rotations
  with `pbc-merge-sweep`, while the padded sweep alone reaches 1.
- **Planted optimum.** All benchmark programs have an optimum of 1 by
  construction, so the gain of `pbc-merge-sweep` need not carry over to other
  programs.

These changes could lower the time further. Each needs its own measurement; the
shares come from a profile at `n = 10` of a prototype with decisions 1, 2, and 5
only:

- `findMCRMergeStep` took about 19 % of the merge time, most of it because
  `matchMCRMergeStep` listed all rotations for each candidate window.
  [pbc-mcr-lazy-partner-scan.md](pbc-mcr-lazy-partner-scan.md) removes this
  list. Each search still starts again at the first layer.
- `regroupLayers` took about 19 % of the sweep time, much of it the pairwise
  scan of the fixed point.
  [pbc-fixed-point-search.md](pbc-fixed-point-search.md) replaces this scan.
- `beginLayerOptimization` and the regroup after it compute the same layering
  several times, about 5 % of the time.
- A merge step cannot use the local update of decision 3 as it is, because its
  merges remove rotations and can absorb Clifford rotations.
