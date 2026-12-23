# Scan for MCR merge partners without listing all rotations

Status: complete. Validated locally. Builds on
[pbc-mcr-merge.md](pbc-mcr-merge.md) (decisions 4 and 9) and
[pbc-mcr-padding.md](pbc-mcr-padding.md) (decisions 5 and 6).

## Goal and scope

Make `matchMCRMergeStep` in `PBC_Harness/Transforms/MCRMerge.cpp` cost only what
its scans read. For every window that a caller can pass, it returns the same
result as before, with the merges in the same order. The search order, the
steps, and all public signatures stay the same.

## Problem

Before this change, `matchMCRMergeStep` listed all `N` rotations in the order of
the step (`buildMCRStepOrder`) for each window that satisfies the relation, and
again as scan items with their exponents. Then `findMCRPartner` scanned from
each rotation of the result and stopped at the first rotation that anticommutes.
The products are dense, so this is usually one of the next few rotations.

In a callgrind profile at `n = 10` with 2 400 rotations, the function took 24.5
% of `pbc-mcr-merge`: 16 160 calls read 22.9 million exponents, about 1 400 for
each call, and only 598 calls found a step. The rest of the search took 5 %,
half of it `indexMCRCandidates`. `pbc-mcr-sweep` does not call the function.

## Design

1. **`findMCRPartner` walks the layers.** It gets the window rotations and the
   axes of the result of the rewrite, and reads the other rotations from the
   layering. `MCRScanItem`, `MCRStepOrder`, and `buildMCRStepOrder` are gone.

   The scan keeps the previous order:
   - `result` comes between the rotations before and after the window. Its
     rotations stop a scan, but none is a partner. This includes the Clifford
     rotation of a split.
   - The layers up to that of the first window rotation precede the window, and
     the later ones follow it. No window has a rotation in an earlier layer than
     its first one (`hasMCRWindowLayers`).
   - `is_contained` skips the window rotations, which leave their layers.
   - A backward scan reads the layers and their members in reverse, so it finds
     the nearest of several rotations with the axis.

2. **`matchMCRMergeStep` lists only the result:** for a split, first the axis of
   window position 0 for the Clifford rotation, then the axis of each position
   of `getMCRResultOrder`, which is the pad axis for a position beyond the
   window rotations. The loop over the result, its assertion, and `minMerges`
   are unchanged.

3. **`findMCRWindowAtLevel` builds the index of `D` for the first candidate
   `C`.** This separate, small change in the StandardMCR part saves the index of
   the levels without a candidate `C`. The EndpointMCR part is unchanged.

**Complexity.** The bound for one window stays `O(n·W/64)`, which a scan reaches
when all rotations commute with the axis. A scan never tests more rotations than
before.

### Rejected alternatives

- **One list of all rotations for each search,** shared by its windows. The
  window rotations leave their places, so each scan would still need the special
  cases above, and each step would still list all rotations once.
- **An iterator over the order of the step.** It hides the two directions, but
  needs more code than the two index expressions, for one user.
- **A search that does not start again at the first layer after each step.** The
  search outside `matchMCRMergeStep` takes 5 %, and a merge or an absorbed
  Clifford rotation can enable a window in an earlier layer. No proof shows that
  such a search finds the same step.

## Expected gain

Prototype with all three changes against the base revision, median of five
circuits, three repetitions:

| `n` | Variant           | Before (s) | After (s) | Ratio | Instructions |
| --: | :---------------- | ---------: | --------: | ----: | -----------: |
|   9 | `pbc-merge`       |      0.200 |     0.186 |  1.07 |        −10 % |
|   9 | `pbc-merge-sweep` |      0.193 |     0.179 |  1.08 |            – |
|  12 | `pbc-merge`       |      4.081 |     3.540 |  1.15 |        −22 % |
|  12 | `pbc-merge-sweep` |      4.083 |     3.510 |  1.16 |            – |

Times are those of the passes; instructions also cover building the program and
the export. At `n = 9`, they are for the published circuits, the times for the
fresh ones. The times of `pbc-sweep` and `pbc-reduce` change by at most 1 %. The
instruction count of `pbc-sweep` rises by 2 % in one build of this code and not
at all in another with the same change 3, which is the only one that this pass
runs. A new build alone changes this count by up to 7 %, because MLIR hashes
addresses ([pbc-regroup-reuse.md](pbc-regroup-reuse.md#expected-gain)).

- **Relative to the first two ideas.** Against the state with
  [pbc-fixed-point-search.md](pbc-fixed-point-search.md) and
  [pbc-regroup-reuse.md](pbc-regroup-reuse.md), the ratio of `pbc-merge` is 1.06
  for `n = 9` and 1.15 for `n = 12` (3.764 to 3.260 s, −25 % instructions).
- **Share of change 3.** It saves 1.6 % of the instructions and about 2 % of the
  time of `pbc-merge` at `n = 12`, close to the noise.
- **Long scans.** Programs of 240 and 600 rotations on disjoint pairs of wires,
  where most rotations commute, take 8 to 17 ms before and after the change.

## Relation to the other ideas

- **Fixed-point search and order check:** no overlap; they change other files.
- **The explicit layering in `mergeWithMCR`:** independent in code, but that
  idea may change how the layering is computed after a step. This plan reads
  only `rotations`, `products`, `layerOf`, and `layers`, and needs `layers` in
  program order. After this change, that layering is the largest part of the
  pass.
- **Clifford absorption:** no overlap.

## Risks

- **A wrong scan order gives a wrong circuit, not a crash,** because a partner
  behind a rotation that anticommutes does not merge correctly. The new test
  below and the comparison of all outputs cover this.

## Tests

The earlier tests do not notice three defects of a scan. They pass if the scan
skips the other members of the first window layer, takes the farther of two
candidates in one layer, or accepts a partner with `k ≠ 3`.
`MCRMergeTest.ScanFindsNearestPartner` in
`PBC_Harness/test/test_pbc_mcr_merge.cpp` covers them. It calls
`matchMCRMergeStep` with StandardMCR on the fixed-point layering of measured
programs on three qubits, with `A = XXI`, `B = YYI`, `C = XYI`, `D = YXI`, and
compares the only partner:

| Program                        | Window         | Partner |
| :----------------------------- | :------------- | :------ |
| `C, A, B, C, D`                | `{1, 2, 3, 4}` | 0       |
| `C, C, A, B, C, D`             | `{2, 3, 4, 5}` | 1       |
| `C` with `k = 4`, `A, B, C, D` | `{1, 2, 3, 4}` | none    |
| `C, A, B, XXZ, C, D`           | `{1, 2, 4, 5}` | none    |
| `A, B, C, D, XYZ, A`           | `{0, 1, 2, 3}` | none    |

The test passes with the code before the change, and fails for each of the three
defects. The earlier tests fail for these other mutations: the scan does not
skip the window rotations, ignores the Clifford rotation of a split, ignores the
other rotations of the result, starts a forward scan one layer too early or too
late, or reads the layers in the wrong order.

## Validation

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-harness-python
ctest --preset release -L pbc-harness
.venv/bin/python -m pytest -q PBC_Harness/test
.venv/bin/python -m PBC_Harness.Benchmark.mcr_profile count \
  --dataset PBC_Harness/benchmark_runs/datasets/fresh_large_with_swap \
  --baseline <last accepted state>
```

Compare circuit JSON, statistics, layer counts, and printed IR with the last
accepted state on the published, fresh, and random programs.

Results of the prototype:

- Identical outputs on all 11 810 such runs.
- In a build that calls the old and the new function side by side, identical
  results for all 152 million calls in these runs. For each window of the
  search, the build also tried all orders of its rotations with all three
  rewrites; 2.9 million calls returned a step.

Results of the implementation:

- 269 C++ and 87 Python tests pass.
- Identical outputs on all 11 810 runs.

## Acceptance criterion

With identical results on all compared runs, the median time of `pbc-merge` on
the five `fresh_large_with_swap` circuits with `n = 12`, measured alternately
with the last accepted state, falls by a factor of at least 1.10 (prototype:
1.15, and 1.12 to 1.19 for the single circuits).

Result: met. The median time of `pbc-merge` falls from 3.95 to 3.45 s, a factor
of 1.15, and 1.10 to 1.17 for the single circuits. The time of `pbc-sweep` does
not change at `n = 12`.
