# Speedups of the PBC passes: decisions and results

Status: complete. Validated locally; no hosted CI builds the harness. Builds on
[pbc-mcr-performance.md](pbc-mcr-performance.md) and measures with the workflow
of [pbc-performance-workflow.md](pbc-performance-workflow.md).
[pbc-inlined-passes.md](pbc-inlined-passes.md) continues from the result of this
record.

## Goal and scope

Lower the time of `pbc-mcr-sweep`, `pbc-mcr-merge`, and `pbc-reduce-layers`
without a change of circuits, statistics, or printed IR. The base is revision
`26fd2e9c2`.

## Outcome

All six steps met their criteria and are in place. Median pass time in seconds
of five circuits with three repetitions, base and result measured alternately:

| `n` | mean input | Variant           | Before | After | Factor |
| --: | ---------: | :---------------- | -----: | ----: | -----: |
|   9 |        970 | `pbc-sweep`       |  0.212 | 0.055 |    3.9 |
|   9 |        970 | `pbc-merge`       |  0.204 | 0.028 |    7.4 |
|   9 |        970 | `pbc-merge-sweep` |  0.203 | 0.028 |    7.3 |
|   9 |        970 | `pbc-reduce`      |  0.032 | 0.005 |    6.1 |
|  12 |      3 454 | `pbc-sweep`       |  2.733 | 0.604 |    4.5 |
|  12 |      3 454 | `pbc-merge`       |  4.327 | 0.244 |   17.8 |
|  12 |      3 454 | `pbc-merge-sweep` |  4.335 | 0.244 |   17.8 |
|  12 |      3 454 | `pbc-reduce`      |  0.381 | 0.028 |   13.6 |

The variants with padding gain as much as those without. At `n = 6`, the factors
are 2.7 to 4.5. The exponent `b` of the fit `instructions ≈ a·N^b` for `n = 10`
to 12 falls from 2.35 to 2.01 for `pbc-sweep`, from 2.36 to 1.77 for
`pbc-merge`, and from 2.10 to 1.29 for `pbc-reduce`.

## Candidates

Inclusive shares in a callgrind profile of the base,
`fresh_large_with_swap/10/0` with 2 397 rotations. The shares of the first two
candidates overlap.

| # | Candidate                                                                                      | sweep | merge | reduce |
| - | :--------------------------------------------------------------------------------------------- | ----: | ----: | -----: |
| 1 | The fixed-point layering compares each rotation with all earlier ones on its wires             |  47 % |  10 % |   79 % |
| 2 | `regroupLayers`, `reorderRotations`, and `beginLayerOptimization` repeat fixed-point work      |  32 % |   6 % |   55 % |
| 3 | `matchMCRMergeStep` lists all rotations for each candidate window                              |     – |  25 % |      – |
| 4 | `mergeWithMCR` computes the explicit layering and hashes all products after each step          |   4 % |  53 % |    1 % |
| 5 | Clifford absorption creates each operation again that a rotation passes                        |  24 % |   0 % |      – |

## Decisions

All five are implemented, in this order. Each step is accepted only with
identical results and if it meets the criterion of its plan.

| Order | Plan                                                                    | Reason for the place in the order                                                                    |
| ----: | :---------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------- |
|     1 | [pbc-fixed-point-search.md](pbc-fixed-point-search.md)                  | Local to one function, helps all passes, and shows what remains of candidate 2                       |
|     2 | [pbc-regroup-reuse.md](pbc-regroup-reuse.md)                            | A few lines; the pairwise check is what remains of candidate 2 after step 1                          |
|     3 | [pbc-mcr-lazy-partner-scan.md](pbc-mcr-lazy-partner-scan.md)            | Small; without it, listing the rotations would dominate the merge after step 4                       |
|     4 | [pbc-merge-layering-cost.md](pbc-merge-layering-cost.md), part 1        | Largest gain for the merge, but the most complex change of the layering contract                     |
|     5 | [pbc-merge-layering-cost.md](pbc-merge-layering-cost.md), part 2        | Helps every layering; the only part of candidate 4 that helps the sweep and the reduction            |
|     6 | [pbc-absorption-cost.md](pbc-absorption-cost.md)                        | Largest rewrite; absorption is 70 % of the sweep only after steps 1 to 5, so its gain is clear then  |

Rejected parts of the candidates:

- **Reusing the first layering of a pass, and an unchecked reorder** (candidate
  2). After step 1 they save about 5 ms of a `pbc-reduce-layers` run at `n = 12`
  and nothing measurable elsewhere. They would add a second way to compute the
  same counts or remove a check.
- **A step search that does not start again at the first layer** (candidate 3).
  No proof shows that it finds the same step.
- **Reusing only the layers before the first changed one** (candidate 4). It
  saves at most 30 %, because the changes are spread evenly.
- **Cheaper single absorption steps only** (candidate 5). They give 1.33 times
  on the sweep at `n = 12` instead of 2.4 times.

## Results of the steps

The factor of each step is relative to the step before it, for `n = 12` with
three repetitions. Bold marks the variant of the criterion.

| Order | Change                                | Criterion                      |    sweep |    merge |   reduce |
| ----: | :------------------------------------ | :----------------------------- | -------: | -------: | -------: |
|     1 | Search the layers from the last one   | sweep instructions −30 %       | **1.51** |     1.08 |     4.90 |
|     2 | No pair check for orders by layer     | reduce time 1.5                |     1.08 |     1.01 | **1.74** |
|     3 | Lazy scan for merge partners          | merge time 1.10                |     1.00 | **1.15** |     1.00 |
|     4 | Layering update after a merge step    | merge time 8                   |     0.98 | **12.9** |     1.00 |
|     5 | Wire numbers by operation             | sweep time 1.15                | **1.22** |     1.04 |     1.52 |
|     6 | Clifford absorption outside the IR    | sweep time 1.8                 | **2.30** |     1.01 |     1.00 |

Step 1 lowers the instruction count of the sweep by 38.3 %.

One difference is accepted: operations that a Clifford rotation passes keep
their discardable attributes after step 6, while they lost them before. No pass
or importer of the harness sets such attributes, so only handwritten IR shows
it.

## Validation

After each step, on the final code of the step:

- **Outputs.** Circuit JSON, statistics, layer counts, and printed IR equal
  those of the base in 11 810 runs: ten pipelines on 781 published and fresh
  circuits (`n` from 2 to 12) and 400 random programs with up to 130 qubits.
- **Tests.** The C++ tests (268 at the base, 271 now) and the 87 Python tests
  pass.

Further checks of single steps:

- Step 3: the previous and the new scan agree in 152 million calls (prototype).
- Step 4: 565 094 updated layerings equal a new one. The code after that check
  differs only in one condition that skips an empty erase.
- Step 5: the previous and the new numbering agree for 902 214 layerings.
- Step 6: 60 000 random programs give byte-identical IR, locations, and
  diagnostics, with 15 004 absorption failures among them; the review repeated
  this with 160 000 programs.
- `clang-tidy` with `mlir/.clang-tidy` reports nothing in the changed harness
  files, and the pre-commit hooks pass.

Not run: the MCR benchmark against the authors' code, and the exact check of the
outputs. The outputs equal those of the base, which passed the exact check for
`n ≤ 8`.

## Limits of the measurements

- **Rebuilding shifts the sweep.** Two builds of the same code differ by up to 7
  % in the instruction count of `pbc-sweep` and by 2 to 5 % in its time. The
  factors 1.00 and 0.98 of steps 3 and 4 are therefore no evidence of a change.
  `pbc-merge` and `pbc-reduce` vary by about 1 %.
- **Instructions overstate or understate time.** Step 2 removes 22 % of the
  instructions of the sweep but only 7 % of its time. The decisions use times,
  except for step 1.
- **One kind of input.** The timed circuits come from the authors'
  unoptimization and have dense products. Sparse programs with many commuting
  rotations gain less. On four programs that were built to be bad for step 1,
  this step alone made `pbc-group-layers` 3 to 7 % slower; they were not timed
  again after the later steps.

## Remaining opportunities

Shares of the instructions of a pass, for one circuit with `n = 12`.
[pbc-inlined-passes.md](pbc-inlined-passes.md) has since done the second and the
fourth item:

- **The step search of `pbc-mcr-merge` (47 %)** starts again at the first layer
  after each step. Skipping layers needs a proof that it finds the same step.
  Hashing products for the index of the fourth rotation takes at least 9 %.
- **The layerings of `pbc-mcr-sweep` (39 %),** almost half of them after a
  split. Absorption now keeps most operations, so a split could update only the
  conjugated rotations. This is the largest step left for the sweep, and as
  risky as step 4.
- **Vectors of `PauliString` (8 % of the merge)** move all later products when a
  step removes rotations.
- **`placeMCRRun`** (removed since then) builds a map of all rotations for each
  step, but needs only the two layers next to the window.
- **Letter attributes (9 % of the sweep)** are looked up again for each changed
  product. A prototype saved 3 to 4 %, which is within the noise.
