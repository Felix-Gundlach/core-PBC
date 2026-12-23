# Speedups of the PBC passes: decisions and results

Status: in progress. Builds on [pbc-mcr-performance.md](pbc-mcr-performance.md)
and measures with the workflow of
[pbc-performance-workflow.md](pbc-performance-workflow.md).

## Goal and scope

Lower the time of `pbc-mcr-sweep`, `pbc-mcr-merge`, and `pbc-reduce-layers`
without a change of circuits, statistics, or printed IR. The base is revision
`26fd2e9c2`.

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

One difference is accepted: operations that a Clifford rotation passes keep
their discardable attributes after step 6, while today they lose them. No pass
or importer of the harness sets such attributes.
