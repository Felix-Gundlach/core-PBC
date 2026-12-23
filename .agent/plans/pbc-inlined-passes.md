# Work on inlined rotations inside the PBC layer passes

Status: complete. Validated locally; no hosted CI builds the harness. The items
under [Open items](#open-items) are open. This record reverses decision 1 of
[pbc-layered-optimization.md](pbc-layered-optimization.md) for the inside of the
passes and replaces the local updates of
[pbc-merge-layering-cost.md](pbc-merge-layering-cost.md), part 1. It builds on
[pbc-rotation-layers.md](pbc-rotation-layers.md),
[pbc-absorption-cost.md](pbc-absorption-cost.md), and
[pbc-speedups.md](pbc-speedups.md).

## Goal and outcome

`pbc-reduce-layers`, `pbc-mcr-merge`, and `pbc-mcr-sweep` used the `pbc.layer`
operations of a function as their working representation. Every rewrite then had
to split, create, rebuild, and prune layers, and to read a new layering from the
changed operations. Now:

- **Between passes** nothing changed: the IR holds the fixed-point layers as
  `pbc.layer` operations, and `pbc-group-layers` after one of the three passes
  changes nothing.
- **Inside a pass** the rotations lie directly in the function body, and a
  `RotationLayering` outside the IR holds the layers. The pass reads the layers
  at its start, inlines them before its first change, and writes the fixed-point
  layers at its end. Every rewrite in between updates the layering.

Input layers that are valid but not the fixed point still decide which rewrites
a pass finds, because the pass reads them before it inlines them. Circuits,
statistics, and diagnostics are those of the revision before the change, up to
the [accepted differences](#accepted-differences).

On circuits with `n = 12` qubits and about 3 450 rotations, `pbc-mcr-sweep` is
3.7 times as fast as before, `pbc-mcr-merge` 1.6 times, and `pbc-reduce-layers`
1.6 times ([Measurements](#measurements)).

`pbc.layer`, `pbc-group-layers`, `pbc-inline-layers`, and
`pbc-absorb-clifford-rotations` behave as before.

| Path                                               | Contents                                                                                    |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `PBC_Harness/Analysis/Layering.{h,cpp}`            | The two states of `RotationLayering`, `computeFixedPointLayers`                             |
| `PBC_Harness/Transforms/LayerEditing.{h,cpp}`      | `inlineLayers`, `writeLayers`, `dropEmptyLayers`, `regroupLayers`, `absorbPendingCliffords` |
| `PBC_Harness/Transforms/LayerOptimization.{h,cpp}` | The start and the end of the three passes                                                   |
| `PBC_Harness/Transforms/ReduceLayers.{h,cpp}`      | `mergeWithinLayers`, `mergeToFixedPoint`                                                    |
| `PBC_Harness/Transforms/MCRWindows.{h,cpp}`        | `MCRPlacement`, `applyMCRWindow`                                                            |
| `PBC_Harness/Transforms/MCRMerge.{h,cpp}`          | The placement of a merge step                                                               |
| `PBC_Harness/Transforms/MCRSweep.{h,cpp}`          | The placement of an exchange, the sweep, and the padding attempts                           |
| `PBC_Harness/Transforms/Passes.td`                 | The pass descriptions, the reference for behavior, input, and failures                      |

## Where the time went

Shares of the instructions of each pass before the change, from callgrind on one
circuit with `n = 12` and 3 453 rotations. The shares are inclusive and overlap,
so they do not add up. A dash means that the share was not recorded.

| Part                                            |  sweep |  merge | reduce |
| :---------------------------------------------- | -----: | -----: | -----: |
| `computeRotationLayering`, all calls            | 39.0 % |  5.7 % | 44.1 % |
| `regroupLayers`                                 | 30.8 % |  8.2 % |      – |
| Creating layers                                 | 14.1 % |  7.4 % | 16.9 % |
| `reorderRotations`                              |  8.7 % |      – | 14.3 % |
| Inlining layers                                 |  5.6 % |  3.0 % |      – |
| Splitting layers                                |  4.2 % |  4.2 % |      – |
| Pruning layers                                  |  2.0 % |  0.7 % |      – |
| `beginLayerOptimization`                        |  3.8 % |  4.8 % | 53.7 % |
| `verifyLayeredNormalForm` at the end (`assert`) |      – |      – | 14.1 % |

The layer operations themselves cost less than the layerings that the passes
computed again because the layers had changed. Removing only the operations
would therefore have left most of the gain unused.

## Decisions

1. **`RotationLayering` in its explicit form is the working representation.**
   `rotations` lists the rotations in program order and `products` their axes.
   `layerOf` never decreases, and each layer is a run of consecutive indices, so
   program order and layer order are the same. `layerOps` tells where the layers
   are. If it is not empty, the IR holds them, one operation for each layer. If
   it is empty, the layering is _inlined_: the rotations lie in the function
   body in the order of `rotations`, without another operation between them.

   The search functions `findMergeGroups`, `findMCRMergeStep`, and
   `findMCRExchange` read the same fields as before and did not change. A second
   type would have needed a second interface for them.

2. **A pass inlines at its first change, not at its start.** A run of
   `pbc-reduce-layers` or `pbc-mcr-merge` on fixed-point layers that finds
   nothing must leave the function unchanged, including wires of a layer on
   which no member acts, locations, and attributes. Inlining the layers and
   writing them again would lose these. `inlineLayers(layering, rewriter)` does
   nothing for an inlined layering, so each function that changes the IR calls
   it first. `pbc-mcr-sweep` always inlines, because a sweep always removed such
   wires.

3. **The layering updates its products by Pauli algebra.** Absorbing a π/4
   rotation with axis `P` turns the axis `Q` of each later rotation that
   anticommutes with `P` into `PQ`; a π/2 rotation changes only signs, which the
   products do not hold. `absorbPendingCliffords` applies this rule, so an
   absorption needs no new layering. It handles the last Clifford rotation
   first, as the absorption does. The handles are read from the body again,
   because absorption replaces a rotation that gains a qubit. This is the
   largest single step for the sweep: alone it made `pbc-mcr-sweep` 1.55 times
   as fast at `n = 12`, and changed the other two passes by at most 1 %.

4. **Wire numbers stay those of the first read.** A wire that loses its last
   rotation keeps its number, so `numWires` can be larger than in a new
   layering. The passes only test products for equality and commutation, and
   neither depends on the numbering.

5. **The fixed point comes from the products.** `computeFixedPointLayers` is the
   second half of `computeRotationLayering` and does not read the IR. A pass
   calls it at its start and in each `regroupLayers`. A regroup cannot be a
   local update, because one merge can move rotations in all later layers.

   Two details of the code look unnecessary, but each was measured:

   - **`computeFixedPointLayers` works on a local object** and moves it back at
     the end. A loop through the reference executes 5 % more instructions (13.01
     M against 12.43 M for 3 000 rotations) and makes `pbc-group-layers` 1.6 %
     slower. The likely reason is that the compiler reads the fields again in
     the inner loops. Local references (0.8 % slower) and a loop that is always
     inlined into both callers (fewest instructions, also 0.8 % slower) were no
     better.
   - **`regroupLayers` copies the products when it sorts them.** Products on
     many wires own heap memory. A moved product keeps its old address, so the
     search for the next step reads memory in random order. With 5 000 rotations
     on 2 000 qubits, moving them took 13.5 s instead of 10.4 s, at equal
     instruction counts.

6. **Placement is data that is decided before the rewrite.** A callback used to
   find the layers next to the rewritten window in the IR. Inlined rotations do
   not show these layers, and they are not needed: a rewrite permutes axes and
   adds at most the axis of a pad, all known beforehand. `MCRPlacement` gives
   the number of rotations that join the previous layer, the sizes of the new
   layers, and the number that joins the next layer. The rules that decide it
   are unchanged ([pbc-layered-optimization.md](pbc-layered-optimization.md),
   decision 6, and [pbc-mcr-sweep.md](pbc-mcr-sweep.md), decision 6).

7. **Empty layers of the input stay until the first rewrite with a merge.** The
   placement of a merge step can see such a layer as the layer before the
   window, so dropping it earlier would change results. `mergeWithinLayers` and
   `applyMCRWindow` drop all empty layers after they applied a merge.
   `runMCRSweep` drops them at its start, and an exchange without a merge cannot
   create one. `padMCRSweepLayers` skips them.

8. **Functions inside a pass return a failure only where they can fail.**
   Rotations without another operation between them can always be reordered, so
   `regroupLayers(layering, rewriter)` returns `bool` and `padMCRSweepLayers`
   the number of pads. `writeLayers` fails if a layer is empty, not contiguous,
   or has a Clifford member. Each of these means that the layering is stale.
   Before it returns the failure, it inlines again what it wrote, so that no
   function is left in a mixture of the two states.

9. **`pbc-absorb-clifford-rotations` stays as it is.** It computes no layering,
   so it has none to maintain. It accepts input that is not in normal form,
   keeps the given layers, and does not promise the fixed point, so inlining
   would change its output. `rebuildLayer` stays for this pass. The three passes
   call the same absorption on flat functions, which it supported before.

10. **`pbc-group-layers` keeps its own `regroupLayers(func, rewriter)`.**
    Sharing more code with the version for a layering made that pass up to 6 %
    slower, because it then sorted products that it never reads.

The change removed `pruneLayers`, `ensureLayeredNormalForm`, `updateMCRLayers`,
and the placement callbacks with their `MCRRunRotation` list. Older records name
them. No pass uses `splitLayer` any more; it stays as a public function for
schedulers that split a layer, and for tests.

## State after a failure

A pass fails midway when a Clifford rotation cannot be absorbed, for example
because the function returns its qubit.

| Failure                                    | State of the function                         | Before this change                    |
| :----------------------------------------- | :-------------------------------------------- | :------------------------------------ |
| Input check, all three passes              | unchanged                                     | the same                              |
| Midway in `pbc-reduce-layers`              | unchanged, because the pass works on a copy   | the same                              |
| Midway in `pbc-mcr-merge`, `pbc-mcr-sweep` | flat, without a `pbc.layer`                   | partly rewritten, with its layers     |
| Inside a padding attempt                   | as before this attempt, in fixed-point layers | the same                              |

After a midway failure in `pbc-mcr-merge` or `pbc-mcr-sweep`, the function
verifies, is linear, and keeps its outcome distribution. It is not in normal
form: it is partly optimized, and the blocked Clifford rotation remains in it.
The layering is not valid any more, and the pass discards it.

The function stays flat because a Clifford rotation cannot be a member of a
layer, and no other operation may lie between two layers. Layers around it would
not be in layered normal form either; they would only look like a valid result.
There is no copy to restore, as before, because a copy would cost every
successful run.

A padding attempt works on a copy of the function and of the layering. If it
fails, `pbc-mcr-sweep` writes the layers of the original function before it
returns the failure.

The other functions of the module still run and end in fixed-point layers.

## Accepted differences

Compared with the revision before the change:

- **Qubit order of a layer.** The operands of a written `pbc.layer` follow the
  first use by its final members. The names of the printed values change with
  this order. The order of the members and of their operands is the same.
- **Location of a changed layer.** It is the fused location of the final
  members.
- **Attributes that someone added to a `pbc.layer` by hand** are lost when a
  pass writes the layers again. No pass or importer of the harness sets any.
- **Value numbers in diagnostics.** MLIR's automatic note "see current
  operation" prints value numbers, which differ because the function is flat.
  Messages, locations, and the order of the diagnostics are the same.
- **The function after a midway failure** ([above](#state-after-a-failure)).

## Validation

The baseline is revision `3e81fd415`, the last commit of `pbc-speedups`. The
final code is `7f2cfe16f`.

- **Tests.** 277 C++ and 87 Python tests pass. No earlier test was removed.
  After each public step, a test writes the layers and compares the maintained
  layering with one that is read from the IR: handles, layers, layer operations,
  and, for each pair of rotations, equality and commutation of the products
  (`expectExplicitLayering`). The next step starts from the maintained layering.
- **Programs of the benchmark.** In 11 810 runs, ten pipelines on 1 181
  programs, circuits, statistics, and counts equal the baseline. The IR is equal
  up to the qubit order of layers and value names; the raw text differs in 904
  runs.
- **Handwritten layers.** 66 000 runs on 6 000 random programs, most of them
  with layers that are not the fixed point, with empty layers, or with idle
  wires, show no difference either. `pbc-group-layers` changes nothing after a
  successful pass. 417 of these runs fail in both versions with equal
  diagnostics up to value numbers. In 269 of them, the IR after the failure
  differs, as described above.
- **Failures inside a padding attempt.** 143 runs fail there. All verify, keep
  their layers, and equal the baseline. 140 equal the result without padding; in
  the other three, an earlier attempt had been kept.
- **Stale layerings.** A temporary build compared the layering with the IR after
  every update in the 11 810 runs and in 11 000 runs on handwritten layers, and
  found no difference. It ran on `3bac4062d`; the commit after it changed only
  an assertion, comments, and tests.
- **Deliberate defects.** The tests fail for each of these: no conjugation of
  the products, the wrong order of the products after a regroup, a π/2 rotation
  that conjugates like a π/4 rotation, no new reading of the handles, a wrong
  index of a Clifford rotation after a merge or a window, Clifford rotations
  matched to the wrong index, no removal of empty layers, handles of the
  original in a padding attempt, and the wrong member order around a pad.

`uvx nox -s cpp-lint` was not run, because its compile database has no harness
sources; `clang-tidy` with `mlir/.clang-tidy` reports nothing in the changed
handwritten files. The documentation build was not run.

## Measurements

Release build with assertions, one desktop machine with six cores (AMD Ryzen 5
4500U) under WSL2, nothing else running. The baseline and the final build ran
alternately.

**Benchmark circuits.** Median pass time in seconds of five circuits with five
repetitions, before / after:

| `n` | `pbc-mcr-sweep`       | `pbc-mcr-merge`       | `pbc-reduce-layers`   |
| --: | :-------------------- | :-------------------- | :-------------------- |
|   6 | 0.0129 / 0.0035, 3.7× | 0.0079 / 0.0037, 2.1× | 0.0018 / 0.0013, 1.4× |
|   9 | 0.0561 / 0.0165, 3.4× | 0.0297 / 0.0158, 1.9× | 0.0053 / 0.0038, 1.4× |
|  10 | 0.2329 / 0.0605, 3.9× | 0.1308 / 0.0770, 1.7× | 0.0168 / 0.0113, 1.5× |
|  12 | 0.5947 / 0.1611, 3.7× | 0.2481 / 0.1524, 1.6× | 0.0292 / 0.0188, 1.6× |

With padding, three repetitions at `n` = 6, 9, and 12 give 3.9, 3.5, and 3.8 for
the sweep and 2.1, 2.0, and 1.6 for merging. Two runs of one build give ratios
between 0.98 and 1.02.

**`pbc-group-layers` alone** is as fast as before. Over ten programs in new
processes, the geometric mean of baseline time / time is 0.997, and 1.003 for a
second copy of the baseline. Single programs lie between 0.972 and 1.009, and
between 0.981 and 1.014 for the copy. The lowest value of both belongs to the
same program.

**Other programs.** Eleven programs unlike the benchmark, with sparse, dense,
commuting, and often equal rotations, show the limits:

- On ten of them, the three passes are 1.01 to 3.9 times as fast as before. The
  gain is smallest for `pbc-mcr-merge` on 4 000 rotations of weight 2 on 500
  qubits.
- On the widest one, 5 000 rotations of weight 2 on 2 000 qubits,
  `pbc-reduce-layers` is 1.4 times as fast, and merging and sweeping take as
  long as before, because the search for steps takes nearly all of the time. The
  mean time of six runs in new processes changes by −0.4 % for the sweep, +0.6 %
  for merging, and +0.4 % for the sweep with three padding attempts, and the
  median by −0.5 %, +1.7 %, and +0.6 %. For a second copy of the baseline, the
  mean changes by −0.5 %, −0.3 %, and −0.3 %. Single runs of one build vary by 2
  to 5 %. Twenty further runs of merging change the mean by +0.24 % with a
  standard error of 0.27 % (second copy: +0.12 %, 0.19 %) and the median by +0.1
  %, so this shows neither a loss nor a gain.

The times of `n ≤ 12` say nothing about larger circuits, and the comparison with
the authors' code in [pbc-mcr-benchmark.md](pbc-mcr-benchmark.md) was not
repeated. The raw results and the scripts are in
`PBC_Harness/benchmark_runs/inlined-2026-12/`, which Git ignores.

## What to watch for

- **A stale layering gives a wrong choice, not a crash.** The program can even
  stay equivalent, so only the comparison with the IR finds it. A new function
  that adds, removes, moves, or conjugates rotations must update the layering
  itself, and its test must compare it after each public step. Do not put the
  comparison into an `assert`: the benchmark build has assertions, and it would
  distort every timing.
- **Memory order matters on wide programs**, and instruction counts do not show
  it (decision 5). Time a change to `regroupLayers` or to the products on a
  program with many qubits too.
- **Layer numbers in a placement.** Empty layers, windows at both ends of the
  function, and merge partners outside the window layers are the cases to test.

## Rejected alternatives

- **Inline at the start of every pass.** It changes runs that find nothing
  (decision 2).
- **Read the layering again after each absorption.** It is correct and simpler,
  but the sweep keeps much less of the gain (decision 3). A prototype that did
  this, and also computed each fixed point from the IR, made the sweep 2.0 times
  as fast at `n = 12`; the final prototype reached 3.7 times.
- **Keep the layers in the IR and only cache the layering.** The passes would
  still pay for creating, splitting, and pruning layers, and every handle in
  `layerOps` would have to follow each change.
- **Mark the layers with attributes on flat rotations.** Every rewrite would
  have to update the attributes, and stale ones would survive the pass.
- **Layers around the blocked Clifford rotation, or a copy to restore, after a
  failure.** See [State after a failure](#state-after-a-failure).

## Open items

- **The search for steps** is now the largest part of `pbc-mcr-merge`, and takes
  nearly all of the time of merging and sweeping on very wide programs. This
  change does not touch it. [pbc-speedups.md](pbc-speedups.md) lists ideas.
- **The assertion at the end of each pass**, `verifyLayeredNormalForm`, is older
  than this change and stays. It took 14 % of the instructions of
  `pbc-reduce-layers` before the change, so timings with assertions overstate
  the cost of that pass.
- **The conjugation of the products** costs one test for each π/4 rotation and
  each rotation after it. It is cheap at the measured sizes.
- **Flat input to `pbc-mcr-sweep`** computes the fixed point twice at the start:
  once for the input, and once in the regroup before the first sweep, which then
  changes nothing.
- **Tests can hang instead of fail.** If the products have the wrong order after
  a regroup, some tests that run a whole pass do not terminate.
  `MergingAndRegroupingUpdateLayering`, `StepsKeepLayeredNormalForm`, and
  `ScheduleStepsUpdateLayering` report this defect directly, so run them alone
  if the suite hangs. A guard in the library would only serve a state that
  correct code never reaches.
