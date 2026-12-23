# Work on inlined rotations inside the PBC layer passes

Status: proposed. The design was prototyped outside the source tree; numbers
marked _prototype_ come from there. Reverses decision 1 of
[pbc-layered-optimization.md](pbc-layered-optimization.md). Builds on
[pbc-rotation-layers.md](pbc-rotation-layers.md),
[pbc-merge-layering-cost.md](pbc-merge-layering-cost.md),
[pbc-absorption-cost.md](pbc-absorption-cost.md), and
[pbc-speedups.md](pbc-speedups.md). The baseline is the last commit of
`pbc-speedups`, 3e81fd415.

## Goal and scope

`pbc-reduce-layers`, `pbc-mcr-merge`, and `pbc-mcr-sweep` stop creating,
splitting, rebuilding, and pruning `pbc.layer` operations while they work.

- **Between passes** nothing changes: the IR holds the fixed-point layers as
  `pbc.layer` operations.
- **Inside a pass** the rotations lie directly in the function body. The pass
  reads the layers at its start, inlines them at its first change, and writes
  the fixed-point layers at its end. In between, a `RotationLayering` holds the
  layers, and every rewrite updates it.

Out of scope: the operation `pbc.layer`, `pbc-group-layers`,
`pbc-inline-layers`, and `pbc-absorb-clifford-rotations`
([decision 9](#decisions)).

Requirements:

1. Circuits and every statistic equal the baseline. The printed IR may differ
   only in the qubit order of `pbc.layer` and the value names that follow from
   it. The order of the members and of their operands stays.
2. Valid input layers that are not the fixed point still work and are read
   before inlining, because they decide which rewrites a pass finds.
3. After a successful pass, `pbc-group-layers` changes nothing.
4. The state after a failure is documented ([Failures](#failures)).
5. Tests compare the maintained layering with the IR. No `assert` recomputes it,
   because the benchmark build has assertions enabled.
6. No pass becomes measurably slower.

The prototype meets all six; [Validation](#validation) has the evidence.
Requirement 6 includes `pbc-group-layers`, which shares the layering analysis.

## Problem

Shares of the instructions of each pass (callgrind, one circuit with `n = 12`
and 3 453 rotations, baseline). The shares are inclusive and overlap, so do not
add them up.

| Part                                            |  sweep |  merge | reduce |
| :---------------------------------------------- | -----: | -----: | -----: |
| `computeRotationLayering`, all calls            | 39.0 % |  5.7 % | 44.1 % |
| `regroupLayers`                                 | 30.8 % |  8.2 % |      – |
| Creating layers (`createLayer`)                 | 14.1 % |  7.4 % | 16.9 % |
| `reorderRotations`                              |  8.7 % |      – | 14.3 % |
| `inlineLayer`                                   |  5.6 % |  3.0 % |      – |
| `splitLayer`                                    |  4.2 % |  4.2 % |      – |
| `pruneLayers`                                   |  2.0 % |  0.7 % |      – |
| `beginLayerOptimization`                        |  3.8 % |  4.8 % | 53.7 % |
| `verifyLayeredNormalForm` at the end (`assert`) |      – |      – | 14.1 % |

A dash means that the share was not recorded. The layer operations themselves
cost less than the layerings that the passes compute again because the layers
changed. The search for merge steps, 47.3 % of `pbc-mcr-merge`, does not change.

## Decisions

1. **`RotationLayering` is the working representation; there is no new type.**
   It keeps the form that `LayeringKind::Explicit` returns:

   - `rotations` lists the rotations in program order, `products` their axes;
   - `layerOf` never decreases, and `layers[l]` is a run of consecutive indices,
     so program order and layer order are the same;
   - `rotationsOnWire`, `naiveLayerOf`, and `numNaiveLayers` are empty.

   `layerOps` tells where the layers live. If it is not empty, the IR still
   holds them, one operation for each layer. If it is empty, the layering is
   _inlined_: the rotations lie directly in the function body, without another
   operation between them, in the order of `rotations`. No function may leave a
   mixture. (Without any layer, both states are the same.)

   A second type would duplicate the interface of `findMergeGroups`,
   `findMCRMergeStep`, and `findMCRExchange`, which stay as they are.

2. **A pass inlines at its first change, not at its start.** A run of
   `pbc-reduce-layers` or `pbc-mcr-merge` that changes nothing keeps its input
   layers today, including the wires on which no member acts, the locations, and
   the attributes. Inlining and writing them again would remove idle wires and
   break requirement 1. `inlineLayers(layering, rewriter)` is therefore
   idempotent, and each function that changes the IR calls it first.
   `pbc-mcr-sweep` always inlines, because a sweep always removes idle wires.

   This also lets the tests call the public functions on layered functions.

3. **Products hold axes only, and the layering updates them itself.** Signs and
   exponents are read from the operations, as today. Absorbing a π/4 rotation
   with axis P replaces the axis Q of each later rotation that anticommutes with
   P by PQ. A π/2 rotation changes only signs. So the products follow from the
   layering, without reading the IR again. This is part of the goal: every
   rewrite that conjugates rotations keeps the layering up to date.

4. **Wire numbers are those of the initial read.** They are never assigned
   again. A wire that loses its last rotation keeps its number, so `numWires`
   can be larger than that of a new layering, but never smaller. No consumer
   depends on the numbering, only on equality and commutation of products.

5. **Empty layers of the input stay until the first rewrite with merges.**
   Baseline behavior that the placement of the first merge step can see: "the
   layer before the window" can be an empty one. The rules are:

   - `mergeWithinLayers` and `applyMCRWindow` drop all empty layers of the
     function after they applied at least one merge, and not before;
   - `runMCRSweep` drops them at its start;
   - `padMCRSweepLayers` skips them as positions and does not drop them;
   - an exchange without merges cannot create one and does not look for them.

6. **The fixed point is computed from the products.** A new function
   `computeFixedPointLayers` does the second half of `computeRotationLayering`
   without the IR. It runs once at the start and in each `regroupLayers` of a
   pass. There is no other recomputation. `regroupLayers` cannot be updated
   locally: one merge can move rotations in all later layers.

7. **Placement is decided before the rewrite.** Today a callback finds the
   layers next to the rewritten window in the IR. In flat IR it cannot, and it
   need not: a rewrite permutes axes and adds at most the pad axis, all known
   beforehand. `MCRPlacement` becomes data (see [Contracts](#contracts)).

8. **In-pass functions no longer check or fail where they cannot.**
   `beginLayerOptimization` has checked the input, and rotations without an
   operation between them can always be permuted. `regroupLayers(layering, …)`
   and `padMCRSweepLayers` therefore return plain values.

9. **`pbc-absorb-clifford-rotations` does not change.** It accepts input that is
   not in normal form, keeps the given layers grouped, and does not promise the
   fixed point. It computes no layering, so it has none to maintain, and
   inlining would change its output. Its layer handling in
   `CliffordAbsorption.cpp` and `rebuildLayer` stay. The in-place passes call
   the same absorption on flat functions, which it already supports.

10. **`regroupLayers(func, rewriter)` keeps its body.** `pbc-group-layers` and
    tests use it. Sharing more code with the in-pass version made that pass up
    to 6 % slower in the prototype, because it then sorted products that it
    never reads.

## Contracts

Names are proposals; the contracts are binding. "Updates the layering" means: on
success, `layering` describes the changed function as in decision 1.

### `Analysis/Layering.h`

- `void computeFixedPointLayers(RotationLayering& layering)`. Input:
  `rotations`, `products`, `numWires`. Overwrites all other fields with the
  fixed point and clears `layerOps`. `rotations` keeps its order, so the layers
  are index runs only after the sort of `regroupLayers`.
  `computeRotationLayering(func, FixedPoint)` calls it.

  **It must work on a local object:** move the argument into a local
  `RotationLayering`, compute, and move it back at the end. Moving copies no
  product. If the loop works through the reference, the layering executes 5 %
  more instructions, and `pbc-group-layers` alone is 1.6 % slower. The likely
  reason is that the compiler reads the fields again in the inner loops. A
  comment in the code must say why the local object is there.
- The comment of `RotationLayering` describes the two states of decision 1.

### `Transforms/LayerEditing.h`

- `void inlineLayers(RotationLayering&, RewriterBase&)` inlines each layer in
  `layerOps` and clears the list. Handles and indices stay valid. Does nothing
  if the layering is inlined.
- `LogicalResult writeLayers(RotationLayering&, RewriterBase&)` calls
  `groupLayer` for each layer and fills `layerOps`. Does nothing if `layerOps`
  is not empty. Fails with a diagnostic if a layer is empty, has a Clifford
  member, or is not contiguous; each of these means that the layering is stale.
  It must diagnose an empty layer explicitly and not read its first member.
- `void dropEmptyLayers(RotationLayering&)` removes empty layers and renumbers
  `layerOf`. Requires an inlined layering.
- `bool regroupLayers(RotationLayering&, RewriterBase&)` moves the rotations
  into the fixed point and updates the layering. Returns false, without a change
  to the IR, if `layerOf` and the number of layers already agree with it. An
  empty layer therefore counts as a difference, as today. The result feeds
  `num-regroups` and ends the loops.

  **When it sorts, it must copy the products, not move them.** Products on many
  wires own heap memory. Moved products keep their old addresses, so the step
  search then reads memory in random order. In the prototype this cost 30 % of
  the time of `pbc-mcr-merge` and `pbc-mcr-sweep` for 5 000 rotations on 2 000
  qubits (13.5 s instead of 10.4 s) with equal instruction counts. A comment in
  the code must give this reason.
- `FailureOr<RotationLayering> reorderIntoFixedPointLayers(func, rewriter)` for
  flat input: checks as `ensureLayeredNormalForm` does today, with the same
  diagnostics and before any change, moves the rotations with
  `reorderRotations`, and returns the inlined fixed point.
- `struct PendingClifford { PPROp rotation; PauliString product; size_t index; }`
  is a Clifford rotation in the IR that is not in the layering. `index` is the
  number of layering rotations before it.
- `LogicalResult absorbPendingCliffords(func, layering, cliffords, rewriter)`.
  Requires an inlined layering that is up to date except for the handles in
  `rotations`, and `cliffords` in program order.
  1. Read which Cliffords have `k = 2` before the absorption erases them.
  2. Call `absorbCliffordRotations`. It absorbs later seeds first.
  3. From the last to the first Clifford with `k = 2`, multiply each product
     from `index` on that anticommutes with `product` by it. The order matters:
     a later Clifford is gone when an earlier one moves, so no Clifford changes
     the product of another.
  4. Read `rotations` again from the body (`getOps<PPROp>()`). Absorption
     replaces a rotation that gains a qubit, but keeps the number and the order
     of the rotations. This step also runs for an empty list, because merges
     create operations.

### `Transforms/LayerOptimization.h`

- `FailureOr<RotationLayering> beginLayerOptimization(func, rewriter, counts)`.
  Flat input: `reorderIntoFixedPointLayers`; `numRegroups` is 1, or 0 without
  rotations. Layered input: `verifyLayeredNormalForm`, then the explicit
  layering, with the IR unchanged; `numRegroups` is 0. `numLayersBefore` is that
  of the fixed point, computed on a copy of the products.
- `LogicalResult endLayerOptimization(func, layering, rewriter, counts)` takes
  the counts from the layering and calls `writeLayers`. It keeps its one
  `assert(verifyLayeredNormalForm(func))` for each function, which is no
  recomputation of the layering.

### `Transforms/ReduceLayers.h`

- `mergeWithinLayers(func, layering, rewriter, counts)` keeps its signature. If
  no merge applies, IR and layering stay as they are. Otherwise the non-Clifford
  rotations of a sum take the index and the layer of the first member with its
  product, and the other members leave. A Clifford part follows them as a
  `PendingClifford` whose `index` is the first index after them. Then drop empty
  layers and absorb.
- `mergeToFixedPoint(func, layering, rewriter, counts)` takes the layering and
  updates it.
- `reduceLayers` still works on a copy. `beginLayerOptimization` runs on the
  copy, so all handles belong to it.

### `Transforms/MCRWindows.h`

- `struct MCRPlacement` with `unsigned numJoinPrevious`,
  `SmallVector<unsigned, 5> newLayers`, and `unsigned numJoinNext` divides the
  non-Clifford rotations of the result, in order: a prefix joins the previous
  layer, then come new layers of the given sizes, and a suffix joins the next
  layer. The numbers add up to the size of the result.
- The _previous_ layer is the rest of the first window layer or, if that is
  empty, the layer before it, even if that has no members. The _next_ layer is
  defined in the same way at the last window layer.
- `getMCRRemainder(layering, window, layer)` returns the members of a layer that
  are not in the window.
- `applyMCRWindow(func, layering, step, placement, rewriter)`:
  1. inline the layers;
  2. make the window contiguous with one `permuteRotations` over the window
     layers: rest of the first layer, window, rest of the last layer. An
     Endpoint middle layer is always wholly in the window. A Padded step has its
     window in two layers;
  3. rewrite and merge as today, in the same order;
  4. replace the changed range of the layering, from the first to the last layer
     that holds a window rotation, a partner, or a joined neighbour, and shift
     the later layer numbers and indices;
  5. drop empty layers if the step has merges;
  6. absorb. The Clifford of a split has the index of the first result rotation.
     The Clifford of a merge stands where the earlier of its two rotations was.

### `Transforms/MCRMerge.h` and `Transforms/MCRSweep.h`

- `applyMCRMergeStep` and `applyMCRExchange` keep their signatures and results.
  - Merge step: the rules of `placeMCRRun` stay. After a split nothing joins the
    previous layer, because the Clifford lies between.
  - Exchange: new layers `{2, 2}` (Standard) or `{1, 2, 1}` (Endpoint). The last
    group joins the remainder instead if there is one that it commutes with.
- `runMCRSweep(func, layering, rewrite, rewriter, counts)` inlines and drops
  empty layers at its start, then updates the layering.
- `size_t padMCRSweepLayers(RotationLayering&, RewriterBase&)` updates the
  layering and returns the number of pads. A pad needs the qubit values between
  layers ℓ and ℓ+1. In flat IR, follow the operands of the chosen rotation
  forward through layer ℓ, or backward through layer ℓ+1. Use a set of the
  members or their indices, so that this stays linear.
- **Padding attempt.** The function must be inlined before
  `transformRotationsOnCopy` clones it. The attempt works on a copy of the
  layering whose `rotations` are read from the clone, which has the same order.
  If the attempt is kept, the copied layering replaces the original together
  with the body. If not, the original layering is still valid.

  If the attempt fails, `sweepWithMCR` calls `writeLayers` with the original
  layering before it returns the failure. The function and this layering did not
  change, and the layering is a fixed point, because each schedule ends with
  `mergeToFixedPoint`. So the call cannot fail, and the documented contract
  stays: the function keeps its state from before the attempt, with its layers.

### Removed and kept

| Function                                                        | Outcome | Reason                                       |
| :-------------------------------------------------------------- | :------ | :------------------------------------------- |
| `pruneLayers` (both)                                            | removed | layers are built once, from their members    |
| `ensureLayeredNormalForm`                                       | removed | replaced by `beginLayerOptimization`         |
| `MCRRunRotation`, `getMCRRunRotations`, `groupMCRLayer`         | removed | the placement is data                        |
| `updateMCRLayers`, `countMCRSweepRotations`, the `pruned` flag  | removed | the layering is always current               |
| `rebuildLayer`                                                  | kept    | `pbc-absorb-clifford-rotations`, tests       |
| `splitLayer`                                                    | kept    | public function for sub-layers, tests        |
| `groupLayer`, `inlineLayer`, `inlineLayers(root)`               | kept    | `writeLayers`, the inline and group passes   |
| `permuteRotations`, `reorderRotations`, `scanBodyLayers`        | kept    | used as before                               |

## Failures

| Failure                                    | State of the function                                  |
| :----------------------------------------- | :----------------------------------------------------- |
| Input check                                | unchanged                                              |
| Midway in `pbc-reduce-layers`              | unchanged, because the pass works on a copy            |
| Midway in `pbc-mcr-merge`, `pbc-mcr-sweep` | flat: no `pbc.layer`; see below                        |
| Inside a padding attempt                   | as before the attempt, with fixed-point layers         |
| Several functions                          | the others still run and end with fixed-point layers   |

A midway failure outside a padding attempt means that a Clifford rotation cannot
be absorbed. The function then verifies, is linear, and keeps its outcome
distribution, but it is not in normal form: it is partly optimized, and the
blocked Clifford rotation remains in it. The layering is not valid afterwards.

The function stays flat because a Clifford rotation cannot be in a layer and no
other operation may lie between two layers. Layers around it would only look
like a valid result. There is no copy to restore, as today: input whose
absorption fails is outside what these passes support. Today such a function
keeps layers, so this is a visible change, which `Passes.td` must state for both
passes. The sentence of `pbc-mcr-sweep` about a failure in a padding attempt
stays true and stays.

Messages, locations, and notes of the diagnostics stay. MLIR's automatic note
"see current operation" prints value numbers, which differ because the function
is flat.

Two further differences affect layers that a pass changes: the debug location of
a `pbc.layer` is the fused location of its final members, and attributes that
someone added to a `pbc.layer` by hand are lost.

## Steps

Each step builds, passes the tests, and equals the baseline. `writeLayers` right
after a changed function keeps the callers that are still on the old form
working; step 5 removes the last of these calls.

Each commit also updates the documentation of the code that it changes: header
comments, `Passes.td`, and `PBCOps.td` describe the code of the same commit.

- [ ] 1. Split `computeFixedPointLayers` off `computeRotationLayering`. Document
      the two states of `RotationLayering`. Measure `pbc-group-layers`.
- [ ] 2. Add the functions of `LayerEditing.h`. `absorbPendingCliffords` first
      reads all products from the IR again after an absorption.
- [ ] 3. Convert `beginLayerOptimization`, `endLayerOptimization`,
      `mergeWithinLayers`, and `mergeToFixedPoint`; `pbc-reduce-layers` is then
      complete. Update its text in `Passes.td`.
- [ ] 4. Convert `applyMCRWindow`, the merge step, and the exchange;
      `pbc-mcr-merge` is then complete. Update its text in `Passes.td`, with the
      state after a failure.
- [ ] 5. Convert `runMCRSweep`, padding, and the padding attempts. Update the
      text of `pbc-mcr-sweep` in `Passes.td`, with the state after a failure.
      Now no pass works on `pbc.layer`, so also update `pbc.layer` in
      `PBCOps.td`, `verifyLayeredNormalForm` in `NormalForm.h`, and what
      `pbc-group-layers` and `pbc-inline-layers` say about the other passes.
- [ ] 6. Remove the obsolete functions with their comments, and references to
      them in other comments.
- [ ] 7. Conjugate the products in `absorbPendingCliffords` (decision 3).

Step 7 completes the goal: before it, the products are correct only because the
IR is read again. It is about ten lines, has its own commit so that its gain can
be measured alone, and makes the sweep 1.6 times as fast as step 6.

**Recording phase.** After the final code is verified, a separate step turns
this plan into a decision record and updates `LOCAL_BUILD.md` and the older plan
records that call `pbc.layer` the working representation inside the passes. The
steps above do not touch them.

## Tests

**Stale layering.** After each public step, a test calls `writeLayers`, which
must succeed, and then the existing `expectExplicitLayering`. That compares
handles, layers, layer operations, and, for each pair, equality and commutation
of the products with a new explicit layering. The products agree in everything
that the passes read. The next step inlines the layers again, so each step
starts from the maintained layering. The checks of layered normal form, pruned
layers, and outcome distribution stay. The one change to the helper: `numWires`
must be at least that of the new layering, not equal (decision 4).

**Changed tests.** Only calls change, not expectations. In the prototype, all
271 C++ tests pass after this.

- `runMCRStepsChecked` and `StepsKeepLayeredNormalForm`: flat input is grouped
  with `groupFixedPointLayers` instead of `ensureLayeredNormalForm`; the
  layering is also compared after each regroup.
- `checkMCRExchanges`, `StandardSweepGuardsMergeOfFig6`,
  `SkipsWindowAfterSeparateRemainder`, `SweepRemovesIdleWires`, and
  `PadsPositionWithUnpairedFirstMember`: read the layering once, pass it on, and
  also compare it after sweeps, merges, and padding.

No test is removed.

**New tests.**

- `mergeWithinLayers` and `regroupLayers` on the random programs of
  `test_pbc_layer_reduction.cpp`, with the comparison after each call. Sums with
  a π/4 and with a π/2 part must both occur.
- A run of `pbc-reduce-layers` and `pbc-mcr-merge` that finds nothing keeps
  layered fixed-point input with an idle wire unchanged.
- Input with empty layers before and after the window of the first merge step
  and of a sweep.
- `FailsWhenSplitCannotBeAbsorbed`, for merge and sweep: the failed function has
  no `pbc.layer`, verifies, and is linear. A module with a second, valid
  function: that one ends in its fixed-point layers.
- An absorption that fails only inside a padding attempt: the function equals
  the result of the pass without padding and is in layered normal form. This
  flat three-qubit program that returns its qubits fails with
  `padding-attempts=1` and succeeds without: `Z(1) +π/8`, `X(2) −π/8`,
  `Y(1)X(2) +π/8`, `Y(1)Z(3) +π/8`, all with their qubits in parentheses. It has
  the layers `{Z, X}` and `{YX, YZ}`.
- `writeLayers` rejects an empty layer.

**Check of the tests.** Break the update on purpose and expect a failure. In the
prototype, the adapted tests fail for each of these eight changes: no
conjugation; no new reading of the handles; the Cliffords matched to the wrong
index; `index` too large by one after a merge within a layer, or after a window;
no `dropEmptyLayers`; the handles of the original instead of the copy in a
padding attempt; and the wrong member order around a pad. A missing
`dropEmptyLayers` violates no other property of the layering, so `writeLayers`
must reject empty layers.

## Validation

The scripts are in `PBC_Harness/benchmark_runs/inlined-2026-12/tools/`, which
Git ignores. Run each against a copy of the baseline module.

1. All C++ and Python tests of the harness, and C++ lint.
2. `equiv2.py`: 11 810 runs. Circuits, statistics, and the IR up to the qubit
   order of layers must be equal.
3. `layered.py` with several seeds: random handwritten IR, mostly with layers
   that are not the fixed point, with empty layers and idle wires. It also
   checks that `pbc-group-layers` changes nothing afterwards. It reports the
   failing runs as different (`diags`); compare these without value numbers.
4. `abtime.py` for `n` = 6, 9, and 12, and the padded variants.
5. Times of programs unlike the benchmark, at least: 5 000 rotations of weight 2
   on 2 000 qubits, a program of commuting rotations, one with many merges,
   layered input, and `pbc-group-layers` alone.
6. `pbc-group-layers` alone, against the baseline and with a second copy of the
   baseline as control. Use new processes in each round, because the addresses
   of a process shift all of its times. **Criterion:** the mean ratio over the
   programs lies within 1 % of 1, and no program lies outside the range of the
   control by more than 1 %. If the final code misses this, compare the
   instructions of the layering functions with callgrind first. The fallback is
   to define the loop once as an always inlined `static` function that both
   public functions call. It has the fewest instructions, but was no faster than
   local references in the prototype (0.992), so measure it too.
7. Once, with a temporary build that is not committed: compare the layering with
   the IR after every update in the runs of 2 and 3.

**Results of the prototype.**

- Check 2: 11 810 equal; the raw IR differs in 904 runs, as allowed.
- Check 3: 88 000 runs with four seeds. No difference in success, statistics, or
  IR. 637 runs fail in both versions. The diagnostics of the 142 failing runs of
  one seed were compared and agree up to value numbers.
- Check 7: no stale layering in 11 810 and 44 000 runs.
- Check 4, median seconds of five circuits, baseline / prototype, in the table
  below. The padded variants gain nearly the same at `n` = 6 and 9.
- Without step 7 and with a fixed point computed from the IR, `n = 12` gives
  2.0× for the sweep, 1.6× for merging, and 1.4× for reducing. The fixed point
  from the products adds 3 to 7 %, step 7 adds 60 % for the sweep only.
- Check 5: the three passes are between 1.03 and 3.8 times as fast as before in
  10 programs with 5 pipelines. On 2 000 qubits, where the step search takes
  nearly all of the time, they are equal within 2 %.
- Checks 5 and 7, the padded variants of check 4, three of the four seeds of
  check 3, the numbers without step 7, and the eight deliberate changes under
  [Tests](#tests) ran before the last two changes to the prototype, the local
  object and the layers after a failed padding attempt. All other results are
  from the final prototype. `pbc-mcr-merge` on 2 000 qubits was measured again
  and is within 1 % of the baseline.
- Check 6: `pbc-group-layers` is as fast as the baseline. The ratios of ten
  programs are between 0.995 and 1.005 with a mean of 1.001; those of the
  control are between 0.991 and 1.011.
- Failures inside a padding attempt: in 143 such runs, the IR equals the
  baseline up to the qubit order of layers.

Variants of `computeFixedPointLayers`, for `pbc-group-layers` alone in one
measurement. The instructions are those of the layering without its callees, for
3 000 rotations; the ratio is the mean of baseline time / time. The results of
check 6 come from a second, independent measurement of the last variant:

| Variant                                      | Instructions | Ratio |
| :------------------------------------------- | -----------: | ----: |
| Baseline                                     |      12.43 M | 1.000 |
| Second copy of the baseline                  |      12.43 M | 1.002 |
| Baseline with an unused function (layout)    |      12.43 M | 1.000 |
| Loop through the reference                   |      13.01 M | 0.984 |
| Local references to `products` and `layerOf` |      12.79 M | 0.992 |
| Loop always inlined into both callers        |      12.25 M | 0.992 |
| **Local object, moved in and out**           |      12.50 M | 1.002 |

Medians of check 4:

| `n` | sweep                 | merge                 | reduce                |
| --: | :-------------------- | :-------------------- | :-------------------- |
|   6 | 0.0131 / 0.0036, 3.7× | 0.0082 / 0.0038, 2.1× | 0.0018 / 0.0013, 1.4× |
|   9 | 0.0549 / 0.0173, 3.2× | 0.0278 / 0.0145, 1.9× | 0.0052 / 0.0037, 1.4× |
|  12 | 0.5930 / 0.1594, 3.7× | 0.2452 / 0.1497, 1.6× | 0.0281 / 0.0186, 1.5× |

Not run on the prototype: the Python tests and C++ lint. Times are from one
desktop machine with assertions enabled.

## Risks

- **A stale layering gives a wrong choice, not a crash.** The program can stay
  equivalent, so only the comparison finds it. This is why each update belongs
  to one function and each public step is compared.
- **Memory order of the products** (`regroupLayers` above). Only wide programs
  show it, and instruction counts do not.
- **Layer numbers in the placement.** Empty layers, windows at both ends of the
  function, and partners outside the window layers are the cases to test.
- **Long flat blocks.** MLIR numbers the operations of a block again after
  insertions when their order is asked for. The measured programs show no loss.

## Rejected alternatives

- **Inline at the start of every pass.** Changes runs that find nothing
  (decision 2).
- **Read the layering again after each absorption.** This is the state before
  step 7. It meets the goal, but the sweep gains 2.0× instead of 3.6×.
- **Keep the layers as `pbc.layer` and only cache the layering.** The passes
  would still pay for creating, splitting, and pruning, and every handle in
  `layerOps` would have to follow each change.
- **Mark the layers with attributes on flat rotations.** Every rewrite would
  have to update attributes, and stale ones would survive the pass.
- **Write layers around the blocked Clifford rotation after a failure.** The
  result would not be in layered normal form either ([Failures](#failures)).
- **A copy to restore after a failure.** It costs every successful run.
- **Check the layering in an `assert`.** It would distort every timing of the
  benchmark build.
