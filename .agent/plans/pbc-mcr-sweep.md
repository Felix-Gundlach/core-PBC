# MCR sweep schedule (`pbc-mcr-sweep`)

Status: complete. Validated locally; no hosted CI builds the harness. The
comparison with the paper's Table 1 and the items under
[Limitations and follow-ups](#limitations-and-follow-ups) are open. Builds on
[pbc-mcr-rewrites.md](pbc-mcr-rewrites.md),
[pbc-mcr-merge.md](pbc-mcr-merge.md), and
[pbc-layered-optimization.md](pbc-layered-optimization.md).
[pbc-inlined-passes.md](pbc-inlined-passes.md) later moved the work inside the
pass from the `pbc.layer` operations to inlined rotations. It replaced how
decisions 6 and 7 update the layering and the state after a failure in decision
9; the schedule, the guards, the placement rules, and the results are unchanged.

## Outcome and scope

The harness has the two MCR rewrites, StandardMCR and EndpointMCR
(`Transforms/MultiProductCommutation.h`), and two strategies that use them:

- `pbc-mcr-merge` applies a rewrite only when it brings two rotations with one
  axis together, and merges them at once ([pbc-mcr-merge.md](pbc-mcr-merge.md)).
- `pbc-mcr-sweep`, the pass of this record, runs the strategy of the paper's MCR
  compiler (arXiv:2509.20052, Algorithm 2). It runs a fixed number of _sweeps_.
  A sweep applies one rewrite to every pair or triple of adjacent T layers,
  whether or not a merge follows. The sweeps alternate between EndpointMCR and
  StandardMCR, starting and ending with EndpointMCR. After each sweep, all
  rotations with equal axes in a common layer merge ("MergeAndExtract"). The
  option `padding-attempts` adds the authors' identity padding between runs of
  the schedule (decision 10).

Both passes run on the same input, so the harness can compare the paper's
schedule with the merge-driven strategy, and the Table 1 comparison (a follow-up
of [pbc-mcr-merge.md](pbc-mcr-merge.md)) can use the paper's own schedule.

| Path                                            | Contents                                                                                            |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `PBC_Harness/Transforms/MCRSweep.{h,cpp}`       | `applyMCRExchange`, `runMCRSweep`, `padMCRSweepLayers`, `sweepWithMCR`, their types, the pass       |
| `PBC_Harness/Transforms/MCRWindows.{h,cpp}`     | `matchMCRExchange`, `findMCRExchange`; one window order for both strategies                         |
| `PBC_Harness/Transforms/ReduceLayers.{h,cpp}`   | `mergeToFixedPoint`, the merge-and-regroup loop of `pbc-reduce-layers`                              |
| `PBC_Harness/Transforms/LayerEditing.{h,cpp}`   | `transformRotationsOnCopy` lets a transform discard its copy                                        |
| `PBC_Harness/Transforms/Passes.td`              | Def `SweepWithMCR` (flag `pbc-mcr-sweep`), the reference for behavior, input, and failures          |
| `PBC_Harness/test/test_pbc_mcr_sweep.cpp`       | Fixture `MCRSweepTest`; program builders and oracle in `PBCTestSupport.h`                           |
| `PBC_Harness/LOCAL_BUILD.md`                    | One entry in the list of layer passes                                                               |

Out of scope:

- speculative padding for `pbc-mcr-merge`
  ([pbc-mcr-padding.md](pbc-mcr-padding.md#limitations-and-follow-ups),
  follow-up 1), which needs another trial design;
- rotations with `k ≠ 3` in a window, and functions that return qubits, as in
  `pbc-mcr-merge`;
- a `pbc-simple-setup` stage ([Limitations](#limitations-and-follow-ups)).

## Background

[pbc-mcr-rewrites.md](pbc-mcr-rewrites.md#background) defines the notation and
the four cases of the two rewrites.
[pbc-mcr-merge.md](pbc-mcr-merge.md#the-papers-mcr-compiler-and-the-authors-code)
describes the paper's Algorithm 2 and how the authors' code
([yforest-osaka/mcr](https://github.com/yforest-osaka/mcr),
`mcr/mcr_optimize.py`) differs from it. The repository has no license, so this
record describes the behavior that the pass reproduces and copies no code. The
parts that the pass depends on, read at commit `4ab1e75`:

- **Partition.** `grouping` gives each rotation the layer after the last layer
  that holds a rotation that anticommutes with it. This is the fixed point of
  `pbc::computeRotationLayering`, with each layer in program order.
- **Schedule.** `optimize_data_loop` partitions the input and runs one
  EndpointMCR sweep (`three_layer_nontrivial_swap`), then three rounds of a
  StandardMCR sweep (`mcr_swap`) and an EndpointMCR sweep. After each sweep,
  `loop_optimization` partitions, merges equal axes within each layer, and moves
  the Clifford rotations out, until the rotation count stops falling. No merge
  comes before the first sweep.
- **StandardMCR sweep.** The sweep visits the pairs of lists `(L_i, L_{i+1})`
  for `i = 0, 1, …` and applies the first window in the order of
  [pbc-mcr-merge.md](pbc-mcr-merge.md#decisions), decision 9. An exchange
  changes the lists in place: `L_i` loses `A`, `B` and gets `C`, `D` (after
  `A_{π/4}` in the split case) at its end. `L_{i+1}` loses `C`, `D` and gets
  `A`, `B` (or `A_{−π/8}`, `B`) at its start. Two guards follow:
  - if the changed `L_{i+1}` has at least three members that do not all commute,
    the sweep skips the pair `i+1`;
  - otherwise, if the changed `L_{i+1}` shares an axis with `L_{i+2}`, the sweep
    skips the pair `i+2` (but not `i+1`). This protects the merge that the
    exchange prepared.
- **EndpointMCR sweep.** The sweep visits the triples `(L_i, L_{i+1}, L_{i+2})`
  with `|L_{i+1}| = 2`. An exchange moves `C` from `L_i` to the start of
  `L_{i+2}` and `D` from `L_{i+2}` to the end of `L_i` (after `C_{π/4}` in the
  split case). If the changed `L_{i+2}` does not commute, the sweep skips the
  triple `i+2`.
- **Clifford rotations.** A split leaves its Clifford rotation in the list until
  `loop_optimization` moves it to the front of the program.
- **Padding.** `full_optimization` runs `optimize_data_loop` up to three times.
  After each run, `attempt_mcr_retry` pads the layers: for each layer whose next
  layer has exactly two rotations `b`, `c`, it appends `M_{π/8}` and `M_{−π/8}`
  to the layer, where `M` is the axis of `abc` and `a` is the first rotation of
  the layer. It does not check that `a` anticommutes with `b` and `c`. A second
  `optimize_data_loop` runs on the padded lists. Because they are already lists,
  it skips the partition and the first EndpointMCR sweep, and starts with a
  StandardMCR sweep. In that sweep, `a` and the pad `M_{π/8}` can form a pair
  that exchanges with `b`, `c`. The padded result replaces the old one if it has
  at most as many rotations. Otherwise `full_optimization` returns the old one.
  It also returns as soon as a result has at most one rotation.

## Decisions

1. **A standalone pass with its own library entry point.** `pbc-mcr-sweep`
   (TableGen def `SweepWithMCR`, so that the generated options struct
   `SweepWithMCROptions` does not collide with the library struct
   `MCRSweepOptions`) lives in `Transforms/MCRSweep.{h,cpp}`. It shares the
   rewrites, the window search, and the window exposure with `pbc-mcr-merge`,
   but not its strategy. `pbc-mcr-merge` keeps its behavior.

2. **The schedule.** The pass runs `2·rounds + 1` sweeps: EndpointMCR, then
   `rounds` times StandardMCR and EndpointMCR. The option `rounds` defaults to
   3, which gives the seven sweeps of the authors' code. Every value is valid,
   and `rounds=0` runs one EndpointMCR sweep. In the paper's terms, `N_iter` is
   `2·rounds + 1`. An option that counts sweeps would accept even values, which
   break the rule "start and end with EndpointMCR".

   ```text
   check the input and group a flat function
   regroup into the fixed-point layers                 // TLayerPartition
   for each sweep kind in E, (S, E) × rounds:
     runMCRSweep(kind)                                 // one sweep, decision 5
     mergeToFixedPoint                                 // MergeAndExtract
     from the third sweep on: stop if this sweep and the sweep before it
     applied no exchange
   padding attempts                                    // decision 10
   ```

   `mergeToFixedPoint` is the loop of `pbc-reduce-layers` without its input
   checks: `mergeWithinLayers`, then `regroupLayers`, until the regroup changes
   nothing. It ends at the fixed-point layers, so every sweep after the first
   starts on the paper's T layers.

   The early stop does not change the result. From the second sweep on, each
   sweep starts on the result of `mergeToFixedPoint`, which a second call does
   not change. After two such sweeps in a row apply nothing, the IR is the same
   as before both, and every later sweep sees an IR that a sweep of its kind
   already saw. The first sweep is excluded because it starts on unmerged
   layers. A rule that also counted it would be wrong: on the program of
   `SweepsAfterQuietFirstSweeps`, the first EndpointMCR sweep finds no triple
   because a middle layer has four members, the merge then cancels two of them,
   the StandardMCR sweep finds nothing, and only the second EndpointMCR sweep
   exchanges, which lowers the π/8 count from 6 to 4.

3. **An exchange applies without a merge.** A sweep applies the first window
   that satisfies the relation, as the paper does. The window does not need to
   enable a merge; the merges come from `mergeToFixedPoint` after the sweep.
   This is the difference from `pbc-mcr-merge`. An exchange keeps the number of
   π/8 rotations, a split keeps it too (`A_{π/8} = A_{π/4}·A_{−π/8}`), and a
   merge removes two. So the schedule never adds a π/8 rotation, but a sweep
   alone can leave the count unchanged. The fixed number of sweeps ends the
   pass, because the relation is symmetric and exchanges alone could cycle.

4. **The window search is the one of `pbc-mcr-merge`, at one level.**
   `findMCRExchange(layering, rewrite, level)` returns the first window of one
   rewrite at one level that satisfies the relation (`matchMCRExchange`):
   StandardMCR on layers ℓ and ℓ+1, or EndpointMCR with `C` in layer ℓ. The
   order within a level is that of `findMCRMergeStep`, which is also the order
   of the authors' `find_mcr` and `find_nontrivial_swap`. `findMCRMergeStep` and
   `findMCRExchange` share one static helper that enumerates the windows of a
   level, so the order is defined once. `matchMCRMergeStep` calls
   `matchMCRExchange` before it scans for partners. A padded window is never an
   exchange: `matchMCRExchange` and `findMCRExchange` return nothing for it.

   Two known differences from the authors' code stay: all four rotations must be
   π/8 rotations (the code accepts any equal angle magnitudes), and `A` and `B`
   must have different axes (Definition 2; `getMultiProductSign`). The code does
   not check the second condition, and within a sweep a changed list can hold
   two rotations with one axis before the merge removes them. The harness skips
   such windows.

5. **A sweep follows the authors' lists, mapped onto the layers of the IR.**
   `runMCRSweep(func, rewrite, rewriter, counts)` works on the explicit layers
   of a function in layered normal form. The schedule calls it on the
   fixed-point layers, except for the first sweep of a padded run (decision 10).
   It walks the layers with a cursor and keeps the IR in layered normal form
   after each exchange. The layer that holds the _trailing_ rotations of an
   exchange (`A`, `B` for StandardMCR, `C` for EndpointMCR) is the authors'
   changed list `L_{i+1}` or `L_{i+2}` if the trailing rotations commute with
   the rest of their window layer (the _remainder_ `R`), or if `R` is empty.
   Otherwise the changed list is two layers, the trailing rotations and then
   `R`, and the authors skip it.
   - StandardMCR, cursor at layer ℓ, no window at ℓ: go to ℓ+1. After an
     exchange with trailing layer `t`: if the trailing rotations joined `R` or
     `R` is empty, go to `t`, and skip the pair at `t+1` if a member of layer
     `t` has the axis of a member of layer `t+1`. Otherwise go to `t+2`, the
     authors' `L_{i+2}`.
   - EndpointMCR, cursor at layer ℓ: a triple needs `|layer ℓ+1| = 2`. After an
     exchange with trailing layer `t`, the authors' next triple starts at the
     middle layer `t−1`. If `C` did not join `R`, the authors' changed `L_{i+2}`
     is two layers, the triple at `t−1` cannot match (its middle list does not
     commute, so the product `ABC` is not Hermitian), and the triple at `t` is
     skipped; go to `t+2`. Otherwise go to `t−1`.

   Each skip moves with the layer it names when a later exchange adds layers.
   Only the skips of the authors' code exist; with them, the sweep takes the
   same exchanges as `mcr_swap` and `three_layer_nontrivial_swap` on the same
   lists, except for the windows of decision 4. Without the merge guard, a
   StandardMCR sweep on Fig. 6 moves the second pair `XX`, `YY` away from the
   first again, and nothing merges.

   The guards decide only which exchanges a sweep takes, not whether an exchange
   is valid. Every window comes from two or three adjacent layers of the IR,
   which are valid layers, so the window can always be made contiguous. The
   paper's pseudocode, which omits the guards, can choose a window in a list
   that does not commute and then applies a wrong rewrite.

6. **Placement of an exchange.** _The placement rules are current. The update of
   the layering and the pruning described below were replaced by
   [pbc-inlined-passes.md](pbc-inlined-passes.md): the layering is updated from
   the placement, also after a split, and there are no layers to prune._
   `applyMCRExchange(func, layering, step, rewriter)` exposes the window and
   applies the rewrite as `applyMCRMergeStep` does (`exposeMCRWindow`,
   `applyStandardMCR`, `applyEndpointMCR`). It then places the result without
   changing the order of the rotations:
   - StandardMCR, `C', D', A', B'`: `C'`, `D'` form a new layer; `A'`, `B'` join
     `R` at its start if both commute with every member of `R`, and otherwise
     form a new layer before `R`.
   - EndpointMCR, `D', A', B', C'`: `D'` forms a new layer, `A'`, `B'` form a
     new layer, and `C'` joins `R` under the same rule.

   The trailing rotations never join a layer outside the window. The placement
   of `applyMCRMergeStep` can do that when `R` is empty, and then the next
   window would see candidates that the paper's list does not hold. Leading
   rotations never join the layer before the window, because a sweep does not
   return to it and `mergeToFixedPoint` regroups at the end.

   The function returns an `MCRExchangePlacement`: the index of the trailing
   layer in the explicit layering after the exchange (`trailingLayer`), and
   whether `R` has members and stays a layer of its own (`remainderSeparate`).
   Placement adds only non-empty layers, and absorption and `pruneLayers` remove
   none of them, so the index follows from the layering before the exchange.
   Case 11 checks it against a new layering.

   `applyMCRWindow` also updates the layering argument, so a sweep computes the
   layering once. An exchange without a split permutes the rotations of the
   window layers and changes signs. It changes no axis, no rotation outside
   these layers, and no number of rotations. So the function reads only the
   window layers again and shifts the later layer numbers. The Clifford rotation
   of a split conjugates later rotations, so after a split the function computes
   the layering again. The updated layering keeps the wire numbers, which can
   differ from those of a new layering, because wires are numbered by first use.
   No consumer depends on them: products are compared and multiplied only within
   one layering.

   An exchange without a split does not call `pruneLayers`, which scans all
   layers and can replace layers outside the window, whose handles the updated
   layering keeps. It leaves no idle wire, because `groupLayer` builds its
   layers from the qubits of their members. `runMCRSweep` prunes once, before it
   computes the layering, so a sweep also removes the idle wires of layered
   input if it takes no exchange.

   `applyMCRMergeStep` keeps its placement. The two functions share every other
   step through a static helper in `MCRMerge.cpp`, with the placement as a
   `function_ref`.

7. **The Clifford rotation of a split is absorbed at once.** Layered normal form
   allows no Clifford rotation, and a layering holds only non-Clifford
   rotations. So `applyMCRExchange` absorbs the split's Clifford rotation toward
   the measurements, as `applyMCRMergeStep` does, instead of keeping it until
   the end of the sweep. This does not change which exchanges the sweep takes.
   The Clifford rotation stands before the leading rotations, and every later
   window of the sweep starts after it: at the trailing layer for StandardMCR,
   and at the layer `A'`, `B'` before it for EndpointMCR. So absorption
   conjugates all rotations that later windows can use by the same Clifford
   operator. Conjugation keeps commutation, products, and signed axes up to one
   common map, so the relation, its sign case, and the merge guard give the same
   answers. The authors move Clifford rotations to the front instead, which
   [pbc-mcr-merge.md](pbc-mcr-merge.md#the-papers-mcr-compiler-and-the-authors-code)
   already records. The merges that follow are the same up to that conjugation.

8. **API.** `Transforms/MCRSweep.h` declares:
   - `MCRSweepOptions { unsigned rounds = 3; unsigned paddingAttempts = 0; }`;
   - `MCRSweepCounts`: rotations and fixed-point layers before and after, sweeps
     run, StandardMCR and EndpointMCR exchanges, splits, skipped pairs and
     triples, merged groups of `mergeToFixedPoint`, regroupings that changed the
     IR, padding attempts, attempts kept, and identities that kept attempts
     inserted. The counts describe the result: they include the kept attempts,
     and a discarded attempt adds only to the number of attempts;
   - `runMCRSweep`: one sweep, public so that tests can check the guards and a
     later strategy can schedule sweeps differently;
   - `padMCRSweepLayers(layering, rewriter) -> size_t`: the pads of one attempt
     (decision 10);
   - `sweepWithMCR(func, options) -> FailureOr<MCRSweepCounts>`: the pass for
     one function.

   `MCRWindows.h` declares `matchMCRExchange` and `findMCRExchange`, and
   `MCRSweep.h` declares `applyMCRExchange` and `MCRExchangePlacement`; they
   return or take an `MCRWindow` with an empty `merges` list. `ReduceLayers.h`
   gains `mergeToFixedPoint`. The static helpers in `MCRSweep.cpp` have names
   that are unique in the unity build of `PBCHarnessTransforms`.

9. **Input, output, and failure are those of `pbc-mcr-merge`.** The input is a
   function in layered normal form, or a flat function in PBC normal form that
   passes `checkReorderable`, which the pass groups first
   (`beginLayerOptimization`). Other input fails with a diagnostic and without a
   change. The pass works in place: a failed absorption is an error, not a
   reason to roll back ([pbc-mcr-merge.md](pbc-mcr-merge.md#decisions), decision
   6). The padding attempts of decision 10 are the only copies. On success, the
   result is in layered normal form with one fixed-point layer in each
   `pbc.layer`, has at most as many π/8 rotations as the input, and keeps the
   measurement outcomes and their probabilities. It does not keep the unitary
   when it absorbs a Clifford rotation, and the layer count can grow. If an
   absorption fails, the pass reports the diagnostics and fails after a partial
   rewrite, as `pbc-mcr-merge` does. The function then has no `pbc.layer`,
   unless the absorption failed in a padding attempt
   ([pbc-inlined-passes.md](pbc-inlined-passes.md)).

10. **Optional padding between runs of the schedule.** The option
    `padding-attempts` (`MCRSweepOptions::paddingAttempts`) reproduces the
    authors' `full_optimization`. Its default, 0, does not pad; the paper calls
    the padding optional, and the authors use 3. With `k > 0`:

    ```text
    run the schedule of decision 2
    repeat at most k times:
      stop if at most one rotation is left
      on a copy: pad the layers, then run the padded schedule      // a trial
      if the trial has more rotations than the function: discard it and stop
      keep the trial
      stop if it has at most one rotation or this is the last attempt
      run the schedule of decision 2 again
    ```

    As in the authors' code, the last kept trial is the result, without a
    further run of the schedule. Rotation counts include every non-Clifford
    rotation, which in the paper's programs are the π/8 rotations.
    - **Where the pads go.** `padMCRSweepLayers` reads the explicit layers once
      (the fixed point, where the schedule calls it) and pads every position. A
      position is a layer ℓ, except the last, whose next layer has exactly two
      members `b` and `c`. With `a` the first member of layer ℓ in program order
      and `M` the unsigned axis of `abc`, the pads are `X = M_{π/8}` followed by
      `Y = M_{−π/8}`, so `Y·X = I`. Like the authors, the function does not
      require `a` to anticommute with `b` and `c`. It skips a position only if
      `M = I`. The pads are new `pbc.ppr` operations on the qubit values between
      the two layers: the function traces the qubits of `a` forward through
      layer ℓ and those of `b` and `c` back through layer ℓ+1. It decides every
      position first and inserts the pads from the last position to the first,
      because pads rewire the values after their layer, which an earlier
      position can also use.
    - **Pads in layered normal form.** The pads must go into a layer of
      commuting rotations. Layer ℓ splits into its members that anticommute with
      `M`, followed by a layer with its other members and then `X` and `Y`. This
      order is valid: the members of layer ℓ commute and can change places, and
      `Y·X = I` can be inserted anywhere. The split keeps together every member
      that can pair with `X`. A pair must commute, and the authors' `find_mcr`
      also rejects a pair that anticommutes, because the product `ABC` is then
      not Hermitian. The authors append the pads to their list even when the
      list then does not commute. In such a list, their sweep can move `X`
      without `Y`, which is not a valid rewrite. The harness cannot do that.

      The split costs no window with `b` and `c`. A member that pairs with them
      anticommutes with both and commutes with `a`, its layer mate, so it
      commutes with `M` and stays in the layer with the pads. The new pair of
      the two parts never matches either: `C` could only be `X`, and the only
      rotation after it, `Y`, has the axis of `X`, not that of `ABX`. The split
      does cost one kind of window, in the first padded sweep only, because
      later sweeps start on regrouped layers. A StandardMCR window of the pair
      before layer ℓ can have `C` in one part and `D` in the other. That needs
      exactly one of `A` and `B` to anticommute with `M`. The authors' list
      still offers such a window, and the harness does not find it. The unpadded
      layers offer it too, but the schedule ends with an EndpointMCR sweep, so
      it need not have been tried.
    - **The padded schedule** starts with a StandardMCR sweep on the padded
      layers, without a regroup or a merge before it, because
      `mergeToFixedPoint` would cancel each `X` against its `Y`. Then follow
      `mergeToFixedPoint`, an EndpointMCR sweep, and `max(rounds, 1) − 1` more
      rounds of StandardMCR and EndpointMCR, each sweep followed by
      `mergeToFixedPoint`. This is the authors' `optimize_data_loop` on lists,
      which skips the partition and the first EndpointMCR sweep. With
      `rounds = 0`, the padded schedule still has one round; without a
      StandardMCR sweep, the pads could not pay off. In the authors' code, each
      round starts again from the padded lists as long as no round has left
      fewer rotations than the padded program had. That round repeats the first
      one exactly. So if the first round does not drop below that count, the
      padded schedule ends after it. The early stop of decision 2 applies from
      the third sweep of the padded schedule, for the same reason as there.
    - **Keep rule.** A trial with as many rotations as the function replaces it,
      as the authors' `≤` does. At most `k` attempts end the pass. The result
      never has more rotations than without padding: no run of the schedule adds
      a rotation, and a kept trial is never worse than the function it replaces.
    - **A copy for each trial.** This is the one copy in the pass. It guards an
      optimization trial, not an absorption. An absorption that fails in a trial
      is still an error: the pass reports it and fails, and the function keeps
      its state from before the trial. The trial uses
      `transformRotationsOnCopy`, whose transform returns `FailureOr<bool>`:
      true moves the copy into the function, false discards it without an error.
      `pbc-reduce-layers` and `pbc-group-layers` always return true, so no
      second copy mechanism exists. Each attempt costs one copy and at most two
      runs of the schedule.

## Validation

The oracle and the checks of every result are those of
[pbc-mcr-merge.md](pbc-mcr-merge.md#validation): the outcome distribution
(`test/OutcomeSimulator`, at most five qubits), `verifyLayeredNormalForm`,
`qco::verifyLinearity`, one fixed-point layer in each `pbc.layer`, and no more
π/8 rotations than the input. The exact unitary of each rewrite is tested in
[pbc-mcr-rewrites.md](pbc-mcr-rewrites.md#validation). Each library run of
`sweepWithMCR` also runs on the program grouped and split into one layer per
rotation, and must give a structurally equal module, because the pass regroups
first. The sweep count must stay within the bound of decisions 2 and 10.

Cases in `PBC_Harness/test/test_pbc_mcr_sweep.cpp`, fixture `MCRSweepTest`:

1. **Fig. 6, one StandardMCR sweep** (`StandardSweepGuardsMergeOfFig6`). On the
   fixed-point layers `{XX, YY}, {XY, YX}, {XX, YY}, {XY, YX}`,
   `runMCRSweep(Standard)` exchanges the first pair only and reports one skipped
   pair: the merge guard skips the pair `(L_2, L_3)`. `mergeToFixedPoint` then
   removes all 8 rotations (Fig. 8 of the paper). The counts are part of the
   contract here, because the guard is the behavior under test.
2. **Skip after a remainder that does not commute**
   (`SkipsWindowAfterSeparateRemainder`). StandardMCR:
   `ZZI, IZZ, IXI, −ZXZ, XIX, YIY`, whose second layer holds two windows for the
   pair `ZZI, IZZ`. EndpointMCR: `IXI, ZZI, IZZ, ZXZ, IZX, XZI, XXX`. In both,
   one sweep takes exactly one exchange and reports one skip, and the skipped
   window satisfies the relation (`findMCRExchange` finds it afterwards).
3. **Fig. 6 through the pass** (`RemovesAllRotationsOfFig6`), with the default
   options and with `rounds=0`: both reach 0 rotations, as the paper reports.
   With `rounds=0`, one EndpointMCR sweep runs and splits a rotation.
4. **An MCR identity next to a rotation** (`RemovesMCRIdentityAfterRotation`,
   the construction of Table II of the paper): the pass leaves only `P`.
5. **Random programs** (`RandomProgramsKeepOutcomeDistribution`, the 30 seeds of
   `MCRMergeTest`): the pass keeps the distribution and the checks above. Across
   the seeds, each rewrite, a split, a skipped pair, and a skipped triple occur.
6. **Rejections and the contract violation**
   (`RejectsUnsupportedInputWithoutChange`, `FailsWhenSplitCannotBeAbsorbed`).
   The rejection inputs of `MCRMergeTest` (shared through
   `makeMCRRejectionCases`) give the same diagnostics and an unchanged module.
   The input of `MCRMergeTest.FailsWhenSplitCannotBeAbsorbed` fails with the
   absorption error, but on the first `XY`, not the first `XX`: the first
   EndpointMCR sweep exchanges directly, the merging skips the sums that it
   cannot absorb, and the StandardMCR sweep then splits `XY`.
7. **The early stop** (`SweepsAfterQuietFirstSweeps`): the program of decision 2
   runs at least three sweeps and ends with at most 4 rotations.

Padding (decision 10):

8. **A program that only padding lowers** (`PaddingLowersProgramWithoutWindow`).
   `makeMCRPaddingRotations`, the program that padded steps of `pbc-mcr-merge`
   lower, does not serve: its useful pair is in a layer of three rotations,
   which the authors do not pad, and padding leaves it at 8 rotations. The test
   uses a program built from Section III.3, `XZ, YY, XX, XY, YX, XX` on two
   qubits, with T layers `{XZ, YY} {XX} {XY, YX} {XX}` and no window. Without
   padding, all 6 rotations stay. With `padding-attempts=3`, through the library
   and the pass, the first StandardMCR sweep exchanges `XX` and the pad with
   `XY`, `YX`; the compensation cancels against `YY` and `XX` merges with the
   last `XX`, so fewer than 6 rotations stay and an attempt is kept.
9. **Never worse, and a discarded trial leaves no trace**
   (`PaddingIsNeverWorse`). On the random programs, `padding-attempts=3` leaves
   at most as many rotations as no padding. With `padding-attempts=1`, every
   program whose attempt is discarded gives a module structurally equal to the
   one without padding. Across the seeds, attempts are kept and discarded.
10. **Pads with `a` that does not anticommute with `b` and `c`**
    (`PadsPositionWithUnpairedFirstMember`). On `XI, XX, XZ, ZX`, `a = XI`
    commutes with `b = XZ`. `padMCRSweepLayers` inserts one identity with axis
    `ZY`, the layers become `{XI} {XX, X, Y} {XZ, ZX}`, and the distribution
    stays. The pass with padding keeps the checks above.

Layering (decision 6):

11. **Single exchanges** (`ExchangesMatchTheLayersOfTheIR`). On the random
    programs of case 5, exchanges of each rewrite, with and without a split, are
    applied one after the other from the layering that the one before updated.
    After each, the placement and the updated layering must describe the IR:
    equal rotations, layers, and layer operations as in a new layering, and for
    each pair of rotations the same answer on equal axes and on commutation.
    Windows at the first and at the last layer occur.
12. **Idle wires** (`SweepRemovesIdleWiresAndEmptyLayers`). On layers that all
    pass a qubit through on which no member acts, an exchange updates the
    layering, and a sweep with and without an exchange gives the module of the
    program without these wires.

The `typos` pre-commit hook takes some two-letter Pauli strings for misspelled
words and rewrites them in tests, comments, and plans: the letter I followed by
Z becomes `IS`, and I followed by Y becomes `IT`. Check its changes, or choose
programs without such strings, as case 10 does.

Mutation checks, all of which make a listed case fail:

1. Remove the merge guard: case 1 takes two exchanges and keeps 8 rotations.
2. Remove the skip after a remainder that does not commute: case 2 takes two
   exchanges.
3. Let the trailing rotations join the layer after the window when `R` is empty:
   cases 1 and 11 fail, because the update of the layering finds a rotation that
   was not in the window layers.
4. Count the first sweep in the early stop: case 7 stops after two sweeps with 6
   rotations.
5. Merge before the first sweep of the padded schedule: the pads cancel at once,
   and case 8 keeps 6 rotations.
6. Run the trial in place, without the copy: case 9 fails.
7. Keep every trial: case 9 fails.

Commands, from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests
ctest --preset release -L pbc-harness
build/release/PBC_Harness/test/pbc-harness-unittests --gtest_filter='*MCR*'
```

Latest local result: all harness tests pass, also `MCRMergeTest` and the tests
of `pbc-reduce-layers` and `pbc-group-layers` without a change to their
expectations, and each mutation check fails as listed. `clang-tidy` with
`mlir/.clang-tidy` reports nothing in the changed sources and headers, and the
pre-commit hooks pass on the changed files (see the harness lint notes in
[pbc-dialect.md](pbc-dialect.md#validation)).

## Limitations and follow-ups

- **Comparison with `pbc-mcr-merge`.** On the 30 random programs of case 5 (522
  π/8 rotations in total), measured on the implementation this record describes:
  `pbc-reduce-layers` leaves 516, `pbc-mcr-merge` 214 (also with
  `rewrites=standard,endpoint,padded`), and `pbc-mcr-sweep` 216 with the default
  options and with `padding-attempts=3`. The sweep matches `pbc-mcr-merge` on 29
  programs and is worse on one (14 against 12). Both passes leave 134
  fixed-point layers in total. Padding lowers none of these programs; with one
  attempt, 29 attempts are kept at an equal count and one is discarded.
- **Comparison with the paper.** Done in
  [pbc-mcr-benchmark.md](pbc-mcr-benchmark.md#results), with
  `padding-attempts=n`, the setting of the authors' `mcr_compiler/benchmark.py`
  (3 is the default of their `full_optimization`). On the data of Table 1, the
  pass leaves 1.00 to 1.52 π/8 rotations on average for `n = 2, …, 9`, where the
  authors' compiler leaves 1.00 to 1.80; on the data of Table 2, both leave
  1.00. The T counts differ on 360 of the 1 600 published circuits without
  padding and on 15 with padding; the harness is better on 162 and 8 of them.
  Besides the two differences of decision 4, two differences that this record
  does not list contribute: `mergeToFixedPoint` merges within the layers that
  the exchanges of a sweep leave and regroups afterwards, where the authors'
  `loop_optimization` regroups first, and `sumAngles` writes three equal π/8
  rotations as `P_{π/2}·P_{−π/8}`, where the authors write `P_{π/4}·P_{π/8}`.
  Each needs its own change with a regression test.
- **Default of `padding-attempts`.** It stays 0, so that the pass output does
  not change. The comparison shows that padding is needed to come near the
  paper: on the data of Table 1, the pass leaves 1.20 to 31.76 π/8 rotations on
  average without padding and 1.00 to 1.52 with `padding-attempts=n`. A change
  of the default is open; the authors' benchmark lets the number grow with the
  qubit count.
- **Harness stage.** `pbc-simple-setup` runs `pbc-mcr-merge` in its last stage,
  `mcr-merge`, and has no stage for `pbc-mcr-sweep`. The stages run in a line,
  so a stage after `mcr-merge` would sweep the output of `pbc-mcr-merge` and not
  compare the two. When the comparison needs runs on the harness inputs, an
  option `--mcr-strategy=merge|sweep` that selects the pass of the `mcr-merge`
  stage fits best; a stage `mcr-sweep` that starts from `reduced` would break
  the rule that each stage starts from the one before it.
- **The early end of the padded schedule** (decision 10) has no case. If the
  padded schedule always runs all its rounds, every test still passes. A case
  needs a program in which the first padded round does not drop below the padded
  count, and in which the later rounds would still lower it when they continue
  from that round's result. No such program is known.
- **The cost of a sweep** is one `findMCRExchange` for each level, one update of
  the layering for each exchange, which replaces the window layers and shifts
  the later layer numbers, and one conjugation of the later products for each
  split ([pbc-inlined-passes.md](pbc-inlined-passes.md)). When this record was
  written, the pass took about 2.5 s for 3 453 rotations on 12 qubits, half the
  time of the authors' Python code
  ([pbc-mcr-benchmark.md](pbc-mcr-benchmark.md#e5-time)).
- **Equal-axis pairs** (decision 4) and **angles other than π/8** stay
  unsupported, as in `pbc-mcr-merge`.

## References

- Y. Mori, H. Hakoshima, and K. Fujii, "Nontrivial multi-product commutation
  relation toward reducing T-count in sequential Pauli-based computation",
  [arXiv:2509.20052](https://arxiv.org/abs/2509.20052) v3 (1 June 2026):
  Algorithms 1 and 2, Section III.3, Figs. 6 to 9, Tables I and II.
- Authors' implementation:
  [github.com/yforest-osaka/mcr](https://github.com/yforest-osaka/mcr), commit
  `4ab1e75`, `mcr/mcr_optimize.py` (`mcr_swap`, `three_layer_nontrivial_swap`,
  `optimize_data_loop`, `loop_optimization`, `grouping`, `attempt_mcr_retry`,
  `full_optimization`), read on 16 and 21 December 2026. No license file.
