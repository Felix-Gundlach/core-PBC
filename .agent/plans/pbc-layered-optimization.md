# Layers as the working representation of PBC optimizations

Status: complete. Validated locally; no hosted CI builds the harness. The items
under [Limitations and follow-ups](#limitations-and-follow-ups) are open. This
record changed decisions of [pbc-rotation-layers.md](pbc-rotation-layers.md) (1,
5, 9, 12, and 13) and [pbc-mcr-merge.md](pbc-mcr-merge.md) (3, 5, 7, 8, 9, 10,
and 11); both records describe the result and link here.

**Decision 1 now holds only between the passes.** Inside `pbc-reduce-layers`,
`pbc-mcr-merge`, and `pbc-mcr-sweep`, the rotations are inlined, and a
`RotationLayering` outside the IR holds the layers.
[pbc-inlined-passes.md](pbc-inlined-passes.md) records this change and its
reasons. The contract between the passes (decision 2), the strategy (decision
3), the placement rules (decision 6), and the results still apply. Notes below
mark the decisions of which only the reasons and the results are current.

## Outcome and scope

The `pbc.layer` operations of a function are the layering that the optimizations
of the harness work on. Before, `pbc-reduce-layers` and `pbc-mcr-merge` worked
on flat IR, recomputed the fixed-point layering of the whole function after
every merge or step, and `pbc-group-layers` grouped the final result for
consumers, as Catalyst splits the work. Now:

- `pbc-reduce-layers` merges rotations with equal axes within each `pbc.layer`.
  `pbc-mcr-merge` searches for MCR merge steps in the layers that the IR holds.
  Both change only the layers that a merge or step touches, and their output is
  grouped.
- After a merge or a step, the layers stay valid: their members are non-Clifford
  rotations that commute in pairs. They need not be Litinski's fixed point. A
  merge can empty a layer or let a later rotation commute with a whole earlier
  layer, and absorption conjugates later rotations.
- A pass regroups to the fixed point only when it is stuck, when the current
  layers allow no merge and no step. It stops when the fixed-point layering
  allows neither. The end state has the guarantee of the flat passes, and the
  output holds the fixed-point layering, so `pbc-group-layers` afterwards
  changes nothing.
- `pbc-simple-setup` groups before it reduces: the stages are `absorbed` →
  `layers` → `reduced` → `mcr-merge`.

The MCR strategy stays the one of
[MCR-merge decision 9](pbc-mcr-merge.md#decisions): apply the first step in a
fixed search order that enables a merge, then repeat. Out of scope: the paper's
sweep schedule and identity padding, updating the products incrementally instead
of reading them again for each step, hardware-aware splitting of layers, and
measurement layers.

| Path                                                               | Contents                                                                                       |
| ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| `PBC_Harness/Analysis/Layering.{h,cpp}`                            | `LayeringKind`, `RotationLayering::layerOps`, and the explicit layering                        |
| `PBC_Harness/Analysis/NormalForm.{h,cpp}`                          | `verifyLayeredNormalForm`                                                                      |
| `PBC_Harness/Transforms/LayerEditing.{h,cpp}`                      | `regroupLayers` and `rebuildLayer`; the other helpers of this record were removed later        |
| `PBC_Harness/Transforms/ReduceLayers.{h,cpp}`                      | `mergeWithinLayers`, `mergeRotationGroup` across blocks, and the loop of `pbc-reduce-layers`   |
| `PBC_Harness/Transforms/MCRMerge.{h,cpp}`, `MCRWindows.{h,cpp}`    | The layered `applyMCRMergeStep` (`applyMCRWindow`) and the loop of `pbc-mcr-merge`             |
| `PBC_Harness/Transforms/Passes.td`, `IR/PBCOps.td`                 | The pass descriptions and the `pbc.layer` description, the reference for behavior and failures |
| `PBC_Harness/Runtime/stages.h`, `simple_setup.cpp`                 | The stage order, also in `Runtime/pipeline.cpp`, `Python/module.cpp`, and `LOCAL_BUILD.md`     |
| `PBC_Harness/test/test_pbc_{layers,layer_reduction,mcr_merge}.cpp` | The tests of [Validation](#validation)                                                         |

## Background

### Any valid layering supports the MCR window argument

[MCR-merge Background](pbc-mcr-merge.md#why-the-windows-come-from-adjacent-layers)
shows why the windows come from adjacent layers. The argument uses only two
facts: rotations in one layer commute, and the layers execute in order. Both
hold for every valid layering, not only for the fixed point:

- StandardMCR with `A`, `B` in layer ℓ and `C`, `D` in layer ℓ+1: the other
  members of layer ℓ can move before `A`, `B`, and those of layer ℓ+1 after `C`,
  `D`, because members of a layer commute. The window is then contiguous.
- EndpointMCR with `C` in layer ℓ−1, exactly `A`, `B` in layer ℓ, and `D` in
  layer ℓ+1: the same reasoning applies.

The scans of `matchMCRMergeStep`
([MCR-merge decision 4](pbc-mcr-merge.md#decisions)) walk the order "layers in
order, each in program order, window contiguous". With explicit layers, this is
the order of the IR after the step makes the window contiguous (decision 5). A
partner that the scan finds can therefore merge in the IR. `matchMCRMergeStep`
and `findMCRMergeStep` read `RotationLayering::layers` and `layerOf`, whatever
layering these hold.

The windows differ between layerings. A window can exist in the explicit layers
but not in the fixed point, or the other way around. Regrouping when stuck
(decision 3) makes sure that the pass does not stop while the fixed point still
has a step.

### Example: Fig. 6 of the MCR paper

`XX, YY, XY, YX, XX, YY, XY, YX` (all `+π/8`) on two measured qubits, grouped
into the fixed-point layers `{XX, YY}`, `{XY, YX}`, `{XX, YY}`, `{XY, YX}`:

1. StandardMCR on the first two layers exchanges directly: `XY, YX, XX, YY`.
   `XX` and `YY` commute with the third layer and join it (decision 6). There
   they merge with their partners into two π/4 rotations, which absorption
   removes. The third layer is then empty and is removed. Absorption also
   conjugates the last layer, so the layers are `{XY, YX}`, `{±YX, ±XY}`.
2. These two layers commute as a whole, but they are separate layers. The pass
   finds no merge in a layer and no step, so it regroups. The fixed point has
   one layer `{XY, YX, ±YX, ±XY}`, and plain merging removes all rotations.

Without the regroup, the pass would stop at four rotations. This example is the
contract case for regrouping when stuck.

### Prior art

- The authors' MCR code
  ([yforest-osaka/mcr](https://github.com/yforest-osaka/mcr) at `4ab1e75`, read
  on 11 December 2026,
  [MCR-merge Background](pbc-mcr-merge.md#the-papers-mcr-compiler-and-the-authors-code))
  keeps the T layers as lists and changes them in place during a sweep. After a
  StandardMCR step, a list can hold rotations that do not commute, and the code
  skips such lists. It recomputes the T layers only between sweeps. The harness
  follows the in-place approach, but keeps every layer valid (decision 6), so
  `pbc.layer` keeps its contract and no guard is needed.
- Catalyst (`PennyLaneAI/catalyst` at `f9d4bea`, read on 3 December 2026):
  `reduce-t-depth` works on flat IR and never creates `pbc.layer`;
  `partition-layers` creates layers for consumers. This is the split that this
  record reverses.

## Decisions

1. **Layers are the working representation of layer-based optimizations.**
   _Reversed for the inside of the passes by
   [pbc-inlined-passes.md](pbc-inlined-passes.md): `pbc.layer` carries the
   layers from pass to pass, and a pass inlines them while it works._ This
   replaces [rotation-layers decision 1](pbc-rotation-layers.md#decisions)
   ("optimize flat, group explicitly") and the flat input of
   [MCR-merge decision 7](pbc-mcr-merge.md#decisions). `pbc.layer` is the state
   of optimizations such as TMerge and MCR, and the state that later passes
   (sweeps, hardware-aware splitting) can change in place. Consumers that need
   explicit layers read the same operations.

   Rejected: keep optimizing on flat IR and group the output. This gives grouped
   output, but the optimizations would never see the layers that the IR holds,
   and every step would inline and regroup the whole function.

2. **Layered normal form is the contract between the passes.** A function is in
   layered normal form if it is in PBC normal form (`verifyNormalForm`), every
   `pbc.ppr` is a member of a `pbc.layer` directly in the body, no operation
   lies between two `pbc.layer` operations in block order, and the layers pass
   `verifyLayers`. `pbc::verifyLayeredNormalForm` checks it, with an error on
   the first rotation outside a layer or on the first operation between two
   layers. Empty layers and wires on which no member acts are allowed; the
   passes remove them (decision 5). `pbc-group-layers` produces the form, and
   plain merging, the MCR step, absorption, and `splitLayer` keep it.

   Reasons for "no operation between layers":
   - The MCR step needs the window to be contiguous after it moves window
     rotations out of their layers. An operation between two layers could sit
     between them.
   - Regrouping inlines the layers. The rotations are then contiguous, so
     `checkReorderable` holds trivially and regrouping cannot fail in the middle
     of `pbc-mcr-merge`, which has no copy to restore.

3. **Regroup when stuck.** Both passes run the same loop:

   ```text
   prepare the input (decision 8)
   loop:
     merge within layers until no merge applies        (decision 7)
     pbc-mcr-merge only: read the explicit layering; if findMCRMergeStep
       finds a step, apply it and continue
     stop if regroupLayers changes nothing (the layers are the fixed point)
   ```

   Each merge lowers the number of non-Clifford rotations, and each step lowers
   the number of π/8 rotations by at least two. A regroup that changes the IR
   follows a merge or a step, except for the grouping of flat input, so there
   are at most `n + 1` regroups for `n` non-Clifford rotations. The loop stops
   only when the fixed-point layering allows no merge within a layer and no
   step, the end state of the flat passes, and the output holds the fixed-point
   layering. The results can differ from those of the flat passes, because the
   steps and merges come in another order; the tests assert the end-state
   guarantee and the known counts, not the path.

   Rejected: regroup after every N steps (a pass option), or never inside the
   pass. Regrouping only when stuck keeps the layers that the optimization
   creates for as long as they allow progress, and still keeps the end-state
   guarantee. An option can be added if a strategy needs it.

4. **The analysis reads the layers of the IR; regrouping is shared.**
   - `computeRotationLayering` has the kind `LayeringKind::Explicit`, which
     reads the layers from the `pbc.layer` operations in block order and
     requires every rotation in a layer. Both kinds compute the products. Only
     the fixed point also has the per-wire lists and the naive partition, whose
     scan compares rotations in pairs, so the explicit kind costs one linear
     pass over the function. `findMergeGroups` works on both: on the fixed
     point, its groups are every group of TMerge; on explicit layers, the groups
     within a layer. Rejected: a separate struct for explicit layers, which
     would need a second implementation of `matchMCRMergeStep`,
     `findMCRMergeStep`, and `findMergeGroups`.
   - `regroupLayers` is the grouping of `pbc-group-layers`, shared by all three
     passes. It changes nothing if the layers already hold the fixed point, so
     the stop test of decision 3 and the idempotence of `pbc-group-layers` are
     one rule. It checks everything that can fail before any change. Its
     dependence check counts each layer as one rotation on its qubits; this
     rejects every function whose inlined form `checkReorderable` rejects, and a
     few more, such as a register round trip on a wire on which no member of the
     layer acts. Inlining first would be exact, but could fail after a change.

5. **The MCR step works on the layers through split, inline, and regroup
   helpers.** _Replaced by [pbc-inlined-passes.md](pbc-inlined-passes.md): the
   step reorders inlined rotations, and `pruneLayers` no longer exists._
   `applyMCRMergeStep` requires layered normal form and the explicit layering;
   `Transforms/MCRMerge.h` lists its steps. The decisions behind them:
   - **The window becomes contiguous by splitting, not by reordering the
     function.** `splitLayer` gives each window rotation its own one-member
     layer, at the end of the first window layer and at the start of the later
     ones, and `inlineLayer` inlines these layers. Because no operation lies
     between layers, the window is then contiguous in the order that
     `matchMCRMergeStep` scans. One part per window rotation also keeps the
     parameter order for a caller's window that lists `A` and `B` against body
     order. The helpers move members without a copy, so the handles of the
     layering stay valid, and the cost is linear in the size of the two or three
     layers.
   - **The result is placed into layers before the merges** (decision 6),
     because `groupLayer` rejects Clifford members and a merge can leave a
     Clifford rotation in a layer. A partner precedes the window exactly when
     its layer is at most the layer of the first window rotation, and
     `mergeRotationGroup` accepts members in different layer bodies.
   - **After absorption, `pruneLayers` removes empty layers and the wires on
     which no member acts**, so that each layer acts on the qubits of its
     members, as `groupLayer` creates them. It scans all layers of the function:
     absorption can replace the layers that a rotation enters or leaves, so
     handles to the touched layers may not survive, and the scan is linear in
     the layer sizes. A step without an absorption prunes only the layers that
     it changed.

   Rejected: an MCR rewrite that rewires across layer bodies directly. It would
   duplicate the rewiring of `MultiProductCommutation.cpp` for each case of
   entering and leaving a body, where split and inline are tested helpers.

6. **Placement keeps the order and changes only the grouping.** After the
   rewrite, `R` lies between the layer directly before it (`P`, if any) and the
   layer directly after it (`N`, if any), which can be a layer other than the
   window's own layers if a split part was empty.
   1. The longest prefix of `R` whose rotations are non-Clifford and commute
      with each other and with every member of `P` joins `P` at its end.
   2. Of the rest, the longest suffix with the same property for `N` joins `N`
      at its start.
   3. Each maximal run of pairwise commuting non-Clifford rotations of what
      remains becomes a new layer (Litinski's naive partition). A Clifford
      rotation of a split stays flat until absorption.

   The order of the rotations never changes, so the layering stays valid. The
   commutation tests use the products of `layering`: the rewrite keeps the axes
   of the window rotations and changes only signs. A Clifford rotation that a
   later merge leaves in `P` or `N` has the axis of a member of its layer, so it
   commutes with the later members, as absorption requires
   (`advanceCliffordRotation`). The layer count can grow by up to two for each
   step; regrouping restores the fixed point when the pass is stuck.

   Rejected: put the rotations of `R` into new layers only. This grows the layer
   count by up to two even when `R` fits into the neighbours, and makes every
   Fig. 6 path depend on regrouping. Rejected: lists that may stop commuting, as
   in the authors' code. They break the `pbc.layer` contract and need the
   authors' guards.

7. **Plain merging within layers does not regroup.** _Still so, but on inlined
   rotations; dropping empty layers from the layering replaces the pruning
   ([pbc-inlined-passes.md](pbc-inlined-passes.md))._ `mergeWithinLayers` merges
   each group of one layer whose sum has fewer non-Clifford rotations, absorbs
   the Clifford remainders, and prunes the layers, until no merge applies. It
   takes the explicit layering of the function and keeps it up to date.
   Regrouping is left to the callers, so that `pbc-mcr-merge` can search for
   steps in the layers that the merges leave. The merge arithmetic and the skip
   rule of
   [rotation-layers decisions 10 and 11](pbc-rotation-layers.md#decisions) are
   unchanged; `reachesQubitEnd` sees through layers.

8. **Input of both passes.** _The accepted input is unchanged;
   `beginLayerOptimization` replaces `ensureLayeredNormalForm`
   ([pbc-inlined-passes.md](pbc-inlined-passes.md))._ `ensureLayeredNormalForm`
   accepts a function in layered normal form, unchanged, or a flat function in
   PBC normal form that passes `checkReorderable`, which it groups with
   `regroupLayers`. It checks before any change; other input fails with a
   diagnostic and without a change, for example layers with an operation between
   them. Flat input that `checkReorderable` rejects, such as a register round
   trip between two rotations or an allocation after a `qco.sink` between
   rotations, therefore fails in `pbc-reduce-layers` too, because its output
   must be grouped. The flat `pbc-reduce-layers` accepted such input and kept it
   flat, so the pass now supports less input than before. `pbc-group-layers`
   rejects such input as well, so in `pbc-simple-setup` these programs already
   fail at the `layers` stage. For the allocation, the qubit-reuse follow-up of
   [pbc-rotation-layers.md](pbc-rotation-layers.md#limitations-and-follow-ups)
   would lift this; for the register round trip, no change is planned. The other
   failure rules stay: `pbc-reduce-layers` keeps its copy and its skipped merges
   ([rotation-layers decisions 11 and 12](pbc-rotation-layers.md#decisions)),
   and `pbc-mcr-merge` works in place and reports a blocked absorption as an
   error ([MCR-merge decision 6](pbc-mcr-merge.md#decisions)).

9. **Counts and statistics.** `LayerReductionCounts` and `MCRMergeCounts` have
   `numRegroups`, the number of regroups that changed the IR, including the
   grouping of flat input, and both passes have the statistic `num-regroups`.
   `numLayersAfter` is the number of `pbc.layer` operations of the output, which
   equals the number of fixed-point layers (decision 3).

10. **Pipeline.** The stages of `pbc-simple-setup` are `qc`, `qco`, `pbc`,
    `absorbed`, `layers`, `reduced`, and `mcr-merge` (`Stage` in
    `Runtime/stages.h`), so reduction and MCR merging start from grouped input.
    For the `clifford-t` program, the π/8 counts of `absorbed`, `layers`,
    `reduced`, and `mcr-merge` are 6, 6, 4, and 4, the last three in two layers.
    The QASM export inlines layers, and the JSON export writes them.

## Validation

The oracles are those of the flat passes: the outcome distribution
(`test/OutcomeSimulator`, which applies `pbc.layer`) and the exact unitary for
merges without a Clifford part. Every pass result must pass
`verifyLayeredNormalForm` and `qco::verifyLinearity`, hold the fixed-point
layering (each `pbc.layer` equals one fixed-point layer, in order), and stay the
same in a second run and under `pbc-group-layers`.

`PBC_Harness/test/test_pbc_layers.cpp` (fixture `LayerTest`):

- `ExplicitLayeringReadsLayersAndRegroupRestoresFixedPoint`: Litinski's Fig. 6,
  grouped and split with `splitLayer` into one layer per rotation, has an
  explicit layering of six layers in block order. `regroupLayers` gives the two
  fixed-point layers, keeps the unitary, and reports a change; a second call
  reports none and keeps the IR.
- `LayeredNormalFormRequiresConsecutiveLayers`: `verifyLayeredNormalForm`
  accepts two consecutive layers and rejects a rotation outside a layer and a
  `qco.alloc` between two layers, each at `loc("offending")` and without a
  change; the explicit layering rejects the rotation outside a layer.

`PBC_Harness/test/test_pbc_layer_reduction.cpp` (fixture `LayerReductionTest`):

- Every outcome case and the 40 random programs run `reduceLayers` on flat input
  and on the same program grouped and split into one layer per rotation. Both
  results hold the fixed-point layering, keep the distribution, and have equal
  rotation counts per exponent and layer sizes; `numRegroups` is at least 1 for
  flat input, and for split input that is not the fixed point.
- `LayerReductionRejectedTest`: both passes reject a Clifford rotation, a
  register round trip, and an allocation after a sink without a change;
  `pbc-reduce-layers` rejects a `qtensor.extract` between two layers, which
  `pbc-group-layers` regroups.

`PBC_Harness/test/test_pbc_mcr_merge.cpp` (fixture `MCRMergeTest`):

- `runMergeWithMCR` runs every library case on flat input, on its fixed-point
  grouping, and on one layer per rotation; all three reach the same π/8 count.
- `RemovesAllRotationsOfFig6` reaches 0 rotations through the pass with each
  rewrite setting, from flat input, the fixed-point grouping, and one layer per
  rotation.
- `StepsKeepLayeredNormalForm` runs the strategy with single library calls on
  Fig. 6, the split cases, and the 30 random programs with each rewrite setting.
  After the grouping, each plain merging, each step, and each regroup, the
  function must pass `verifyLayeredNormalForm`, have no empty layer and no wire
  on which no member acts, and keep the distribution; each step removes at least
  two π/8 rotations.
- `AcceptsLayeredInput`: a single layer in the fixed point is accepted and stays
  unchanged. `RejectsUnsupportedInputWithoutChange` rejects two layers with a
  `qtensor.extract` between them. `KeepsProgramWithoutEnabledMerge` expects the
  output of `pbc-group-layers`.

Mutation checks:

1. Never regroup in `pbc-mcr-merge`: Fig. 6 from the fixed-point grouping stops
   at 4 rotations, and four other MCR tests fail.
2. Let placement join a rotation to `P` that anticommutes with a member:
   `verifyLayers` fails in `StepsKeepLayeredNormalForm`.
3. Skip `pruneLayers` (removed since then) after a step: the empty-layer and
   idle-wire checks of `StepsKeepLayeredNormalForm` fail.
4. Never regroup in `pbc-reduce-layers`: the outcome cases and the random
   programs fail, because the result is not the fixed point.

Commands, from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-simple-setup
ctest --preset release -L pbc-harness
build/release/PBC_Harness/test/pbc-harness-unittests --gtest_filter='*Layer*:*MCR*'
build/release/PBC_Harness/pbc-simple-setup --program=clifford-t --stage=mcr-merge
```

`pbc-simple-setup` deletes the previous contents of `PBC_Harness/outputs`. Copy
the directory elsewhere before ad hoc runs if its files matter.

Latest local result (14 December 2026, `release` preset with Clang 23 and LLVM
23.1 with assertions): all 248 harness tests pass, and each mutation check made
the listed tests fail. The mutation checks of
[MCR-merge Validation](pbc-mcr-merge.md#validation) still hold.
`pbc-simple-setup --program=clifford-t --stage=mcr-merge` gives the counts of
decision 10, and `inputs/fig8_input_clifford_t-synthesized.qasm`, the input of
Fig. 8 of the MCR paper, keeps its 8 π/8 rotations in four layers through
`reduced` and has none after `mcr-merge`. The pytest tests of `PBC_Harness/test`
pass. `clang-tidy` 23 with `mlir/.clang-tidy` reports nothing in the changed
harness sources and headers, apart from existing findings in the `NB_MODULE`
macro of `Python/module.cpp`. The four source gates pass by hand, and
`uvx prek run --files` passes on the changed files (see the harness lint notes
in [pbc-dialect.md](pbc-dialect.md#validation)). `uvx nox -s cpp-lint` was not
run, because its compile database has no harness sources.

## Limitations and follow-ups

- **Each step of `pbc-mcr-merge` still costs a pass over all rotations.**
  _Partly done in [pbc-inlined-passes.md](pbc-inlined-passes.md): the placement
  builds no map, and an absorption updates the products without a new layering.
  `findMergeGroups` still reads all layers._ A step that absorbs no Clifford
  rotation updates the layering from the layers that it changed
  ([pbc-merge-layering-cost.md](pbc-merge-layering-cost.md)), as the exchanges
  of `pbc-mcr-sweep` do. But the placement still builds a map of the handles of
  all rotations, `findMergeGroups` reads all layers, and an absorption requires
  a new layering, because it conjugates later rotations.
- **The paper's sweep schedule** changes the layers in place, as the authors'
  code does, in the pass `pbc-mcr-sweep` ([pbc-mcr-sweep.md](pbc-mcr-sweep.md)).
- **Local compaction.** Moving a layer's members into the layer before it, where
  they commute with all members, would delay regrouping. Litinski's move rule
  does this; it is not needed for correctness.
- **Other producers of layers.** A hardware-aware split (RELIQ) keeps layered
  normal form, but a later reduction or MCR pass regroups when stuck and undoes
  the split. A pipeline must split after the optimizations.
- **`pbc-group-layers` keeps its copy.** `regroupLayers` checks its input before
  any change, so the copy of `transformRotationsOnCopy` is no longer needed for
  this pass; it only costs one clone of each function.

## References

- Y. Mori, H. Hakoshima, and K. Fujii, "Nontrivial multi-product commutation
  relation toward reducing T-count in sequential Pauli-based computation", PRX
  Quantum 7, 020345 (2026),
  [doi:10.1103/qw5z-3bwz](https://doi.org/10.1103/qw5z-3bwz),
  [arXiv:2509.20052](https://arxiv.org/abs/2509.20052). Figure numbers refer to
  arXiv v3.
- D. Litinski, "A Game of Surface Codes: Large-Scale Quantum Computing with
  Lattice Surgery", Quantum 3, 128 (2019),
  [arXiv:1808.02892](https://arxiv.org/abs/1808.02892). Layers, the greedy
  algorithm, and Fig. 6.
