# MCR merge steps (`pbc-mcr-merge`)

Status: complete. Validated locally; no hosted CI builds the harness. The
comparison with the paper's Table 1 is deferred; it and the other items under
[Limitations and follow-ups](#limitations-and-follow-ups) are open. Builds on
[pbc-absorption-steps.md](pbc-absorption-steps.md) and
[pbc-mcr-rewrites.md](pbc-mcr-rewrites.md).
[pbc-layered-optimization.md](pbc-layered-optimization.md) later moved the step
and the strategy onto the `pbc.layer` operations and changed decisions 3, 5, 7,
8, 9, 10, and 11; this record describes the result.
[pbc-inlined-passes.md](pbc-inlined-passes.md) later replaced how a step changes
the layers (decision 5) and the state after a failure (decision 6): inside the
pass, the rotations are inlined, and a `RotationLayering` holds the layers.

## Outcome and scope

The rewrites StandardMCR and EndpointMCR of
[pbc-mcr-rewrites.md](pbc-mcr-rewrites.md) exchange two pairs of π/8 rotations
by the multi-product commutation relation (MCR). An exchange alone does not
lower the T count. It pays off when it brings a rotation next to another
rotation with the same axis, so that the two merge.

The harness now has the _MCR merge step_. One step:

1. applies one MCR rewrite;
2. merges each pair of rotations that the rewrite brings together;
3. absorbs the Clifford rotations that the split and the merges create.

A step applies only if it enables at least one merge. One simple strategy uses
the step: find the first step in a fixed search order, apply it, merge as
`pbc-reduce-layers` does, and repeat; regroup to the fixed-point layers when
nothing applies, and stop when the fixed point allows nothing either. The pass
`pbc-mcr-merge` and the library function `pbc::mergeWithMCR` run this strategy.
The functions that match and apply one step are public, so that a later analysis
can choose the steps in another way.

| Path                                          | Contents                                                                                                                          |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `PBC_Harness/Transforms/MCRMerge.{h,cpp}`     | `matchMCRMergeStep`, `findMCRMergeStep`, `applyMCRMergeStep`, `mergeWithMCR`, and the pass                                        |
| `PBC_Harness/Transforms/ReduceLayers.{h,cpp}` | The shared merge code: `Angle`, `AngleSum`, `sumAngles`, `mergeRotationGroup`, `mergeWithinLayers`                                |
| `PBC_Harness/Transforms/Passes.td`            | The description of `pbc-mcr-merge` (def `MergeWithMCR`), the reference for its behavior, input, and failures                      |
| `PBC_Harness/test/test_pbc_mcr_merge.cpp`     | The tests of the step and the pass (fixture `MCRMergeTest`)                                                                       |

`pbc-simple-setup` runs the pass in its last stage, `mcr-merge`, after
`reduced`. [pbc-mcr-padding.md](pbc-mcr-padding.md) later added identity padding
as a third kind of step (`rewrites=padded`, off by default). Out of scope: the
paper's sweep schedule, steps that pay off only after several exchanges,
rotations with `k ≠ 3`, and functions that return qubits (decision 6). The
[follow-ups](#limitations-and-follow-ups) describe these.

## Background

[pbc-mcr-rewrites.md](pbc-mcr-rewrites.md#background) defines the conventions,
the relation, and the four cases of the two rewrites. Layers are the `pbc.layer`
operations of the function. At the fixed point of
`pbc::computeRotationLayering`, they equal the paper's T layers (Definition 1),
as
[pbc-rotation-layers.md](pbc-rotation-layers.md#litinskis-algorithm-and-its-fixed-point)
shows.

### Why the windows come from adjacent layers

A rewrite needs its four rotations next to each other. Consider StandardMCR with
`A`, `B` in layer ℓ and `C`, `D` in layer ℓ+1. A rotation `X` that has to stay
between `A` and `C` needs a chain `A → X → C` of anticommuting rotations, which
would force `ℓ < layer(X) < ℓ + 1`. So the other rotations of layer ℓ can move
before `A` and `B`, and the other rotations of layer ℓ+1 after `C` and `D`, by
exchanges of commuting rotations. For EndpointMCR with `C` in layer ℓ−1 and `D`
in layer ℓ+1, a chain `C → X → D` forces `X` into layer ℓ. This is why
EndpointMCR needs exactly the two rotations `A` and `B` in the middle layer.

### The paper's MCR compiler and the authors' code

Algorithm 2 repeats a fixed number of times: partition the rotations into T
layers, run one sweep of one rewrite (StandardMCR on each pair of adjacent
layers, or EndpointMCR on each triple), and merge equal axes and extract the
Clifford rotations ("MergeAndExtract"). Each step applies the first match it
finds, whether or not a merge follows. The two rewrites alternate, starting and
ending with EndpointMCR.

The authors' code ([yforest-osaka/mcr](https://github.com/yforest-osaka/mcr) at
`4ab1e75`, `mcr/mcr_optimize.py`, read on 11 December 2026) differs from the
pseudocode:

- **A sweep changes the layer lists in place, and the next step uses the changed
  list.** After a StandardMCR step at pair j, list j+1 is `A, B` followed by the
  rest of layer j+1, and its members need not commute. `mcr_swap` then skips
  pair j+1. `three_layer_nontrivial_swap` skips triple j+2 when the changed
  right list does not commute. The pseudocode omits this check. Without it, a
  later step can choose two rotations that cannot move to the end of their list,
  and the rewrite is then wrong.
- **A guard protects merges.** After a StandardMCR step at pair j, if the
  changed list j+1 commutes and shares an axis with list j+2, `mcr_swap` skips
  pair j+2. Without the guard, on Fig. 6 the second exchange moves the second
  `XX`, `YY` pair away from the first again, and nothing merges.
- **Schedule.** `optimize_data_loop` runs one EndpointMCR sweep and then three
  rounds of StandardMCR and EndpointMCR, seven sweeps in total, with merging to
  a fixed point after each. `full_optimization` repeats this up to three times
  with identity padding.
- **Cliffords.** The code collects the Clifford rotations of splits and merges
  into a separate Clifford circuit at the front of the output.

The sweep needs the guards and the fixed iteration count because a rewrite alone
gains nothing and the relation is symmetric: after an exchange, the two pairs
satisfy it again. The step here applies a rewrite only together with the merges
it enables, so neither is needed (decision 1). The repository has no license
file, so neither its code nor its data may be copied into this repository. A web
search on 11 December 2026 found no MCR implementation in Catalyst, tket, or
Qiskit.

## Decisions

1. **A step is an exchange with its merges and absorptions, and it applies only
   if it enables a merge.** Two π/8 rotations with one axis merge into a π/4
   rotation or cancel, so each step removes at least two π/8 rotations. A loop
   of steps therefore ends, although the relation is symmetric, without sweeps,
   guards, or an iteration count. Every step leaves the function in layered
   normal form, so the layers stay valid between steps, and any strategy can
   choose the next step.

2. **Plain functions, not an MLIR `RewritePattern`.** A step matches on the
   layering of the whole function, which every step changes. A pattern rooted at
   one operation would have to recompute the layering for each match attempt. A
   pattern-based pass can still use the absorption pattern of
   [pbc-absorption-steps.md](pbc-absorption-steps.md).

3. **Windows come from adjacent layers of the layering.** The pass first reads
   the layers of the `pbc.layer` operations (`computeRotationLayering` with
   `LayeringKind::Explicit`) and then keeps them up to date. They need not be
   the fixed point. The argument of
   [Background](#why-the-windows-come-from-adjacent-layers) uses only that the
   members of a layer commute and that the layers execute in order, so it holds
   for every valid layering
   ([pbc-layered-optimization.md](pbc-layered-optimization.md)).
   - StandardMCR: `A`, `B` in layer ℓ, `C`, `D` in layer ℓ+1.
   - EndpointMCR: layer ℓ contains exactly `A` and `B`, `C` is in layer ℓ−1, and
     `D` in layer ℓ+1.

   All four rotations have `k = 3`, as in the paper. `pbc::getMultiProductSign`
   on the products of the layering tests the relation, and the signs of the
   rotations select the direct case or the split case.

4. **A step enables a merge exactly when a scan from a π/8 rotation of the
   result finds a partner.** The step executes an order of all rotations: the
   layers in order, each in program order, except that the window is contiguous.
   StandardMCR puts `A`, `B` at the end of layer ℓ and `C`, `D` at the start of
   layer ℓ+1. EndpointMCR puts `C` at the end of layer ℓ−1 and `D` at the start
   of layer ℓ+1. The rewrite then replaces the window in this order. Two
   rotations can merge exactly when no rotation between them anticommutes with
   their common axis. This is the condition of `pbc::findMergeGroups`, and
   `mergeRotationGroup` relies on it.

   Before any change, `matchMCRMergeStep` walks this order with the window
   replaced by its result. A scan from a rotation `R` stops at the first
   rotation that anticommutes with `R`. The Clifford rotation of a split counts
   as a rotation: `A_{π/4}` anticommutes with `C` and `D` and stops their scans,
   and `C_{π/4}` commutes with `D`. The first rotation with the axis of `R` is
   the partner if it has `k = 3`. Only these scans can find a partner:

   | Rewrite and case        | Window after the step        | Scans that can find a partner                    |
   | ----------------------- | ---------------------------- | ------------------------------------------------ |
   | StandardMCR, `D = −ABC` | `C, D, A, B`                 | `C`, `D` backward; `A`, `B` forward              |
   | StandardMCR, `D = +ABC` | `A_{π/4}, C, D, A_{−π/8}, B` | `A_{−π/8}`, `B` forward                          |
   | EndpointMCR, `D = +ABC` | `D, A, B, C`                 | `D` backward; `C` forward                        |
   | EndpointMCR, `D = −ABC` | `C_{π/4}, D, A, B, C_{−π/8}` | `D` backward, past `C_{π/4}`; `C_{−π/8}` forward |

   Every other scan stops inside the window, at a rotation that anticommutes
   with `R`, and before the rewrite every scan in the table stopped there too.
   So the scans find exactly the merges that the step enables. Each partner pair
   has two π/8 rotations, so its merge always removes both.

   The implementation scans both directions from every π/8 rotation of the
   result instead of encoding the table. This finds the same partners, and the
   split's Clifford rotation then really stops a scan (`C` backward in the
   StandardMCR split), so a defect there makes a test fail (mutation check 1).

5. **Applying a step to the layers.** _The order of the rotations, the placement
   rules of item 3, and the order of the merges and absorptions are current. The
   means are not: the step reorders inlined rotations instead of splitting
   layers, decides the placement before the rewrite, and updates the layering
   without reading the IR ([pbc-inlined-passes.md](pbc-inlined-passes.md))._
   `applyMCRMergeStep` requires layered normal form and the explicit layering
   ([pbc-layered-optimization.md](pbc-layered-optimization.md), decisions 5 and
   6):
   1. it makes the window contiguous in the order of decision 4: `splitLayer`
      gives each window rotation its own layer, at the end of the layer of the
      first window rotation and at the start of the later layers, and
      `inlineLayer` inlines these layers. No other operation lies between two
      layers, so the window is then contiguous;
   2. calls `applyStandardMCR` or `applyEndpointMCR` on the window;
   3. places the result into layers without changing its order: the longest
      prefix of non-Clifford rotations that commute with each other and with the
      layer before joins it, the longest such suffix joins the layer after, and
      each maximal run of the other pairwise commuting non-Clifford rotations
      becomes a new layer. The Clifford rotation of a split stays flat;
   4. merges each partner pair with `mergeRotationGroup`, the two members in
      program order, also across layer bodies. One merge does not invalidate
      another: the sum takes the place of a member with the same axis, so every
      rotation between the members of another pair still commutes with that
      pair's axis;
   5. absorbs the Clifford rotation of the split and the Clifford remainders of
      the merges with `absorbCliffordRotations`, which handles the last one
      first ([pbc-absorption-steps.md](pbc-absorption-steps.md#decisions)). This
      order matters: in the EndpointMCR split case, the remainder of `D` and its
      partner can precede `C_{π/4}`;
   6. removes the empty layers and the wires on which no member acts
      (`pruneLayers`), after an absorption from all layers and otherwise from
      the changed ones, and updates the layering (decision 9).

   Two π/8 rotations sum to `±π/4` or to nothing, never with the factor
   `P_π = −I`, so a step adds no global phase; the code asserts this.
   `splitLayer`, `inlineLayer`, and `groupLayer` move the members without a
   copy, so the partner handles stay valid. The rewrite returns new handles for
   the window.

6. **No copy; a failed absorption is an error.** The step and the pass change
   the function in place, without `transformRotationsOnCopy`. The input contract
   requires that every qubit end in the function after its measurements: at
   `qco.sink`, `qco.reset`, or in a register that the program deallocates.
   Programs that `qco-to-pbc` converts from QC programs meet it, and in them
   absorption cannot be blocked. If absorption fails anyway, the input breaks
   the contract, for example a function that returns a qubit, or the code has a
   defect. The pass then reports the absorption diagnostics and fails. The
   function keeps its outcome distribution in this state, because the exchange
   and the merges are exact and every absorption step keeps the outcomes, but it
   is not in normal form and has no `pbc.layer`
   ([pbc-inlined-passes.md](pbc-inlined-passes.md)).

7. **The input is layered or flat, and the checks run before any change.**
   `mergeWithMCR` accepts a function in layered normal form
   (`pbc::verifyLayeredNormalForm`) or a flat function in PBC normal form that
   passes `pbc::checkReorderable`, which it groups first
   (`pbc::beginLayerOptimization`;
   [pbc-layered-optimization.md](pbc-layered-optimization.md), decision 8).
   Other input, for example layers with another operation between them, fails
   with a diagnostic and without a change, because there is no copy to restore.
   This record first required flat input and recomputed the fixed point after
   each step; the layered step replaced that.

8. **Shared merge code.** `Angle`, `AngleSum`, `sumAngles`, and
   `mergeRotationGroup` (formerly the private `mergeGroup`) are in `mlir::pbc`
   and declared in `ReduceLayers.h`. The merge loop of `pbc-reduce-layers` is
   public as `mergeWithinLayers(func, layering, rewriter, counts)`. It requires
   layered normal form and its explicit layering, merges within the layers of
   the layering until no merge applies, keeps the layering up to date, and fails
   after a partial rewrite if absorption fails. `reduceLayers` copies the
   function and runs the loop of decision 9 without steps.

9. **The strategy: plain merging and the first step, regrouping when stuck.**

   ```text
   check the input and group a flat function (decision 7)
   layering = the explicit layering of func
   loop:
     mergeWithinLayers(func, layering)               // updates layering
     step = findMCRMergeStep(layering, options)
     if there is a step:
       applyMCRMergeStep(func, layering, step)       // updates layering
       continue
     stop if regroupLayers(layering) changes nothing // updates layering
   write the layers into func
   ```

   No step reads a new layering from the IR
   ([pbc-inlined-passes.md](pbc-inlined-passes.md)).

   Plain merging after each step finds merges that absorption creates. A
   Clifford rotation conjugates only the rotations after it, so one of them can
   gain a partner before it, as in `pbc-reduce-layers`. The steps work on the
   layers that the previous steps leave, which need not be the fixed point; the
   pass regroups only when neither a merge nor a step applies, and stops when
   the fixed point allows neither
   ([pbc-layered-optimization.md](pbc-layered-optimization.md), decision 3).
   Each step removes at least two π/8 rotations and plain merging adds none, so
   there are at most `T/2` steps for `T` π/8 rotations in the input, and a
   regroup that changes the IR follows a merge or a step.

   Search order: for ℓ = 0, 1, …, first the StandardMCR windows of layers ℓ and
   ℓ+1, then the EndpointMCR windows with middle layer ℓ+1. For StandardMCR, the
   pairs `(A, B)` of layer ℓ come in lexicographic order of their positions in
   the layer, and `C` runs over layer ℓ+1 in order. `D` is the first π/8
   rotation of layer ℓ+1 after `C` with the axis of `ABC`, found in a map from
   axis to the π/8 rotations of the layer (`DenseMapInfo<BitVector>`). For
   EndpointMCR, `A` and `B` are the two middle members, `C` runs over layer ℓ,
   and `D` is the first π/8 rotation of layer ℓ+2 with the axis of `ABC`. The
   first window that `matchMCRMergeStep` accepts wins. Restricting `D` to π/8
   rotations changes nothing after plain merging, which merges every group with
   one axis in a layer.

   Cost of one search: `O(Σ_ℓ m_ℓ²·m_{ℓ+1}·W/64)` for the relation tests, where
   `m_ℓ` is the size of layer ℓ and `W` the number of wires, plus at most
   `O(n·W/64)` for the scans of each window that satisfies the relation, with
   `n` rotations. A scan reads only the rotations up to the one that stops it.
   Each step adds the splits of two or three layers, the placement, which is
   linear in the sizes of the neighbouring layers, and the absorption. This is
   acceptable for the paper's benchmark sizes (at most five qubits and about 300
   rotations); it is not measured.

10. **API and code layout.** `Transforms/MCRWindows.h` declares `MCRRewrite` and
    the window type `MCRWindow`, which `pbc-mcr-sweep` shares.
    `Transforms/MCRMerge.h` declares `MCRMergeOptions`, `MCRMergeCounts`, and
    the four functions `matchMCRMergeStep`, `findMCRMergeStep`,
    `applyMCRMergeStep`, and `mergeWithMCR`. A step holds the rewrite, the
    window as indices into `RotationLayering::rotations` in the parameter order
    of the rewrite, whether the rewrite splits a rotation, and for each enabled
    merge the window position of the rotation (for a split, its rest) and the
    index of its partner.

    `matchMCRMergeStep` checks decisions 3 and 4 for a window that the caller
    chooses and does not change the IR. A later analysis can use it in place of
    `findMCRMergeStep`, on any valid layering. `applyMCRMergeStep` requires a
    function in layered normal form and a step that one of the two returned for
    its explicit layering, with no change to the IR since. It fails only if
    absorption fails or the code has a defect, with a diagnostic.
    `MCRMergeOptions` selects the rewrites. `MCRMergeCounts` follows
    `LayerReductionCounts`. `Transforms/MCRMerge.cpp` also holds the pass and
    belongs to `PBCHarnessTransforms`.

11. **The pass `pbc-mcr-merge`.**
    - The TableGen def is `MergeWithMCR`. A def named `MCRMerge` would generate
      a pass options struct `MCRMergeOptions` that collides with the library
      struct.
    - Option `rewrites`: a list of `standard` and `endpoint`, default both. With
      one rewrite, the search skips the windows of the other. This measures the
      effect of each rewrite, and the tests check each one through the pass. Any
      other value fails the pass with a diagnostic and no change. The option is
      a list of strings, not of `MCRRewrite`: in MLIR 23.1, `Pass::ListOption`
      parses each element with a separate parser that never receives the names
      of `cl::values`, so an enum list option compiles but rejects every value
      ("Cannot find option named 'standard'"). An enum list becomes possible
      when `Pass::ListOption` applies `cl::values` to its element parser.
    - On success, the result is in layered normal form, with one fixed-point
      layer in each `pbc.layer`. Each step removes at least two π/8 rotations,
      and no step adds one. The measurement outcomes and their probabilities
      stay the same. The unitary is not kept when a Clifford rotation is
      absorbed, as in `pbc-reduce-layers`. The layer count can grow, because the
      steps target the T count, the only count that the paper reports.
    - Failure: decisions 6 and 7.
    - Statistics and counts: rotations and fixed-point layers before and after,
      StandardMCR and EndpointMCR steps, splits, merges of steps, plain merges,
      and regroupings that changed the IR.

## Validation

The oracle is the outcome distribution (`test/OutcomeSimulator`, at most five
qubits) of measured programs. Every result must pass `verifyLayeredNormalForm`
and `qco::verifyLinearity`, hold one fixed-point layer in each `pbc.layer`, and
not have more π/8 rotations than the input. Each library run also starts from
the program grouped into its fixed-point layers and split into one layer per
rotation, which must reach the same π/8 count
([pbc-layered-optimization.md](pbc-layered-optimization.md#validation)).
The library runs also check that each step removes at least two π/8 rotations
and that a disabled rewrite takes no step. The exact unitary of each rewrite is
tested in [pbc-mcr-rewrites.md](pbc-mcr-rewrites.md#validation).

Cases in `PBC_Harness/test/test_pbc_mcr_merge.cpp` (fixture `MCRMergeTest`):

1. **Fig. 6** (`RemovesAllRotationsOfFig6`). Two measured qubits with
   `XX, YY, XY, YX, XX, YY, XY, YX`, all `+π/8`. `pbc-reduce-layers` alone keeps
   all 8 rotations: four layers, none with equal axes. The pass reaches 0, as
   Fig. 8 shows, with `rewrites=standard`, `rewrites=endpoint`, no option, and
   `rewrites=standard,endpoint`, and keeps the distribution. The paths:
   - StandardMCR exchanges the first two layers, and `XX` and `YY` merge with
     the third layer. Absorbing the two π/4 rotations turns the last layer into
     `±YX, ±XY`, which merges with the new first layer.
   - EndpointMCR around the second layer splits `XX`. `YY` merges with the first
     layer, and the rest of `XX` cancels against the third. The two Clifford
     rotations conjugate the second and fourth layer alike, so they merge.
2. **An MCR identity next to a rotation** (`RemovesMCRIdentityAfterRotation`).
   This is Algorithm 4 without the exchange step, the benchmark of Table 2.
   Three measured qubits carry `P, A, B, C, D, −A, −B, −C, −D` with `P = XIX`,
   `A = ZZI`, `B = IZZ`, `C = IXI`, `D = −ZXZ`, so `D = −ABC`. `P` anticommutes
   with `A` and `B`, and `ABP` has the axis `YIY`, which no later layer
   contains, so no window with `P` matches. `pbc-reduce-layers` alone keeps 9
   rotations; each rewrite alone leaves only `P`, without a split.
   - StandardMCR exchanges layers 1 and 2. Then `A` and `B` cancel against `−A`
     and `−B`, and plain merging cancels `C` and `D`.
   - EndpointMCR finds `A` in layer 1, the middle layer `{C, D}`, and `−B` in
     layer 3, because `CDA = −B`. It exchanges `A` and `−B` directly, so `A` and
     `B` cancel, and plain merging cancels `C` and `D`.
3. **Split cases** (`SplitsKeepOutcomeDistribution`,
   `SplitCliffordRotationStopsScan`). Fig. 6 with the first `YX` negated and
   case 2 with `D` negated (StandardMCR), and case 2 with `−B` negated
   (EndpointMCR): the counts report a split, the T count drops, and the
   distribution stays the same. One StandardMCR variant inserts `Q = IXI`, with
   the axis of `C`, in layer 0. `matchMCRMergeStep` on the window `A, B, C, D`
   must report a split and no merge with `Q`, because `A_{π/4}` stops the scan
   from `C`.
4. **No enabled merge** (`KeepsProgramWithoutEnabledMerge`). `XX, YY, XY, YX`
   and `XX, XY, YX, YY` on two measured qubits: the rewrite applies to the
   window, but `matchMCRMergeStep` returns nothing, `mergeWithMCR` takes no
   step, and the module equals the output of `pbc-group-layers`
   (`areModulesStructurallyEquivalent`).
5. **Random programs** (`RandomProgramsKeepOutcomeDistribution`, 30 seeds of
   `std::mt19937`). Three or four measured qubits, three to six random π/8
   filler rotations, and one or two inserted identities
   `A, B, C, D, −A, −B, −C, −D` with random signed products on three random
   qubits; a third have `D` negated, so they are not identities and split. In
   half of the programs, a random order that keeps every anticommuting pair in
   order hides the identities among the fillers, as the exchange step of
   Algorithm 4 does. Each program runs with each rewrite alone and with both,
   and keeps the distribution. Across the seeds, each rewrite and a split apply
   at least once.
6. **Rejections** (`RejectsUnsupportedInputWithoutChange`,
   `RejectsUnknownRewrite`). An error at `loc("offending")` and an unchanged
   module for a Clifford rotation in the input (not normal form), a
   `qtensor.extract` between two layers (not layered normal form), and a
   register round trip between two rotations (`checkReorderable`). An unknown
   value of `rewrites` fails with a diagnostic that names it, and the module
   stays unchanged.
7. **Contract violation** (`FailsWhenSplitCannotBeAbsorbed`). Fig. 6 with the
   first `YX` negated on returned qubits, with `rewrites=standard`: the pass
   fails with the absorption error on the Clifford rotation of the split `XX`.

Mutation checks:

1. Let the Clifford rotation of a split not stop scans: cases 3 and 5 fail.
2. Apply windows without an enabled merge: case 4 fails. Other cases can then
   loop forever, so run this mutation with the filter
   `*KeepsProgramWithoutEnabledMerge*` and a timeout.
3. Skip the absorption of a step: the normal-form check fails, as the assertion
   at the end of `mergeWithMCR` in builds with assertions and as the test's
   `verifyLayeredNormalForm` check otherwise.

Commands, from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests
ctest --preset release -L pbc-harness
build/release/PBC_Harness/test/pbc-harness-unittests --gtest_filter='*MCR*'
```

Latest local result (14 December 2026, `release` preset with Clang 23 and LLVM
23.1 with assertions): all harness tests pass. Each mutation check made the
listed cases fail, also after the step moved onto the layers
([pbc-layered-optimization.md](pbc-layered-optimization.md#validation)).
`clang-tidy` with `mlir/.clang-tidy` reports nothing in the changed sources and
headers, and `uvx pre-commit run --files` passes on the changed files (see the
harness lint notes in
[pbc-dialect.md](pbc-dialect.md#validation)).

## Limitations and follow-ups

- **Comparison with the paper.** Done in
  [pbc-mcr-benchmark.md](pbc-mcr-benchmark.md#results) on all published
  programs. On the data of Table 1, `pbc-reduce-layers` alone gives the TMerge
  column (32.68 for `n = 2`, 295.96 for `n = 5`). `pbc-mcr-merge` leaves 2.36,
  6.10, 3.44, and 1.44 π/8 rotations on average for `n = 2, …, 5`, where the
  authors' compiler leaves 1.00 to 1.16, and reaches the optimum on every
  program from `n = 6` to 9, where the authors' compiler misses it on one to
  four programs for each `n`. `rewrites=standard,endpoint,padded` lowers four of
  the 1 600 programs.
- **Steps that pay off later.** The search finds only windows that enable a
  merge at once. It misses windows whose merge appears only after several
  exchanges, or only after the Clifford rotation of a split conjugates the later
  rotations. A later analysis can test such windows with `matchMCRMergeStep`
  extended by a lookahead.
- **The paper's sweep schedule** is the pass `pbc-mcr-sweep`
  ([pbc-mcr-sweep.md](pbc-mcr-sweep.md)), a second strategy over the same
  rewrite functions with the authors' guards (see
  [Background](#the-papers-mcr-compiler-and-the-authors-code)). On the random
  programs of the tests, it leaves 216 of 522 π/8 rotations, where this pass
  leaves 214.
- **Identity padding** (Sec. III.3; `attempt_mcr_retry` in the authors' code):
  padded steps, see [pbc-mcr-padding.md](pbc-mcr-padding.md). Padding that pays
  off only in later steps is open there.
- **Larger middle layers for EndpointMCR.** Padded steps cover them: an
  EndpointMCR window is a padded window whose pad merges with `D`, and the
  middle layer of a padded window can have any size, see
  [pbc-mcr-padding.md](pbc-mcr-padding.md#endpointmcr-is-a-padded-standardmcr).
- **Other angles.** The direct exchanges hold for any angle shared within each
  pair, and the merge arithmetic of `pbc-reduce-layers` handles mixed exponents.
  Partners with `k ≠ 3` then need the check that the sum has fewer non-Clifford
  rotations.
- **Functions that return qubits.** A check with `pbc::reachesQubitEnd` could
  skip the windows whose Clifford rotations cannot be absorbed.
- **Layer count.** The pass can increase the T depth. A T-depth-aware variant
  would need a criterion that the paper does not give.

## References

- Y. Mori, H. Hakoshima, and K. Fujii, "Nontrivial multi-product commutation
  relation toward reducing T-count in sequential Pauli-based computation", PRX
  Quantum 7, 020345 (2026),
  [doi:10.1103/qw5z-3bwz](https://doi.org/10.1103/qw5z-3bwz),
  [arXiv:2509.20052](https://arxiv.org/abs/2509.20052). Section, algorithm,
  figure, and table numbers in this record refer to arXiv v3 (1 June 2026).
- Authors' implementation:
  [github.com/yforest-osaka/mcr](https://github.com/yforest-osaka/mcr), commit
  `4ab1e75`, read on 11 December 2026. No license file.
- Y. Mori, H. Hakoshima, K. Sudo, T. Mori, K. Mitarai, and K. Fujii, "Quantum
  circuit unoptimization", Phys. Rev. Research 7, 023139 (2025). The benchmark
  construction of Algorithm 4.
- D. Litinski, "A Game of Surface Codes: Large-Scale Quantum Computing with
  Lattice Surgery", Quantum 3, 128 (2019),
  [arXiv:1808.02892](https://arxiv.org/abs/1808.02892). Layers and the angle
  convention.
