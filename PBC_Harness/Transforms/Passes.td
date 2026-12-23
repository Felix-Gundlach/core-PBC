// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef PBC_HARNESS_TRANSFORMS_PASSES_TD
#define PBC_HARNESS_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

// The statistics that every layer optimization reports
// (`pbc::LayerOptimizationCounts`).
defvar PBC_LayerOptimizationStatistics =
    [Statistic<"numRotationsBefore", "num-rotations-before",
               "Number of rotations in the input">,
     Statistic<"numRotationsAfter", "num-rotations-after",
               "Number of rotations in the output">,
     Statistic<"numLayersBefore", "num-layers-before",
               "Number of fixed-point layers of the input">,
     Statistic<"numLayersAfter", "num-layers-after",
               "Number of fixed-point layers of the output">,
     Statistic<"numRegroups", "num-regroups",
               "Number of regroupings to the fixed-point layering that changed "
               "the layers">,
];

def AbsorbCliffordRotations
    : Pass<"pbc-absorb-clifford-rotations", "mlir::ModuleOp"> {
  let summary = "Move Clifford rotations to the end of their qubits and "
                "remove them";
  let description = [{
    Moves every Pauli or Clifford rotation, that is every `pbc.ppr` with an
    angle exponent `k ≤ 2`, past the later Pauli product measurements and
    non-Clifford rotations on its qubits, and removes it where all its qubits
    end. This is the Clifford elimination of Litinski's "A Game of Surface
    Codes" (arXiv:1808.02892, Sec. 1). For a Clifford+T program the result
    contains only `pbc.ppr` with `k ≥ 3` and `pbc.ppm`, among the quantum
    operations of the input.

    The pass keeps the measurement outcomes and their joint probabilities. It
    does not keep the final state or the unitary: a removed rotation changes
    qubits that the program discards.

    Let `U = P_{sπ/2^k}` be the Clifford rotation and `Q = s'·P'` the signed
    product of the next operation. `U` followed by an operation on `Q` equals
    an operation on `U†QU` followed by `U`, where

    | `U`                 | `P`, `P'` commute | `P`, `P'` anticommute |
    | ------------------- | ----------------- | --------------------- |
    | `P_{sπ/4}`, `k = 2` | `Q`               | `i·s·P·Q`             |
    | `P_{sπ/2}`, `k = 1` | `Q`               | `-Q`                  |

    A measurement of `Q` becomes a measurement of `U†QU` with the same
    outcome, and a rotation `Q_θ` becomes `(U†QU)_θ`. Conjugation creates no
    global phase, so `qco.gphase` operations stay unchanged.

    The pass handles the Clifford rotations from the last to the first. The
    next operation of a rotation is the first operation in block order that
    uses one of its qubit results, is in the same block, and is a `pbc.ppm`, a
    `pbc.ppr` with `k ≥ 3`, or a `pbc.layer`. The changed operation acts on
    its old qubits in operand order, also where its new letter is `I`. For
    `i·s·P·Q`, it also acts on the other qubits of the rotation, after its old
    qubits. The rotation then follows it. Operations between the rotation and
    the next operation that depend on the rotation move after the rotation,
    in their order. A Clifford rotation never moves past another one.

    A rotation moves through a `pbc.layer` in steps. It enters the layer: the
    layer gains a wire for each qubit of the rotation that it does not use,
    the rotation moves to the start of the body, and the operations that
    depend on the rotation move after the layer. In the body, the rotation
    moves past the members as past other non-Clifford rotations. When all its
    qubits reach `pbc.yield`, it leaves the layer and continues directly after
    it, and the layer loses the wires on which only the rotation acted. A
    Pauli or Clifford rotation in a layer body, such as the Clifford rotation
    of a merge, starts where it is.

    All members of a layer are conjugated by the same rotation, so they still
    commute in pairs, and the layer keeps its members and their angles. A
    member that anticommutes with the rotation also acts on the other qubits
    of the rotation, so the layer can act on more qubits. A rotation that
    starts in a body conjugates only the members after it, so the layer stays
    valid only if the rotation commutes with each of them. The result passes
    `pbc::verifyLayers` under these conditions, but it need not be the
    fixed-point layering of `pbc-group-layers`: the rotations before a
    Clifford rotation do not change, so a later member can start to commute
    with a whole earlier layer. Run `pbc-group-layers` again if the fixed
    point matters.

    Before a rotation moves, it drops its qubits with the letter `I`. A Pauli
    or Clifford rotation whose letters are all `I` is a global phase, and the
    pass removes it.

    A qubit ends where its value is used by `qco.sink`, by `qco.reset`, or by
    a `qtensor.insert` at a constant index whose register reaches
    `qtensor.dealloc` through inserts and extracts at other constant indices
    only. The user must be in the block of the rotation. Function results,
    calls, region operations, and dynamic indices do not end a qubit. The pass
    removes a rotation when all its qubits end.

    The pass requires verified IR, runs `qco::verifyLinearity` first, and
    fails if the check fails. It fails with a diagnostic and does not change
    the IR if a Pauli or Clifford rotation is neither directly in the body of
    a `func.func` nor in a `pbc.layer` there, for example in a `qco.if` branch
    or a `qco.ctrl` body.

    A rotation stays when an operation that the pass cannot move it past
    blocks it, for example a QCO gate, a call, a region operation other than
    `pbc.layer`, a function result, or a register slot that the program
    extracts again. A rotation also stays when moving it would reorder
    operations with memory effects, such as `qco.sink` and `cbit.store`. The
    pass then reports an error on each Pauli or Clifford rotation that
    remains, with a note at the first blocking user if there is one, and
    fails. In this case the IR is partially transformed.
  }];

  let dependentDialects = ["mlir::pbc::PBCDialect"];
}

def ReduceLayers : Pass<"pbc-reduce-layers", "mlir::ModuleOp"> {
  let summary = "Merge rotations with equal axes within layers";
  let description = [{
    Merges the non-Clifford rotations with equal axes in each layer of a
    function and absorbs the Clifford rotations of the sums, until no merge
    applies. This is the layer reduction of Litinski's "A Game of Surface
    Codes" (arXiv:1808.02892, Sec. 1): when two π/8 rotations share a layer,
    they combine into a π/4 rotation, which the measurements absorb, so the T
    count drops. The number of layers never grows and can drop.

    A layer is a set of pairwise commuting rotations. Two rotations have the
    same axis if they have equal letters on equal wires, ignoring the letter I.
    Rotations with the same axis in one layer can merge, because every rotation
    between them commutes with the axis (`pbc::findMergeGroups`).

    The pass reads the layers of a function from its `pbc.layer` operations and
    inlines them before its first change. While it works, the rotations lie
    directly in the function body and a `pbc::RotationLayering` outside the IR
    holds the layers. At the end, the pass writes the layers back as `pbc.layer`
    operations (`pbc::writeLayers`).

    The input is a function in layered normal form
    (`pbc::verifyLayeredNormalForm`), as `pbc-group-layers` produces it: every
    rotation is a member of a `pbc.layer`, no other operation lies between two
    layers, and the members of each layer are non-Clifford rotations that
    commute in pairs. The layers need not be the fixed point; they decide which
    rotations the pass merges first. The pass also accepts a flat function in
    PBC normal form (`pbc::verifyNormalForm`) that passes
    `pbc::checkReorderable`, and starts with its fixed-point layers, as
    `pbc-group-layers` finds them.

    The pass then repeats these steps:

    1. It merges within the layers until no merge applies
       (`pbc::mergeWithinLayers`): it merges each group of rotations with the
       same axis in one layer, removes the empty layers, and absorbs the
       Clifford rotations of the merges as `pbc-absorb-clifford-rotations` does.
    2. It stops if the layers are the fixed point of Litinski's greedy
       algorithm (`pbc::computeRotationLayering`), where the layer of a
       rotation is the length of the longest chain of anticommuting rotations
       that ends at it. Otherwise it regroups the rotations into the
       fixed-point layers (`pbc::regroupLayers`).

    A merge changes only its own layer and the layers that the absorption of
    its Clifford rotation passes. Between two regroupings, the layers need not
    be the fixed point: a merge can empty a layer or let a later rotation
    commute with a whole earlier layer, and absorption conjugates the later
    rotations. The pass regroups only when no merge applies. Each merge removes
    at least one non-Clifford rotation, and each regrouping that changes the
    layers follows a merge, except for the first one, so the loop ends.
    At the fixed point, two rotations with the same axis share a layer exactly
    when no rotation between them anticommutes with the axis, so the result
    allows no further merge.

    A merge replaces a group with the sum of its angles,
    `n·π/2^K = Σ s_i·π/2^(k_i)`, where `K` is the largest exponent and `n`
    is taken modulo `2^(K+1)`, because `P_{θ+2π} = P_θ`. The pass writes
    the sum with the fewest non-Clifford rotations: for `k = K, K-1, …, 3`, an
    odd `n` gives a rotation with exponent `k` and the sign `d = 2 - (n mod 4)`,
    and `n` becomes `(n - d)/2`; an even `n` becomes `n/2`. The rest is
    `m·π/4`. Reduced into {-1, 0, 1, 2} modulo 4, `m = ±1` gives a π/4
    rotation and `m = 2` a π/2 rotation. Each subtracted 4 is a factor
    `P_π = -I`; for an odd number of them, the pass adds `qco.gphase(π)` at
    the start of the function. For example, π/8 + π/8 gives a π/4 rotation,
    +π/8 - π/8 gives nothing, three π/8 rotations give -π/8 and a π/2
    rotation, and π/8 + π/16 gives π/4 and -π/16. The first rotation of the
    group becomes the rotations of the sum, on its qubits and with its
    letters, and the other rotations are removed. This is exact, because every
    rotation between them commutes with the axis.

    The pass merges a group only if the sum has fewer non-Clifford rotations
    than the group. A sum with a Clifford rotation also needs every qubit with
    a letter other than I to reach its end through measurements and
    non-Clifford rotations only (`pbc::reachesQubitEnd`). Otherwise, for
    example when the function returns the qubit, the pass skips the group and
    counts it in `num-skipped-merges`.

    On success, the result is in layered normal form, and each `pbc.layer`
    holds one fixed-point layer, so `pbc-group-layers` afterwards changes
    nothing. No two rotations with equal axes share a layer, except in groups
    that the pass skips or whose sum needs as many non-Clifford rotations as
    the group, such as π/8 + π/32. The numbers of rotations and fixed-point
    layers do not grow. A second run gives the same IR. The pass keeps the
    measurement outcomes and their probabilities. Without merges that have a
    Clifford rotation, it keeps the unitary, including global phase.

    If the input layers are the fixed point and no merge applies, the pass does
    not change them, also if they have qubits on which no member acts.
    Otherwise it creates every `pbc.layer` again: each acts only on the qubits
    of its members and has their fused location, and discardable attributes of
    the input layers are lost.

    The pass fails with a diagnostic for other input: a function with
    rotations or layers that is not in normal form, a flat function that fails
    `pbc::checkReorderable`, for example because a rotation depends on another
    rotation through a register, or layers with another operation between
    them. It also fails if the absorption of a merge is blocked, for example
    because operations with memory effects would change their order. It works
    on a copy of each function and changes a function only if every step
    succeeds.

    The statistics sum over all functions. They count only in builds with
    `LLVM_ENABLE_STATS`, which requires that `NDEBUG` is undefined or that
    `LLVM_FORCE_ENABLE_STATS` is set. `num-regroups` counts the regroupings
    that changed the layers, including the grouping of flat input.
    `pbc::reduceLayers` in `Transforms/ReduceLayers.h` returns the counts of
    one function in every build.
  }];

  let statistics = !listconcat(
      PBC_LayerOptimizationStatistics,
      [Statistic<"numMerges", "num-merges", "Number of merged groups">,
       Statistic<"numSkippedMerges", "num-skipped-merges",
                 "Number of groups whose Clifford rotation cannot be absorbed">,
  ]);

  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::pbc::PBCDialect",
                           "mlir::qco::QCODialect"];
}

def MergeWithMCR : Pass<"pbc-mcr-merge", "mlir::ModuleOp"> {
  let summary = "Merge π/8 rotations after exchanges by the multi-product "
                "commutation relation";
  let description = [{
    Lowers the number of π/8 rotations of each function with the
    multi-product commutation relation (MCR) of Mori, Hakoshima, and Fujii
    ("Nontrivial multi-product commutation relation toward reducing T-count
    in sequential Pauli-based computation", arXiv:2509.20052). Two pairs of
    commuting π/8 rotations can exchange places as blocks, although each
    rotation of one pair anticommutes with each rotation of the other. The
    rewrites StandardMCR and EndpointMCR (`pbc::applyStandardMCR` and
    `pbc::applyEndpointMCR`) make this exchange, in one of two sign cases with
    a split of one rotation into a π/4 rotation and a π/8 rotation. An
    exchange alone does not lower the T count. It pays off when it brings a
    rotation next to another rotation with the same axis, so that the two
    merge.

    One MCR merge step applies one rewrite, merges each pair of rotations
    that the rewrite brings together, and absorbs the Clifford rotations of
    the split and of the merges, as `pbc-absorb-clifford-rotations` does. A
    step applies only if it enables at least one merge. Two π/8 rotations
    with one axis merge into a π/4 rotation or cancel, so each step removes
    at least two π/8 rotations.

    The pass handles layers as `pbc-reduce-layers` does: it reads them from the
    `pbc.layer` operations of a function, keeps them outside the IR while the
    rotations lie directly in the function body, and writes them back at the
    end. The windows of the two rewrites come from adjacent layers, and all
    their rotations are π/8 rotations:

    - StandardMCR: `A` and `B` are in layer l, and `C` and `D` in layer l+1.
    - EndpointMCR: layer l contains exactly `A` and `B`, `C` is in layer l-1,
      and `D` is in layer l+1.

    Members of a layer commute and the layers execute in order, so every
    valid layering, not only the fixed point, can make such a window
    contiguous. `pbc::matchMCRMergeStep` defines which merges a window
    enables.

    A padded step creates a StandardMCR window from three rotations, as
    Section III.3 of the paper does: `S` in layer l and a pair `P`, `Q` in
    layer l+1, or the pair in layer l and `S` in layer l+1. `P` and `Q`
    must commute and have different axes, and `S` must anticommute with
    both. The step inserts the identity `Y·X` with the axis of `SPQ` next to
    the window and exchanges `X, S` with `P, Q`, or `P, Q` with `S, X`
    (`pbc::applyPaddedStandardMCR`). The sign of `X` makes the exchange
    direct, without a split. `Y` stays next to the window. The identity adds
    two π/8 rotations, so a padded step applies only if it enables at least
    two merges.

    The pass repeats these steps:

    1. It merges within the layers as `pbc-reduce-layers` does, until no
       merge applies (`pbc::mergeWithinLayers`).
    2. It searches the layers for the first step in a fixed order
       (`pbc::findMCRMergeStep`): for l = 0, 1, …, first the
       StandardMCR windows of layers l and l+1, then the EndpointMCR windows
       with middle layer l+1. If there is a step, it applies the step
       (`pbc::applyMCRMergeStep`) and starts again.
    3. Otherwise, if the layers are not the fixed point of
       `pbc::computeRotationLayering`, it regroups the rotations into the
       fixed-point layers (`pbc::regroupLayers`) and starts again.
    4. Otherwise, if padded steps are enabled, it searches the fixed-point
       layers for the first padded step: for l = 0, 1, …, first the windows
       with `S` in layer l, then those with `S` in layer l+1. If there is a
       step, it applies the step and starts again.
    5. Otherwise it stops.

    A step moves the rotations of its window next to each other, applies the
    rewrite, and puts the result into layers without changing the order of the
    rotations: the longest prefix that commutes with the layer before the
    result joins that layer, the longest such suffix joins the layer after it,
    and the other non-Clifford rotations form new layers of pairwise commuting
    rotations. It also merges and absorbs, which can empty layers and
    conjugates later rotations. The layers stay valid, but they need not be the
    fixed point. The pass regroups only when neither a merge nor a step
    applies, so it uses the layers that the steps create as long as they allow
    progress, and it stops only when the fixed point allows neither.

    Plain merging after each step finds merges that the absorption creates.
    For `T` π/8 rotations in the input, there are at most `T/2` steps. The
    search does not find windows whose merges appear only after several
    exchanges, and it does not keep a padded identity that enables no merge at
    once. It does not use the sweep schedule of the paper, so the results can
    differ from those of the paper's MCR compiler; `pbc-mcr-sweep` runs that
    schedule.

    The option `rewrites` selects the rewrites, as a list of `standard`,
    `endpoint`, and `padded`, for example `rewrites=standard,padded`. Without
    the option, the pass uses `standard` and `endpoint`; the paper also makes
    padding optional. Another value is an error. Padded steps come only after
    every other choice, so a program that the pass lowers without `padded`
    takes the same steps with it before the first padded step.

    The input is that of `pbc-reduce-layers`: a function in layered normal
    form (`pbc::verifyLayeredNormalForm`), such as the output of
    `pbc-group-layers` or `pbc-reduce-layers`, or a flat function in PBC
    normal form (`pbc::verifyNormalForm`) that passes
    `pbc::checkReorderable`, for which the pass starts with the fixed-point
    layers. Every qubit must end in the function after its measurements, at
    `qco.sink`, `qco.reset`, or in a register that the program deallocates, as
    `pbc-absorb-clifford-rotations` defines it. Programs that `qco-to-pbc`
    converts from QC programs meet this condition.

    On success, the result is in layered normal form, and each `pbc.layer`
    holds one fixed-point layer, so `pbc-group-layers` afterwards changes
    nothing. The number of π/8 rotations does not grow; each step lowers it
    by at least two. The pass keeps the measurement outcomes and their
    probabilities. It does not keep the unitary when it absorbs a Clifford
    rotation. The number of fixed-point layers can grow, because the steps
    target the T count. As for `pbc-reduce-layers`, fixed-point layers on which
    the pass finds nothing stay unchanged, and otherwise the pass creates every
    `pbc.layer` again.

    The pass fails with a diagnostic and without a change to the function if
    the input checks fail, for example for layers with another operation
    between them. It works in place, without a copy. If a Clifford rotation of
    a step or a merge cannot be absorbed, for example because the function
    returns its qubit, the pass reports the diagnostics of the absorption and
    fails. The function is then flat, without a `pbc.layer`, because a Clifford
    rotation cannot be in a layer and no other operation may lie between two
    layers. It is valid and linear and keeps its outcome distribution, but it is
    partially rewritten and not in normal form: the blocked Clifford rotation
    remains in it. The pass still transforms the other functions of the module.

    The statistics sum over all functions and count only in builds with
    `LLVM_ENABLE_STATS`. `num-regroups` counts the regroupings that changed
    the layers, including the grouping of flat input. `pbc::mergeWithMCR` in
    `Transforms/MCRMerge.h` returns the counts of one function in every build.
  }];

  let options = [ListOption<
                     "rewrites", "rewrites", "std::string",
                     "The rewrites to use: standard, endpoint, padded, or a "
                     "list of them (default: standard,endpoint)">,
  ];

  let statistics =
      !listconcat(PBC_LayerOptimizationStatistics,
                  [Statistic<"numStandardSteps", "num-standard-steps",
                             "Number of steps with StandardMCR">,
                   Statistic<"numEndpointSteps", "num-endpoint-steps",
                             "Number of steps with EndpointMCR">,
                   Statistic<"numPaddedSteps", "num-padded-steps",
                             "Number of padded steps">,
                   Statistic<"numSplits", "num-splits",
                             "Number of steps that split a rotation">,
                   Statistic<"numStepMerges", "num-step-merges",
                             "Number of merges that the steps enabled">,
                   Statistic<"numPlainMerges", "num-plain-merges",
                             "Number of merged groups of the plain merging">,
  ]);

  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::pbc::PBCDialect",
                           "mlir::qco::QCODialect"];
}

def SweepWithMCR : Pass<"pbc-mcr-sweep", "mlir::ModuleOp"> {
  let summary = "Exchange π/8 rotations in sweeps by the multi-product "
                "commutation relation and merge after each sweep";
  let description = [{
    Lowers the number of π/8 rotations of each function with the sweep
    schedule of the MCR compiler of Mori, Hakoshima, and Fujii ("Nontrivial
    multi-product commutation relation toward reducing T-count in sequential
    Pauli-based computation", arXiv:2509.20052, Algorithm 2). The rewrites
    StandardMCR and EndpointMCR (`pbc::applyStandardMCR` and
    `pbc::applyEndpointMCR`) exchange two pairs of π/8 rotations by the
    multi-product commutation relation (MCR), in one of two sign cases with a
    split of one rotation into a π/4 rotation and a π/8 rotation.
    `pbc-mcr-merge` describes the rewrites and their windows.

    A sweep applies one rewrite to each pair of adjacent T layers
    (StandardMCR) or to each triple (EndpointMCR), in layer order, whether
    or not a merge follows. The pass runs `2·rounds + 1` sweeps: EndpointMCR,
    then `rounds` times StandardMCR and EndpointMCR, so it starts and ends
    with EndpointMCR. After each sweep, it merges the rotations with equal
    axes as `pbc-reduce-layers` does, until the layers are the fixed point
    and no merge applies (`pbc::mergeToFixedPoint`). This is the step
    "MergeAndExtract" of the paper. No merge comes before the first sweep.
    `pbc-mcr-merge` uses the same rewrites with another strategy: it applies
    a rewrite only together with the merges that it enables.

    The pass handles layers as `pbc-reduce-layers` does: it reads them from the
    `pbc.layer` operations of a function, keeps them outside the IR while the
    rotations lie directly in the function body, and writes them back at the
    end. It first regroups the rotations into the fixed-point layers of
    `pbc::computeRotationLayering`, the T layers of the paper, and each
    sweep starts on these layers. A sweep moves a cursor over the layers and
    looks for the first window at the cursor (`pbc::findMCRExchange`), in the
    order of `pbc-mcr-merge`:

    - StandardMCR at layer l: `A` and `B` in layer l, `C` and `D` in layer
      l+1.
    - EndpointMCR at layer l: `C` in layer l, exactly `A` and `B` in layer
      l+1, and `D` in layer l+2.

    All four rotations are π/8 rotations, and the relation must hold, so `A`
    and `B` have different axes. If there is no window, the cursor moves to
    the next layer. Otherwise the sweep applies the exchange
    (`pbc::applyMCRExchange`) and places its result into layers without a
    change of order. The rotations that move to the end of the window, the
    trailing rotations (`A'` and `B'` for StandardMCR, `C'` for EndpointMCR),
    join the other members of the last window layer, the remainder, at its
    start if they commute with each of its members. Otherwise they form a
    layer before the remainder. Each other run of the result that commutes
    in pairs becomes a new layer, and no rotation joins a layer outside the
    window. The Clifford rotation of a split is absorbed at once, as
    `pbc-absorb-clifford-rotations` does, which conjugates the rotations
    after it.

    The sweep follows the authors' code (github.com/yforest-osaka/mcr,
    `mcr_swap` and `three_layer_nontrivial_swap`). That code changes the T
    layers in place: an exchange puts the trailing rotations at the start of
    the list of the remainder. This changed list is the trailing layer, or
    the trailing layer and the remainder after it if the remainder stays a
    layer of its own. After an exchange with trailing layer t, the cursor
    moves as the authors' code does:

    - If the remainder stays a layer of its own, the changed list does not
      commute, and the sweep skips the window that starts with it. The
      cursor moves to layer t+2, after the remainder.
    - StandardMCR, otherwise: the cursor moves to layer t. If a member of
      layer t has the axis of a member of layer t+1, the sweep also skips
      the pair at layer t+1, which protects the merge that the exchange
      prepared. The skip moves with its layer when a later exchange adds
      layers.
    - EndpointMCR, otherwise: the cursor moves to layer t-1, so that the
      next triple has the changed list in its middle.

    These skips decide only which exchanges a sweep takes. Each window comes
    from adjacent layers of the current layering, so every exchange is exact.
    Without the merge guard, a StandardMCR sweep on Fig. 6 of the paper moves
    the second pair away from the first again, and nothing merges.

    An exchange keeps the number of π/8 rotations, a split keeps it too, and
    each merge of two π/8 rotations removes both. So the pass never adds a
    π/8 rotation, but a sweep alone can leave the count unchanged. The
    relation is symmetric, so exchanges alone could repeat forever; the fixed
    number of sweeps ends the pass. The pass stops early after the third or
    a later sweep if that sweep and the one before it take no exchange. From
    the second sweep on, each sweep starts on the result of the merging,
    which a second merging does not change, so the IR is then the one before
    both sweeps, and the later sweeps would change nothing. The first sweep
    starts before any merge, so a quiet first sweep does not count.

    Two differences from the authors' code remain. All four rotations of a
    window must be π/8 rotations, where the code accepts any equal angle
    magnitudes, and `A` and `B` must have different axes, which the code
    does not check. The code moves the Clifford rotations to the front of
    the program instead of absorbing them; the merges are the same up to the
    conjugation by these rotations.

    The option `rounds` sets the number of rounds of StandardMCR and
    EndpointMCR after the first sweep. The default 3 gives the seven sweeps
    of the authors' code, and `rounds=0` runs one EndpointMCR sweep.

    The option `padding-attempts` adds the optional identity padding of the
    paper (Section III.3) as the authors' code does it (`full_optimization`
    and `attempt_mcr_retry`). With the default 0, the pass does not pad; the
    authors use 3. With k > 0, after the schedule, the pass makes at most k
    attempts, and stops when at most one rotation is left. An attempt works
    on a copy of the function:

    1. It pads the fixed-point layers (`pbc::padMCRSweepLayers`). A position
       is a layer l, except the last, whose next layer has exactly two
       members `b` and `c`. With `a` the first member of layer l and `M` the
       unsigned axis of `abc`, the pass inserts the identity of `X = M_{π/8}`
       followed by `Y = M_{-π/8}` after layer l. Layer l splits into its
       members that anticommute with `M`, followed by a layer with its other
       members, `X`, and `Y`. In the next StandardMCR sweep, `a` and `X` can
       form a pair that exchanges with `b` and `c`. As in the authors' code,
       `a` need not anticommute with `b` and `c`. A position where `M` is the
       identity gets no pads.
    2. It runs the padded schedule: a StandardMCR sweep on the padded layers,
       without a merge before it, which would cancel each `X` against its
       `Y`, then an EndpointMCR sweep, and `max(rounds, 1) - 1` more rounds,
       each sweep followed by the merging. If the first round leaves at least
       as many rotations as the padded program has, the padded schedule ends
       after it; in the authors' code, the later rounds then repeat it
       exactly.

    The copy replaces the function if it has at most as many rotations.
    Otherwise the pass discards it and stops padding. After a kept attempt
    that is not the last one, the pass runs the schedule again; the last kept
    attempt is the result, as in the authors' code. So padding never leaves
    more rotations than the pass without padding. Rotation counts include
    every non-Clifford rotation.

    The input is that of `pbc-mcr-merge`: a function in layered normal form
    (`pbc::verifyLayeredNormalForm`) or a flat function in PBC normal form
    (`pbc::verifyNormalForm`) that passes `pbc::checkReorderable`. Every qubit
    must end in the function after its measurements, at `qco.sink`,
    `qco.reset`, or in a register that the program deallocates, as
    `pbc-absorb-clifford-rotations` defines it. Programs that `qco-to-pbc`
    converts from QC programs meet this condition.

    On success, the result is in layered normal form, and each `pbc.layer`
    holds one fixed-point layer, so `pbc-group-layers` afterwards changes
    nothing. The pass creates every `pbc.layer` again. Each layer acts only on
    the qubits of its members, also if the input has layers with other qubits
    and the pass changes no rotation. The number of π/8 rotations does not
    grow. The pass keeps the measurement outcomes and their probabilities. It
    does not keep the unitary when it absorbs a Clifford rotation. The number
    of fixed-point layers can grow.

    The pass fails with a diagnostic and without a change to the function if
    the input checks fail, for example for layers with another operation
    between them. It works in place; only a padding attempt works on a copy.
    If the Clifford rotation of a split or a merge cannot be absorbed, for
    example because the function returns its qubit, the pass reports the
    diagnostics of the absorption and fails. The function is then flat, without
    a `pbc.layer`, because a Clifford rotation cannot be in a layer and no
    other operation may lie between two layers. It is valid and linear and
    keeps its outcome distribution, but it is partially rewritten and not in
    normal form: the blocked Clifford rotation remains in it. If this happens
    in a padding attempt, the function keeps its state from before the attempt,
    in layered normal form with its fixed-point layers. The pass still
    transforms the other functions of the module.

    The statistics sum over all functions and count only in builds with
    `LLVM_ENABLE_STATS`. `num-skipped-pairs` and `num-skipped-triples` count
    the windows that the skips above leave out. `num-regroups` counts the
    regroupings that changed the layers, including the grouping of flat input.
    The counts describe the result: they include the kept padding attempts,
    and a discarded attempt adds only to `num-padding-attempts`.
    `pbc::sweepWithMCR` in `Transforms/MCRSweep.h` returns the counts of one
    function in every build.
  }];

  let options = [Option<"rounds", "rounds", "unsigned", /*default=*/"3",
                        "The number of rounds of a StandardMCR sweep and an "
                        "EndpointMCR sweep after the first EndpointMCR sweep">,
                 Option<"paddingAttempts", "padding-attempts", "unsigned",
                        /*default=*/"0",
                        "The maximum number of identity padding attempts "
                        "after the schedule (0 does not pad)">,
  ];

  let statistics = !listconcat(
      PBC_LayerOptimizationStatistics,
      [Statistic<"numSweeps", "num-sweeps", "Number of sweeps that ran">,
       Statistic<"numStandardExchanges", "num-standard-exchanges",
                 "Number of exchanges with StandardMCR">,
       Statistic<"numEndpointExchanges", "num-endpoint-exchanges",
                 "Number of exchanges with EndpointMCR">,
       Statistic<"numSplits", "num-splits",
                 "Number of exchanges that split a rotation">,
       Statistic<"numSkippedPairs", "num-skipped-pairs",
                 "Number of pairs of layers that StandardMCR sweeps skipped">,
       Statistic<"numSkippedTriples", "num-skipped-triples",
                 "Number of triples of layers that EndpointMCR sweeps skipped">,
       Statistic<"numMerges", "num-merges",
                 "Number of merged groups after the sweeps">,
       Statistic<"numPaddingAttempts", "num-padding-attempts",
                 "Number of padding attempts, kept or discarded">,
       Statistic<"numKeptPaddingAttempts", "num-kept-padding-attempts",
                 "Number of padding attempts that replaced the function">,
       Statistic<"numPads", "num-pads",
                 "Number of identities that the kept attempts inserted">,
  ]);

  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::pbc::PBCDialect",
                           "mlir::qco::QCODialect"];
}

def GroupLayers : Pass<"pbc-group-layers", "mlir::ModuleOp"> {
  let summary = "Group the rotations into the fewest layers";
  let description = [{
    Partitions the non-Clifford rotations of each function into layers of
    pairwise commuting rotations, moves the rotations into layer order, and
    wraps each layer in a `pbc.layer`. The layers can execute one after the
    other, and the rotations of one layer at the same time: the time-optimal
    scheme of Litinski's "A Game of Surface Codes" (arXiv:1808.02892,
    Sec. 5.1) executes one layer per measurement time. For a Clifford+T
    program, the number of layers is the T depth.

    The layering is the fixed point of Litinski's greedy algorithm
    (`pbc::computeRotationLayering`, Sec. 1): the layer of a rotation is the
    length of the longest chain of anticommuting rotations that ends at it. No
    other layering of the same rotations has fewer layers. Litinski's naive
    partition of the input order can have more layers; the statistics report
    both counts. The pass does not change any rotation.

    The `pbc.layer` operations hold the layers of a function between passes.
    The layer optimizations read them, inline them before their first change,
    keep the layers outside the IR (`pbc::RotationLayering`), and write the
    fixed-point layers back at their end, as this pass gives them. Consumers
    such as schedulers, resource estimates, and exports read the same
    operations.

    The input is a function in PBC normal form (`pbc::verifyNormalForm`),
    with or without `pbc.layer`. If its layers already hold the fixed point,
    with every rotation in a layer, no other operation between two layers, and
    no empty layer, the pass changes nothing. Otherwise it inlines the
    existing layers and recomputes them, so a split of a layer is undone. It
    keeps the order of the rotations within a layer and moves the other
    operations between the rotations before or after all rotations
    (`pbc::reorderRotations`).

    On success, the result is in layered normal form
    (`pbc::verifyLayeredNormalForm`). Each `pbc.layer` holds one layer, in
    layer order, and every rotation in a layer after the first anticommutes
    with some rotation in the layer before it. The pass keeps the unitary,
    including global phase. A second run gives the same IR.
    `pbc-inline-layers` afterwards gives the rotations flat in layer order.

    The pass fails with a diagnostic if a function with rotations or layers is
    not in normal form or fails the condition of `pbc::checkReorderable`,
    with each layer counted as a rotation on its qubits: no rotation may
    depend on another rotation through an operation that is not a rotation,
    and reordering must not exchange two operations with memory effects. It
    works on a copy of each function and changes a function only if every
    step succeeds.

    The statistics sum over all functions and count only in builds with
    `LLVM_ENABLE_STATS`. `pbc::summarizeLayers` returns the counts of one
    function.
  }];

  let statistics =
      [Statistic<"numNaiveLayers", "num-naive-layers",
                 "Number of layers in Litinski's naive partition of the input "
                 "order">,
       Statistic<"numLayers", "num-layers",
                 "Number of fixed-point layers, which become pbc.layer "
                 "operations">,
  ];

  let dependentDialects = ["mlir::pbc::PBCDialect"];
}

def InlineLayers : Pass<"pbc-inline-layers", "mlir::ModuleOp"> {
  let summary = "Replace each pbc.layer with its member rotations";
  let description = [{
    Replaces every `pbc.layer` with its members, in body order, at the
    position of the layer. The result applies the same unitary. Consumers
    that do not support layers, such as `pbc-to-qco`, need this flat form.
    `pbc-group-layers` groups the rotations again. The layer optimizations also
    accept flat input and return layers.
  }];

  let dependentDialects = ["mlir::pbc::PBCDialect"];
}

#endif // PBC_HARNESS_TRANSFORMS_PASSES_TD
