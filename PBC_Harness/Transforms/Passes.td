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
    extracts again. A rotation
    also stays when moving it would reorder operations with memory effects,
    such as `qco.sink` and `cbit.store`. The pass then reports an error on
    each Pauli or Clifford rotation that remains, with a note at the first
    blocking user if there is one, and fails. In this case the IR is partially
    transformed.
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
    `pbc-group-layers` then groups the rotations into `pbc.layer` operations.

    A layer is a set of pairwise commuting rotations, as
    `pbc::computeRotationLayering` defines it: the fixed point of Litinski's
    greedy algorithm, where the layer of a rotation is the length of the
    longest chain of anticommuting rotations that ends at it. Two rotations
    have the same axis if they have equal letters on equal wires, ignoring the
    letter I. They share a layer exactly when no rotation between them
    anticommutes with the axis (`pbc::findMergeGroups`).

    The input is a function in PBC normal form (`pbc::verifyNormalForm`),
    with or without `pbc.layer`. The pass inlines the layers, so its result
    is flat. It then repeats these steps until no merge applies: it computes
    the layering, merges each group of rotations with equal axes in one
    layer, and absorbs the Clifford rotations of the merges as
    `pbc-absorb-clifford-rotations` does. Each merge removes at least one
    non-Clifford rotation, so the loop ends.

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

    On success, the result is flat and in normal form. No two rotations with
    equal axes share a layer, except in groups that the pass skips or whose
    sum needs as many non-Clifford rotations as the group, such as
    π/8 + π/32. The numbers of rotations and layers do not grow. A second run
    gives the same IR. The pass keeps the measurement outcomes and their
    probabilities. Without merges that have a Clifford rotation, it keeps the
    unitary, including global phase.

    The pass fails with a diagnostic if a function with rotations or layers is
    not in normal form, and if the absorption of a merge is blocked, for
    example because operations with memory effects would change their order.
    It works on a copy of each function and changes a function only if every
    step succeeds.

    The statistics sum over all functions. They count only in builds with
    `LLVM_ENABLE_STATS`, which requires that `NDEBUG` is undefined or that
    `LLVM_FORCE_ENABLE_STATS` is set. `pbc::reduceLayers` in
    `Transforms/ReduceLayers.h` returns the counts of one function in every
    build.
  }];

  let statistics =
      [Statistic<"numRotationsBefore", "num-rotations-before",
                 "Number of rotations in the input">,
       Statistic<"numRotationsAfter", "num-rotations-after",
                 "Number of rotations in the output">,
       Statistic<"numLayersBefore", "num-layers-before",
                 "Number of fixed-point layers of the input">,
       Statistic<"numLayersAfter", "num-layers-after",
                 "Number of fixed-point layers of the output">,
       Statistic<"numMerges", "num-merges", "Number of merged groups">,
       Statistic<"numSkippedMerges", "num-skipped-merges",
                 "Number of groups whose Clifford rotation cannot be absorbed">,
  ];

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

    Layers are the fixed-point layers of `pbc::computeRotationLayering`, as
    in `pbc-reduce-layers`. The windows of the two rewrites come from
    adjacent layers, and all their rotations are π/8 rotations:

    - StandardMCR: `A` and `B` are in layer l, and `C` and `D` in layer l+1.
    - EndpointMCR: layer l contains exactly `A` and `B`, `C` is in layer l-1,
      and `D` is in layer l+1.

    `pbc::matchMCRMergeStep` defines which merges a window enables. The pass
    repeats these steps:

    1. It merges as `pbc-reduce-layers` does, until no merge applies.
    2. It computes the layering and searches for the first step in a fixed
       order (`pbc::findMCRMergeStep`): for l = 0, 1, …, first the
       StandardMCR windows of layers l and l+1, then the EndpointMCR windows
       with middle layer l+1.
    3. It stops if there is no step, and otherwise applies the step.

    Plain merging after each step finds merges that the absorption creates.
    For `T` π/8 rotations in the input, there are at most `T/2` steps. The
    search does not find windows whose merges appear only after several
    exchanges. It does not use the sweep schedule or the identity padding of
    the paper, so the results can differ from those of the paper's MCR
    compiler.

    The option `rewrites` selects the rewrites, as a list of `standard` and
    `endpoint`, for example `rewrites=standard`. Without the option, the pass
    uses both. Another value is an error.

    The input is a flat function in PBC normal form
    (`pbc::verifyNormalForm`), without `pbc.layer`, that passes
    `pbc::checkReorderable`. Run `pbc-inline-layers` first, or use the output
    of `pbc-reduce-layers`. Every qubit must end in the function after its
    measurements, at `qco.sink`, `qco.reset`, or in a register that the
    program deallocates, as `pbc-absorb-clifford-rotations` defines it.
    Programs that `qco-to-pbc` converts from QC programs meet this condition.

    On success, the result is flat and in normal form. The number of π/8
    rotations does not grow; each step lowers it by at least two. The pass
    keeps the measurement outcomes and their probabilities. It does not keep
    the unitary when it absorbs a Clifford rotation. The number of layers can
    grow, because the steps target the T count. Run `pbc-group-layers`
    afterwards for the fixed-point layering.

    The pass fails with a diagnostic and without a change to the function if
    the input checks fail. It works in place, without a copy. If a Clifford
    rotation of a step cannot be absorbed, for example because the function
    returns its qubit, the pass reports the diagnostics of the absorption and
    fails. The function then keeps its outcome distribution, but it is
    partially rewritten and not in normal form.

    The statistics sum over all functions and count only in builds with
    `LLVM_ENABLE_STATS`. `pbc::mergeWithMCR` in `Transforms/MCRMerge.h`
    returns the counts of one function in every build.
  }];

  let options = [ListOption<
                     "rewrites", "rewrites", "std::string",
                     "The rewrites to use: standard, endpoint, or both (the "
                     "default)">,
  ];

  let statistics = [Statistic<"numRotationsBefore", "num-rotations-before",
                              "Number of rotations in the input">,
                    Statistic<"numRotationsAfter", "num-rotations-after",
                              "Number of rotations in the output">,
                    Statistic<"numLayersBefore", "num-layers-before",
                              "Number of fixed-point layers of the input">,
                    Statistic<"numLayersAfter", "num-layers-after",
                              "Number of fixed-point layers of the output">,
                    Statistic<"numStandardSteps", "num-standard-steps",
                              "Number of steps with StandardMCR">,
                    Statistic<"numEndpointSteps", "num-endpoint-steps",
                              "Number of steps with EndpointMCR">,
                    Statistic<"numSplits", "num-splits",
                              "Number of steps that split a rotation">,
                    Statistic<"numStepMerges", "num-step-merges",
                              "Number of merges that the steps enabled">,
                    Statistic<"numPlainMerges", "num-plain-merges",
                              "Number of merged groups of the plain merging">,
  ];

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
    both counts. The pass does not change any rotation; `pbc-reduce-layers`
    merges them before.

    The input is a function in PBC normal form (`pbc::verifyNormalForm`),
    with or without `pbc.layer`. The pass inlines the existing layers and
    recomputes them, so a split of a layer is undone. It keeps the order of
    the rotations within a layer and moves the other operations between the
    rotations before or after all rotations (`pbc::reorderRotations`).

    On success, the result is in normal form and passes `pbc::verifyLayers`.
    Each `pbc.layer` holds one layer, in layer order, and every rotation in a
    layer after the first anticommutes with some rotation in the layer before
    it. The pass keeps the unitary, including global phase. A second run gives
    the same IR. `pbc-inline-layers` afterwards gives the rotations flat in
    layer order.

    The pass fails with a diagnostic if a function with rotations or layers is
    not in normal form or fails the condition of `pbc::checkReorderable`: no
    rotation may depend on another rotation through an operation that is not a
    rotation, and reordering must not exchange two operations with memory
    effects. It works on a copy of each function and changes a function only
    if every step succeeds.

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
    that do not support layers, such as `pbc-to-qco`, need this flat form,
    and `pbc-group-layers` groups the rotations again.
  }];

  let dependentDialects = ["mlir::pbc::PBCDialect"];
}

#endif // PBC_HARNESS_TRANSFORMS_PASSES_TD
