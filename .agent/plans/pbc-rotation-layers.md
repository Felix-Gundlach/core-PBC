# PBC rotation layers

Status: complete. Validated locally; no hosted CI builds the harness. The items
under [Limitations and follow-ups](#limitations-and-follow-ups) are open.
[pbc-layered-optimization.md](pbc-layered-optimization.md) later made the
`pbc.layer` operations the state of reduction and changed decisions 1, 5, 9, 12,
and 13; this record describes the result.
[pbc-inlined-passes.md](pbc-inlined-passes.md) then moved the work inside the
passes back to inlined rotations; `pbc.layer` holds the layers between passes.

## Outcome and scope

After Clifford absorption
([pbc-clifford-absorption.md](pbc-clifford-absorption.md)), a harness program is
a sequence of non-Clifford rotations (`pbc.ppr` with `k ≥ 3`) followed by Pauli
product measurements. Litinski groups these rotations into _layers_ of mutually
commuting rotations and reduces the number of layers with a greedy algorithm
(["A Game of Surface Codes"](https://arxiv.org/abs/1808.02892), v3, Sec. 1, p.
6). The number of π/8 rotations is the T count, and the number of layers is the
T depth. The layer count matters because Fowler's time-optimal scheme, as
Litinski implements it, executes one layer per measurement time `t_m`, so a
computation with `n_L` layers takes `n_L·t_m` (Sec. 5.1). When two equal π/8
rotations share a layer, they combine into a π/4 rotation, which is absorbed, so
the T count drops (p. 6). Sec. 6.1 applies the same algorithm to rotations of
any angle. [References](#references) lists the cited papers.

`PBC_Harness/` provides three components:

1. **Find layers.** `pbc::computeRotationLayering` computes Litinski's naive
   partition of the current order and the fixed point of his greedy algorithm.
   `pbc::findMergeGroups` finds rotations that can merge, and
   `pbc::summarizeLayers` reports rotation and layer counts.
2. **Move rotations and layers.** `pbc::reorderRotations` reorders the rotations
   of a function when the new order exchanges only commuting rotations.
   `pbc::groupLayer`, `pbc::inlineLayer`, and `pbc::splitLayer` create, remove,
   and split `pbc.layer` operations.
3. **Reduce and group.** `pbc-group-layers` moves the rotations into layer order
   and wraps each layer in a `pbc.layer`. `pbc-reduce-layers` merges rotations
   with equal axes within the layers and absorbs the Clifford remainders until
   no merge applies; it starts from the `pbc.layer` operations of its input, and
   its output is grouped
   ([pbc-layered-optimization.md](pbc-layered-optimization.md)).
   `pbc-inline-layers` flattens layers again. `pbc-simple-setup` runs grouping
   in the stage `layers` and reduction in the stage `reduced`, after absorption.

The input is a function in PBC normal form (`pbc::verifyNormalForm`). Grouping
also needs the dependence condition of decision 8. Out of scope: splitting
layers for hardware limits, multi-product commutation rewrites, and other
consumers of layers, which the representation supports (decision 4);
measurements and classically conditioned operations inside layers (decision 2);
functions with more than one block; rotations in other regions; Python bindings;
and pages in `docs/`. Absorption through `pbc.layer` came later, in
[pbc-layer-aware-absorption.md](pbc-layer-aware-absorption.md); decisions 2 to 5
describe its effect on layers.

| Path                                                         | Contents                                                                                     |
| ------------------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| `PBC_Harness/Analysis/Wires.{h,cpp}`                         | `pbc::WireNumbering`, shared by the normal-form check and the layer analysis                 |
| `PBC_Harness/Analysis/PauliString.{h,cpp}`                   | Symplectic Pauli products over wire numbers                                                  |
| `PBC_Harness/Analysis/Layering.{h,cpp}`                      | `computeRotationLayering`, `findMergeGroups`, `summarizeLayers`, `verifyLayers`              |
| `PBC_Harness/Analysis/NormalForm.{h,cpp}`                    | Uses `WireNumbering`; accepts `pbc.layer`                                                    |
| `PBC_Harness/IR/PBCOps.td`, `IR/PBCOps.cpp`                  | `pbc.layer`, `pbc.yield`, and the rotation matrix that `pbc.ppr` and `pbc.layer` share       |
| `PBC_Harness/Transforms/RotationMotion.{h,cpp}`              | Reordering                                                                                   |
| `PBC_Harness/Transforms/LayerEditing.{h,cpp}`                | Grouping, inlining, splitting, and `transformRotationsOnCopy`                                |
| `PBC_Harness/Transforms/CliffordAbsorption.h`                | The absorption step and functions, and `reachesQubitEnd`                                     |
| `PBC_Harness/Transforms/ReduceLayers.{h,cpp}`                | `pbc-reduce-layers` and `pbc::reduceLayers`                                                  |
| `PBC_Harness/Transforms/GroupLayers.cpp`                     | `pbc-group-layers`                                                                           |
| `PBC_Harness/Transforms/InlineLayers.cpp`                    | `pbc-inline-layers`                                                                          |
| `PBC_Harness/Transforms/Passes.td`                           | Pass descriptions, which are the reference for behavior, input, and failures                 |
| `PBC_Harness/test/OutcomeSimulator.{h,cpp}`                  | Outcome oracle, shared with the absorption tests, extended to `pbc.layer`                    |
| `PBC_Harness/test/test_pbc_layers.cpp`                       | Analysis, operation, and motion tests, and Fig. 6 through `pbc-group-layers`                 |
| `PBC_Harness/test/test_pbc_layer_reduction.cpp`              | Pass tests, the workflow from QCO, and the random programs                                   |
| `PBC_Harness/simple_setup.cpp`, `PBC_Harness/LOCAL_BUILD.md` | Stages `reduced` and `layers`, the Clifford+T program, and the user guide                    |

`PBCHarnessDialect` links `MLIRMQTUtils` for the layer syntax, and
`PBCHarnessTransforms` links `PBCHarnessAnalysis`.

## Background

### Commutation and order

Two Pauli products commute exactly when the number of shared wires on which
their letters differ and neither letter is `I` is even. Signs and angles do not
matter. [Dialect decision 11](pbc-dialect.md#decisions) defines a wire.

The rotations of a function body in block order form Litinski's sequence.
Exchanging two neighbouring rotations that commute does not change the operator.
Let `G` be the graph with an edge `i → j` for every pair of rotations where `i`
comes before `j` and the two anticommute. Exchanges never change the relative
order of an anticommuting pair, and every order that keeps all such pairs can be
reached by exchanges, so `G` describes the program up to commuting exchanges. A
_layering_ gives each rotation a layer number such that rotations in one layer
commute pairwise and `i → j` implies a smaller number for `i`. Executing the
layers in order is then a valid order.

### Litinski's algorithm and its fixed point

The naive partition scans the rotations in order. A rotation joins the current
layer if it commutes with every rotation in it, and otherwise starts a new
layer. Litinski's algorithm then repeats until nothing changes: for each layer
`i`, move every rotation of layer `i + 1` that commutes with all rotations in
layer `i` to layer `i`.

**The loop ends at `L(j)`, the length of the longest chain of anticommuting
rotations in `G` that ends at `j`.** No layering can give `j` a smaller number,
so the layer count is minimal for the given rotations. Proof:

- Along a chain, every layering increases the layer number at each step, so
  every layering gives `j` at least `L(j)`.
- A move keeps a valid layering, because the moved rotation commutes with layer
  `i` and with the rest of layer `i + 1`. Rotations only move down, so the loop
  ends, and no empty layer remains below a non-empty one.
- At the fixed point, every rotation `j` in a layer `ℓ ≥ 2` anticommutes with
  some rotation `r` in layer `ℓ − 1`, or it would move. `r` comes before `j` in
  the layer order, and anticommuting pairs keep their order, so `r → j` is an
  edge of `G`. Following such edges gives a chain of `ℓ` rotations ending at
  `j`, so `ℓ ≤ L(j)`.

Consequences:

- One pass in block order computes the fixed point: `L(j)` is one more than the
  largest `L(i)` over the earlier rotations `i` that anticommute with `j`, or 1
  if there is none (decision 7).
- The fixed point depends only on `G`, not on the order of commuting rotations.
- Mori et al. define a T layer by the same property: every rotation in layer
  `i + 1` anticommutes with some rotation in layer `i` (Definition 1).
- Two rotations with the same axis (equal letters on equal wires, any sign and
  angle) share a layer exactly when no rotation between them anticommutes with
  the axis. This is the merge condition of TMerge, so merging within layers
  finds every TMerge pair of the current rotations.
- In an order sorted by layer, the naive partition equals the layering, so the
  layering can be read back from flat output.

Merging and absorption never increase the layer count. Absorbing the Clifford
remainder of a merge in layer `ℓ` conjugates only later rotations, which keeps
their relations. Earlier rotations have numbers at most `ℓ`, and later ones
already have at least `ℓ + 1`, so by induction no number grows.

The passes do not find the minimal T count or T depth over all equivalent
circuits. Dedicated T-depth optimizations can do better; Litinski cites three as
refs. 27 to 29 (Amy, Maslov, Mosca, and Roetteler; Selinger; Amy, Maslov, and
Mosca).

### Litinski's example

Fig. 6 shows six π/8 rotations on four qubits. Rotations 1 and 4 have the sign
`−`:

| Rotation | q1 q2 q3 q4 | Sign | Naive layer | Fixed-point layer |
| -------- | ----------- | ---- | ----------- | ----------------- |
| 1        | `I Z I I`   | −    | 1           | 1                 |
| 2        | `X Y Z Y`   | +    | 2           | 2                 |
| 3        | `X I Y Z`   | +    | 2           | 1                 |
| 4        | `X Z I X`   | −    | 3           | 2                 |
| 5        | `X Z Y I`   | +    | 3           | 1                 |
| 6        | `Y I Y Y`   | +    | 4           | 2                 |

The figure's right-hand side shows the order 1, 3, 5, then 2, 4, 6. Catalyst's
`reduce-t-depth` test uses the same example.

## Prior art

Read on 3 December 2026.

- **Catalyst** (`PennyLaneAI/catalyst` `main` at `f9d4bea`). `pbc.layer` has one
  block ending in `pbc.yield`, carries values of any type, and allows PPRs and
  PPMs; no verifier checks the body or commutation, and results are not
  positional (classical results first, then qubits grouped by entry qubit).
  `partition-layers` creates layers by a greedy scan and tests commutation
  against a GF(2) row-echelon basis of the layer from four members on.
  `reduce-t-depth` works on flat IR, never creates `pbc.layer`, runs Litinski's
  loop on the naive partition, and merges only equal pairs by halving the
  rotation kind; cancellation is a TODO. No other Catalyst pass accepts
  `pbc.layer`.
- **RELIQ** (Sethi, Nambisan, Baker): per-qubit port limits force large
  commuting groups to run in sequence; minimizing the depth is NP-hard.
  Requirement here: layers must split into sub-layers, and a scheduler needs
  each rotation's letters and qubit support.
- **MCR** (Mori, Hakoshima, Fujii): rewrites pairs of rotations across two or
  three adjacent T layers and reports T count only. It calls a T gate a π/4
  rotation, which is Litinski's π/8 rotation. Requirement here: cheap flattening
  and regrouping.
- **TMerge** (Zhang and Chen; named by Vandaele et al.): merges two rotations
  with the same axis if every rotation between them commutes with it, in
  `O(n·k²)` for `n` qubits and `k` rotations.

## Decisions

1. **Explicit layers.** `pbc.layer` groups the rotations of one layer.
   `pbc-group-layers` creates layers, and `pbc-inline-layers` removes them. This
   record first decided to optimize on flat IR and to group only for consumers,
   as Catalyst does. [pbc-layered-optimization.md](pbc-layered-optimization.md)
   replaced that decision: passes read the layers of their input and return
   grouped output, and consumers such as schedulers, resource estimates,
   exports, and visualization read the same operations. While a layer
   optimization works, its rotations are inlined, and a `RotationLayering`
   outside the IR holds the layers
   ([pbc-inlined-passes.md](pbc-inlined-passes.md)).

   Rejected: flat IR only, which cannot represent a scheduler's sub-layers or a
   chosen grouping. Rejected: a discardable `pbc.layer = n` attribute on each
   rotation, which a rewrite that recreates the rotation drops silently.

2. **A layer contains only non-Clifford rotations** (`pbc.ppr` with any `k ≥ 3`,
   Sec. 6.1). For Clifford+T input, a layer is a T layer, and each member
   consumes one magic state (Fig. 7). Clifford rotations stay outside:
   absorption removes them. `pbc::verifyLayers` checks this rule, and the
   verifier does not, because absorption moves Clifford rotations through layer
   bodies (decision 3). Measurements stay outside: in normal form they follow
   all rotations, and their classical outcomes create dependences that
   commutation does not capture. Catalyst allows PPMs in layers; a measurement
   layer can be added later. Classically conditioned rotations would need
   dependence edges in the layering; the dependence condition of decision 8
   rejects them until then.

3. **The `pbc.layer` operation.** It reuses the modifier syntax of `qco.inv`
   through `mqt::parseTargetAliasing` and `mqt::printTargetAliasing`:

   ```mlir
   %a1, %b1, %c1 = pbc.layer (%a = %a0, %b = %b0, %c = %c0) {
     %a2, %b2 = pbc.ppr ZZ pi_8 %a, %b : !qco.qubit, !qco.qubit
     %c2 = pbc.ppr X -pi_8 %c : !qco.qubit
     pbc.yield %a2, %b2, %c2 : !qco.qubit, !qco.qubit, !qco.qubit
   } : {!qco.qubit, !qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit, !qco.qubit}
   ```

   - Operands and results are qubits only, and result `i` continues operand `i`,
     because QCO's linear qubit semantics need positional region results. The
     operation implements `WireOpInterface` and `UnitaryOpInterface`, as
     `qco.inv` does, so `qco::verifyLinearity`, the wire tracking, and the QCO
     DD simulator treat a layer as one gate on its qubits. It has the traits
     `qco::QubitScope`, `SingleBlockImplicitTerminator<"YieldOp">`,
     `RecursiveMemoryEffects`, and `RecursivelySpeculatable`. `PBCOps.td`
     declares its own `QubitScope` record, because `QCOOps.td` also defines
     every QCO operation. `qco.yield` cannot be reused, because its parent list
     names only QCO operations.
   - Semantics: the product of the member rotations. The members must commute
     pairwise, so passes may reorder, merge, or split them freely. An empty body
     is the identity.
   - The verifier checks only structure, in linear time: members are `pbc.ppr`,
     block argument `i` flows through the members to operand `i` of `pbc.yield`,
     and each qubit value has one use. It does not check commutation, as
     `scf.parallel` does not check independence; the pairwise check costs
     `O(m²·w/64)` and lives in `pbc::verifyLayers`. The verifier also allows
     Clifford members (`k ≤ 2`), which exist only while Clifford absorption
     moves them through the body; `pbc::verifyLayers` rejects them.
   - `getUnitaryMatrix` multiplies the member matrices with the builder that
     `PPROp::getUnitaryMatrix` uses. `qco::composeBodyMatrix` supports only one-
     and two-qubit embeddings and full-width operations. The matrix is dense, so
     tests stay at about four qubits.
   - Differences from Catalyst: positional qubits only and a restricted body.
     The operation names and the assignment-list form match Catalyst, so IR from
     both projects reads alike.

4. **Metadata is computed, sub-layers are consecutive layers, and the
   commutation check is optional.**
   - `LayerOp` methods return the members, their number, the number for each
     exponent, and the qubit support. Nothing is stored in attributes, so
     nothing goes stale. ODS emits operation classes in alphabetical order, so
     `LayerOp` declarations cannot name `SmallVector<PPROp>`.
   - `summarizeLayers` works on flat and grouped functions. It reports the
     rotation count for each exponent (the T count for `k = 3`), the naive and
     fixed-point layer counts (the T depth), the size of each layer, and the
     number of `pbc.layer` operations.
   - Splitting a layer into consecutive `pbc.layer` operations is always valid.
     A port-limited scheduler such as RELIQ splits layers this way; the number
     of layer operations is then the scheduled depth, while `summarizeLayers`
     still reports the logical depth.
   - `verifyLayers` reports the first Clifford member of each layer, and the
     first anticommuting pair, with an error on the later member and a note at
     the earlier one. Passes that create layers assert it, so the check runs
     only with assertions. Catalyst's GF(2) basis lowers the cost to
     `O(m·w²/64)` if larger layers need it.

5. **Which passes keep, drop, or require layers.**

   | Pass or check                                | Flat input | Grouped input                                                                  | Output  |
   | -------------------------------------------- | ---------- | ------------------------------------------------------------------------------ | ------- |
   | `qco-to-pbc`                                 | QCO input  | not applicable                                                                 | flat    |
   | `pbc-absorb-clifford-rotations`              | supported  | moves Clifford rotations through the layers                                    | grouped |
   | `pbc-reduce-layers`                          | groups it  | requires layered normal form; merges within the layers                         | grouped |
   | `pbc-mcr-merge`, `pbc-mcr-sweep`             | groups it  | requires layered normal form; rewrites within and between adjacent layers      | grouped |
   | `pbc-group-layers`                           | supported  | keeps fixed-point layers; otherwise inlines and recomputes them                | grouped |
   | `pbc-inline-layers`                          | no change  | inlines every layer                                                            | flat    |
   | `pbc::verifyNormalForm`                      | supported  | treats a layer like a rotation: no layer after a measurement                   | none    |
   | `pbc::verifyLayers`                          | succeeds   | checks that the members are non-Clifford and commute                           | none    |
   | `computeRotationLayering`, `summarizeLayers` | supported  | reads members in body order at the position of their layer                     | none    |

   Absorption conjugates every member that a Clifford rotation passes, so the
   members still commute. A Clifford rotation that starts in a layer body keeps
   the layer valid only if it commutes with the later members, as the remainder
   of a merge does. The layers then pass `verifyLayers`, but they need not be
   the fixed point; run `pbc-group-layers` again if it matters.

   `pbc-reduce-layers` and `pbc-mcr-merge` group flat input only if it passes
   `checkReorderable` (decision 8), and accept grouped input only in layered
   normal form: every rotation in a layer and no other operation between two
   layers ([pbc-layered-optimization.md](pbc-layered-optimization.md)).

6. **Shared wire identity and symplectic products.** `WireNumbering` moved from
   `NormalForm.cpp` to `Analysis/Wires.{h,cpp}`. It numbers wires densely in
   order of first appearance, covers scalar roots, constant register slots, and
   `qtensor.from_elements`, and follows `pbc.layer` and every
   `qco::WireOpInterface` operation. A slot holds the wire of the qubit last
   inserted there at a constant index, so a qubit that moves to another slot
   keeps its wire; an insert at a dynamic index keeps the slot assignment, as
   `qco::verifyLinearity` assumes. `PauliString` stores a product as two
   `llvm::BitVector`s, `x` and `z`; two products anticommute when
   `(x₁ ∧ z₂) ⊕ (z₁ ∧ x₂)` has odd popcount, and equal vectors mean the same
   axis. The absorption pass keeps its letter-wise algebra, because it works
   along the dataflow and not over wires.

7. **The analysis computes the fixed point in one pass.** Production code uses
   the `L(j)` recurrence; the tests run Litinski's loop literally as an oracle.
   The layer of rotation `j` is one more than the last layer with a member that
   anticommutes with `j`, so the analysis searches the layers from the last one
   down and stops at the first such member. Before that, it tests the current
   naive layer from its end, which gives the naive partition and a lower bound
   for the layer. Absorption spreads products over many qubits, and about half
   of the pairs of such products anticommute, so a few tests per rotation
   suffice. Sparse products on many wires commute mostly because they share no
   wire. There, the search gives up after as many tests as the fullest wire of
   `j` has rotations, and a scan of the earlier rotations on the wires of `j`
   replaces it. Cost: at most `O(Σ_w m_w² · W/64)` for `m_w` rotations on wire
   `w` and `W` wires, which programs with many commuting rotations reach.
   [pbc-fixed-point-search.md](pbc-fixed-point-search.md) records the
   measurements and the rejected alternatives. The analysis fails with a
   diagnostic for more than one block, a rotation in another region, or an
   untrackable wire. `findMergeGroups` orders its groups by layer and first
   member, independently of pointer or hash order.

8. **Reordering keeps the wiring linear and exchanges only commuting
   rotations.** `reorderRotations` takes a permutation of the function's
   rotations and leaves the IR unchanged on failure.
   - It rejects an order that exchanges an anticommuting pair, with an error on
     the later rotation. The check reads the lists of rotations on each wire
     that decision 7 uses. It is skipped if the fixed-point layers never
     decrease along the new order, as in the order for `pbc-group-layers`: of
     two anticommuting rotations, the earlier one has the smaller layer, so such
     an order keeps every anticommuting pair
     ([pbc-regroup-reuse.md](pbc-regroup-reuse.md)).
   - Dependence condition (`checkReorderable`): no rotation may depend on
     another rotation through an operation that is not a rotation, for example
     `pbc.ppr` → `qtensor.insert` → `qtensor.extract` → `pbc.ppr`, and moving
     operations must not reorder two operations with memory effects.
   - Rewiring: under that condition, the rotations on each wire form one SSA
     chain from an entry value to an exit use. The new order reassigns operands
     along each chain; results stay positional and each value keeps one use.
   - Placement: in the range `S` from the first to the last rotation, an
     operation that is not a rotation moves after all rotations if it uses a
     value of a rotation or of an operation that moves after, also in nested
     regions, or if it has memory effects and follows a moved operation with
     memory effects. The others move before the rotations; each group keeps its
     order. Operations with memory effects in `S` are `qco.alloc`, `qco.sink`,
     `qtensor.alloc`, `qtensor.dealloc`, `qco.gphase`, and the `cbit`
     operations. The rule needs no normal form, keeps the exact unitary and
     global phase, and can extend qubit lifetimes.
   - Rejected: `mlir::sortTopologically`, which orders only by SSA dependence
     and could reorder operations with memory effects. Rejected: repeated
     neighbour exchanges, which need a quadratic number of rewrites.
   - `groupLayer` requires members that are contiguous in block order, as
     reordering leaves them, and rejects Clifford members. `inlineLayer` uses
     `mqt::inlineModifierBody`. `splitLayer` inlines the layer, rewires the
     members into part order, and creates one layer for each non-empty part. To
     move a grouped layer or a rotation between layers, inline, reorder, and
     group again, in linear time.

9. **Reduction and grouping are separate passes without options.** A pipeline
   can group rotations that another pass changed, or reduce them.
   [pbc-layered-optimization.md](pbc-layered-optimization.md) defines how
   reduction works on the layers; the merge rules of decisions 10 and 11 are
   unchanged.
   - `pbc-reduce-layers` moves flat input into its fixed-point layers or reads
     the layers of grouped input, then merges within them (`mergeWithinLayers`):
     every group with one axis in a layer (decision 10), followed by the
     absorption of the Clifford remainders (decision 11). When no merge applies,
     it regroups to the fixed point and stops if that changes nothing. A merge
     replaces the first member in place and removes the others, so it moves no
     rotation. A merge with a Clifford part is skipped where an axis qubit does
     not end after its measurements.
   - `pbc-group-layers` checks the dependence condition, reorders the rotations
     by layer, keeping block order within a layer, and wraps each layer
     (`regroupLayers`). It changes nothing if the layers already are the fixed
     point.
   - Statistics: `pbc-reduce-layers` counts rotations and fixed-point layers
     before and after, merges, skipped merges, and regroupings;
     `pbc-group-layers` counts naive and fixed-point layers. Together they
     separate the effect of compaction from that of merging. LLVM counts
     statistics only with `LLVM_ENABLE_STATS`, which holds for the harness build
     (`-UNDEBUG` against an LLVM with assertions). `pbc::reduceLayers` returns
     the counts of one function in every build.
   - Guarantees: the result of `pbc-reduce-layers` is in layered normal form
     with one fixed-point layer in each `pbc.layer`, and has no two rotations
     with equal axes in one layer, except in skipped groups and in groups whose
     sum needs as many non-Clifford rotations as the group, such as π/8 + π/32.
     Rotation and layer counts never grow, and measurement outcomes and their
     probabilities stay the same. The result of `pbc-group-layers` passes
     `verifyNormalForm` and `verifyLayers`, holds one fixed-point layer in each
     `pbc.layer`, and keeps the exact unitary. A second run of either pass, and
     `pbc-group-layers` after `pbc-reduce-layers`, changes nothing.

10. **Merge arithmetic is exact.** The description of `pbc-reduce-layers` in
    `Passes.td` states the rule: the sum `n·π/2^K` of a group, with `n` taken
    modulo `2^(K+1)`, is written as the non-adjacent form of `n` cut off at
    `k = 3`, followed by at most one π/4 or π/2 rotation and a factor `−I` for
    each subtracted π. `n` uses `llvm::APInt`, because `K` can be 63. A
    brute-force comparison with every signed-digit vector for `K` from 3 to 9
    confirmed that the truncated non-adjacent form has the fewest non-Clifford
    digits; the script was not kept. A group merges only if its sum has fewer
    non-Clifford rotations than the group. The first member in block order
    becomes the sum, with its operands and letters, and the other members are
    erased; this is exact, because every rotation between the members commutes
    with the axis. One `qco.gphase(π)` at the start of the body collects an odd
    number of `−I` factors; there it lies outside the operations that reordering
    moves and never between a Clifford rotation and its next operation. Unlike
    Catalyst, the rule covers cancellation, groups of any size, and mixed
    exponents.

11. **Clifford remainders are absorbed; merges that cannot be absorbed are
    skipped.** `absorbCliffordRotations` (`Transforms/CliffordAbsorption.h`)
    absorbs the remainders with the pass's rewriter; the absorption pass calls
    it too. A merge with a Clifford part applies only if every wire of the axis
    ends in the function after its measurements (`pbc::reachesQubitEnd`): at
    `qco.sink`, `qco.reset`, or in a deallocated register. Otherwise the pass
    skips and counts it, for example when the function returns the qubit. The
    pass decides every merge of an iteration before it changes the IR, because a
    merge does not move the end of another group's wire. A Clifford rotation
    never moves past another one, so `absorbCliffordRotations` sorts the
    remainders into program order and absorbs them from the last to the first.
    Two remainders on a shared wire are therefore both absorbed, in any order in
    which the pass passes them
    ([pbc-absorption-steps.md](pbc-absorption-steps.md)).

12. **The passes change a function only on success.** `transformRotationsOnCopy`
    runs a pass's steps on a clone of each function with rotations or layers and
    moves the clone's body into the original only when every step succeeds.
    `pbc-reduce-layers` needs it, because absorption can be blocked after a
    partial merge, for example by the memory-effect order of the operations that
    move with a rotation. Both passes check their input before any change:
    `pbc-group-layers` through `regroupLayers`, which counts each layer as a
    rotation on its qubits in the dependence check, and `pbc-reduce-layers`
    through `beginLayerOptimization`.

13. **Harness stages.** `pbc-simple-setup` runs `pbc-group-layers` in the stage
    `layers` and then `pbc-reduce-layers` in the stage `reduced`, on the layers
    of the stage before
    ([pbc-layered-optimization.md](pbc-layered-optimization.md), decision 10).
    Both print pass statistics and `summarizeLayers` to stderr, so stdout keeps
    only the IR, and write `layers-output.pbc.mlir` and
    `reduced-output.pbc.mlir`. `--program=clifford-t` selects a three-qubit
    Clifford+T program instead of the Bell pair, followed by measurements of all
    qubits:

    ```text
    h q[0]; t q[0]; cx q[0], q[1]; t q[0];
    t q[1]; h q[1]; t q[1];
    t q[2]; h q[2]; t q[2];
    ```

    After absorption it has six π/8 rotations. The T-H-T sequences on `q[1]` and
    `q[2]` need two layers each; through the CNOT, the first rotation of the
    `q[1]` sequence also acts on `q[0]`. The two sequences are independent, but
    the naive partition of the program order takes three layers, and grouping
    packs them into two. The two T gates on `q[0]` are `X` rotations in the
    first layer, which reduction merges into an absorbed π/4 rotation, leaving
    four rotations in two layers.

## Validation

Three oracles, each independent of the code it checks:

- **Exact unitary** (`mqt::test::expectFullUnitaryEqual`) for rotation-only
  functions that return their qubits, on at most four qubits: reordering,
  grouping, inlining, splitting, the layer matrix, `pbc-group-layers`, and
  `pbc-reduce-layers` with merges that have no Clifford part.
- **Outcome distribution** (`test/OutcomeSimulator.{h,cpp}`, which applies
  `pbc.layer` bodies), within 10⁻¹², for every run whose merges have a Clifford
  part.
- **Literal Litinski loop** in the test file, which must give the naive and
  fixed-point layers of `computeRotationLayering`.

Every pass result must pass `verifyNormalForm` and `qco::verifyLinearity` and
stay the same in a second run. Reduction and grouping results must pass
`verifyLayeredNormalForm` and hold one fixed-point layer in each `pbc.layer`,
and `pbc-group-layers` must not change a reduction result. The outcome cases run
reduction on flat input and on the same program grouped and split into one layer
per rotation, which must reach the same rotation counts
([pbc-layered-optimization.md](pbc-layered-optimization.md#validation)). Qubits
of cases with Clifford remainders end with `qco.sink` or in a deallocated
register, so the merge is not skipped.

Accepted cases:

1. Workflow: the QCO circuit `h a; t a; cx a, b; t a` with both qubits measured,
   through `qco-to-pbc`, `normalize-global-phases`, absorption, and reduction.
   Both T gates become `X` rotations on `a` and merge; the T count drops from 2
   to 0, and the outcome distribution matches the absorbed program and is not
   deterministic.
2. Fig. 6, with and without the `I` letters: naive count 4, layers {1, 3, 5} and
   {2, 4, 6} as two `pbc.layer` operations, unitary kept. This is Litinski's
   published example and the contract for this exact shape.
3. `ZZ`, `XX`, `ZZ` (π/8) on two measured qubits: the `ZZ` pair merges across
   `XX`, and the T count drops from 3 to 1.
4. Without a Clifford part: an opposite-sign π/8 pair cancels, a π/16 pair
   becomes π/8, and eight π/8 rotations become `qco.gphase(π)`, checked with
   global phase.
5. Three equal π/8 rotations, then an anticommuting rotation and a `Y`
   measurement: the π/2 remainder flips signs, which the `Y` measurement
   detects.
6. Two rounds: `Y`, `Z`, `Z`, `X` (π/8) on one qubit. Round 1 merges the `Z`
   pair and turns `X` into `−Y`; round 2 cancels it against `Y`. T count 4 → 0.
7. Mixed exponents: π/8 + π/16 gives π/4 and −π/16.
8. Skipped merge: an equal-sign π/8 pair on a returned qubit gives one skipped
   merge, and both rotations stay in one layer.
9. Grouping: seven rotations on two returned qubits with four naive and three
   fixed-point layers of 3, 2, and 2 members; two `X` rotations that share a
   layer stay unmerged, the unitary is kept, and `pbc-inline-layers` gives layer
   order.
10. 40 seeded random programs on three or four qubits with twelve rotations
    (letters from `I`, `X`, `Y`, `Z`, `k ∈ {3, 4}`, both signs, a third repeated
    products). The analysis must match the literal loop; a random valid order
    and grouping must keep the unitary of the rotation-only variant; reduction
    of the measured variant, flat and split into one layer per rotation, must
    keep the distribution, end in layered normal form, and not increase the
    counts. The generator uses `std::mt19937` with `rng() % n`, as the
    absorption tests do.

Operation cases: custom and generic round trips of `pbc.layer`, including an
empty layer; the verifier rejects a measurement, a captured qubit, swapped yield
operands, a value used twice, and mismatched types; `verifyLayers` rejects
anticommuting members and a Clifford member; `verifyNormalForm` accepts layers
before measurements and rejects a layer after one and a Clifford member.

Rejected cases expect a diagnostic at `loc("offending")` and IR that
`areModulesStructurallyEquivalent` finds unchanged: a Clifford rotation after a
layer (both passes); a register round trip between two anticommuting rotations
and an allocation after a `qco.sink` between rotations (both passes reject them,
because reduction must group its result); a `qtensor.extract` between two layers
(reduction rejects it, grouping regroups it); an order for `reorderRotations`
that exchanges an anticommuting pair; a split with the wrong number of parts;
non-contiguous `groupLayer` members; and a rotation inside `qco.ctrl` for the
analysis.

Commands, from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-simple-setup
ctest --preset release -L pbc-harness
build/release/PBC_Harness/test/pbc-harness-unittests --gtest_filter='*Layer*'
build/release/PBC_Harness/pbc-simple-setup --program=clifford-t --stage=reduced
```

`pbc-simple-setup` deletes the previous contents of `PBC_Harness/outputs` before
it writes new files.

Historical result (3 December 2026, `release` preset with Clang 23 and LLVM 23.1
with assertions): all harness tests pass, and every stage of `pbc-simple-setup`
runs for both programs; the `clifford-t` program gives the counts of decision
13. Deliberate errors in the sign of the non-adjacent form, the `−I` factor, the
candidate skip of the analysis, and the anticommutation check of
`reorderRotations` each made a test fail. `clang-tidy` with `mlir/.clang-tidy`
reports nothing in the new and changed code, the hand-checked source gates pass,
and `uvx prek run --files` passes on the changed files (see the harness lint
notes in [pbc-dialect.md](pbc-dialect.md#validation)). The only remaining
`clang-tidy` findings are in untouched helpers of `simple_setup.cpp`.
[pbc-layered-optimization.md](pbc-layered-optimization.md#validation) records
the validation of the passes in their current form.

## Limitations and follow-ups

Design limitations:

- When an operation with memory effects blocks the absorption of a merge, for
  example a `qco.alloc` between the sink of one qubit and the next measurement
  of another, reduction fails for the whole function and keeps it unchanged. A
  per-merge fallback needs the movability check of the absorption step
  (`advanceCliffordRotation`) before the merge, or a retry without the blocked
  group.
- Qubit reuse: an allocation after a sink between rotations blocks grouping, and
  therefore also reduction and MCR merging, which group their result. Letting
  `qco.alloc` move before the `qco.sink` of another qubit would remove this, at
  the cost of a higher peak qubit count.
- A non-Clifford rotation whose letters are all `I` is a global phase and stays
  in layer 1. The canonicalization listed in `pbc-dialect.md` would replace it
  with `qco.gphase`.

Extensions:

- Hardware-aware splitting, for example RELIQ's port model and list scheduling,
  on top of `splitLayer`. A later reduction or MCR pass regroups when it is
  stuck and undoes such a split, so a pipeline must split after them.
- Measurement layers and classically conditioned rotations, for example the
  magic-state circuit of Fig. 7, need classical dependence edges in the
  layering.
- Catalyst's GF(2) basis, if pairwise commutation checks become slow.

Test gaps:

- The random programs do not assert that each seed merges. If the generator
  changes so that no group forms, the merge path stops being exercised without a
  failure. An assertion on `numMerges` across the seeds would catch it.

Code cleanup:

- `LayerOp` defines its `WireOpInterface` accessors by hand instead of reusing
  `PBC_WireAccessors` in `PBCOps.td`, as `pbc.ppr` and `pbc.ppm` do.
- `PauliString::getLetter` and `PauliString::getWeight` have no callers.
- Consolidation candidates: fold `PauliString` into `Layering`; put the three
  layer passes and their headers into fewer files; share one helper for the
  rotation product that `Layering`, `verifyLayers`, and the `LayerOp` methods
  build separately; share the per-wire chain tracking of `groupLayer` and
  `reorderRotations`. Removing `splitLayer`, the general permutation API of
  `reorderRotations`, or the test-only `LayerOp` metadata would shrink the code
  further, but reverses decisions 4 and 8 and the RELIQ and MCR requirements
  above.

## References

Papers cited in this plan, in order of first citation. The entries were checked
against arXiv on 3 December 2026. [Prior art](#prior-art) names the software
sources.

- D. Litinski, "A Game of Surface Codes: Large-Scale Quantum Computing with
  Lattice Surgery", Quantum 3, 128 (2019),
  [doi:10.22331/q-2019-03-05-128](https://doi.org/10.22331/q-2019-03-05-128),
  [arXiv:1808.02892](https://arxiv.org/abs/1808.02892). Section, page, and
  figure numbers in this plan refer to arXiv v3.
- A. G. Fowler, "Time-optimal quantum computation" (2012),
  [arXiv:1210.4626](https://arxiv.org/abs/1210.4626). Litinski's ref. 21, the
  scheme of his Sec. 5.
- Y. Mori, H. Hakoshima, and K. Fujii, "Nontrivial multi-product commutation
  relation toward reducing T-count in sequential Pauli-based computation", PRX
  Quantum 7, 020345 (2026),
  [doi:10.1103/qw5z-3bwz](https://doi.org/10.1103/qw5z-3bwz),
  [arXiv:2509.20052](https://arxiv.org/abs/2509.20052). The MCR compiler and
  Definition 1 of a T layer.
- M. Amy, D. Maslov, M. Mosca, and M. Roetteler, "A meet-in-the-middle algorithm
  for fast synthesis of depth-optimal quantum circuits", IEEE Transactions on
  Computer-Aided Design of Integrated Circuits and Systems 32(6), 818–830
  (2013),
  [doi:10.1109/TCAD.2013.2244643](https://doi.org/10.1109/TCAD.2013.2244643),
  [arXiv:1206.0758](https://arxiv.org/abs/1206.0758). Litinski's ref. 27.
- P. Selinger, "Quantum circuits of T-depth one", Phys. Rev. A 87, 042302
  (2013),
  [doi:10.1103/PhysRevA.87.042302](https://doi.org/10.1103/PhysRevA.87.042302),
  [arXiv:1210.0974](https://arxiv.org/abs/1210.0974). Litinski's ref. 28.
- M. Amy, D. Maslov, and M. Mosca, "Polynomial-time T-depth optimization of
  Clifford+T circuits via matroid partitioning", IEEE Transactions on
  Computer-Aided Design of Integrated Circuits and Systems 33(10), 1476–1489
  (2014),
  [doi:10.1109/TCAD.2014.2341953](https://doi.org/10.1109/TCAD.2014.2341953),
  [arXiv:1303.2042](https://arxiv.org/abs/1303.2042). Litinski's ref. 29.
- S. Sethi, D. Nambisan, and J. M. Baker, "RELIQ: Optimizing Parallel Execution
  of Commuting Pauli Product Rotations" (2026), preprint,
  [arXiv:2605.23738](https://arxiv.org/abs/2605.23738) (v2). Port-limited
  execution of commuting rotations.
- F. Zhang and J. Chen, "Optimizing T gates in Clifford+T circuit as π/4
  rotations around Paulis" (2019), preprint,
  [arXiv:1903.12456](https://arxiv.org/abs/1903.12456). The merge procedure that
  later papers call TMerge.
- V. Vandaele, S. Martiel, S. Perdrix, and C. Vuillot, "Optimal Hadamard gate
  count for Clifford+T synthesis of Pauli rotations sequences" (2023, revised
  2024), [doi:10.1145/3639062](https://doi.org/10.1145/3639062),
  [arXiv:2302.07040](https://arxiv.org/abs/2302.07040). Names Zhang and Chen's
  procedure TMerge.
