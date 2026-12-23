# Layer-aware Clifford absorption

Status: complete. A library feature: the harness pipeline
(`PBC_Harness/Runtime/pipeline.cpp`) did not change.
[pbc-absorption-steps.md](pbc-absorption-steps.md) later split the rewrite into
reusable steps, and [pbc-layered-optimization.md](pbc-layered-optimization.md)
builds on both. Since [pbc-inlined-passes.md](pbc-inlined-passes.md), the layer
passes absorb on inlined rotations, and only `pbc-absorb-clifford-rotations`
moves Clifford rotations through layers.

## Outcome and scope

`pbc-absorb-clifford-rotations` moves each Pauli or Clifford rotation (`pbc.ppr`
with `k ≤ 2`) past the later non-Clifford rotations and measurements on its
qubits and removes it where all its qubits end. Before this change, it rejected
every function that contained a `pbc.layer`. Now a Clifford rotation before a
layer enters the body, moves past the members as it moves past flat non-Clifford
rotations, and leaves the layer after `pbc.yield`. A Clifford rotation that
starts in a layer body, such as the Clifford rotation of a merge, moves on from
where it is. The description of the pass in `PBC_Harness/Transforms/Passes.td`
and `advanceCliffordRotation` in `Transforms/CliffordAbsorption.h` are the
reference.

Supported seeds are Clifford rotations directly in a `func.func` body or in a
`pbc.layer` there, through any number of layers. Clifford rotations in other
nested regions stay unsupported, and the pass reports them before any change.
`pbc::reachesQubitEnd` sees through layers, so it agrees with the pass: from a
layer body, it continues at the layer result of the same index.

Out of scope: restoring the fixed-point layering (see the limitations), and
changes to the harness stages.

## Why the layer stays valid

Let `U` be the Clifford rotation and `Q_1 … Q_n` the pairwise commuting members.
When `U` enters at the start of the body and moves to `pbc.yield`, every member
is conjugated by the same `U`:

```text
U · Q_1 ⋯ Q_n  =  (U Q_1 U†) ⋯ (U Q_n U†) · U
```

1. `U` never changes while it moves. A member changes exactly when its product
   anticommutes with `U`.
2. Conjugation by one unitary keeps commutation relations, so the members still
   commute in pairs, and the layer keeps its members, their angles, and its T
   count.
3. A changed member `i·s·P·Q` also acts on the qubits of `U` that it did not
   use. The body cannot capture a qubit from above (`QubitScope`), so every
   qubit of `U` must be a wire of the layer before `U` moves through the body.

A Clifford rotation that starts in the body conjugates only the members after
it, so the layer stays valid only if it commutes with each of them. The Clifford
rotation of a merge does: it has the axis of a member.

## Decisions

- **The `pbc.layer` verifier checks only structure.** Members may be Clifford
  rotations; `pbc::verifyLayers` owns the rule that members have `k ≥ 3`,
  together with pairwise commutation. Absorption moves a Clifford rotation
  through a body in several rewrites, and a producer creates the Clifford
  rotation of a merge inside a layer before absorption, so the IR must verify
  between these rewrites, for example when a debug build verifies after each
  pattern or prints IR on failure. `checkLayer` in `Analysis/NormalForm.cpp`
  rejects a Clifford member itself, with the error of a flat Clifford rotation.
- **Enter, move, exit as separate steps.** Entering moves `U` to the start of
  the body and the dependents of `U` after the layer. In the body, `U` moves
  past members with the flat rewrite, so the Pauli algebra and the rules for
  dependents and memory effects exist once. Exiting moves `U` after the layer
  and removes the wires on which only `U` acted, so the layer keeps an extra
  wire only where a member gained a letter. In the IR, `U` needs a wire for each
  of its qubits, so a step that puts `U` into the body adds the missing wires.
  `absorbCliffordRotation` keeps `U` outside the IR while it moves through the
  body, and adds these wires only when a member needs them
  ([pbc-absorption-cost.md](pbc-absorption-cost.md)). The first member that
  anticommutes with `U` for `k = 2` gains all qubits of `U`, so both ways give
  the same wires.
- **Layers are rebuilt by splicing the body** (`pbc::rebuildLayer`), so members
  keep their handles. The function started private to the absorption and became
  public when `pbc::pruneLayers` (removed since then) needed it.
- **Clifford rotations that a producer creates inside a layer are ordinary
  seeds.** No helper moves them out or splits the layer. They must commute with
  the later members on their wires; the pass does not check this.
- **A valid layering is enough.** Absorption does not restore the fixed point.

Rejected: moving a Clifford rotation past a whole layer in one rewrite, with a
helper that places a Clifford rotation created inside a layer before or after
it. It existed only to keep a non-Clifford rule in the verifier true between
rewrites; with the rule in `pbc::verifyLayers`, it is extra code for the same
result. The later loop over a layer body in
[pbc-absorption-cost.md](pbc-absorption-cost.md) needs no second implementation:
the steps and the loop use the same class.

## Validation

`PBC_Harness/test/test_pbc_clifford_absorption.cpp` checks outcome
distributions, rotation and layer counts, and `pbc::verifyLayers` after
absorption (`expectAbsorbed`): accepted cases `Layer`, `LayerGainsWire`, and
`DependentMovesAfterLayers`; `CliffordMemberMatchesFlatProgram`, which compares
a Clifford member that starts in a layer with the flat program; and
`RandomProgramsKeepOutcomeDistribution`, which wraps runs of commuting
non-Clifford rotations in layers with `pbc::groupLayer`.
`PBC_Harness/test/test_pbc_layers.cpp` rejects a Clifford member in
`pbc::verifyLayers` and in the normal-form check. Run from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests
ctest --preset release -L pbc-harness
```

## Limitations

1. **Wider layers.** A member that anticommutes with `U` gains the qubits of
   `U`, so `LayerOp::getSupport` and member weights can grow, as flat absorption
   grows the same rotations. Hardware-aware splitting and resource estimates
   must read the layers after absorption.
2. **Dependents.** If the layer uses a value of a dependent of `U`, or an
   operation with memory effects would be reordered, entering is refused as for
   flat operations, with the error and note of a blocked rotation.
3. **The layers may stop being the fixed point.** Absorption conjugates the
   rotations after `U` but not those before it, so a later member can start to
   commute with a whole earlier layer. `pbc::verifyLayers` still passes, but the
   postcondition and idempotence of `pbc-group-layers` can fail. Run
   `pbc-group-layers` again if the fixed point matters.
4. **Cost.** Entering and exiting take time linear in the number of wires of the
   layer. They rebuild the layer only if its wires change; the body moves by a
   splice.
5. **Several Clifford rotations.** A Clifford rotation never moves past another
   one, inside or outside a layer.
