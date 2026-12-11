# Layer-aware Clifford absorption

Status: proposed; design decided, not implemented. This is a library feature:
the harness pipeline (`PBC_Harness/Runtime/pipeline.cpp`) does not change.

## Goal and scope

`pbc-absorb-clifford-rotations`
(`PBC_Harness/Transforms/AbsorbCliffordRotations.cpp`) moves each Pauli or
Clifford rotation (`pbc.ppr` with `k ≤ 2`) past the later non-Clifford rotations
and measurements on its qubits and removes it where all its qubits end. Today it
refuses any function that contains a `pbc.layer`: `absorbCliffordRotations`
reports every layer and fails before any change, and the pass description tells
users to run `pbc-inline-layers` first.

This plan lets the existing absorption pattern walk through layers. A Clifford
rotation before a layer enters the body, moves past the members exactly as it
moves past flat non-Clifford rotations, and leaves the layer after `pbc.yield`.
A Clifford rotation that is already inside a layer body, for example the
remainder of a merge of two members, walks from where it is. Absorption then
continues after the layer. This is the "layer-aware absorption" extension in
[pbc-rotation-layers.md](pbc-rotation-layers.md#limitations-and-follow-ups).

In scope:

- The `pbc.layer` verifier allows Clifford rotations in a body. The rule that
  members are non-Clifford moves to `pbc::verifyLayers`, which already owns the
  other property of a valid layering, pairwise commutation.
- Absorption of seeds directly in a `func.func` body or in a `pbc.layer` that is
  directly in a `func.func` body, through any number of layers, in the pass and
  in `pbc::absorbCliffordRotations` (`Transforms/CliffordAbsorption.h`).
- `pbc::reachesQubitEnd` sees through layers, so it agrees with the pass.
- Documentation in `IR/PBCOps.td`, `Transforms/Passes.td`,
  `Transforms/CliffordAbsorption.h`, and `Analysis/Layering.h`.

Out of scope:

- Changes to the harness pipeline or its stages.
- A merge step on grouped IR. `pbc-reduce-layers` keeps inlining; a later
  producer can create its Clifford remainder inside the layer and absorb it.
- Restoring the fixed-point layering. A valid layering, checked by
  `pbc::verifyLayers`, is enough (see problem 3).
- Cliffords in nested regions other than a function body and a layer in it.

## Background: why the layer stays valid

Let `U` be the Clifford rotation and `Q_1 … Q_n` the members of a layer, which
commute in pairs. When `U` enters at the start of the body and walks to
`pbc.yield`, every member is conjugated by the same `U`:

```text
U · Q_1 ⋯ Q_n  =  (U Q_1 U†) ⋯ (U Q_n U†) · U
```

in the convention of `moveRotationPast`. Three facts follow:

1. `U` itself never changes while it moves: `moveRotationPast` places a copy
   with the same letters, sign, and exponent after each operation. A member
   changes exactly when its product anticommutes with `U` on the shared wires.
2. Conjugation by one unitary keeps commutation relations, so the conjugated
   members still commute in pairs. The layer keeps its members, their angles,
   and its T count.
3. A changed member `i·s·P·Q` also acts on the qubits of `U` that it did not use
   (rule "the other rotation qubits have the letters of P"). The body cannot
   capture a qubit from above (`QubitScope`), so every qubit of `U` must be a
   wire of the layer before `U` walks through the body.

A Clifford rotation that starts inside the body conjugates only the members
after it. The layer stays valid if it commutes with each of these members on the
shared wires, because then none of them changes. A merge remainder satisfies
this: it has the axis of a member, and that member commutes with every other
member. Producers must create only such Cliffords inside a layer. Otherwise the
layer can stop commuting, and `pbc::verifyLayers` reports it.

## Design

### Verifier: members may be Clifford, valid layerings may not

`LayerOp::verifyRegions` (`IR/PBCOps.cpp`) checks only the structure of the
body: it contains only `pbc.ppr` of any angle, followed by `pbc.yield`, and
every wire continues from its block argument to the yield operand of the same
index. It no longer checks the angle exponent.

`pbc::verifyLayers` (`Analysis/Layering.cpp`) additionally fails on a member
with `k ≤ 2`, with an error on that member, before it checks commutation.
"Members are non-Clifford" thus becomes a property of a valid layering, like
"members commute", and not an op invariant.

Reason: absorption walks a Clifford through the body over several rewrites, and
a producer creates a remainder inside a layer before absorption. With the old
verifier, the IR would be invalid between these steps. Builds with
`MLIR_ENABLE_EXPENSIVE_PATTERN_API_CHECKS` verify after each pattern, and
`op->dump()` and IR printing on failure verify before they print, so they would
report errors or fall back to the generic form while debugging. A driver that
stops early would also leave IR that does not verify. Moving the rule keeps the
op contract true at every point; `verifyLayers` checks the layering at the
boundaries where it matters.

Consumers that relied on the old verifier:

- `Analysis/NormalForm.cpp`: `checkLayer` treats a layer as one rotation,
  because "the layer verifier allows only non-Clifford rotations". It must
  reject a Clifford member itself, with the error that `checkRotation` gives a
  flat Clifford rotation. Otherwise a layer with a Clifford member passes the
  normal-form check.
- `pbc::groupLayer` already rejects Clifford members on its own and does not
  change. `pbc-group-layers` and `pbc-reduce-layers` inline layers and check
  normal form first, so they do not change.
- `LayerOp::getNumMembersWithExponent`, `getSupport`, `getUnitaryMatrix`, the
  layering analysis, the circuit JSON export, `pbc-to-qco`, and the test
  `OutcomeSimulator` treat members as `pbc.ppr` of any angle. Confirm this while
  implementing; none is expected to change.

### The pattern: enter, walk, exit

`AbsorbCliffordRotation` accepts a seed whose parent is a `func.func`, or a
`pbc.layer` whose parent is a `func.func`. All existing helpers work per block
(`canMovePast`, `findNextOperation`, `collectDependents`, `checkMovable`), so in
a body the "block" is the body. In a body, every user of a qubit value is a
member or `pbc.yield`: a Clifford there is never blocked and has no dependents.

`matchAndRewrite` handles, in this order:

1. **Identity letters.** `dropIdentityQubits`, unchanged.
2. **Removal.** In a function body, remove the rotation if all its qubits end,
   unchanged. In a layer body, `endsQubit` is false, because the user is
   `pbc.yield`.
3. **Exit.** In a layer body, if every result of `U` goes to `pbc.yield`:
   - The wires to remove are the wires of `U` whose block argument has `U` as
     its only use. No member acts on them, so they only pass `U` through.
   - If there are none, create `U` directly after the layer on the layer results
     of its wires, replace the other uses of those results with the new outputs,
     and replace the old `U` with its inputs, so `pbc.yield` returns them.
   - Otherwise rebuild the layer without these wires first. The new `U` takes
     the layer results of its kept wires and the old layer operands of its
     removed wires.
4. **Walk.** In a layer body, if `findNextOperation` finds a member, move past
   it with the existing `moveRotationPast<PPROp>`. Fact 3 guarantees that a
   changed member only gains qubits that are wires of the layer.
5. **Enter.** In a function body, `canMovePast` also accepts a `pbc.layer` in
   the same block, so `findNextOperation` can choose it, and `collectDependents`
   and `checkMovable` apply unchanged. `LayerOp` has `RecursiveMemoryEffects`
   and pure members, so it is effect-free. To enter:
   - Rebuild the layer. Operand `j` is the input of `U` where the old operand
     was a result of `U`, and the old operand otherwise. Append the inputs of
     the qubits of `U` that the layer does not use, in operand order of `U`. The
     appended results replace the other uses of these results of `U`.
   - Create `U` at the start of the body on the block arguments of its wires,
     and replace the other uses of these arguments with the outputs of `U`.
   - Move the dependents after the new layer and erase the old `U`.
6. Otherwise fail the match. In a layer body this happens only while another
   Clifford rotation in the same body uses a result of `U`. Replacing that
   rotation when it moves on makes the driver retry `U`, as for flat rotations.

One static helper in `AbsorbCliffordRotations.cpp` rebuilds a layer with
appended or removed wires: it creates a `LayerOp` with the new operands, splices
the old body into it (`inlineRegionBefore`, constant time), adds or erases block
arguments and `pbc.yield` operands, and replaces the old layer results. Existing
block arguments keep their values, so no member needs remapping. No other code
needs this helper, so it stays private.

Reasons:

- **Reuse.** The walk is the existing flat rewrite. The Pauli algebra and the
  dependent and memory-effect rules exist once.
- **Every qubit of `U` is a wire on entry.** Appending all missing qubits of
  `U`, instead of only the ones that a member needs, removes the need to know in
  advance which members anticommute with `U`. Exit removes the wires that stayed
  unused, so the layer gains a wire only where a member gained a letter.
- **No placement step.** Cliffords created inside a layer are ordinary seeds, so
  producers need no helper that moves them out or splits the layer.

Rejected: passing a whole layer in one rewrite, with a temporary copy of `U`
walked inside, plus a helper that places a Clifford created inside a layer
before or after the layer or splits it. It existed only to keep the old verifier
rule true between rewrites; with the rule in `verifyLayers`, it is extra code
for the same result.

### Other changes

- `absorbCliffordRotations`: remove the up-front layer rejection, and find the
  function of a seed with `getParentOfType<func::FuncOp>()`. The final check
  walks the function, so it also reports a Clifford left in a body.
- Pass support check in `runOnOperation`: accept a Clifford in a layer that is
  directly in a function body; the error for other nested Cliffords stays.
- `reachesQubitEnd`: once `canMovePast` accepts layers, it continues through a
  layer through `getOutputForInput`. When it starts in a body and reaches
  `pbc.yield`, it continues at the layer result of the same index, so a producer
  can ask before it creates a remainder inside a layer. `pbc-reduce-layers`
  inlines layers before it calls this, so its behavior does not change.
- Documentation:
  - `IR/PBCOps.td`: the `pbc.layer` description states the structural rule, and
    that a valid layering, checked by `pbc::verifyLayers`, has only members with
    `k ≥ 3`. Clifford members exist only while Clifford absorption moves them
    through the body.
  - `Analysis/Layering.h`: the `verifyLayers` contract adds the non-Clifford
    rule.
  - `Transforms/Passes.td`: `pbc-absorb-clifford-rotations` describes entry,
    walk, exit, and the seeds it accepts; `pbc-inline-layers` no longer names
    absorption as a pass that needs flat IR.
  - `Transforms/CliffordAbsorption.h`: the seed contract and the failures of
    `absorbCliffordRotations`, and the layer behavior of `reachesQubitEnd`.

## Problems and limits

1. **Wider layers.** A member that anticommutes with `U` gains the qubits of
   `U`, so the layer support (`LayerOp::getSupport`) and member weights can
   grow. Flat absorption grows the same rotations; the layer only makes it
   visible. Hardware-aware splitting (RELIQ) and resource estimates must read
   the layer after absorption.
2. **Dependents and the layer.** If the layer uses a value of a dependent of
   `U`, or an operation with memory effects would be reordered, entry is refused
   as for flat operations. Example: `U` on `a, b`, a `qtensor.insert` of `b`
   before the layer, and a layer that reads the register again. The error and
   the note at the blocking user stay as they are.
3. **The layering may stop being the fixed point.** Absorption conjugates every
   rotation after `U` but none before it. Relations between a rotation before
   and one after `U` can change, so a later member can start to commute with a
   whole earlier layer. `pbc::verifyLayers` still passes, but the
   `pbc-group-layers` postcondition (each member after the first layer
   anticommutes with a member of the layer before) and its idempotence can fail.
   Run `pbc-group-layers` again if the fixed point matters. Flat absorption
   followed by grouping, the current harness order, is unaffected.
4. **Cliffords created inside a layer** must commute with every later member on
   the shared wires (see the background). The pass does not check this;
   `pbc::verifyLayers` reports a layer that stops commuting.
5. **Cost.** Entry and exit rebuild the layer in time linear in its number of
   wires; the body moves by a splice. The walk touches only members on the wires
   of `U`, as the flat walk does.
6. **Several Cliffords.** A Clifford rotation still never moves past another
   one, inside or outside a layer, so their relative order and the driver-order
   dependence recorded in the rotation-layers plan are unchanged.

## Validation

Extend the existing workflows; assert outcome distributions, rotation counts,
and layer validity, not the exact rewrite.

`PBC_Harness/test/test_pbc_clifford_absorption.cpp`:

- Replace the `Layer` rejection case with an accepted case built from the same
  source. Add accepted cases where `U` anticommutes with a member and acts on a
  qubit outside the layer, so the layer gains a wire; where a dependent moves
  after the layer; and where a Clifford member that commutes with all members
  starts inside a layer, compared with the flat program as reference.
- In `RandomProgramsKeepOutcomeDistribution`, wrap runs of contiguous, pairwise
  commuting non-Clifford rotations with `pbc::groupLayer`, so the random
  programs contain layers between Clifford rotations. `expectAbsorbed` already
  checks the outcome distribution with `OutcomeSimulator`, which supports
  `pbc.layer`, and the rotation counts, which include members.
- For layered inputs, also assert that `pbc::verifyLayers` passes and that the
  number of layers is unchanged.

`PBC_Harness/test/test_pbc_layers.cpp`:

- The `CliffordMember` case moves from the verifier rejection cases to the
  `verifyLayers` rejection cases. The `Measurement` case keeps failing in the
  verifier, with the new diagnostic text.
- A layer with a Clifford member fails the normal-form check.

Commands from the repository root:

```bash
cmake --build --preset release
ctest --preset release -R pbc
```

## Decisions

- The pattern walks through layers in several rewrites; no rewrite passes a
  whole layer at once.
- The `pbc.layer` verifier allows Clifford members; `pbc::verifyLayers` owns the
  non-Clifford rule, so IR between rewrites stays valid.
- Clifford rotations that a producer creates inside a layer are ordinary seeds;
  they must commute with the later members on their wires.
- A valid layering is enough; absorption does not restore the fixed point.
- Library feature only; the harness pipeline does not change.
