# Clifford absorption as reusable steps

Status: complete. Implemented and validated locally; no hosted CI builds the
harness. [pbc-mcr-merge.md](pbc-mcr-merge.md) builds on it.
[pbc-absorption-cost.md](pbc-absorption-cost.md) later changed how the rewrites
of decisions 1 and 3 work, but not their results.

## Outcome and scope

`pbc-absorb-clifford-rotations`
(`PBC_Harness/Transforms/CliffordAbsorption.cpp`) moves each Pauli or Clifford
rotation (`pbc.ppr` with `k ≤ 2`) past the later measurements, non-Clifford
rotations, and layers on its qubits, and removes it where all its qubits end.
The description of the pass in `Transforms/Passes.td` stays the reference for
what a rotation can move past and where a qubit ends.

Before this change, one MLIR pattern held the rewrite, and
`pbc::absorbCliffordRotations(seeds)` ran it with the greedy pattern driver. A
caller that creates a Clifford rotation inside a larger rewrite, such as the MCR
merge step, could not use it: the function started its own driver with its own
rewriter, and its result depended on the order in which the driver visited the
seeds.

Absorption is now built on one step, declared in
`Transforms/CliffordAbsorption.h`:

| Function                                       | Does                                                                |
| ---------------------------------------------- | ------------------------------------------------------------------- |
| `advanceCliffordRotation(rotation, rewriter)`  | One step; returns the rotation that continues, or null if removed   |
| `absorbCliffordRotation(rotation, rewriter)`   | Moves the rotation until it is removed, or reports a block          |
| `absorbCliffordRotations(seeds, rewriter)`     | Sorts the seeds into program order and absorbs from the last        |
| `populateAbsorbCliffordRotationPatterns(set)`  | Adds the pattern `AbsorbCliffordRotation`, which wraps one step     |

Callers: the pass passes every Pauli and Clifford rotation with an `IRRewriter`.
`reduceLayersInPlace` in `Transforms/ReduceLayers.cpp` passes the Clifford
remainders of its merges with its own rewriter. `pbc::reachesQubitEnd` did not
change.

## Decisions

1. **One step function owns the rewrite.** `advanceCliffordRotation` does the
   first of these actions that applies: drop the qubits with the letter `I` (and
   remove the rotation if all letters are `I`); remove the rotation if all its
   qubits end; leave the layer if all its results go to `pbc.yield`; enter the
   next `pbc.layer`, or move past the next measurement or non-Clifford rotation
   together with the operations that depend on the rotation. Every action
   replaces the rotation, so a caller continues with the returned handle. The
   step fails without a change and without a diagnostic if the rotation is
   unsupported or blocked. The class `MovingRotation` does the rewrites: it
   takes the rotation out of the IR, moves its qubit values, and puts it back.
   An operation that the rotation passes changes in place, or not at all if it
   commutes with the rotation. The step creates it again only if it gains a
   qubit.

   Reason: the pattern and direct callers need exactly one step, and because the
   step returns the replacement, a loop can follow the rotation without a
   worklist.

2. **The pattern stays, as a wrapper.** `matchAndRewrite` calls the step and
   reports a match failure if it fails. `populateAbsorbCliffordRotationPatterns`
   lets a pattern-based pass add it to its own set. Its API comment states the
   driver condition: the greedy driver enqueues new operations only in its
   scope, so a driver whose seeds all lie in one layer body must set the scope
   to the function body (`GreedyRewriteConfig::setScope`), or a rotation that
   leaves the layer stops.

3. **`absorbCliffordRotation` gives the result of repeated steps.** After each
   step, it moves the rotation on with `MovingRotation::moveFreely`, which does
   not create the rotation again for each operation that it passes. That
   function stops where dependents must move or an operation blocks the
   rotation, and the next step handles or reports this. Each part moves the
   rotation later in program order or removes it, so the loop ends. On a blocked
   step it reports an error on the rotation and a note at its first blocking
   user; the rotation stays where it is blocked, and the earlier steps stay
   applied. An unsupported rotation (not a Clifford rotation directly in a
   function body or in a layer there) gets the pass's existing "cannot be
   absorbed: the pass supports…" error instead, without a change.

4. **`absorbCliffordRotations` absorbs the seeds from the last, without the
   driver.** It reports unsupported seeds first and skips them. It groups the
   other seeds by function, sorts each group into program order (by the position
   in the function body of the seed or its layer, then by the position in the
   layer body; by block order if the function has several blocks), removes
   duplicates, and absorbs from the last seed to the first. After a blocked seed
   it continues, so each seed that stays gets its diagnostic, and it fails at
   the end if a seed stayed.

   The waiting seeds keep valid handles: absorption replaces only the rotation,
   operations after it, and the layers it enters or leaves, whose bodies move
   without a copy; a rotation never moves past an earlier seed.

   Reasons:
   - The pass description already states this order ("from the last to the
     first"); the loop gives it directly.
   - A Clifford rotation never moves past another one. Two remainders of a merge
     on a shared wire were both absorbed only because the driver's worklist
     handled the last seed first. The result no longer depends on the order in
     which the caller passes the seeds.
   - The scope workaround for rotations that leave a layer is gone from the
     library.
   - Callers pass their own rewriter, so a caller with a listener sees every
     change.

5. **Consequences for the pass and the build.**
   - The pass keeps its behavior, its pre-check (unsupported rotations fail
     before any change), and its diagnostic texts. It now reports blocked
     rotations while it absorbs, from the last to the first, instead of in
     program order after a driver run. Each remaining rotation still gets one
     error and a note.
   - `PBCHarnessTransforms` no longer uses the greedy driver and no longer links
     `MLIRTransformUtils`; the test target links it for `applyPatternsGreedily`.

## Validation

New cases in `PBC_Harness/test/test_pbc_clifford_absorption.cpp`:

1. `AbsorbsOneRotation`: two Clifford rotations on a shared qubit.
   `absorbCliffordRotation` on the later one removes it, leaves the earlier one
   with the same handle, and keeps the outcome distribution
   (`test/OutcomeSimulator`). A second call on the earlier one gives a program
   that passes `verifyNormalForm` with the same distribution.
2. `SeedOrderDoesNotChangeResult`: for the 40 seeded random programs of
   `RandomProgramsKeepOutcomeDistribution`, flat and layered,
   `absorbCliffordRotations` with the seeds reversed gives a module that
   `areModulesStructurallyEquivalent` finds equal to the result with the seeds
   in program order. Contract reason for the exact comparison: the function
   sorts the seeds itself.
3. `PatternKeepsOutcomeDistribution`: `populateAbsorbCliffordRotationPatterns`
   with `applyPatternsGreedily` on the same random programs leaves no Pauli or
   Clifford rotation, keeps every other operation and the distribution, and
   passes `verifyLayers` (the checks of `expectAbsorbed`, which takes the
   absorption to run as a parameter). The random programs measure between
   rotations, so `verifyNormalForm` does not apply to them.
4. `ReportsBlockedRotation`: a function returns the qubit of a Clifford
   rotation. `absorbCliffordRotation` fails with one error at `loc("offending")`
   and a note at the `func.return`, and the rotation stays.

The existing absorption, reduction, and layer tests passed without changes.
Mutation check: absorbing the seeds from the first to the last made 8 tests
fail, among them case 2, `LayerReductionTest.RandomPrograms`, and
`LayerReductionTest.ConvertedCircuitLosesBothTGates`, so no extra
`pbc-reduce-layers` case was needed.

Commands, from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests
ctest --preset release -L pbc-harness
build/release/PBC_Harness/test/pbc-harness-unittests --gtest_filter='*CliffordAbsorption*:*LayerReduction*'
```

Latest local result (14 December 2026, `release` preset with Clang 23 and LLVM
23.1 with assertions): all 243 harness tests pass; `pbc-simple-setup` and the
Python module build. `clang-tidy` with `mlir/.clang-tidy` reports nothing in the
changed files, and `clang-format` leaves them unchanged (see the harness lint
notes in [pbc-dialect.md](pbc-dialect.md#validation)).

## Limitations and follow-ups

- A Clifford rotation never moves past another one, even if they commute. A
  caller with several rotations must absorb the later ones first, which
  `absorbCliffordRotations` does. Moving a rotation past a later commuting
  Clifford rotation would remove this rule.
- The step reports nothing about why it failed. `absorbCliffordRotation`
  recomputes the first blocking user for its note; a caller that needs the
  reason must do the same.
- A pass that uses the pattern with the greedy driver must set the scope for
  seeds in a layer body (decision 2).
