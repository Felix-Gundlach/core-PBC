# Absorb a Clifford rotation without creating it at every step

Status: complete. Validated locally, and the result meets the acceptance
criterion. Builds on
[pbc-clifford-absorption.md](pbc-clifford-absorption.md),
[pbc-layer-aware-absorption.md](pbc-layer-aware-absorption.md), and
[pbc-absorption-steps.md](pbc-absorption-steps.md). The numbers are relative to
the state with these plans:
[pbc-fixed-point-search.md](pbc-fixed-point-search.md),
[pbc-regroup-reuse.md](pbc-regroup-reuse.md),
[pbc-mcr-lazy-partner-scan.md](pbc-mcr-lazy-partner-scan.md), and both parts of
[pbc-merge-layering-cost.md](pbc-merge-layering-cost.md).

## Goal and scope

`absorbCliffordRotation` takes the Clifford rotation out of the IR, moves its
qubit values through the program, and changes only the operations that
anticommute with it. Circuits, statistics, printed IR, locations, and
diagnostics stay the same. The rules of `pbc-absorb-clifford-rotations`, the
public functions, and the steps of `advanceCliffordRotation` do not change.

The change is in `Transforms/CliffordAbsorption.{h,cpp}`, with one helper in
`IR/PBCOps.{h,cpp}`.

## Problem

Before this change, `pbc-mcr-sweep` absorbed the Clifford rotation of each
exchange with a split through the rest of the program. In the state with the
four earlier plans, absorption took 70 % of the instructions of the sweep
(`n = 12`, 3 453 rotations), and `PPROp::create` alone 44 %.

`advanceCliffordRotation` created two operations for each one that it passed:
the passed one, also if it commuted with the rotation, and the rotation itself.
It also created the rotation when it entered and left a layer, and rebuilt a
layer to add wires that it often removed again.

Little of this was needed. In the same run, the rotations pass 67 976 members.
Half of these passes change no letter: the products commute, or the rotation is
a Pauli rotation and changes only the sign. 44 % of them (30 121) change only
the letters and the sign, on the same qubits. The other 6 % (4 074) add a qubit
and need a new operation, because the number of results of an operation is
fixed.

## Design

### The rotation outside the IR

A class `MovingRotation` in the anonymous namespace of `CliffordAbsorption.cpp`
holds a rotation `U` that is not in the IR:

- the location, sign, and angle exponent;
- the letters, none of which is `I`, and for each the qubit value on which `U`
  acts at its position;
- the position, as an insertion point. The `pbc.layer` around `U`, if any, is
  the parent of its block.

In a layer body, a qubit of `U` without a wire of the layer keeps its value from
before the layer. It is recognized by its parent block (`isOutsideLayer`).

| Member              | Does                                                                                                         |
| ------------------- | ------------------------------------------------------------------------------------------------------------ |
| constructor         | Drops the letters `I`, then replaces the operation with its operands                                         |
| `insert()`          | Adds the missing wires, creates the operation at the position, and moves the other uses to its results       |
| `movePast(next)`    | Conjugates a measurement or non-Clifford rotation (below)                                                    |
| `leaveLayer()`      | Goes after the layer. Removes the wires of `U` on which no member acts                                       |
| `addMissingWires()` | `rebuildLayer` with a wire for each outside qubit, in the order of `U`                                       |
| `advance(next)`     | `movePast`, or goes to the start of a layer body, with the block argument of each used wire. No layer change |
| `moveFreely()`      | The loop below                                                                                               |

**`movePast(next)`** finds the operand of `next` for each qubit through its one
use, and the parity of anticommuting letters.

- If `next` commutes with `U`, it does not change.
- If it anticommutes and `k = 1`, only its sign changes, in place.
- If it anticommutes and `k = 2`, call `addMissingWires()` and compute the
  product as before. If `next` has all qubits of `U`, set the letters and the
  sign in place. Otherwise create the changed operation (`addQubits`), with the
  other qubits after those of `next`, move the later uses of these qubits to its
  results, and replace `next`.

Then the qubits that `next` uses continue at its results.

A layer thus gets missing wires only when a member needs them. This gives the
same wires as before, where entering added all wires and leaving removed the
unused ones: the first member that anticommutes with `U` for `k = 2` gains all
qubits of `U`, so either all missing wires stay or none.

**`leaveLayer()`** marks a wire as unused if its value is still the block
argument. Collect the uses after the layer before `rebuildLayer`, and read the
new values from these uses, because rebuilding replaces the results.

### The two callers

**`moveFreely()`** repeats, while `U` has a qubit:

1. Find the first user of the qubits in block order, without the outside qubits.
   The answer is null if a user is in another block.
2. If it is `pbc.yield`, call `leaveLayer()`. No member is then left.
3. If the rotation can move past it (`canMovePast`), call `advance`.
4. If `U` is not in a layer and all its qubits end (`endsQubit`), return null:
   `U` is absorbed.
5. Otherwise, return `insert()`.

If the first user is the next operation, nothing before it depends on `U`: no
dependents move, and `checkMovable` cannot fail. All other cases, that is
dependents, another Clifford rotation, and a blocked rotation, end the loop. The
rotation is then exactly where the earlier steps would have put it.

**`absorbCliffordRotation`** alternates between one `advanceCliffordRotation`
step and `moveFreely()` until one of them removes the rotation. If the step
fails, it reports the error as before. The step comes first, so a rotation that
is blocked from the start keeps its handle and discardable attributes. This
creates the rotation at most once more for each absorption.

**`advanceCliffordRotation`** keeps its checks and its steps, but uses the class
for its rewrites. This removed `dropIdentityQubits`, `moveRotationPast`,
`enterLayer`, and `exitLayer`, so the Pauli algebra and the handling of wires
exist once:

- a letter `I`: construct and, if a qubit is left, `insert()`;
- all results go to `pbc.yield`: construct, `leaveLayer()`, `insert()`;
- otherwise, after `checkMovable`: construct, `advance(next)`, `insert()`, and
  move the dependents after the new rotation, or after the layer that it
  entered.

It must keep one step for each layer that it enters and each that it leaves. In
the greedy driver, a rotation can wait before a later Clifford rotation in a
layer. If it waited before the layer instead, the driver might not retry it when
that rotation leaves. The constructor erases the operation, which makes the
driver retry the operations that define its operands, as before.

### Other changes

- `getPauliProductAttr(context, letters)` in `IR/PBCOps.{h,cpp}` returns the
  attribute of a product. `buildProduct` and `movePast` use it.
- API comments: `absorbCliffordRotation` gives the result of repeated steps
  instead of calling the step repeatedly. An operation that the rotation passes
  keeps its handle and its discardable attributes unless it gains a qubit.
- Records: decisions 1 and 3 of `pbc-absorption-steps.md`, decision 3 of
  `pbc-clifford-absorption.md`, and "Enter, move, exit", the rejected
  alternative, and limitation 4 of `pbc-layer-aware-absorption.md` describe the
  new rewrites.

**Complexity.** Passing an operation costs time linear in the weight of `U` and
the number of letters of the operation. A layer costs time linear in the weight
and in its number of wires, and is rebuilt only if its wires change. Program
parts without a qubit of `U` are not visited, as before.

## Relation to the earlier rejection

`pbc-layer-aware-absorption.md` rejected moving past a whole layer in one
rewrite. That rewrite needed a second implementation of the algebra and a helper
for Clifford rotations that start inside a layer, and its only purpose was a
stricter verifier. Here, the same class serves both the steps and the loop, a
rotation can start in a layer body, and the reason is measured time.

## Rejected alternatives

- **Only cheaper steps.** The new class in `advanceCliffordRotation` without
  `moveFreely` makes the sweep 1.20 (`n = 9`) and 1.33 (`n = 12`) times faster,
  against 1.93 and 2.36 for the full prototype. The rotation is still created at
  each step, and the layers are still rebuilt.
- **Looking up each Pauli letter attribute once per product.** It saves 3 to 4 %
  of the sweep, which is within the noise. It can be added in
  `getPauliProductAttr` later.
- **One pass for all seeds with a tableau.** A split has one Clifford rotation,
  so the sweep gains nothing. It would need its own rules for dependents and
  errors.
- **Moving dependents in the loop.** The programs of the MCR passes have none in
  layered normal form, and the step already handles them.

## Gain

Median of five circuits, five repetitions, alternating with the state of the
four earlier plans:

| `n` | Variant           | Before (s) | After (s) | Ratio | Ratio of single circuits |
| --: | :---------------- | ---------: | --------: | ----: | :----------------------- |
|   9 | `pbc-sweep`       |      0.098 |     0.054 |  1.82 | 1.67 to 1.91             |
|   9 | `pbc-merge`       |      0.028 |     0.027 |  1.01 | 1.01 to 1.03             |
|   9 | `pbc-reduce`      |      0.005 |     0.005 |  1.01 | 0.99 to 1.03             |
|  12 | `pbc-sweep`       |      1.319 |     0.569 |  2.32 | 2.05 to 2.36             |
|  12 | `pbc-merge`       |      0.240 |     0.233 |  1.03 | 1.02 to 1.03             |
|  12 | `pbc-reduce`      |      0.027 |     0.027 |  1.01 | 0.97 to 1.02             |

An earlier run with three repetitions gave 1.84 for `pbc-sweep` at `n = 9`, and
2.28 at `n = 12`. The effect on `pbc-merge` and `pbc-reduce` is within the
noise. All five plans together take `pbc-sweep` at `n = 12` from 2.54 to 0.56 s,
4.6 times faster than the base revision.

In the prototype, absorption then takes about a quarter of the instructions of
the sweep. Computing layerings takes 36 %, much of it after splits. Because
absorption now keeps most operations, a later plan could update the products and
layers of only the changed rotations.
[pbc-inlined-passes.md](pbc-inlined-passes.md) does this: the layering
conjugates its products itself, and the three layer passes absorb on inlined
rotations. The path through `pbc.layer` operations and `rebuildLayer` remains
for `pbc-absorb-clifford-rotations`.

## Relation to the other ideas

No overlap in code, and no dependency: the change also works without the other
plans, but the ratio is then smaller, because absorption was 24 % of the sweep
at the base revision.

## Risks

- **Wrong wires or positions in rare shapes**: rotations that are blocked inside
  a layer, unused wires, and dependents. This is the main risk. The random
  comparison below covers these shapes; repeat it after a change here.
- **Stale values.** `MovingRotation` holds values and handles while the IR
  changes. Only the class itself may change the IR between its construction and
  `insert()`.
- **Discardable attributes.** Before, each passed rotation, measurement, or
  rebuilt layer lost them, because it was created again. An operation that
  changes in place or not at all now keeps them. No pass or importer of the
  harness sets any, so this shows only for handwritten IR with such attributes.
  It is the one known difference in printed IR.

## Tests

`CliffordAbsorptionTest.StepsGiveTheSameProgram` repeats
`advanceCliffordRotation` for each Clifford rotation from the last to the first,
for the 40 random programs of `SeedOrderDoesNotChangeResult`, flat and layered,
and compares the module with the result of the pass
(`areModulesStructurallyEquivalent`). The contract reason is the API comment of
`absorbCliffordRotation`.

With this test, the suite fails for each of these mutations: unused wires stay,
`insert()` does not add missing wires, `moveFreely` ignores dependents,
`leaveLayer` keeps the old position, the sign or the letters do not change in
place, the sign does not change for `k = 1`, and the new wires are assigned in
reverse order. Without the new test, no test notices the first one. Skipping a
user in another block instead of stopping is not noticed; no tested program has
such a user before the next operation.

## Validation

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-harness-python
ctest --preset release -L pbc-harness
.venv/bin/python -m pytest -q PBC_Harness/test
.venv/bin/python -m PBC_Harness.Benchmark.mcr_profile count \
  --dataset PBC_Harness/benchmark_runs/datasets/fresh_large_with_swap \
  --baseline <last accepted state>
```

Compare circuit JSON, statistics, layer counts, and printed IR with the last
accepted state on the published, fresh, and random programs. The sweep
instruction count can change by several percent through relinking alone, so
decide by time.

Results of the implementation:

- 60 000 random PBC programs give byte-identical IR with locations and
  byte-identical diagnostics before and after the change. They contain layers
  with Clifford members and unused wires, measurements, resets, early sinks,
  registers whose slots are extracted again, QCO gates that block a rotation,
  and subsets of the seeds. In a fifth of them, the greedy driver applies the
  pattern. Absorption fails in 15 004 of them, before and after. The result is
  the same if each Clifford rotation has a discardable attribute.
- The quick equivalence run (217 programs, 2 170 runs) shows no difference.
- All 271 C++ tests and 87 Python tests of the harness pass. `clang-tidy`
  reports nothing in the changed sources.

## Acceptance criterion

With identical results on all compared runs, on the five `fresh_large_with_swap`
circuits with `n = 12`, measured alternately with the last accepted state, the
median time of `pbc-sweep` falls by a factor of at least 1.8 (result: 2.32).
