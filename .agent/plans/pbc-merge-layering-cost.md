# Update the layering after a merge step, and number wires by operation

Status: complete. Validated locally. Builds on
[pbc-mcr-performance.md](pbc-mcr-performance.md) (decisions 2 to 4),
[pbc-fixed-point-search.md](pbc-fixed-point-search.md),
[pbc-regroup-reuse.md](pbc-regroup-reuse.md), and
[pbc-mcr-lazy-partner-scan.md](pbc-mcr-lazy-partner-scan.md). All numbers below
are relative to the state with these plans unless they name the base revision.

[pbc-inlined-passes.md](pbc-inlined-passes.md) replaced part 1: a step now
updates the layering of inlined rotations from its placement, also after an
absorption, and `updateMCRLayers`, `pruneLayers`, and the new layering after an
absorption or a merge round no longer exist. Item 7 of part 1
(`findMergeGroups`) and part 2 are unchanged. The problem, the measurements, and
the reasons below explain why the layering is updated at all.

## Goal and scope

Two independent parts, each with its own commit and criterion:

1. **Local update.** `pbc-mcr-merge` reads only the layers that a step changed,
   as `pbc-mcr-sweep` already does for its exchanges.
2. **Wire numbers by operation.** `WireNumbering` stores one map entry for each
   rotation or layer instead of one for each value, which makes every layering
   cheaper.

Circuits, statistics, printed IR, and diagnostics stay the same. Part 1 comes
first, because it has most of the gain for merging. Part 2 is the only one that
helps `pbc-mcr-sweep` and `pbc-reduce-layers`.

## Problem

Before part 1, `mergeWithinLayers` computed the explicit layering of the whole
function after each step and hashed every product in `findMergeGroups`, and
`applyMCRWindow` pruned every layer. For a circuit with `n = 12` and 3 453
rotations, these are 862 steps, and `mergeWithinLayers` took 87 % of the
instructions of the pass.

A step changes few layers. In 11 810 runs on published, fresh, and random
programs, 99.3 % of 349 000 merge steps leave no Clifford rotation, because the
merged rotations cancel. Such a step changes only the layers of its window and
of its partners, which span a median of three layers, and the layers next to the
window, which the placement can extend.

The first changed layer is spread evenly over the program: the layers before it
hold 30 % of the rotations. Reusing only these layers would therefore save less
than a third.

The remaining full layerings (7 % of the exchanges, the merge rounds, and the
fixed points) took 29 % of the instructions of `pbc-mcr-sweep` before part 2,
most of it for hash maps with one entry for each qubit value.

## Part 1: update the layering after a step

_Replaced by [pbc-inlined-passes.md](pbc-inlined-passes.md), except for item 7._

1. **`applyMCRWindow` updates the layering** (`MCRWindows.{h,cpp}`). It takes
   `RotationLayering&` and guarantees on success that this is the explicit
   layering of the changed function, up to the wire numbers. `applyMCRMergeStep`
   takes `RotationLayering&` too and passes the guarantee on.
   - Before any change, compute `firstLayer` and `lastLayer`: the smallest and
     the largest layer of the window rotations and of the partners in
     `step.merges`. If the step has merges, extend the range by one layer on
     each side where there is one, because the placement of a merge step can
     extend the neighbours of the window. Keep the operation before
     `layerOps[firstLayer]`, which can be null, and the operation after
     `layerOps[lastLayer]`. The step does not change these two.
   - If `cliffords` is empty after the merges, the operations between these two
     are the new layers. Prune them if the step has merges, collect them again,
     and call `updateMCRLayers`.
   - Otherwise absorb, prune the whole function, and compute the layering again,
     as before. Absorption conjugates later rotations and can replace every
     later layer.

2. **`updateMCRLayers(layering, firstLayer, lastLayer, newLayers, window, run)`**
   is `updateExchangedLayers` from `MCRSweep.cpp`, moved to `MCRWindows.cpp` and
   generalized to a result with fewer rotations or layers:
   - The old rotations are the index range `[begin, end)` with `layerOf` in
     `[firstLayer, lastLayer]`; `layerOf` ascends, so `lower_bound` and
     `upper_bound` find it, also next to an empty layer.
   - Map the handles of the old rotations, without those of the window, and then
     those of `run` to their products. A new rotation can have the address of an
     erased window rotation, so the order and the exclusion matter. Partners are
     erased after all new rotations exist, so their addresses are not reused.
   - Read the members of `newLayers` into new `rotations`, `products`,
     `layerOf`, and `layers`. Copy the products before the old ones are
     replaced.
   - Add the difference in the number of layers to `layerOf` of all later
     rotations, and the difference in the number of rotations to the indices in
     all later `layers`.
   - Replace the ranges in the five vectors. Overwrite the common part and erase
     or insert only the rest, so that an exchange, which keeps the number of
     rotations, does not move the later products.

3. **`applyMCRExchange`** has no update of its own and only computes the
   placement. `updateExchangedLayers`, the recomputation after a split, and the
   search for the first new layer are gone.

4. **`mergeWithinLayers(func, layering, rewriter, counts)`** returns
   `LogicalResult`. `layering` is the explicit layering of `func` before the
   call and of the result after it. The first round uses it as it is; the
   function computes a new one only after a round with merges.
   `mergeToFixedPoint` computes the layering before each call.

5. **`mergeWithMCR`** computes the layering before the loop and after each
   regroup that changes the IR, and passes it through the steps and merges.

   Layered input can have empty layers and idle wires. The first step or merge
   removes them from the whole function, and input without either keeps them. A
   local step prunes only its own layers, so after the first step,
   `mergeWithMCR` calls `pruneLayers(func)` and computes the layering again. No
   later change leaves a layer to prune outside its range.

6. **`pruneLayers(ArrayRef<LayerOp>, rewriter)`** in `LayerEditing.{h,cpp}` is
   the previous loop; `pruneLayers(func, rewriter)` calls it for all layers.

7. **`findMergeGroups` compares small layers in pairs.** Skip a layer with at
   most eight members if no two of its products are equal. All other layers use
   the previous code, so there is one way to build the groups. The function
   still reads all layers, which takes 4 % of the pass afterwards. Without this
   change, the hashing would dominate the pass.

**Complexity.** A step without a Clifford rotation costs the size of the layers
in its range, plus `O(N)` cheap index updates and moves of the later products (8
% of the pass afterwards). A step with one costs as much as before.

## Part 2: number wires by operation

All changes are in `Analysis/`.

1. **`WireNumbering`.** Block argument `i` and result `i` of a `pbc.layer`, and
   result `i` of a `pbc.ppr`, continue operand `i`. So `visit` stores for these
   two operations only the wires of the operands, consecutively in
   `SmallVector<unsigned> operandWires_`, and their start in
   `DenseMap<Operation*, size_t> firstOperandWire_`. `getWire` finds the
   operation that defines the value or owns the block argument, and reads the
   wire there. It remembers the last entry of the map that was recorded or
   found, because consecutive operands often come from one operation. All other
   values, also the results of a rotation that was not visited, use the map from
   values to wires. `getOperandWires(op)` returns the wires of a visited
   rotation or layer.

   Wire numbers do not change, because `visit` reads the operands in the order
   in which `getPauliProduct` read them before.

   The numbering refers to operations by address, as it already did to values.
   So the IR must not change while it is in use, which the class comment states.
   All three users only read the IR during its lifetime.

2. **`collectRotations`** visits all operations first and then builds the
   products from `getOperandWires`. The number of wires is known by then, so the
   products are created with their final size: `getPauliProduct` gets an
   optional parameter `numWires = 0` for the initial size.

3. **The search for rotations in other regions** walks only the operations of
   the body that have a region and are not a `pbc.layer`, whose verifier allows
   only rotations. It stays before the numbering, so the same error comes first.

`WireNumbering` is also used by `NormalForm.cpp` and `CircuitJSON.cpp`, which do
not change but must be rebuilt.

## Rejected alternatives

- **Part 2 alone.** `pbc-merge` becomes 1.84 times faster at `n = 12`, against
  13.2 times with part 1.
- **Reusing only the layers before the first changed one.** It saves at most 30
  % and needs the wires at the boundary. It would also cover the steps with a
  Clifford rotation, but these are only 0.7 % of all.
- **Renumbering all layers but reusing the products by handle.** It is simpler,
  but visits every rotation of the program after each step.
- **Checking only changed layers in `findMergeGroups`.** The full check is cheap
  after item 7 and cannot miss a group.
- **A comparison with a new layering in an `assert`.** The benchmark build has
  assertions on, so it would undo the gain (decision 5 of
  `pbc-mcr-performance.md`).

## Expected gain

Prototype, median of five circuits, three repetitions. Part 1 is relative to the
state with the three earlier plans, part 2 to part 1:

| `n` | Variant           | Before (s) | Part 1 (s) | Ratio | Part 2 (s) | Ratio |
| --: | :---------------- | ---------: | ---------: | ----: | ---------: | ----: |
|   9 | `pbc-sweep`       |      0.129 |      0.126 |  1.03 |      0.095 |  1.35 |
|   9 | `pbc-merge`       |      0.162 |      0.030 |  5.32 |      0.027 |  1.14 |
|   9 | `pbc-reduce`      |      0.007 |      0.007 |  1.01 |      0.005 |  1.49 |
|   9 | `pbc-merge-sweep` |      0.161 |      0.030 |  5.41 |      0.027 |  1.13 |
|  12 | `pbc-sweep`       |      1.599 |      1.549 |  1.03 |      1.276 |  1.24 |
|  12 | `pbc-merge`       |      3.278 |      0.249 | 13.18 |      0.233 |  1.09 |
|  12 | `pbc-reduce`      |      0.043 |      0.043 |  1.00 |      0.026 |  1.61 |
|  12 | `pbc-merge-sweep` |      3.268 |      0.251 | 13.00 |      0.230 |  1.09 |

The ratios of part 2 come from a separate alternating run. The ratio of
`pbc-sweep` for part 1 varied between 0.95 and 1.04 over three runs of nearly
the same code, so part 1 has no proven effect on the sweep. This plan and the
three earlier ones together, against the base revision at `n = 12`: `pbc-sweep`
2.53 to 1.29 s, `pbc-merge` 4.14 to 0.24 s, and `pbc-reduce` 0.365 to 0.027 s.

Sparse programs with up to 5 000 rotations on up to 2 000 wires and programs
with many commuting rotations are not slower with either part.

**What remains.** At `n = 12`, the search for a step, which starts again at the
first layer each time, takes 48 % of `pbc-merge`, and the rewrite and its layers
37 %. Clifford absorption takes 70 % of `pbc-sweep`.

## Relation to the other ideas

- **Lazy partner scan:** both change `MCRMerge.cpp`, but different functions.
  Without it, listing all rotations would take most of the pass after part 1.
- **Fixed-point search and order check:** no overlap in code. Part 2 also makes
  their layerings cheaper.
- **Clifford absorption:** no overlap in code. It becomes the largest part of
  the sweep. If it stops replacing the operations that it passes, a local update
  after a split may become possible; this plan does not need it.

## Risks

- **A stale layering gives a wrong circuit, not a crash.** This is the main risk
  of part 1. The range must cover every changed layer. The tests below compare
  the updated layering with a new one after each step and each exchange.
- **A future rewrite or placement that changes a layer outside the range**
  breaks the update. The contract of `MCRPlacement` states that a placement
  changes only the layers of the window and, for a step with merges, their
  direct neighbours.
- **`numWires` can stay larger than in a new layering** if a merge removes the
  last rotation on a wire that nothing else uses. As with the wire numbers, no
  consumer depends on it.

## Tests

- `runMCRStepsChecked` in `test_pbc_mcr_merge.cpp` compares the layering with
  `expectExplicitLayering` after each step too, not only after
  `mergeWithinLayers`.
- `MCRMergeTest.StepsKeepLayeredNormalForm` has two more programs, because no
  other test notices a range that ignores a partner after the window or the
  layer directly after it. Both have three qubits, are grouped with
  `groupCommutingRuns`, and use StandardMCR only:
  - partners several layers before and after the window, eight rotations left:
    `−XYI, IIZ, IIX, IYZ, XXI, YYI, XYI, YXI, IXZ, IIX, IIZ, −XXI`;
  - a partner only before the window, and a result that joins the layer after
    the window, four rotations left: `−XYI, XXI, YYI, XYI, YXI, XXZ`.
- `MCRMergeTest.StepRemovesIdleWiresOfAllLayers` covers the pruning after the
  first step: the program `−XY, XX, YY, XY, YX, ZI, XI, ZI, XI, ZI` on two
  qubits in its fixed-point layers, with and without a third qubit that passes
  through every layer. With StandardMCR only, both give one step, no split, no
  regroup, and equal modules. `addIdleWire` in `PBCTestSupport` adds such a
  wire, also for `MCRSweepTest.SweepRemovesIdleWires`.
- Part 2 has no new test. The layer, normal form, and export tests cover the
  numbering, and `LayerTest.RejectsRotationInOtherRegion` the third item.

The suite fails for each of these mutations of part 1: no pruning after the
first step, no extension by the layer before or by the layer after the window, a
range that ignores the partners before or after the window, no shift of the
later layer numbers or indices, a local update despite an absorption without a
split, no pruning of the changed layers, no new layering after a regroup, and no
groups in small layers. For part 2, it fails without the search for rotations in
other regions, without the wires of layer results and arguments, and if
`getWire` does not replace the last entry.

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
accepted state on the published, fresh, and random programs, after each part.

Results of part 1:

- Identical outputs on all 11 810 such runs.
- A build that compares the layering after every `applyMCRWindow` with a new
  one, up to a permutation of the wires, finds no difference in the same runs:
  218 642 exchanges and 346 452 merge steps with a local update, and 19 287
  rewrites with a new layering. The same check in the C++ tests with 1 500
  instead of 30 random programs, which also start from other layers than the
  fixed point, finds none either.
- 270 C++ and 87 Python tests pass, and `clang-tidy` reports nothing in the
  changed files.

Results of part 2:

- Identical outputs on all 11 810 such runs.
- A build that runs the previous numbering next to the new one, in the layer
  analysis, the normal form check, and the export, finds the same wire for each
  value, the same origins, and the same diagnostics. In the same runs, it also
  compares the products and layers of 902 214 layerings with 66 million
  products, and finds no difference.
- The same build reports equal diagnostics in equal order for 384 small programs
  that combine rotations in another region, a layer in another region, registers
  with constant and dynamic indices, and rotations outside a layer, and for a
  function with two blocks.
- 270 C++ and 87 Python tests pass, and `clang-tidy` reports nothing in the
  changed files.

## Acceptance criteria

With identical results on all compared runs, on the five `fresh_large_with_swap`
circuits with `n = 12`, measured alternately with the last accepted state:

- **Part 1:** the median time of `pbc-merge` falls by a factor of at least 8
  (prototype: 13.2). Result: met. The median falls from 3.42 to 0.26 s, a factor
  of 12.9, and 12.4 to 13.3 for the single circuits.
- **Part 2:** the median time of `pbc-sweep` falls by a factor of at least 1.15
  (prototype: 1.24, and 1.23 to 1.28 for the single circuits). Result: met. The
  median falls from 1.59 to 1.30 s, a factor of 1.22 in two runs, and 1.20 to
  1.27 for the single circuits. Repeated runs of one build vary by a few
  percent; one earlier run gave 1.15.
