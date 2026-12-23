# Skip the pairwise order check for orders that follow the layers

Status: complete. Validated locally. Builds on
[pbc-rotation-layers.md](pbc-rotation-layers.md) (decision 8) and
[pbc-fixed-point-search.md](pbc-fixed-point-search.md). All shares and gains
below are relative to the state with the fixed-point search.

[pbc-inlined-passes.md](pbc-inlined-passes.md) later gave the layer
optimizations a `regroupLayers` for a layering outside the IR, which orders the
rotations without this check and without a second layering. The shortcut below
still serves `pbc-group-layers` and the grouping of flat input.

## Goal and scope

Make `reorderRotations` in `PBC_Harness/Transforms/RotationMotion.cpp` cheap for
the orders that `regroupLayers` gives it. It stays a checked function with the
same signature, results, and diagnostics. No caller changes.

The original idea was to compute the fixed point once instead of up to four
times at the start of a pass. With the fixed-point search, a repeated layering
is cheap, so this plan does not remove it (see
[Rejected alternatives](#rejected-alternatives)).

## Problem

`regroupLayers` computes the fixed-point layering, sorts the rotations by layer,
and calls `reorderRotations`. This function computes the layering again, for the
same order, and then checks every pair of rotations that share a wire for an
exchange of anticommuting rotations. The products are dense, so the check visits
almost every pair, although an order by layer cannot fail it.

Shares of the pass in a callgrind profile, one circuit with `n = 12` and 3 453
rotations, with the fixed-point search:

| Part                                                             | sweep | merge | reduce |
| :--------------------------------------------------------------- | ----: | ----: | -----: |
| Pairwise check in `reorderRotations`                             |  24 % |   3 % |   69 % |
| Layering in `reorderRotations`                                   | 1.6 % | 0.2 % |  2.2 % |
| Layering in `beginLayerOptimization`                             | 0.3 % | 0.1 % |  3.4 % |
| `regroupLayers` at the start of `sweepWithMCR`                   | 0.3 % |     – |      – |
| All fixed-point layerings in `regroupLayers` (42 / 14 / 2 calls) | 3.3 % | 0.2 % |  5.6 % |

## Design

`reorderRotations` already has the fixed-point layering of the current order. Of
two rotations that anticommute, the earlier one has the smaller layer. If the
layers never decrease along the new order, every anticommuting pair therefore
keeps its order, and the check cannot fail. Test this first, after the
permutation check:

```cpp
// Of two rotations that anticommute, the earlier one has the smaller layer.
// An order in which the layers never decrease therefore keeps every such pair
// in order. For any other order, only candidates that the order moves after
// rotation j need the commutation test.
const bool followsLayers = llvm::is_sorted(order, [&](PPROp a, PPROp b) {
  return layering->layerOf[indexOf.at(a)] < layering->layerOf[indexOf.at(b)];
});
```

Run the present pairwise loop only if `followsLayers` is false. The loop and its
diagnostic do not change. Prefer an `if` around the loop to an extra condition
in its header.

**Contract.** The function accepts and rejects the same orders as before: the
shortcut only accepts orders that the loop accepts, and all others reach the
loop. It relies only on the documented property of `RotationLayering`, not on
how the caller obtained the order. The function computes the layering itself, so
no result can be stale.

**Complexity.** `O(N)` map lookups in addition to the layering. For other
orders, the bound `O(Σ_w m_w² · W/64)` stays.

**Documentation.**

- `RotationMotion.h`, `reorderRotations`: the sentence "The cost is that of
  `computeRotationLayering`" becomes: for an order in which the fixed-point
  layers never decrease, as `regroupLayers` uses, the cost is that of
  `computeRotationLayering`. Any other order also needs a comparison of the
  rotations in pairs, at most `O(Σ_w m_w² · W/64)`.
- `pbc-rotation-layers.md`, decision 8: name the shortcut and its reason.
- `LayerEditing.h`, `regroupLayers`: "the cost is that of two
  `computeRotationLayering` calls" becomes true again and stays.

### Rejected alternatives

- **An unchecked variant of `reorderRotations` for `regroupLayers`.** _The
  passes now use one on inlined rotations; `pbc-group-layers` keeps the check
  ([pbc-inlined-passes.md](pbc-inlined-passes.md))._ It also saves the second
  layering. Prototype, together with the next item: 3 ms less for `pbc-reduce`
  at `n = 12`, and no measurable gain for `pbc-sweep`. It would leave the
  checked function without a caller outside the tests, and a wrong order would
  silently change the program.
- **Reuse at the start of a pass.** After grouping flat input,
  `beginLayerOptimization` could count the `pbc.layer` operations and their
  members, and `sweepWithMCR` could skip its first `regroupLayers`. Prototype: 5
  ms less for `pbc-reduce` at `n = 12` (0.042 to 0.037 s) and 1 to 2 % for
  `pbc-sweep`, which is within the noise. It adds a second way to compute the
  same counts and couples both functions through `numRegroups`. Reconsider it
  only if `pbc-reduce-layers` alone becomes important.
- **Passing a `RotationLayering` between the functions or caching it.** _Now
  done, because every rewrite updates the layering
  ([pbc-inlined-passes.md](pbc-inlined-passes.md))._ Each change of the IR
  invalidates it, and one fixed-point layering costs about 5 ms for 3 450
  rotations.
- **Skipping the explicit layering after a regroup.** It takes 0.7 % of the
  sweep for all its sweeps together.

## Expected gain

Prototype against the state with the fixed-point search, median of five
circuits, five repetitions:

| `n` | Variant      | Before (s) | After (s) | Ratio | Instructions |
| --: | :----------- | ---------: | --------: | ----: | -----------: |
|   9 | `pbc-sweep`  |      0.137 |     0.128 |  1.07 |        −16 % |
|   9 | `pbc-merge`  |      0.175 |     0.172 |  1.02 |         −3 % |
|   9 | `pbc-reduce` |      0.009 |     0.007 |  1.26 |        −19 % |
|  12 | `pbc-sweep`  |      1.642 |     1.538 |  1.07 |        −23 % |
|  12 | `pbc-merge`  |      3.738 |     3.725 |  1.00 |         −3 % |
|  12 | `pbc-reduce` |      0.073 |     0.042 |  1.74 |        −48 % |

Times are those of the passes. Instructions also cover building the program and
the export; at `n = 9` they are for the published circuits, the times for the
fresh ones. The removed loop executes many cheap instructions, so the
instruction counts overstate the gain in time.

**Limits of the measurement.** Relinking the same code with an unused data
object changes the instruction count of `pbc-sweep` by up to 7 % (58.4 to 62.5 ·
10⁹ before the change, 46.0 to 49.1 · 10⁹ after it), because MLIR hashes
addresses. `pbc-merge` and `pbc-reduce` change by less than 1 %. Such builds
differ by up to 2 % in time. A difference of a few percent in either number for
`pbc-sweep` is therefore no evidence.

## Relation to the other ideas

- **Fixed-point search:** independent in code. It does not touch this check,
  which reads `rotationsOnWire`, so that field stays public. Without the search,
  this change still removes the loop, but the layerings then dominate.
- **`matchMCRMergeStep`, the explicit layering in `mergeWithMCR`, Clifford
  absorption:** no overlap.

## Risks

- **An error in the fixed-point layering would no longer be caught here.** The
  pairwise loop was an independent check of the order from `regroupLayers`. The
  passes still check their result with `verifyLayeredNormalForm` in builds with
  assertions, but this does not compare the order with the input. The tests
  compare the layering with Litinski's literal loop and the unitaries before and
  after grouping.
- **The gain for the MCR passes is small:** 7 % of the sweep time and nothing
  measurable for merging.

## Tests

`ReorderRejectsExchangeOfAnticommutingRotations` in `test_pbc_layers.cpp` covers
an invalid order. With the prototype, it fails if the shortcut accepts every
order, and also if it compares the layers in the wrong direction.

`ReorderKeepsUnitaryAndMovesOtherOperations` covers a valid order that needs the
pairwise loop. Its order goes back from layer 1 to layer 0, which the test
asserts, and exchanges two commuting rotations that share a qubit. The orders by
layer in the grouping tests take the shortcut.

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
accepted state on the published, fresh, and random programs. The prototype gives
identical results on all 11 810 such runs, and all 268 C++ tests of the harness
pass with it.

The implementation gives identical results on all 11 810 runs, and 268 C++ and
87 Python tests pass.

## Acceptance criterion

With identical results on all compared runs, the median time of `pbc-reduce` on
the five `fresh_large_with_swap` circuits with `n = 12`, measured alternately
with the state that has the fixed-point search, falls by a factor of at least
1.5 (prototype: 1.74). Report `pbc-sweep` as well, but do not decide by it,
because its gain is only a few times the noise.

Result: met. The median time of `pbc-reduce` falls from 0.077 to 0.044 s, a
factor of 1.74, and that of `pbc-sweep` from 1.77 to 1.64 s.
