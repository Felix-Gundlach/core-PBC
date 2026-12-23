# Search the fixed-point layers from the last one down

Status: proposed. A prototype meets the acceptance criterion; nothing is
implemented in the source tree. Builds on
[pbc-rotation-layers.md](pbc-rotation-layers.md) (decision 7) and
[pbc-mcr-performance.md](pbc-mcr-performance.md).

## Goal and scope

Make `computeRotationLayering(func, LayeringKind::FixedPoint)` in
`PBC_Harness/Analysis/Layering.cpp` cheap without a change of its result. Every
field of `RotationLayering`, all diagnostics, and all pass outputs stay
identical. The explicit layering, the callers, and the number of calls do not
change.

## Problem

To place rotation `j`, the function visits every earlier rotation that shares a
wire with it. Absorption spreads the products over most wires, so this is almost
every pair: 4.3 million commutation tests and 85 ms for one call with 3 453
rotations on 12 qubits, of which the rest of the loop needs 0.2 ms.

In a callgrind profile at `n = 10`, the fixed point takes about 47 % of
`pbc-mcr-sweep`, 79 % of `pbc-reduce-layers`, and 10 % of `pbc-mcr-merge`.

The layer of `j` is one more than the last layer with a member that anticommutes
with `j`. Two random products anticommute with probability of about one half, so
a search from the last layer down stops after a few tests: 7 486 tests for the
call above, about two for each rotation.

## Design

All changes are in the fixed-point part of `Layering.cpp`. Two static functions
place one rotation, and the loop chooses between them:

```cpp
/// The layers of the next rotation, given those of all earlier rotations.
struct LayerPlacement {
  unsigned layer = 0;            // The fixed-point layer.
  bool startsNaiveLayer = false; // Anticommutes with the current naive layer.
};
```

The current naive layer is always the contiguous range `[naiveBegin, j)`, so the
loop keeps `naiveBegin` and `naiveLayer` instead of comparing `naiveLayerOf`.

1. **`searchLayers(layering, j, naiveBegin, maxComparisons)`** returns
   `std::optional<LayerPlacement>`.
   - Test the rotations `j - 1, j - 2, …, naiveBegin` and stop at the first one
     that anticommutes, `c`. Then `startsNaiveLayer` is true and the layer is at
     least `layerOf[c] + 1`. All rotations after `c`, or the whole naive layer
     if there is no `c`, commute with `j`. Call the start of this range
     `commutingBegin`.
   - For each layer from the last one down to this lower bound, test the members
     in ascending order. Leave the layer at the first member `≥ commutingBegin`,
     because the rest is known to commute. The first anticommuting member, in
     layer `ℓ`, gives the layer `ℓ + 1`. If no member anticommutes, the lower
     bound is the layer, or 0 without `c`.
   - Count every test, and return `std::nullopt` before test
     `maxComparisons + 1`.

2. **`scanWires(layering, j, naiveBegin, support, visitedBy)`** returns
   `LayerPlacement`. It is the present scan over `rotationsOnWire`, with
   `i >= naiveBegin` as the test for the current naive layer. It handles sparse
   products on many wires, where the search would test many rotations that share
   no wire with `j`.

3. **The loop** computes the support, the limit, and the placement, and then
   updates `naiveLayerOf`, `layerOf`, `layers`, and `rotationsOnWire` as today:

   ```cpp
   // numEntries: the sum of rotationsOnWire[w].size() over the support.
   // mostOnOneWire: the largest of these sizes.
   const size_t maxComparisons = numEntries >= j ? j : mostOnOneWire;
   auto placement = searchLayers(layering, j, naiveBegin, maxComparisons);
   if (!placement) {
     placement = scanWires(layering, j, naiveBegin, support, visitedBy);
   }
   ```

   The search tests each earlier rotation at most once, so it never gives up for
   the limit `j`.

**Complexity.** For rotation `j`, let `C_j` be `numEntries`. The scan needs at
most `C_j` tests. The search needs at most `maxComparisons ≤ C_j`, and it passes
over only layers whose members it has tested. So the bound `O(Σ_w m_w² · W/64)`
stays, with at most twice as many tests as list entries. In the sparse case
(`C_j < j`), the search costs at most `mostOnOneWire` tests, and the scan visits
at least that many different rotations, so the search adds at most one test for
each rotation that the scan visits.

**`rotationsOnWire` stays.** The scan and the limit read it, and so does the
check in `reorderRotations`.

**Documentation.**

- `Layering.h`, `computeRotationLayering`: keep the sentence on the explicit
  layering. Replace the cost of the fixed point by: it tests for each rotation
  the current naive layer and then the layers from the last one down, and stops
  at the first anticommuting rotation. Dense products need a few tests for each
  rotation. The cost is at most `O(Σ_w m_w² · W/64)`, which programs with many
  commuting rotations reach.
- `pbc-rotation-layers.md`, decision 7: describe the search, the scan as its
  fallback, and the same bound. Remove "this suffices for some thousands of
  rotations".
- The comment in `computeRotationLayering` that mentions "the scan below".

### Rejected alternatives

- **The search without a limit.** It needs `O(N²)` tests for commuting rotations
  on disjoint wires: 116 ms instead of 0.3 ms for 3 000 rotations on 3 000
  wires.
- **The limit `mostOnOneWire` for all rotations.** A large layer of commuting,
  dense products then pays for the search and the scan, and `pbc-group-layers`
  takes 23 % longer on such a program (`Z⁸`, below).
- **The limit `C_j` for all rotations.** Commuting products in blocks of 10
  wires, `W = 100`, then take three times as long as today.
- **Lists by layer for each wire**, merged from the last layer down. This needs
  no fallback, but a new structure with sorted insertion, and `reorderRotations`
  still needs the present lists. The search already costs little more than
  building the lists.

## Expected gain

Prototype against the base revision, median of five circuits:

| `n` | Variant           | Before (s) | After (s) | Ratio | Instructions |
| --: | :---------------- | ---------: | --------: | ----: | -----------: |
|   9 | `pbc-sweep`       |      0.189 |     0.139 |  1.36 |        −33 % |
|   9 | `pbc-merge`       |      0.190 |     0.174 |  1.09 |        −10 % |
|   9 | `pbc-reduce`      |      0.029 |     0.009 |  3.11 |        −55 % |
|   9 | `pbc-merge-sweep` |      0.189 |     0.174 |  1.08 |            – |
|  12 | `pbc-sweep`       |      2.465 |     1.722 |  1.43 |        −35 % |
|  12 | `pbc-merge`       |      3.972 |     3.720 |  1.07 |         −9 % |
|  12 | `pbc-reduce`      |      0.358 |     0.072 |  4.97 |        −74 % |
|  12 | `pbc-merge-sweep` |      4.001 |     3.697 |  1.08 |            – |

Times are those of the passes; instructions also cover building the program and
the export. The loop over the rotations takes 0.34 ms instead of 86 ms for a
circuit with `n = 12`, of which 0.23 ms are the supports and the lists. The
collection of the rotations, which does not change, is not included.

Inputs that are bad for the search, one `pbc-group-layers` run:

| Program                                               | Before (s) | After (s) |
| :---------------------------------------------------- | ---------: | --------: |
| 2 000 `Z` on disjoint wires, `W = 2000`               |      0.019 |     0.020 |
| 5 000 commuting `Z²`, `W = 500`                       |      0.093 |     0.093 |
| 5 000 commuting `Z⁸` in blocks of 10 wires, `W = 100` |      0.112 |     0.120 |
| 4 000 commuting `Z⁸`, `W = 12`                        |      0.290 |     0.147 |
| 5 000 random products of weight 2, `W = 500`          |      0.020 |     0.021 |

The layering alone is at most 1.3 times slower on programs of this kind. The
worst constructed program, a chain of 200 anticommuting rotations on one wire
and then 10 000 commuting ones, half of them on this wire, with `W = 1000`,
takes 0.34 s instead of 0.24 s.

## Relation to the other ideas

- **Repeated fixed-point work** (`regroupLayers`, `reorderRotations`,
  `beginLayerOptimization`): independent in code, but this change makes each
  repeated layering cheap. What then remains is the collection of the rotations
  and the inversion check of `reorderRotations`, which scans `rotationsOnWire`
  in the same way and does not change here. Profile again before that idea is
  decided. If that idea removes the last reader of `rotationsOnWire` outside
  `Layering.cpp`, the field can become local.
- **`matchMCRMergeStep`, the explicit layering in `mergeWithMCR`, Clifford
  absorption:** no overlap.

Implement this idea first: it is local, and it changes the shares of the others.

## Risks

- **A wrong layer for a rare shape of input,** because two functions compute the
  placement. The random programs of the tests use both.
- **Slower layerings for sparse, commuting programs**, bounded as above.

## Tests

No new test is necessary. `LayerReductionTest.RandomPrograms` compares `layerOf`
and `naiveLayerOf` with Litinski's literal loop, and the `Fig6` tests of
`test_pbc_layers.cpp` check fixed values. With the prototype, the suite fails
for each of these mutations: the scan returns no result, skips `naiveBegin`, or
ignores candidates in the layer `placement.layer`; the search ends one layer too
early, does not test `naiveBegin`, or treats the whole naive layer as commuting.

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
accepted state on the published, fresh, and random programs, including random
programs with more than 64 qubits. The prototype gives identical results on all
11 810 such runs, and all 268 C++ tests of the harness pass with it.

## Acceptance criterion

With identical results on all compared runs, the total instruction count of
`pbc-sweep` on the five `fresh_large_with_swap` circuits with `n = 12` falls by
at least 30 % against the last accepted state (prototype: 35 %). This assumes
that no change to the number of layerings was accepted before.
