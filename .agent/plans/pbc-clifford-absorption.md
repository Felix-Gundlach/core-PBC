# PBC Clifford absorption pass

Status: complete. Validated locally; no hosted CI builds the harness. The
follow-ups below are open.

## Outcome and scope

The pass `pbc-absorb-clifford-rotations`
(`pbc::createAbsorbCliffordRotations()`) performs the Clifford elimination of
Section 1 of Litinski's
["A Game of Surface Codes"](https://arxiv.org/abs/1808.02892). It moves every
Pauli and Clifford rotation (`pbc.ppr` with `k ≤ 2`) past the later measurements
and non-Clifford rotations on its qubits, rewriting their products, and removes
the rotation where all its qubits end. The result keeps the measurement outcomes
and their joint probabilities, but not the final state or the unitary. For the
Bell-state program of `pbc-simple-setup`, only `pbc.ppm X` on `q[0]` and
`pbc.ppm ZX` on `q[1]`, `q[0]` remain, which is in normal form.
`pbc-simple-setup --stage=absorbed` runs the pass after `qco-to-pbc` and
`normalize-global-phases`.

| Path                                                | Contents                                                       |
| --------------------------------------------------- | -------------------------------------------------------------- |
| `PBC_Harness/Transforms/Passes.td`                  | Pass definition; its description is the reference              |
| `PBC_Harness/Transforms/CliffordAbsorption.cpp`     | Pauli algebra, rewrite pattern, and pass driver                |
| `PBC_Harness/Transforms/Passes.h`, `CMakeLists.txt` | `GEN_PASS_DECL` in `mlir::pbc`; library `PBCHarnessTransforms` |
| `PBC_Harness/test/test_pbc_clifford_absorption.cpp` | Workflow tests with a measurement-statistics oracle            |
| `PBC_Harness/LOCAL_BUILD.md`                        | User guide for the pass and the `absorbed` stage               |

Not supported: merging adjacent rotations, moving measurements, magic states,
Clifford rotations inside regions (for example the `qco.if` branches that
`qco-to-pbc` produces for classically controlled gates), and rotations whose
qubits pass through calls, region operations, QCO gates, or function results.
The pass reports these with diagnostics. A Clifford+T program ends in normal
form only if its measurements follow its last non-Clifford rotation, because the
pass does not move measurements.

## Litinski's rules

Let `U = P_{sπ/2^k}` with `k ≤ 2` be the Clifford rotation and `Q = s'·P'` the
signed product of the next operation. In time order, `U` followed by an
operation on `Q` equals an operation on `U†QU` followed by `U`:

| `U`                 | `P`, `P'` commute | `P`, `P'` anticommute |
| ------------------- | ----------------- | --------------------- |
| `P_{sπ/4}`, `k = 2` | `Q`               | `i·s·P·Q`             |
| `P_{sπ/2}`, `k = 1` | `Q`               | `−Q`                  |

For `k = 2`, `U = (I − isP)/√2`, and an anticommuting `Q` gives
`U†QU = (I + isP)²·Q/2 = isPQ`. For `k = 1`, `U = −isP` and `U†QU = −Q`. A
measurement of `Q` becomes a measurement of `U†QU` with the same outcome,
because `Π_±(Q)·U = U·Π_±(U†QU)`. Conjugation creates no global phase, so
`qco.gphase` stays unchanged.

`P` and `P'` anticommute when the number of shared qubits on which their letters
differ and neither letter is `I` is odd. The letter product uses `XY = iZ`,
`YZ = iX`, and `ZX = iY`, with `−i` in reverse order. For anticommuting products
the leading `i` times the letter phases is `±1`; an assertion checks this. The
letter product is a `switch` over the cyclic order X, Y, Z, because no code may
depend on the enum case values ([dialect decision 4](pbc-dialect.md#decisions)).

## Decisions

1. **One pass with one pattern, seeded into the greedy driver.** A TableGen pass
   on `mlir::ModuleOp` collects the Clifford rotations in block order and passes
   them to `applyOpPatternsGreedily` with
   `GreedyRewriteStrictness::ExistingAndNewOps`, folding off, and constant CSE
   off. The worklist is a stack, so processing starts with the last rotation,
   and moved rotations are new operations. Erasing a rotation re-queues the
   operations that define its operands, so a rotation that waited behind a moved
   or removed rotation is retried. Because that re-queued predecessor lands on
   top of the moved rotation, the driver interleaves rotations instead of
   finishing one before the next. Correctness and termination do not depend on
   the order. Operations that a rewrite moves also count as new, so they enter
   the worklist; the driver would erase a moved operation that is trivially
   dead, which only an unused classical operation behind a QCO measurement can
   be.

   Rejected: the region driver (`applyPatternsGreedily`). It puts every
   operation on the worklist and erases unrelated dead operations, such as
   unused constants. No pass registration and no `add_mlir_doc`, for the reason
   in pbc-dialect.md.

2. **The next operation is the next one in the dataflow graph.** For rotation
   `R`, the next operation `N` is the first operation in block order that uses a
   result of `R`, is in the same block, and is a `pbc.ppm` or a `pbc.ppr` with
   `k ≥ 3`. Rejected: swapping `R` with the next operation in block order, which
   gets stuck when a `qco.sink` or `qtensor.insert` ends one qubit of `R` before
   a later operation on another qubit.

3. **Rewrite and placement.** The pattern creates `N'` on `U†QU` at the position
   of `N` and a copy `R'` of `R` directly after it, then moves the dependents
   after `R'` in their order. Dependents are the operations strictly between `R`
   and `N` that use results of `R`, directly or transitively, including uses in
   nested regions. `N'` keeps every qubit of `N`, also where its new letter is
   `I`; for `i·s·P·Q` it also acts on the other qubits of `R`, after the qubits
   of `N`. A measurement therefore keeps its outcome, and results of `N` map one
   to one. The pattern replaces `R` instead of updating it in place, so that the
   driver re-queues its predecessors.

   Since [pbc-absorption-cost.md](pbc-absorption-cost.md), `N'` is a new
   operation only if `N` gains a qubit. Otherwise `N` changes in place, or not
   at all if it commutes with `R`. Placement and products are the same.

   The match fails without changing the IR if `N` uses a result of a dependent
   (the swap would create a cycle), if a dependent is a measurement or a
   non-Clifford rotation (this keeps the termination argument), or if a
   dependent with memory effects would move past a non-dependent with memory
   effects (`isMemoryEffectFree`).

4. **A Clifford rotation never moves past another one.** Otherwise moves can
   cycle: anticommuting `[P, Q]` with `k = 2` becomes `[iPQ, P]`, then
   `[Q, iPQ]`, then `[P, Q]`. Termination: each move reduces the number of pairs
   of a Clifford rotation before a non-Clifford `pbc` operation in block order,
   and each removal reduces the number of Clifford rotations. The number of
   rewrites is at most `C·(N + 2)` for `C` Clifford rotations and `N`
   non-Clifford operations.

5. **End of a qubit.** A result of `R` ends when its only user is in the block
   of `R` and is `qco.sink`, `qco.reset`, or a `qtensor.insert` at a constant
   index whose register reaches `qtensor.dealloc` in that block through inserts
   and extracts at other constant indices only. Function results, calls, region
   operations, dynamic indices, and users in other blocks or nested regions do
   not end a qubit. When all results of `R` end, the pattern removes `R`, which
   is correct because `R` then acts only on qubits that the program discards or
   resets.

6. **Linearity first.** The pass runs `qco::verifyLinearity` and fails if the
   check fails. The pattern then takes the sole user with `*value.user_begin()`,
   as the [MLIR policy](../../docs/development.md#linear-quantum-values)
   requires.

7. **Unsupported input fails the pass.** Before the driver runs, the pass
   reports every Clifford rotation whose parent is not a `func.func` and fails
   without changing the IR: removing a rotation drops a phase, which is relative
   under a modifier. After the driver, it reports an error on each remaining
   Clifford rotation, with a note at the first user that neither ends the qubit
   nor can be passed, and fails with partially transformed IR. Succeeding would
   hide the remaining rotation from later steps. Rejected: checking every
   blocking condition before the rewrite, which would repeat the dependence
   analysis.

8. **The moving rotation drops its qubits with the letter `I`.** Before it
   moves, the pattern replaces the rotation with one on only its non-`I` qubits,
   and removes a Clifford rotation whose letters are all `I`, which is a global
   phase. Otherwise the rotation would have to reach the end of qubits on which
   it acts as the identity, and a register slot that is extracted again would
   block it.

## Validation

The oracle in the test file is a state-vector simulator on at most five qubits.
It computes the joint distribution of the `i1` results of `@main`, with one
branch for each measurement outcome and one for each Kraus operator `|0⟩⟨0|` and
`|0⟩⟨1|` of `qco.reset`. It applies Pauli products directly as
`P|x⟩ = i^{#Y}·(−1)^{|x ∧ z|}·|x ⊕ f⟩`, independently of
`PPROp::getUnitaryMatrix` and of the pass. Distributions must agree within
10⁻¹². Every accepted case must also verify, pass `qco::verifyLinearity`,
contain no Clifford rotation, and keep the number of non-Clifford rotations and
measurements.

Accepted cases: the QCO Bell circuit with T and H on the target through
`qco-to-pbc` and `normalize-global-phases`, which must also reach normal form; a
qubit that ends with `qco.sink` while another continues (the plan's worked
example); Pauli rotations around `ZZ_{π/8}` with a `Y` measurement; a reset
qubit that is reused; a chain of Clifford rotations on one qubit; `I` letters on
both sides of the rewrite; and an `I` letter on a register slot that is
extracted again. Leading π/8 rotations make the case distributions depend on the
signs that the pass computes. A further test runs 40 seeded random programs on
three qubits with random products, operand orders, signs, `k ∈ {1, 2, 3}`, and
measurements, each ending with a measurement on all three qubits. It uses
`std::mt19937` with `rng() % n`, because `std::uniform_int_distribution` and
`std::shuffle` differ between standard libraries.

Rejected cases expect failure and a diagnostic at `loc("offending")`: a QCO gate
after the rotation, a function result, a register slot that is extracted again,
a register access between the rotation and its next operation that feeds that
operation, and a rotation in a `qco.if` branch. The last case must leave the IR
unchanged (`areModulesStructurallyEquivalent`).

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-simple-setup
ctest --preset release -L pbc-harness
```

Latest local result: both targets build without warnings, and all harness tests
pass. Deliberately broken versions of the pass fail the tests: a wrong sign for
`k = 1` or `k = 2`, a dropped rotation sign, the product `Q·P` instead of `P·Q`,
a wrong cyclic phase, missing extra qubits, an end check that accepts a
re-extracted slot, and a missing cycle check. Treating `I` as anticommuting
trips the phase assertion. Removing the non-Clifford-dependent or memory-effect
checks is not detected, because neither changes outcome statistics on the test
inputs. On the `--stage=pbc` output of the Bell program, the pass reaches normal
form. Pre-commit hooks pass on the changed files; the four source gates pass by
hand; clang-tidy 23 with `mlir/.clang-tidy` reports no findings in the pass and
test sources (see the lint notes in
[pbc-dialect.md](pbc-dialect.md#validation)). `uvx nox -s cpp-lint` was not run,
because its compile database has no harness sources.

## Limitations and follow-ups

- **Reset reuse.** A reset that is a dependent drags the reused qubit's later
  operations along. If a non-Clifford rotation on the reused qubit comes before
  the next operation on another qubit of the rotation, the rotation is blocked.
  Splitting `qco.reset` into `qco.sink` and `qco.alloc` before absorption would
  decouple the two lives of the qubit, but the memory-effect check would then
  need to know that the two operations touch different resources.
- **Coarse memory-effect check.** `qco.sink` and `cbit.store` do not alias, but
  the check treats every pair of operations with memory effects as ordered.
- **Register order.** Inserts and extracts at distinct constant indices commute.
  Reordering them would unblock the case where a register access feeds the next
  operation.
- **Untested guards.** The non-Clifford-dependent and memory-effect checks need
  structural tests, because the statistics oracle cannot observe them.
- **Weak Bell oracle.** The Bell circuit with T and H on the target is exactly
  uniform, so it cannot detect a sign error. H, T, H on `q[0]` followed by CNOT
  gives `P(00) = cos²(π/8)`.
- **Single-sweep design.** One forward pass per function could keep the
  accumulated Clifford as a tableau and rewrite each measurement and
  non-Clifford rotation in place, replacing the greedy driver, the moved
  dependents, and the termination argument, at a cost of O(operations × qubits).
  It needs a preceding step that moves qubit ends to the end of the block.
- Rotation layers and T-depth reduction are planned in
  [pbc-rotation-layers.md](pbc-rotation-layers.md).
