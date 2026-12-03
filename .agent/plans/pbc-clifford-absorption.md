# PBC Clifford absorption pass

Status: proposed. Nothing is implemented. The open questions at the end need an
answer before implementation starts.

## Goal and scope

Add a pass to the PBC harness that moves every Clifford rotation in a `pbc`
program to the end of its qubits and removes it there. Litinski describes this
step in ["A Game of Surface Codes"](https://arxiv.org/abs/1808.02892), Sec. 1.
The result contains only `pbc.ppr` with angle exponent `k ≥ 3` (`π/8` for
Clifford+T input) and `pbc.ppm`. The pass keeps the measurement outcomes and
their probabilities. It does not keep the final state or the unitary.

The pass processes the Clifford rotations of a block from the last to the first.
It moves each rotation one operation later at a time, using Litinski's
commutation rules. When every qubit of the rotation has ended, the pass removes
the rotation.

The input is the dialect in `PBC_Harness/IR/` (see
[pbc-dialect.md](pbc-dialect.md)). Out of scope:

- conversion from QCO to PBC, which `qco-to-pbc` provides
  ([qco-to-pbc-conversion.md](qco-to-pbc-conversion.md)); tests parse textual
  IR;
- merging adjacent rotations, moving measurements, and magic states;
- rotations whose qubits pass through calls, region operations, or QCO gates.
  The pass reports these with a diagnostic (decision 8).

Planned files:

| Path                                                 | Contents                                              |
| ---------------------------------------------------- | ----------------------------------------------------- |
| `PBC_Harness/Transforms/Passes.td`                   | Pass definition; its description is the reference     |
| `PBC_Harness/Transforms/Passes.h`                    | `GEN_PASS_DECL` in `mlir::pbc`                        |
| `PBC_Harness/Transforms/AbsorbCliffordRotations.cpp` | Pattern, Pauli algebra, pass driver                   |
| `PBC_Harness/Transforms/CMakeLists.txt`              | TableGen target and library `PBCHarnessTransforms`    |
| `PBC_Harness/test/test_pbc_clifford_absorption.cpp`  | Workflow tests with a measurement-statistics oracle   |
| `PBC_Harness/LOCAL_BUILD.md`                         | Short section on the pass                             |

## Litinski's rules

Let `U = P_{sπ/2^k}` with `k ≤ 2` be the Clifford rotation, and let `Q = s'·P'`
be the signed product of the next operation. In time order, `U` followed by an
operation on `Q` equals an operation on `U†QU` followed by `U`:

| `U`                   | `P`, `P'` commute | `P`, `P'` anticommute |
| --------------------- | ----------------- | --------------------- |
| `P_{sπ/4}`, `k = 2`   | `Q`               | `i·s·P·Q`             |
| `P_{sπ/2}`, `k = 1`   | `Q`               | `−Q`                  |

Derivation: for `k = 2`, `U = (I − isP)/√2`. If `Q` anticommutes with `P`, then
`Q·(I − isP) = (I + isP)·Q`, so `U†QU = (I + isP)²·Q/2 = isPQ`. For `k = 1`,
`U = −isP` and `U†QU = PQP = −Q`. A rotation `Q_θ` becomes `(U†QU)_θ`. A
measurement of `Q` becomes a measurement of `U†QU` with the same outcome value,
because `Π_±(Q)·U = U·Π_±(U†QU)` for the projectors `Π_± = (I ± Q)/2`.
Conjugation creates no global phase, so `qco.gphase` stays unchanged.

`P` and `P'` anticommute when the number of shared qubits on which their letters
differ is odd, as in `pbc::verifyNormalForm`. To compute `i·P·P'` letter by
letter, use `XY = iZ`, `YZ = iX`, `ZX = iY`; the reverse order gives `−i`, and
equal letters give the identity. The leading `i` times the letter phases is
always `±1` for anticommuting products, which gives the new sign `s·s'·(±1)`. An
identity letter is not an operand of the new operation (dialect decision 4).

Example: moving `(ZX)_{−π/4}` past a measurement of `Z` on its second qubit
gives a measurement of `−ZY` on both qubits.

## Decisions

1. **One pass, one pattern.** A TableGen pass `pbc-absorb-clifford-rotations` on
   `mlir::ModuleOp`, as in `mlir/include/mqt/Dialect/QCO/Transforms/`, with one
   `OpRewritePattern<PPROp>`. The library `PBCHarnessTransforms` links
   `PBCHarnessDialect`, `MLIRPass`, `MLIRTransformUtils`, `MLIRQCOUtils`,
   `MLIRQTensorDialect`, `MLIRDialectUtils`, and `MLIRSideEffectInterfaces`. No
   pass registration and no `add_mlir_doc`, for the reason given in
   pbc-dialect.md: nothing uses a textual pipeline yet.

2. **Seed the greedy driver, last rotation first.** Collect the rotations with
   `k ≤ 2` in block order and pass them to `applyOpPatternsGreedily`. Its
   worklist is a stack, so it starts with the last rotation. A moved rotation is
   a new operation and goes on top of the stack. The driver therefore moves one
   rotation until it is removed or blocked, then continues with the previous
   one. Erasing an operation re-queues the operations that define its operands,
   so a rotation that waited behind a removed rotation is retried.
   Configuration:
   - `GreedyRewriteStrictness::ExistingAndNewOps`, so only the seeds and new
     operations enter the worklist;
   - `enableFolding(false)` and `enableConstantCSE(false)`.

   The region driver (`applyPatternsGreedily`, bottom-up by default) also starts
   at the end of each block. It is rejected because it puts every operation on
   the worklist and erases unrelated dead operations, such as unused constants.

   The worklist behavior was read from `GreedyPatternRewriteDriver.cpp` on
   llvm-project `main`. The local LLVM 23.1 installation has no sources. The
   test with chained rotations (Validation) confirms the behavior on 23.1.

3. **"Next operation" means the next operation in the dataflow graph.** For
   rotation `R`, the candidate `N` is the first operation in block order that
   uses a result of `R`, is in the same block, and is a `pbc.ppm` or a `pbc.ppr`
   with `k ≥ 3`.

   Rejected: swapping `R` with the next operation in block order. This approach
   gets stuck on valid IR. When a `qco.sink` or `qtensor.insert` ends one qubit
   of `R` before a later operation on another qubit of `R`, `R` cannot move past
   it in block order.

4. **Rewrite and placement.** The pattern creates `N'` (on `U†QU`) at the
   position of `N`, then a new `R'` directly after it. It moves the dependents
   after `R'`, keeping their order. Dependents are the operations strictly
   between `R` and `N` that use results of `R`, directly or transitively,
   including uses in nested regions. Dependents do not depend on `N`, and `N`
   does not depend on them (see the conditions below). They therefore act on
   other qubits than `N` and commute with it.
   - `N'` acts on the qubits of `N` in operand order, with the input of `R`
     where `N` used a result of `R`. If `P` and `P'` anticommute and `k = 2`,
     `N'` also acts on the other qubits of `R`, in the operand order of `R`.
     `N'` omits qubits with an identity letter.
   - `R'` has the letters, sign, exponent, and operand order of `R`. Operand `i`
     is the result of `N'` for input `i` of `R`. If `N'` does not act on that
     qubit, operand `i` is input `i` of `R`.
   - Result `j` of `N` becomes result `i` of `R'` if operand `j` of `N` was
     result `i` of `R`. Otherwise it becomes the result of `N'` for the same
     qubit. The outcome of a `pbc.ppm` becomes the outcome of `N'`.
   - All results of `R` become the results of `R'`. The pattern uses `replaceOp`
     on `R` instead of changing `R` in place, so that the driver re-queues the
     predecessors of `R` (decision 2).

   The match fails without changing IR in these cases:
   - `N` uses a result of a dependent. Then another path leads from `R` to `N`,
     and the swap would create a cycle. Example: an insert into a register
     followed by an extract of another slot that feeds `N`.
   - A dependent is a `pbc.ppm` or a `pbc.ppr` with `k ≥ 3`. Such an operation
     depends on `R` through another Clifford rotation, which moves first. This
     condition keeps the termination argument of decision 5.
   - A dependent with memory effects (`qco.sink` and `qtensor.dealloc` free
     memory, `cbit.store` writes it) would move past an operation with memory
     effects that is not a dependent (for example `cbit.store` or `qco.gphase`).
     Use `isMemoryEffectFree`.

   Example: `XX_{π/4}` on `a, b`, then `M_Z(a)`, `qco.sink(a)`, `Z_{π/8}(b)`,
   and `M_X(b)`. The steps are:
   - The rotation moves past `M_Z(a)`, which becomes `M_{YX}(a, b)`.
   - It moves past `Z_{π/8}(b)`, which becomes `(YX)_{π/8}(b, a)`. The sink of
     `a` moves after the rotation.
   - It moves past `M_X(b)`, which does not change because both products have
     `X` on `b`.
   - Both qubits end, so the pass removes the rotation.

5. **A Clifford rotation never moves past another one.** Otherwise moves can
   cycle. For anticommuting `P` and `Q` with `k = 2`, `[P, Q]` becomes
   `[iPQ, P]`, then `[Q, iPQ]`, then `[P, Q]` again.

   Termination: count the pairs of a rotation with `k ≤ 2` before a non-Clifford
   `pbc` operation in block order. Each move reduces this count by at least one.
   Moving dependents moves only Clifford rotations and other operations later,
   so it cannot increase the count. Each removal reduces the number of Clifford
   rotations. The number of rewrites is at most `C·N + C` for `C` Clifford
   rotations and `N` non-Clifford operations.

6. **End of a qubit.** A result of `R` ends when its only user is one of:
   - `qco.sink`;
   - `qtensor.insert` at a constant index, where the register chain reaches
     `qtensor.dealloc` and passes only further inserts and extracts at other
     constant indices.

   Dynamic indices, `func.return`, calls, region operations, and all other users
   do not end the qubit. This is conservative, because a caller can continue to
   use returned qubits. When all results of `R` end, the pattern uses
   `replaceOp(R, R.getQubitsIn())`. The erasure re-queues the previous rotation
   on the same qubits.

7. **Linearity.** The pass calls `qco::verifyLinearity` first and fails if the
   check fails. The pattern then uses `*value.user_begin()` without further
   use-count checks, as the
   [MLIR policy](../../docs/development.md#linear-quantum-values) requires.

8. **Unsupported input fails the pass.** After the driver stops, the pass
   reports an error on each remaining rotation with `k ≤ 2`. If a user of the
   rotation is neither the end of a qubit nor a `pbc` operation it can move
   past, the error has a note at the first such user. Then the pass calls
   `signalPassFailure`. The IR is then partially transformed, which the pass
   description states.

   Rejected: a separate check before the rewrite. It would repeat the dependence
   analysis of decision 4.

## Validation

`expectFullUnitaryEqual` cannot check this pass, because removing rotations
changes the final state (dialect decision 3). The oracle is a small state-vector
simulator in the test file. It computes the joint distribution of the `i1`
values that `@main` returns, with one branch for each measurement outcome. It
applies each Pauli product directly with `P|x⟩ = i^{#Y}·(−1)^{|x ∧ z|}·|x ⊕ f⟩`,
independently of `PPROp::getUnitaryMatrix` and of the pass's Pauli algebra. It
supports `qco.alloc`, `qco.sink`, `qtensor` alloc, extract, insert, and dealloc,
`arith.constant`, `qco.gphase`, both `pbc` operations, and `func.return`, on at
most five qubits. Distributions must agree within 10⁻¹².

For every accepted case, the output must pass verification and
`qco::verifyLinearity` and contain no rotation with `k ≤ 2`. The number of
rotations with `k ≥ 3` and the number of measurements must not change, because
the rules map each operation to exactly one operation.

Accepted cases:

1. A Bell pair with a T rotation and a basis change on the target. It uses a
   `qtensor` register, measures both qubits, and inserts them at the end. The
   result must also pass `pbc::verifyNormalForm`, and its outcome distribution
   must not be deterministic.
2. A qubit that ends with `qco.sink` while another qubit continues: the example
   in decision 4.
3. Pauli rotations (`k = 1`) around a `ZZ_{π/8}` rotation, with a `Y`
   measurement on the second qubit. The `Y` measurement detects a wrong sign.
4. A measurement between rotations, followed by a Clifford rotation and a `π/8`
   rotation. This result is not in normal form, but the statistics must match.
5. A chain of Clifford rotations behind each other on one qubit. This case
   checks the re-queueing that decision 2 relies on.

One test runs about 40 seeded random programs on three qubits, each with about
ten operations. The operations have random products, operand orders, signs, and
`k ∈ {1, 2, 3}`, with some measurements between rotations. This test checks the
sign and phase bookkeeping. Use `std::mt19937` with `rng() % n`, because
`std::uniform_int_distribution` differs between standard libraries.

Rejected cases: expect pass failure and a diagnostic at `loc("offending")`.

- A Clifford rotation followed by `qco.h`.
- A Clifford rotation on a function argument that `func.return` returns.

Commands, from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests
ctest --preset release -L pbc-harness
```

Lint follows the harness notes in
[pbc-dialect.md](pbc-dialect.md#validation).

## Work remaining

- [ ] `PBC_Harness/Transforms/` builds as `PBCHarnessTransforms`, and
      `PBC_Harness/CMakeLists.txt` adds it.
- [ ] The Pauli conjugation and pattern absorb accepted cases 1–5.
- [ ] The random-program test passes.
- [ ] Rejected cases fail with diagnostics on the offending rotation.
- [ ] `LOCAL_BUILD.md` describes the pass. The Litinski follow-up in
      pbc-dialect.md links here.
- [ ] Harness lint passes. Compact this plan into a decision record.

## Open questions

1. **Include `k = 1`?** Proposed: yes. Pauli rotations `P_{±π/2}`, such as the X
   gate, are Clifford. Without them, the result is not limited to `π/8`
   rotations and measurements, and `pbc::verifyNormalForm` rejects it. The
   pattern handles them with the second row of the table.
2. **Name.** Proposed: "Clifford absorption" (`pbc-absorb-clifford-rotations`)
   instead of "Pauli absorption". In the dialect, `PPROp::isPauli()` means
   `k = 1`, and pbc-dialect.md already calls this step Clifford absorption.
3. **Failure behavior.** Proposed: fail the pass on unsupported input (decision
   8), as the repository policy requires. The alternative is to leave blocked
   rotations in place and succeed.
