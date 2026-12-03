# PBC Clifford absorption pass

Status: proposed. Nothing is implemented. The design questions are answered;
implementation can start with the first item of
[Work remaining](#work-remaining).

## Goal and scope

Add a pass to the PBC harness that moves every Clifford rotation (`k ≤ 2`, that
is, every `π/2` and `π/4` rotation) in a `pbc` program to the end of its qubits
and removes it there. Litinski describes this step in
["A Game of Surface Codes"](https://arxiv.org/abs/1808.02892), Sec. 1. The
result contains only `pbc.ppr` with angle exponent `k ≥ 3` (`π/8` for Clifford+T
input) and `pbc.ppm`. The pass keeps the measurement outcomes and their
probabilities. It does not keep the final state or the unitary.

The pass processes the Clifford rotations of a block from the last to the first.
It moves each rotation one operation later at a time, using Litinski's
commutation rules. When every qubit of the rotation has ended, the pass removes
the rotation.

The input is the dialect in `PBC_Harness/IR/` (see
[pbc-dialect.md](pbc-dialect.md)). Out of scope:

- conversion from QCO to PBC, which `qco-to-pbc` provides
  ([qco-to-pbc-conversion.md](qco-to-pbc-conversion.md)); one test starts from
  QCO through it, and the others parse textual PBC IR;
- merging adjacent rotations, moving measurements, and magic states;
- Clifford rotations inside regions, and Clifford rotations whose qubits pass
  through calls, region operations, or QCO gates. The pass reports these with a
  diagnostic (decisions 8 and 10). The supported input is strict Clifford+T, as
  `qco-to-pbc` accepts it: CNOT is the only controlled gate, and `qco-to-pbc`
  replaces it with rotations, so no modifiers remain. `qco-to-pbc` still
  produces one unsupported form from valid circuits: it converts classically
  controlled gates inside `qco.if` branches.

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
differ and neither letter is `I` is odd, as in `pbc::verifyNormalForm`. To
compute `i·P·P'` letter by letter, use `XY = iZ`, `YZ = iX`, `ZX = iY`; the
reverse order gives `−i`, equal letters give `I`, and `I` times a letter gives
that letter. The leading `i` times the letter phases is always `±1` for
anticommuting products, which gives the new sign `s·s'·(±1)`. The new product
can have the letter `I` on a qubit (decision 4). Implement the letter product
with a `switch` over the letters, because no code may depend on the enum case
values ([dialect decision 4](pbc-dialect.md#decisions)).

Examples: moving `(ZX)_{−π/4}` past a measurement of `Z` on its second qubit
gives a measurement of `−ZY` on both qubits. Moving `XX_{π/4}` past `(XZ)_{π/8}`
gives `(I⊗Y)_{π/8}`, because the letters `X` cancel on the first qubit.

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

4. **Rewrite and placement.** `R` has no letter `I` here (decision 9). The
   pattern creates `N'` (on `U†QU`) at the position of `N`, then a new `R'`
   directly after it. It moves the dependents after `R'`, keeping their order.
   Dependents are the operations strictly between `R` and `N` that use results
   of `R`, directly or transitively, including uses in nested regions.
   Dependents do not depend on `N`, and `N` does not depend on them (see the
   conditions below). They therefore act on other qubits than `N` and commute
   with it.
   - `N'` acts on the qubits of `N` in operand order, with the input of `R`
     where `N` used a result of `R`. It keeps every qubit of `N`, also where its
     new letter is `I`. If `P` and `P'` anticommute and `k = 2`, `N'` also acts
     on the other qubits of `R`, in the operand order of `R`; their letters are
     never `I`, because of decision 9. A measurement therefore keeps its qubits
     and its outcome, and `π/8` rotations in the result can carry qubits with
     `I`, which the canonicalization listed in pbc-dialect.md can drop later.
     Rejected: omitting every qubit with `I`. It needs a rule for results of `N`
     on omitted qubits, and `N'` must keep its qubits when `N` has only `I`
     letters.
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
   rotations. Dropping the qubits with the letter `I` (decision 9) keeps the
   block order and happens at most once for each rotation, because moved
   rotations keep their letters. The number of rewrites is at most `C·(N + 2)`
   for `C` Clifford rotations and `N` non-Clifford operations.

6. **End of a qubit.** A result of `R` ends when its only user is one of:
   - `qco.sink`;
   - `qco.reset`, which discards the state of the qubit and prepares `|0⟩`, as a
     sink followed by an allocation would;
   - `qtensor.insert` at a constant index, where the register chain reaches
     `qtensor.dealloc` and passes only further inserts and extracts at other
     constant indices.

   Dynamic indices, `func.return`, calls, region operations, and all other users
   do not end the qubit. This is conservative, because a caller can continue to
   use returned qubits. When all results of `R` end, the pattern uses
   `replaceOp(R, R.getQubitsIn())`. The erasure re-queues the previous rotation
   on the same qubits.

   Removal is correct because `R` then acts only on qubits that the program
   discards or resets, so the state of the other qubits, and every later
   measurement, does not change. This holds only where no modifier encloses `R`
   (decision 10).

7. **Linearity.** The pass calls `qco::verifyLinearity` first and fails if the
   check fails. The pattern then uses `*value.user_begin()` without further
   use-count checks, as the
   [MLIR policy](../../docs/development.md#linear-quantum-values) requires.

8. **Unsupported input fails the pass.** The result must contain no rotation
   with `k ≤ 2`. A remaining one means that an earlier step left an unsupported
   operation in its way, or that the program is outside the scope above, for
   example because it has classically controlled gates. Succeeding would hide
   this from later steps.

   Before the driver runs, the pass reports every Clifford rotation that
   decision 10 excludes and fails without changing the IR. After the driver
   stops, the pass reports an error on each remaining rotation with `k ≤ 2`. If
   a user of the rotation is neither the end of a qubit nor a `pbc` operation it
   can move past, the error has a note at the first such user. Then the pass
   calls `signalPassFailure`. In this second case the IR is partially
   transformed, which the pass description states.

   Rejected: checking every blocking condition before the rewrite. It would
   repeat the dependence analysis of decision 4.

9. **The moving rotation drops its qubits with the letter `I`.** Before `R`
   moves, the pattern replaces it with a rotation on only the qubits where its
   letter is not `I`. This is the same operator, and the results of `R` on the
   dropped qubits become their inputs. A Clifford rotation whose letters are all
   `I` is a global phase, and the pattern removes it, which is safe outside
   modifiers (decision 10).

   Without this step, `R` would have to reach the end of qubits on which it acts
   as the identity. An operation there that the pass cannot move past, such as a
   `qco.if`, or a register slot that the program extracts again, would block `R`
   although `R` does not act on that qubit. `qco-to-pbc` writes no `I` letters,
   so only other producers are affected. Decision 4 covers the `I` letters of
   `N'`.

10. **Only rotations directly in a function body.** The pass absorbs a Clifford
    rotation only if its parent operation is a `func.func`. Decision 8 reports
    every other Clifford rotation before any rewrite, so the pass fails without
    changing the IR.

    The supported Clifford+T input has no modifiers (see the scope). The check
    therefore matters mainly for gates that `qco-to-pbc` converts inside
    `qco.if` branches: they fail cleanly instead of after a partial rewrite. It
    also keeps the pass from silently changing other valid IR. Removing a
    rotation drops a phase, and under `qco.ctrl` that phase is relative, for
    example on an ancilla that the body allocates and sinks. The pass does not
    check whether a modifier calls a function through `qco.call`, because the
    supported input contains no `qco.call`.

## Validation

`expectFullUnitaryEqual` cannot check this pass, because removing rotations
changes the final state (dialect decision 3). The oracle is a small state-vector
simulator in the test file. It computes the joint distribution of the `i1`
values that `@main` returns, with one branch for each measurement outcome. It
applies each Pauli product directly with `P|x⟩ = i^{#Y}·(−1)^{|x ∧ z|}·|x ⊕ f⟩`,
where `I` sets no bit in `f` or `z`. This is independent of
`PPROp::getUnitaryMatrix` and of the pass's Pauli algebra. It supports
`qco.alloc`, `qco.sink`, `qco.reset`, `qtensor` alloc, extract, insert, and
dealloc, `arith.constant`, `qco.gphase`, both `pbc` operations, and
`func.return`, on at most five qubits. It applies `qco.reset` as two branches
that record no outcome, with the Kraus operators `|0⟩⟨0|` and `|0⟩⟨1|`.
Distributions must agree within 10⁻¹².

For every accepted case, the output must pass verification and
`qco::verifyLinearity` and contain no rotation with `k ≤ 2`. The number of
rotations with `k ≥ 3` and the number of measurements must not change, because
the rules map each operation to exactly one operation.

Accepted cases:

1. A Bell pair with a T gate and an H gate on the target, written as a QCO
   circuit on a `qtensor` register that measures both qubits. The test runs
   `qco-to-pbc` and `normalize-global-phases` first, as
   `pbc-simple-setup --lower-to-pbc` does, and compares the converted program
   with the absorbed one. The result must also pass `pbc::verifyNormalForm`, and
   its outcome distribution must not be deterministic.
2. A qubit that ends with `qco.sink` while another qubit continues: the example
   in decision 4.
3. Pauli rotations (`k = 1`) around a `ZZ_{π/8}` rotation, with a `Y`
   measurement on the second qubit. The `Y` measurement detects a wrong sign.
4. A qubit that is measured, reset with `qco.reset`, and used again, with
   Clifford and `π/8` rotations before and after the reset. One Clifford
   rotation before the reset also acts on a qubit that continues. The reset
   therefore moves after it as a dependent (decision 4) and later ends its qubit
   (decision 6). This result is not in normal form, but the statistics must
   match.
5. A chain of Clifford rotations behind each other on one qubit. This case
   checks the re-queueing that decision 2 relies on.
6. Identity letters: `XX_{π/4}` before `(XZ)_{π/8}`, whose new product `I⊗Y` has
   an `I` on a qubit of `N` that `N'` keeps (decision 4). The case also contains
   a measurement with an `I` letter on a qubit of the rotation.
7. A Clifford rotation with the letter `I` on a register qubit that the program
   inserts, extracts again, and measures. The rotation must be absorbed
   (decision 9).

One test runs about 40 seeded random programs on three qubits, each with about
ten operations. The operations have random products from the letters `I`, `X`,
`Y`, and `Z` (including products of only `I`), random operand orders, signs, and
`k ∈ {1, 2, 3}`, with some measurements between rotations. This test checks the
sign and phase bookkeeping. Use `std::mt19937` with `rng() % n`, because
`std::uniform_int_distribution` differs between standard libraries.

Rejected cases: expect pass failure and a diagnostic at `loc("offending")`.

- A Clifford rotation followed by `qco.h`.
- A Clifford rotation on a function argument that `func.return` returns.
- A Clifford rotation inside a `qco.if` branch, as `qco-to-pbc` produces for a
  classically controlled gate. The IR must not change (decision 10), which the
  test checks with `areModulesStructurallyEquivalent`, as the normal-form tests
  do.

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
- [ ] The Pauli conjugation and pattern absorb accepted cases 1–7, with the `I`
      rules of decisions 4 and 9. The test target links `PBCHarnessQCOToPBC` and
      `MLIRMQTTransforms` for case 1.
- [ ] The random-program test passes.
- [ ] Rejected cases fail with diagnostics on the offending rotation. The
      decision 10 case leaves the IR unchanged.
- [ ] `LOCAL_BUILD.md` describes the pass. The Litinski follow-up in
      pbc-dialect.md links here.
- [ ] Harness lint passes. Compact this plan into a decision record.
