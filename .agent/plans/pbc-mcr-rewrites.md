# Multi-product commutation rewrites (StandardMCR and EndpointMCR)

Status: complete. [pbc-mcr-merge.md](pbc-mcr-merge.md) builds on it. Open
follow-ups are listed under
[Limitations and follow-ups](#limitations-and-follow-ups).

## Outcome and scope

Mori, Hakoshima, and Fujii define the _multi-product commutation relation_
(MCR): two pairs of commuting π/8 rotations can exchange places as blocks,
although each rotation of one pair anticommutes with each rotation of the other
(["Nontrivial multi-product commutation relation toward reducing T-count in sequential Pauli-based computation"](https://arxiv.org/abs/2509.20052),
v3). Their two rewrites, StandardMCR and EndpointMCR (Algorithm 1), keep the
number of π/8 rotations. They move rotations so that a later merge can combine
rotations with equal axes that exchanges of commuting rotations cannot bring
together.

The harness has both rewrites as library functions. Each function rewrites four
given rotations that are adjacent in block order, in both sign cases, and keeps
the unitary exactly, including global phase. The caller chooses the rotations.
[pbc-mcr-merge.md](pbc-mcr-merge.md) adds a caller that applies a rewrite only
when it enables a merge, and absorbs the Clifford rotations that result.

| Path                                                     | Contents                                                                         |
| -------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `PBC_Harness/Analysis/PauliString.{h,cpp}`               | `PauliString::multiplyWithPhase`, `pbc::getMultiProductSign`                     |
| `PBC_Harness/Transforms/MultiProductCommutation.{h,cpp}` | `pbc::applyStandardMCR`, `pbc::applyEndpointMCR`, library `PBCHarnessTransforms` |
| `PBC_Harness/test/test_pbc_mcr.cpp`                      | Tests in `pbc-harness-unittests`                                                 |

The API comments in `MultiProductCommutation.h` and `PauliString.h` are the
reference for the supported rotations, the window condition, the result, and the
failures.

Out of scope: the search for rotations to rewrite, merging, absorption, a pass,
and a harness stage (all in [pbc-mcr-merge.md](pbc-mcr-merge.md) or later). Also
out of scope: identity padding (Sec. III.3), which
[pbc-mcr-padding.md](pbc-mcr-padding.md) adds, and splits of rotations other
than π/8 rotations.

## Background

### Conventions

The paper writes `R_P(θ) = exp(−iθP/2)`. The harness writes `P_φ = exp(−iφP)`
(`pbc.ppr`, Litinski's convention). The paper's T-type rotation `R_P(π/4)` is
therefore `pbc.ppr P pi_8`, its Clifford rotation `R_P(π/2)` is
`pbc.ppr P pi_4`, and `R_P(−π/4)` is `pbc.ppr P -pi_8`. Because
`(−P)_φ = P_{−φ}`, the _signed axis_ of `pbc.ppr P s·pi_8` is `s·P`.

Below, `A`, `B`, `C`, `D` are signed axes of π/8 rotations, and a list such as
`A, B, C, D` is an order of execution, first rotation left. `A_{π/4}` is the
Clifford rotation about `A`, and `A_{−π/8}` is the π/8 rotation about `−A`.

### The relation

Definition 2 and Theorem 1: if `A` and `B` commute, `C` and `D` commute, `A` and
`B` each anticommute with `C` and `D`, and `A + B` commutes with `C + D`, then
`A, B, C, D` equals `C, D, A, B`. Theorem 2: if `A` and `B` commute and `C`
anticommutes with both, these conditions hold exactly when `D = −ABC`.

The match test needs only two checks, for these reasons:

- If `C` anticommutes with `A` and `B`, then `ABC` is Hermitian, that is a Pauli
  product with sign ±1, exactly when `A` and `B` commute. So "`D = ±ABC`"
  implies that `A` and `B` commute, and then `C` and `D` commute too. The test
  is: `C` anticommutes with `A` and `B`, and `D` has the axis of `ABC`. The sign
  of `ABC` relative to `D` then selects the case.
- The axes of `A` and `B` must differ. Otherwise `ABC = ±C`, and the relation
  does not apply. The other axes differ automatically.

`D = ±ABC` also gives `C = ±AB·D` with the same sign, because `(AB)² = I`. The
relation therefore does not depend on the order of `C` and `D`.

### The two rewrites

StandardMCR acts on `A, B, C, D`:

| Case       | Result                       | Reason                                                                 |
| ---------- | ---------------------------- | ---------------------------------------------------------------------- |
| `D = −ABC` | `C, D, A, B`                 | Theorem 1                                                              |
| `D = +ABC` | `A_{π/4}, C, D, A_{−π/8}, B` | `A_{π/8} = A_{π/4}·A_{−π/8}`, then Theorem 1 with `−A` in place of `A` |

EndpointMCR acts on `C, A, B, D`:

| Case       | Result                       | Reason                                                   |
| ---------- | ---------------------------- | -------------------------------------------------------- |
| `D = +ABC` | `D, A, B, C`                 | see below                                                |
| `D = −ABC` | `C_{π/4}, D, A, B, C_{−π/8}` | split `C`, then the case above with `−C` in place of `C` |

Proof of the direct endpoint case: insert `D_{π/8}·D_{−π/8}` before `C`. The
pairs `(−D, C)` and `(A, B)` satisfy the relation, because
`−C·(−D)·A = CABCA = B`, so they exchange places. Then `D_{−π/8}` cancels
against the final `D_{π/8}`, which commutes with `C`. The sign rule is the
reverse of the one for StandardMCR, as the paper notes.

All four results are exact unitary identities, including global phase. A split
adds one Clifford rotation and keeps the number of π/8 rotations, so no rewrite
changes the T count. The two direct exchanges hold for any angles, as long as
the rotations of each pair share an angle, because the proof of Theorem 1 does
not use π/4. Only the split needs π/8: then the extra rotation is a Clifford
rotation, which measurements can absorb.

A one-off numerical script (NumPy and SciPy, three qubits, random signed
products; not kept) checked these facts before the implementation: all four
identities hold exactly, the opposite sign is never a plain exchange, `ABC` is
Hermitian exactly when `A` and `B` commute, and the direct exchanges hold for
any angle shared within each pair. The exact-unitary tests now check the four
identities, and the direct exchanges with the exponents 3 and 4 (see
[Validation](#validation)).

## Decisions

1. **Library functions on given rotations; no pattern and no pass.** The
   functions rewrite four rotations that the caller names. Choosing them needs
   the layering of the whole function, and a rewrite pays off only if a merge
   follows. Both belong to the caller, see
   [pbc-mcr-merge.md](pbc-mcr-merge.md#decisions).

2. **The four rotations must be adjacent in block order, and the functions check
   this.** Each rotation must directly follow the previous one in block order,
   as `pbc::groupLayer` requires for its members. The caller makes them adjacent
   with `pbc::reorderRotations`, which exchanges only commuting rotations and
   checks this. A rewrite then only rewires the window: the new rotations take
   the values that enter the window, and the uses of the values that leave it
   move to the new results. The IR must be linear (`qco::verifyLinearity`); the
   functions do not check this.

   Rejected: an unchecked `applyRotationOrder` split from `reorderRotations`,
   which would execute an order that exchanges anticommuting rotations. Then the
   proof that the new order is equal would sit in the caller, apart from the IR
   change that depends on it.

3. **Each function handles both sign cases; the split is an internal step.**
   `applyStandardMCR(a, b, c, d, rewriter)` and
   `applyEndpointMCR(c, a, b, d, rewriter)` take the rotations in program order,
   under the paper's names, and return a `MultiProductRewrite`: the four
   non-Clifford rotations in their new order and the Clifford rotation of a
   split, or null. The sign of the relation selects the case. StandardMCR splits
   `A`, the first rotation of its pair, as the authors' code does, and
   EndpointMCR splits `C`; in both, this is the first rotation of the window.
   The result is a contiguous run, with the Clifford rotation first if there is
   one. The rewrite keeps the unitary, also in the split case, because the
   Clifford rotation stays in the IR. Absorbing it is the caller's step. Both
   functions share one implementation, and each rewrite is a constant table: the
   roles in program order, the roles in the new order, and the sign `σ` of
   `D = σ·ABC` for which it exchanges directly.

   Supported rotations: every rotation has `k ≥ 3`, and the rotations of each
   pair (`A`, `B` and `C`, `D`) share an angle exponent. A split also needs
   `k = 3` for the split rotation. The split stays private until a second caller
   needs it. Identity padding does not: it always chooses the direct case
   ([pbc-mcr-padding.md](pbc-mcr-padding.md)).

4. **New operations replace the window.** The function creates the new rotations
   before the window, then replaces the old ones from the last to the first in
   program order. In that order, the window rotations that use a result are
   already erased when the result is replaced, so every remaining use is outside
   the window and gets the last value on its wire. The four input handles are
   not valid after a success; handles of other rotations stay valid.

   Rejected: moving the old rotations in place, as `reorderRotations` does. It
   would keep the handles, but it must record the uses that leave the window
   before it changes any operand: in the new order, a value that leaves the old
   window can become an operand inside it (in StandardMCR, `A` can now use the
   result of `C`), so replacing all its uses afterwards would make a rotation
   use its own result.

5. **Signed products in `PauliString`.** `PauliString::multiplyWithPhase(rhs)`
   multiplies `rhs` into the product from the right and returns `e` such that
   the old product times `rhs` is `i^e` times the new product. It works on whole
   words: each anticommuting wire adds `i` for the letter pairs XY, YZ, and ZX
   and `−i` for YX, ZY, and XZ, and on an anticommuting wire the `−i` pairs are
   exactly those with `x₁ ⊕ z₁ ⊕ x₂ ⊕ z₂ ⊕ x₁·z₂ = 1`.

   `getMultiProductSign(a, b, c, d)` returns the sign `s` with `d = s·abc` for
   the unsigned products if the relation holds up to this sign: `c` anticommutes
   with `a` and `b`, `a` and `b` differ, and `abc` is `±d`. An odd total phase
   means that `abc` is not Hermitian, which happens exactly when `a` and `b`
   anticommute; then there is no match. The products may have different sizes.
   For rotations with signs `s_A`, `s_B`, `s_C`, `s_D`, the signed relation is
   `D = (s_D·s·s_A·s_B·s_C)·ABC`.

   The rewrite functions compute the products over a local wire numbering of the
   window: an operand that is not a result of an earlier window rotation starts
   a wire, and a result continues the wire of its operand. The cost therefore
   does not depend on the size of the function.
   [pbc-mcr-merge.md](pbc-mcr-merge.md) calls `getMultiProductSign` on the
   products of `pbc::computeRotationLayering`. The absorption pass keeps its
   letter-wise algebra (decision 6 of
   [pbc-rotation-layers.md](pbc-rotation-layers.md#decisions)).

6. **Failure and results.** A function fails with one error and without a
   change. It checks, in this order: for each rotation in program order, that it
   directly follows the previous one, that `k ≥ 3`, and, for the second rotation
   of a pair, that the exponents match; then the relation; then `k = 3` for a
   split. The error is on the first offending rotation and names its role, for
   example "cannot be rewritten by StandardMCR as rotation B: it anticommutes
   with rotation A, but the rotations of a pair must commute". If
   `getMultiProductSign` rejects the window, the rewrite checks the first three
   rotations against the earlier ones to find the broken condition, and
   otherwise reports that the axis of `D` is not that of `ABC`. Callers such as
   the MCR merge step test the relation first, so the error points to a defect
   in the caller.

   On success, every new rotation keeps the location of the rotation it
   replaces. The Clifford rotation and the rest of a split take the location of
   the split rotation.

7. **Code layout.** The window check, the local wire numbering, the rewiring,
   and the split are static functions in `MultiProductCommutation.cpp`, which
   joins `PBCHarnessTransforms` (it already links `PBCHarnessAnalysis`). The
   harness libraries and the test target are unity builds, so static helpers,
   file-scope constants, and anonymous-namespace structs need names that no
   other file of the target uses (`AbsorbCliffordRotations.cpp` already defines
   `multiply(Sign, Sign)`). The new names therefore carry `MCR`.

## Validation

The oracle is the exact unitary (`mqt::test::expectFullUnitaryEqual`) of
rotation-only functions that return their qubits. Every result must pass
`verify` and `qco::verifyLinearity`, and its rotations must be contiguous.

Commands, from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests
ctest --preset release -L pbc-harness
build/release/PBC_Harness/test/pbc-harness-unittests --gtest_filter='*MCR*'
```

The tests in `PBC_Harness/test/test_pbc_mcr.cpp`:

1. **The four cases on Fig. 6.** Two qubits. StandardMCR on `XX, YY, XY, YX`,
   which has `D = −ABC`, gives `XY, YX, XX, YY`. With `D` negated it splits
   `XX`. EndpointMCR on `XX, XY, YX, YY`, which has `D = −ABC`, splits `XX`.
   With `D` negated it exchanges directly. Each result keeps the unitary, has
   the documented rotations in block order, and keeps the locations.
2. **Random windows.** Seeds 0 to 39 of `std::mt19937`, both rewrites for each
   seed, on three qubits. The test computes `ABC` and its phase with its own
   letter table, chooses the case, and sets the sign of `D` to match. Operands
   come in random order, with random extra qubits that have the letter I, and up
   to two random rotations before and after the window check the rewiring. Each
   pair shares a random exponent in {3, 4}, except that a split pair has
   `k = 3`. Every result keeps the unitary and splits exactly in the chosen
   case, and each of the four cases occurs.
3. **Rejections.** An error at `loc("offending")` and IR that
   `areModulesStructurallyEquivalent` finds unchanged, for: a rotation between
   two window rotations, a Clifford rotation in the window, different exponents
   within a pair, `A` and `B` that anticommute, `D` with another axis, and a
   split of a rotation with `k = 4` for each rewrite.

Mutation checks: reverse the sign rule of StandardMCR, reverse it for
EndpointMCR, replace the split by a direct exchange, and drop the `−i` term in
`multiplyWithPhase`. Each change must make a test fail.

Latest result (local, LLVM 23.1): the three tests pass, and so does
`ctest -L pbc-harness`. Each of the four mutations makes all three tests fail;
for the split mutation, the unitary comparison alone reports wrong matrix
entries. clang-tidy with `mlir/.clang-tidy` reports nothing for the changed
sources and headers, and the pre-commit hooks pass on the changed files. The
source gates that skip `PBC_Harness/` were checked by hand, as described in the
harness notes of [pbc-dialect.md](pbc-dialect.md#validation).

## Limitations and follow-ups

- **Splits of other angles.** `P_{π/2^k} = P_{π/2^(k−1)}·P_{−π/2^k}` holds for
  every `k`, but for `k > 3` the extra rotation is not a Clifford rotation, so
  the split does not help the T count.
- **Identity padding** (Sec. III.3): `applyPaddedStandardMCR`, see
  [pbc-mcr-padding.md](pbc-mcr-padding.md).
- **Linearity is a precondition.** The functions assume linear IR and do not
  check it. On IR where a value has several uses, the local wire numbering
  treats the uses as different wires, and the result is wrong.

## References

- Y. Mori, H. Hakoshima, and K. Fujii, "Nontrivial multi-product commutation
  relation toward reducing T-count in sequential Pauli-based computation", PRX
  Quantum 7, 020345 (2026),
  [doi:10.1103/qw5z-3bwz](https://doi.org/10.1103/qw5z-3bwz),
  [arXiv:2509.20052](https://arxiv.org/abs/2509.20052). Section, algorithm,
  figure, and table numbers in this plan refer to arXiv v3 (1 June 2026).
- Authors' implementation:
  [github.com/yforest-osaka/mcr](https://github.com/yforest-osaka/mcr), commit
  `4ab1e75`, read on 11 December 2026. No license file, so neither its code nor
  its data may be copied into this repository.
- D. Litinski, "A Game of Surface Codes: Large-Scale Quantum Computing with
  Lattice Surgery", Quantum 3, 128 (2019),
  [arXiv:1808.02892](https://arxiv.org/abs/1808.02892). The angle convention.
