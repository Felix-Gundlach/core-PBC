# PBC dialect

Status: complete. Validated locally; no hosted CI builds the harness (see
[Validation](#validation)).

## Outcome and scope

The harness has an MLIR dialect, `pbc`, for Pauli-based computation (PBC) in the
form that Litinski uses in
["A Game of Surface Codes"](https://arxiv.org/abs/1808.02892) (Quantum 3, 128,
2019). A program is a sequence of Pauli product rotations (`pbc.ppr`) and Pauli
product measurements (`pbc.ppm`) on QCO qubits. Users can write, parse, print,
and verify these operations and mix them with QCO operations. The QCO DD
simulator applies rotations exactly, including global phase. A program in the
form that Litinski's Clifford elimination produces passes
`pbc::verifyNormalForm`. The pass `qco-to-pbc` converts Clifford+T circuits from
QCO ([qco-to-pbc-conversion.md](qco-to-pbc-conversion.md)). Later work will add
Litinski's transformations.

All code is under `PBC_Harness/`, separate from `mlir/`, so that later variants
can be compared with it:

| Path                                               | Contents                                                                                               |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `IR/PBCDialect.td`, `IR/PBCOps.td`                 | Dialect, enums, attributes, and operations. Their descriptions are the syntax and semantics reference. |
| `IR/PBCDialect.cpp`, `IR/PBCOps.cpp`               | Assembly directives, verifiers, builders, and the rotation matrix (library `PBCHarnessDialect`)        |
| `Analysis/NormalForm.h`, `Analysis/NormalForm.cpp` | `pbc::verifyNormalForm` (library `PBCHarnessAnalysis`)                                                 |
| `test/`                                            | `pbc-harness-unittests`, CTest label `pbc-harness`                                                     |
| `simple_setup.cpp`, `LOCAL_BUILD.md`               | Registration in `pbc-simple-setup`; build and test guide                                               |

The harness builds only with `-DMQT_BUILD_PBC_HARNESS=ON`, and its tests also
need `BUILD_MQT_CORE_TESTS`. `mqt-core` libraries, tools, and documentation do
not use it. The harness does not call `add_mlir_doc`, because the root
`mlir-doc` target copies generated pages into `docs/mlir/`, which would add the
dialect to the repository documentation.

Not supported: conversion from PBC to QCO, canonicalization and other
transformation passes, magic-state operations, controlled PBC operations, Python
bindings, a counterpart in the QC dialect (which uses reference semantics), DD
simulation of `pbc.ppm`, a `QCOProgramBuilder` API, and pages in `docs/`.

## Background

Litinski defines a Pauli product rotation as `P_φ = exp(−iPφ)` (arXiv
1808.02892v3, Sec. 1, p. 5). `P` is a tensor product of the single-qubit Pauli
operators I, X, Y, and Z, where I is the identity (Litinski writes `1`). On one
qubit, `P_φ` is the standard rotation `R_P(2φ)`. The dialect supports the angles
`φ = ±π/2^k` for an integer `k ≥ 1`. The rotation `P_{π/2^k}` lies in level `k`
of the Clifford hierarchy:

| `k` | Angle | Kind         | Single-qubit example                   |
| --- | ----- | ------------ | -------------------------------------- |
| 1   | π/2   | Pauli        | `Z_{π/2} = −i·Z`                       |
| 2   | π/4   | Clifford     | `Z_{π/4} = e^{−iπ/4}·S`                |
| 3   | π/8   | non-Clifford | `Z_{π/8} = e^{−iπ/8}·T`                |
| `k` | π/2^k | non-Clifford | `Z_{π/2^k} = e^{−iπ/2^k}·P(π/2^(k−1))` |

`P(λ)` is the phase gate `diag(1, e^{iλ})`, `qco.p` in QCO. Litinski writes
these relations without phase factors, for example CNOT =
`(Z⊗X)_{π/4} · (1⊗X)_{−π/4} · (Z⊗1)_{−π/4}`. The product is in fact
`e^{iπ/4}·CNOT`; the dialect keeps such factors.

Signs are necessary. T† is `Z_{−π/8}` up to global phase, and Litinski's
commutation rule turns a product `P'` that anticommutes with a π/4 rotation
about `P` into `±iPP'`, a product with sign +1 or −1. Because `(−P)_φ = P_{−φ}`,
a negative angle and a negative product describe the same rotation. A Pauli
product measurement `M_P` measures the eigenvalue +1 or −1 of `P`. If `P` is the
identity on every qubit, the outcome is fixed.

## Decisions

1. **A separate dialect on QCO qubits.** `pbc` operations consume and produce
   `!qco.qubit` values, as `qtensor` operations do, and the dialect depends on
   `QCODialect`. QCO allocation, measurement, functions, `qtensor` registers,
   and `qco::verifyLinearity` therefore apply unchanged, and IR that mixes QCO
   and PBC operations verifies. The QCO-to-PBC conversion therefore works one
   operation at a time without type conversion, and its target declares QCO
   gates illegal and everything else, including `pbc`, legal.

   Rejected: a separate `!pbc.qubit` type. It would duplicate allocation, sink,
   static-qubit, and measurement operations, and QTensor and the linearity
   utilities accept only `qco::QubitType`.

2. **QCO operation semantics.** Each operation takes the qubits it acts on as
   operands and returns one qubit result for each operand. Result `i` continues
   operand `i` (`qco::WireOpInterface`), and each qubit value has exactly one
   use. Both operations are `Pure`, as QCO gates and `qco.measure` are.

3. **Exact semantics with global phase.** `pbc.ppr` applies exactly `exp(−iPφ)`,
   and a PBC program carries its global phase in `qco.gphase` operations, as QCO
   does. The conversion from QCO adds each gate's phase factor, for example
   `e^{iπ/8}` for T. Tracking the phase costs little: Litinski's commutation
   rule is a conjugation and creates no phase. Phase factors arise only when
   gates become rotations and when two `k = 1` rotations merge to `−I`.

   `pbc.ppr` implements `qco::UnitaryOpInterface`. Its matrix is
   `cos φ · I − i·sin φ · P` for the signed angle `φ`, with operand 0 as the
   most significant basis bit, as in QCO. The QCO DD simulator applies it
   through `getUnitaryMatrixDynamic`, so `mqt::test::expectFullUnitaryEqual`
   compares PBC programs with QCO circuits exactly. The matrix is dense and
   needs `O(4^n)` memory for `n` qubits, which suits tests with up to about four
   qubits.

   A `pbc.ppr` inside `qco.ctrl`, `qco.inv`, `qco.pow`, or a unitary function is
   valid IR with a correct meaning, so verification accepts it: an operation
   verifier must not restrict what encloses it
   ([development policy](../../docs/development.md#passes-verifiers-and-rewrites)).
   Support ends at the passes instead. The normal-form check rejects region
   operations and calls, and the QCO-to-PBC conversion accepts only the
   Clifford+T gates X, Y, Z, H, S, T, and CNOT.

   QCO passes that iterate over `UnitaryOpInterface` operations also see
   `pbc.ppr`. The QCO cleanup pipeline (`runQCOCleanupPipeline`) preserves the
   unitary of a mixed program. Synthesis passes may replace rotations with QCO
   gates; for example, `FuseSingleQubitUnitaryRuns` fuses every single-qubit
   unitary with a known matrix. Do not run such passes on PBC programs.

   Unitary equivalence cannot check Litinski's Clifford absorption, with or
   without phase. Absorbing Clifford rotations into the final measurements
   changes the final state and preserves only the measurement outcomes and their
   probabilities. Tests of that step need a simulation of `pbc.ppm`.

   Rejected: defining PBC programs only up to global phase. `pbc.ppr` could then
   not implement `UnitaryOpInterface`, because QCO modifiers rely on the exact
   unitary and a dropped phase becomes a wrong relative phase under control.
   Without the interface, QCO DD simulation rejects PBC operations, and every
   test needs a separate lowering and a comparison up to global phase.

4. **Two TableGen enums.** `#pbc.pauli` has the cases `I` (0), `X` (1), `Y` (2),
   and `Z` (3), in the order of the Pauli matrices σ₀ to σ₃; `#pbc.sign` has
   `plus` (0) and `minus` (1). Both are `I32EnumAttr`s wrapped in `EnumAttr`s,
   as CBit does for `#cbit.init`, and both operations share them. No code
   depends on the case values, and textual IR prints the letters.

   `Pauli` includes the identity because measurements need it. A measurement
   keeps its qubits and its outcome when its product acts as the identity on
   some or all of them. A measurement of `±I` has a fixed outcome (0 for `plus`,
   1 for `minus`), but later operations can still use that outcome. Without `I`,
   such a measurement would have no letters and could not be written. Pauli
   algebra in later transformations, for example `iPP'`, produces identities and
   can keep them instead of changing the operand list.

   A qubit with the letter `I` stays an operand, so the operation stays ordered
   with the other operations on that qubit. For rotations, this order is a false
   wire dependency between operations that commute, and removing the qubit gives
   the same operator. Producers that do not need the order omit such qubits:
   `qco-to-pbc` writes Litinski's `(1⊗X)` as a single-qubit `X` rotation. Code
   that tests commutation must treat `I` as commuting with every letter
   (decision 11). The enum is generated from TableGen rather than reusing the
   C++ enum `mqt::PauliAxis`, so that IR carries typed enum attributes.

   `Sign` is an enum rather than a `UnitAttr`, so that both operations share one
   typed attribute, generic IR states its meaning (`#pbc.sign<minus>`), and
   `switch` statements are exhaustive. The value `v` encodes the factor
   `(−1)^v`, so the product of two signs is an exclusive or.

5. **The angle is an exponent.** `pbc.ppr` stores `angle_exponent`, the integer
   `k` in `φ = ±π/2^k`, with `1 ≤ k ≤ 63`. `k` is also the Clifford-hierarchy
   level, so `isPauli()` is `k = 1`, `isClifford()` is `k ≤ 2`, and `getAngle()`
   scales π exactly by a power of two. The name is "angle", not "phase", because
   "phase" means a global phase (`qco.gphase`) in QCO. `k = 0` would be
   `P_π = −I`, a global phase. The upper bound keeps the denominator `2^k` of
   the custom syntax in a `uint64_t`; a larger bound needs a syntax that prints
   `k`.

   Exact reasoning (verifiers, the normal-form check, and future merge patterns)
   uses only the sign and `k`, never the floating-point angle. Numerical
   evaluation has limits: matrix comparisons with tolerance 10⁻¹² cannot tell
   `P_{π/2^k}` from the identity for `k ≥ 42`, and the DD package rounds weights
   below about 2.3·10⁻¹³ (`dd::RealNumber::eps`), that is for `k ≥ 44`. Keep
   `k ≤ 10` in matrix tests.

   Rejected: an enum of angles, because a new hierarchy level would change the
   dialect. Rejected: rational or floating-point angles, because they admit
   angles outside `±π/2^k` and need tolerances for equality. Rejected: one
   signed integer for sign and angle, as Catalyst's `rotation_kind`, because
   `pbc.ppm` has a sign but no angle and the operations could no longer share
   `Sign`.

6. **The Pauli product is an array of enum attributes.** Both operations store
   `paulis` as an `ArrayAttr` of at least one `#pbc.pauli`, as upstream
   `vector.contract` stores its iterator types. Letter `i` acts on operand `i`.
   MLIR uniques `ArrayAttr`, so two operations use the same letters exactly when
   their `paulis` attributes are equal, a cheap test for future merge patterns.
   Pauli algebra stays out of the attributes: whether two operations commute
   depends on how their operand lists overlap, so that code belongs to the
   passes and checks that need it.

7. **Each operation has one `sign` attribute.** In `pbc.ppr` the sign belongs to
   the angle, and the custom syntax prints it with the angle, as Litinski labels
   rotations. In `pbc.ppm` it belongs to the measured operator `s·P` and prints
   before the product. Both readings mean the same operator. For `k = 1` the two
   signs differ only by a global phase, because `P_{−π/2} = −P_{π/2}`; a future
   canonicalization may normalize the sign to `plus` and emit `qco.gphase(π)`.

8. **`pbc.ppm` returns the qubits, then the outcome.** The results follow the
   order of `qco.measure`, and the `i1` outcome prints as `%b`, as in QCO.
   Outcome 0 means eigenvalue +1 of `s·P`. The operation implements
   `WireOpInterface` but not `UnitaryOpInterface`, and DD simulation reports it
   as unsupported.

9. **Compact assembly syntax.** The product prints as a letter string, the sign
   as an optional `-`, and the angle as `pi_` followed by the denominator `2^k`:

   ```mlir
   %a1, %b1 = pbc.ppr XZ -pi_8 %a0, %b0 : !qco.qubit, !qco.qubit
   %a2, %b2, %b = pbc.ppm -ZZ %a1, %b1 : !qco.qubit, !qco.qubit
   ```

   The generic form shows the attributes, for example:

   ```mlir
   <{angle_exponent = 3 : i64, paulis = [#pbc.pauli<X>, #pbc.pauli<Z>],
     sign = #pbc.sign<minus>}>
   ```

10. **C++ builders, but no program builder.** Each operation has a builder that
    takes qubits, letters, a sign, and for `pbc.ppr` the exponent. The builders
    add the attributes by name, as `qco::CallOp::build` does, and MLIR moves
    them into properties when it creates the operation. Do not delegate to the
    generated builder instead: clang-analyzer then reports a dangling reference
    (`core.StackAddressEscape`) in upstream `OperationState`, which stores
    captureless lambdas in `function_ref` members (compare
    llvm/llvm-project#126600). `QCOProgramBuilder` is `final` and keeps its
    qubit tracking private, so it has no PBC methods; most tests parse textual
    IR.

11. **A normal-form check.** `pbc::verifyNormalForm(Operation* root)` certifies
    the form that Litinski's Clifford elimination produces. It follows CUDA-Q's
    `qlx-verify-pbc`, but allows every non-Clifford level instead of only T-type
    rotations. The normal form is a property of a whole program, not an
    invariant of one operation, so it is a separate function and not an
    operation verifier. It requires verified IR, runs `qco::verifyLinearity`
    first, reports the first violation as a diagnostic on the offending
    operation, and does not change the IR. For each function, it requires:

    1. one block with only qubit allocation, static qubits, sinks, `qtensor`
       operations, `pbc.ppr`, `pbc.ppm`, `qco.gphase`, `func.return`, and
       classical operations without quantum values, regions, or calls;
    2. `k ≥ 3` for every `pbc.ppr`, because Pauli and Clifford rotations must
       have been absorbed;
    3. no `pbc.ppr` after a `pbc.ppm`;
    4. measured products that commute in pairs. Two products commute exactly
       when the number of shared wires on which their letters differ and neither
       letter is `I` is even.

    A wire is a scalar root, or a register with a constant slot index.
    `qco::collectWireOrigins` cannot provide this: it maps the remaining tensor
    of `qtensor.extract` to the register, but makes each extracted qubit its own
    root. Two extractions of the same slot would then look like different wires,
    and an anticommuting pair measured on them would pass. For the same reason,
    slot `i` of a register built by `qtensor.from_elements` continues the wire
    of element `i`. Extraction at a dynamic index fails, because the check
    cannot prove that two slots are distinct. The cost is linear in the number
    of operations, plus the sum over wires of the squared number of measurements
    on that wire.

## Prior art

The following projects were read on 1 December 2026, at the commits named. They
change quickly, so check them again before relying on details.

| Project                                                                                                                                | Rotation and measurement                                        | Pauli product, sign, and angle                                                                    |
| -------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| [Catalyst](https://docs.pennylane.ai/projects/catalyst/en/stable/code/dialects/PBC/PBCOps.html) `pbc` (`qec` before 0.15), stable docs | `pbc.ppr`, `pbc.ppm`                                            | strings; signed `rotation_kind` in {±1, ±2, ±4, ±8}; optional sign on `ppm`                       |
| [CUDA-Q](https://github.com/NVIDIA/cuda-quantum) Quake, `922b82a`                                                                      | `quake.exp_pauli`, `quake.mpp`                                  | string, may contain I; runtime `f64` angle with `exp(+iθP)`; `negated` flag on `mpp`              |
| CUDA-Q QLX (`preview/logical`), `922b82a`                                                                                              | `qlx.apply #qlx.action<pauli_rotation>`, `#qlx.instrument<mpp>` | `x_mask`/`z_mask` integers, at most 63 qubits; `sign` ±1; `f64` angle with `R_P(θ) = exp(−iθP/2)` |
| [FTQC](https://github.com/QSCSoftwareEcosystem/FTQC) (arXiv 2611.13301), `aec92fa`                                                     | none; Clifford+T gates on code-typed logical qubits             | two-patch XX/ZZ lattice surgery only                                                              |
| [inconspiquous](https://github.com/xdslproject/inconspiquous) (xDSL), `ab7fb4f`                                                        | none; gates are attributes on a generic `qssa.gate`             | float multiple of π                                                                               |

The dialect follows Quake in allowing I in a product, QLX in putting qubits
before the measurement bit, QLX and Catalyst in separate signs on rotations and
measurements, and `qlx-verify-pbc` in the normal-form check. It differs in three
ways: typed attributes on dedicated operations instead of strings or parameter
dictionaries, an exact angle exponent, and products without a qubit limit. Every
project that implements Pauli algebra uses symplectic bits (QLX masks, FTQC
`PauliUtils.h`, inconspiquous `PauliProp`); here, the passes that need them
compute them.

Conventions differ between the projects, so convert angles before comparing
them. Quake's `exp_pauli(θ, P)` is Litinski's `P_{−θ}`, and QLX's `R_P(θ)` is
`P_{θ/2}`. The QLX documentation (`magic-states-and-protocols.md`) writes
Litinski's convention as `exp(iφP)` with `θ = −2φ`; Litinski's paper gives
`exp(−iPφ)`, so `θ = 2φ`. Catalyst's documentation uses both signs. FTQC's
`!ftqc.magic_state` and `!ftqc.pauli_frame` types and QLX's frame operations are
references for the magic-state follow-up.

## Validation

Configure `build/release` with `-DMQT_BUILD_PBC_HARNESS=ON` (see
`PBC_Harness/LOCAL_BUILD.md`), then run from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-simple-setup
ctest --preset release -L pbc-harness
```

The tests cover custom and generic round trips for both operations, both signs,
products with `I` letters and products of only `I`, and `k` = 1, 2, 3, 10, and
63; diagnostics for an empty product, an unknown letter, mismatched letters and
operands, invalid angles, and out-of-range exponents; the C++ builders;
linearity through registers and positional wire correspondence of `pbc.ppm`; the
QCO cleanup pipeline on a mixed program; and the normal-form rules, including
both wire-identity cases of decision 11 and `I` letters in both directions: `ZI`
and `ZX` commute, but `XI` and `ZX` anticommute although their letters differ on
both wires. Eleven exact unitary oracles compare rotations with independent QCO
circuits, including Litinski's CNOT identity, which needs `gphase(π/4)`; a `ZX`
rotation against `qco.rzx`, which fails if operand order is reversed; a `ZIX`
rotation against `qco.rzx` on the outer qubits; and an `II` rotation against
`qco.gphase`.

Repository lint needs care for files under `PBC_Harness/`:

- The pre-commit source gates `disallow-const-mlir-handles`,
  `disallow-stl-streams`, `disallow-parent-relative-includes`, and
  `cpp-documentation-style` match only paths such as `mlir/`. Check those rules
  by hand.
- `uvx nox -s lint` runs `prek run --all-files`, which skips untracked files.
  For untracked harness files, run `uvx prek run --files <files>` instead.
- `uvx nox -s cpp-lint` configures the `lint` preset, which does not enable the
  harness, so its compile database has no harness sources. The `build/release`
  database does not help directly either: the `base` preset enables
  `CMAKE_UNITY_BUILD`, so it lists only unity sources, and clang-tidy then
  guesses flags for the harness files (the tests lose their GoogleTest include
  paths). Run LLVM 23 clang-tidy with a compile database that maps each harness
  source to its target's unity command. Use `--config-file=mlir/.clang-tidy`:
  `PBC_Harness/` otherwise inherits the root configuration, whose
  `misc-const-correctness` conflicts with the rule against `const` MLIR handles.

Latest local result: both targets build without warnings, and all 75 harness
tests pass. Mutating the matrix (reversed operand order, no factor `i` for Y, or
`I` treated as X or Z) fails the expected unitary oracles. Counting `I` letters
in the commutation check fails the identity cases of the normal-form tests. A
temporary test, not kept, compared `PPROp::getUnitaryMatrix` with
`cos φ·I − i·sin φ·P`, with `P` built from Kronecker products, for every product
of one to three letters from I, X, Y, and Z, both signs, and `k` from 1 to 4.
The pre-commit hooks pass on the changed files. The `typos` hook can rewrite a
Pauli string in IR text that resembles a misspelled word, so check its changes
to test sources. The four source gates pass by hand, and clang-tidy 23 with the
MLIR configuration reports no findings in the changed harness sources and their
headers. `uvx nox -s cpp-lint` was not run, because its compile database has no
harness sources.

## Limitations and follow-ups

- PBC-to-QCO conversion. The QCO-to-PBC direction exists
  ([qco-to-pbc-conversion.md](qco-to-pbc-conversion.md)); because its input is
  strictly Clifford+T, it never has to recognize angles from `f64` values.
- Canonicalization of adjacent rotations with equal `paulis` on the same wires.
  The rules follow from the sign and `k` without a table. Equal `k` and equal
  signs give one rotation with `k − 1`; for `k = 1` the product is
  `P_{±π} = −I`, so remove both and emit `qco.gphase(π)`. Equal `k` and opposite
  signs cancel. Exponents `k` and `k + 1` with opposite signs give one rotation
  with `k + 1` and the sign of the rotation with `k`, because
  `π/2^k − π/2^(k+1) = π/2^(k+1)`. Other pairs stay separate. The sign of a
  `k = 1` rotation may be normalized to `plus` with `qco.gphase(π)` (decision
  7). A rotation can drop its qubits with the letter `I`, and a rotation whose
  letters are all `I` becomes `qco.gphase(−φ)` (decision 4).
- Litinski's transformations: move Clifford rotations (`k ≤ 2`) past rotations
  of any `k` and absorb them into measurements, producing the form that
  `pbc::verifyNormalForm` accepts. These need Pauli algebra on products aligned
  to wires, for example a symplectic bit representation. The inverse of a
  rotation is the same rotation with the opposite sign. The pass
  `pbc-absorb-clifford-rotations` absorbs Clifford rotations in function bodies
  ([pbc-clifford-absorption.md](pbc-clifford-absorption.md)), and
  `pbc-reduce-layers` merges the remaining rotations within layers and groups
  them into `pbc.layer` operations
  ([pbc-rotation-layers.md](pbc-rotation-layers.md)).
- Simulation of `pbc.ppm`, so that tests can compare measurement outcomes of
  whole programs, including after Clifford absorption (decision 3). The cheapest
  route is a test-only lowering to QCO. Clifford basis changes map each letter
  to Z, a CNOT ladder collects the parity on one qubit, and `qco.measure`
  measures it. Undoing the ladder and the basis changes gives an exact
  projective measurement of the product; for `minus`, flip the bit. DD support
  for `pbc.ppm` can replace this lowering later.
- Magic-state preparation and classically conditioned corrections. Catalyst uses
  a `cond` operand; `qco.if` may be enough here.
- DD-native construction of large rotations.
- A bound on the dense matrix. `PPROp::getUnitaryMatrix` shifts by the operand
  count, which is undefined from 64 operands on, and the QCO DD simulator checks
  the wire count only after it has built the matrix. `qco.barrier` has the same
  shape. Until the DD-native construction exists,
  `hasCompileTimeKnownUnitaryMatrix` could return false above a small bound.
- A public `QCOProgramBuilder` method that creates any `WireOpInterface`
  operation and updates qubit tracking by position (decision 10).
- A pass wrapper for `pbc::verifyNormalForm`, if a pipeline needs one.
- A `PBC_Harness/.clang-tidy` that applies the MLIR configuration, so that
  editors and ad hoc clang-tidy runs use the same checks as `mlir/`.
