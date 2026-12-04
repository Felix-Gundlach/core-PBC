# Pauli-based computation: the PBC harness compared with six other projects

This report compares the PBC dialect and passes in `PBC_Harness/` with the
Pauli-based computation (PBC) support in Catalyst, CUDA-Q, Qiskit, tket,
PBCCompiler.jl, and CompHybPBC. It concentrates on two questions:

1. How does each project represent qubits, Pauli products, angles, measurements,
   and groups of operations, and how are these values created?
2. Which operations does each project allow, and which does it verify?

Section 4 lists the other significant differences found along the way, and
Section 5 says what they mean for the harness. All sources were read on 3
December 2026 at the commits listed in [Sources](#sources). These projects
change quickly, so check them again before you rely on a detail.

Throughout, a *Pauli product rotation* (PPR) is `P_φ = exp(−iPφ)` for a Pauli
product `P`, and a *Pauli product measurement* (PPM) measures the eigenvalue ±1
of `P`. These are Litinski's definitions ("A Game of Surface Codes",
arXiv:1808.02892, Sec. 1). Projects that use a different angle convention are
converted in [Section 1.3](#13-angles-and-conventions).

## Summary

- **Two different models carry the name PBC.** The harness, Catalyst, CUDA-Q's
  logical dialect (QLX), Qiskit, and tket's Pauli-graph libraries implement
  *Litinski's program form*: a static sequence of PPRs and PPMs that a compiler
  optimizes. PBCCompiler.jl and CompHybPBC implement the
  *Bravyi–Smith–Smolin model* in the form of Peres and Galvão: T gates become
  magic-state gadgets, and a classical loop decides at run time which commuting
  Pauli measurement to perform next. These two projects have no compiler IR in
  the MLIR sense, so only their data types and gate sets compare directly.
- **Only the harness stores an angle as an exact Clifford-hierarchy level of any
  depth.** A `pbc.ppr` has a sign and an exponent `k` with angle `±π/2^k`,
  `1 ≤ k ≤ 63`. Catalyst allows `±π/1, ±π/2, ±π/4, ±π/8` plus a separate
  arbitrary-angle operation, QLX's normal form allows only Litinski's `π/8`,
  Qiskit's new middle-end IR stores multiples of π as a float, and everything
  else uses floating-point radians, half-turns, or symbolic expressions.
- **Every project stores Pauli products differently**: typed enum arrays
  (harness), string arrays (Catalyst), string literals or run-time strings
  (Quake), 64-bit masks in a generic parameter dictionary (QLX, at most 63
  qubits), boolean vectors (Qiskit), a templated sparse-or-dense tensor with a
  coefficient type (tket), and bit-packed stabilizer-library types or plain bit
  lists (the two research codes).
- **The harness has a small operation set**: `pbc.ppr`, `pbc.ppm`, `pbc.layer`,
  and `pbc.yield`. Qiskit's is as small (one rotation gate, one measurement
  instruction) but sits in a full circuit model with arbitrary angles. Compared
  with Catalyst the harness lacks classically conditioned rotations,
  arbitrary-angle rotations, magic-state preparation, decomposition of rotations
  into measurements, and a lowering that executes the program. Compared with
  tket's Pauli graphs, it lacks resets, mid-circuit measurements, and
  classically conditioned operations as primitives that its optimization passes
  understand.
- **The harness verifies the most.** Its verifiers check every letter, the angle
  range, and the full structure of a layer; separate checks certify Litinski's
  normal form and pairwise commutation in layers. Catalyst checks much less: a
  `pbc.ppr` with an unknown letter verifies, and `pbc.layer` has no verifier.
- **Clifford elimination keeps different things.** The harness removes a
  Clifford rotation where its qubits end, so it keeps the measurement outcomes
  but not the unitary. Qiskit (with `fix_clifford=True`) and tket keep the final
  Clifford as gates or a tableau, so their output is operator-equivalent to the
  input.
- **Layers differ the most in what they may contain.** The harness's `pbc.layer`
  carries only qubits, positionally, and contains only non-Clifford rotations;
  its layering is the optimal fixed point of Litinski's greedy algorithm.
  Catalyst's `pbc.layer` carries any values and may contain measurements. tket
  checks commutation when a commuting-set box is constructed. QLX, Quake, and
  Qiskit have no grouping construct.

## Two meanings of "Pauli-based computation"

*Litinski's program form* rewrites a Clifford+T circuit into rotations by `π/8`
(one per T gate) followed by measurements; the Clifford gates are commuted to
the end and absorbed into the measurements. The result is a static program, and
the interesting compiler problems are T count, T depth (the number of layers of
commuting rotations), Pauli weight, and the lattice-surgery schedule. The
harness, Catalyst, QLX, and Qiskit target this form. tket uses the same algebra
mainly to optimize and resynthesize ordinary circuits (two-qubit gate count, T
count).

*The Bravyi–Smith–Smolin model* (as developed by Peres and Galvão, Quantum 7,
1126, 2023, and arXiv:2408.04007) replaces each T gate with a gadget that
consumes a magic state, then simulates all stabilizer qubits classically. Only
the `t` magic-state qubits remain quantum, and the computation becomes at most
`t` independent, pairwise commuting Pauli measurements on them. Which
measurement comes next depends on earlier outcomes, so the "compiled program"
exists only during execution. PBCCompiler.jl and CompHybPBC implement this
model; both interleave compilation with a simulator.

## 1 Data types

### 1.1 Qubits and ownership

| Project        | Quantum value                                                          | Semantics                                                                                                     |
| -------------- | ---------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Harness        | `!qco.qubit`; registers are QCO `qtensor` values                       | Linear SSA values: each value has exactly one use (`qco::verifyLinearity`); result `i` continues operand `i`. |
| Catalyst       | `!quantum.bit` for `pbc.*`; `!qref.bit` for `pbc.ref.*`                | Value form returns new qubit values; reference form mutates in place and returns only the outcome.            |
| Quake (CUDA-Q) | `!quake.ref` and `!quake.veq<n>` (memory), `!quake.wire` (value)       | Both forms; `quake.mpp` returns wires only in value form.                                                     |
| QLX (CUDA-Q)   | `!qlx.logical_qubit`, an unplaced logical qubit                        | Linear, single use; every transforming operation returns one successor per input.                             |
| Qiskit         | Qubit indices in `QuantumCircuit`/`DAGCircuit`; `Qid` in the new MIR   | In place. MIR instructions mutate qids; its verifier rejects overlapping qids in one instruction.             |
| tket           | `Qubit` unit IDs in a `Circuit`; tket2's Pauli graph has a qubit count | In place. tket2 Pauli-graph operations act on all qubits of the graph (full-width strings).                   |
| PBCCompiler.jl | A 1-based `Vector{Int}` of qubit indices per operation                 | In place, `Vector{CircuitOp}`.                                                                                |
| CompHybPBC     | OpenQASM 2 text with registers `q_stab` and `q_magic`                  | In place; Pauli operators are bit vectors over all qubits.                                                    |

The harness shares QCO's value model, so QCO allocation, `qco.sink`, functions,
and `qtensor` registers work unchanged around PBC operations, and one function
can mix QCO and PBC operations. QLX and Catalyst's value form work the same way.
A consequence of value semantics: the harness marks `pbc.ppm` as `Pure`, as QCO
marks `qco.measure`, so only data dependences order measurements. Catalyst's
`pbc.ppm` declares no effects (MLIR then assumes unknown effects), and Quake's
`mpp` declares measurement effects.

### 1.2 Pauli products

| Project           | Storage                                                                      | Letter `i` acts on                  | Letter I                                      | Sign                                                     | Size limit                           |
| ----------------- | ---------------------------------------------------------------------------- | ----------------------------------- | --------------------------------------------- | -------------------------------------------------------- | ------------------------------------ |
| Harness           | `ArrayAttr` of `#pbc.pauli<I/X/Y/Z>` enum attributes                         | operand `i`                         | allowed; the qubit stays an ordered operand   | separate `#pbc.sign<plus/minus>`                         | none                                 |
| Catalyst          | `ArrayAttr` of `StrAttr`, for example `["X", "I", "Z"]`                      | operand `i`                         | allowed; an all-I `pbc.ppr` folds away        | `pbc.ppr`: sign of `rotation_kind`; `pbc.ppm`: `negated` | none; pass option `max-pauli-size`   |
| Quake             | `StrAttr` literal, or a run-time `!cc.ptr`/`!cc.charspan`                    | target qubit `i`                    | allowed                                       | `mpp negated`; rotation sign in the angle                | none                                 |
| QLX               | `x_mask`, `z_mask` (`i64`) in the `parameters` dictionary of `qlx.apply`     | bit `i` = logical-qubit operand `i` | normal form requires support-minimal products | `sign` = ±1 in the same dictionary                       | 63 qubits (non-negative `i64` masks) |
| Qiskit            | `z`, `x` as `Vec<bool>` (Rust) or NumPy arrays, from `quantum_info.Pauli`    | qubit `n−1−i` of label position `i` | allowed; a PPM may not be all-I               | PPR: folded into the angle; PPM: `neg`                   | none                                 |
| Qiskit MIR        | `PauliString(Vec<Pauli>)` with enum `I, X, Z, Y`                             | qid `i` of the instruction          | allowed                                       | rotation: in the angle; measurement: none                | none                                 |
| tket              | `PauliTensor<Container, Coeff>`: dense vector or sparse qubit map            | index `i` / map key                 | allowed                                       | coefficient: none, quarter turns, complex, or symbolic   | none                                 |
| tket2 Pauli graph | `Vec<Pauli>` over all graph qubits; bit-packed inside passes                 | qubit `i`                           | needed (full width)                           | measurement sign bit; rotation sign in the angle         | none                                 |
| PBCCompiler.jl    | `QuantumClifford.PauliOperator` (bit-packed x/z plus phase) and a qubit list | `qubits[i]`                         | allowed                                       | phase of the `PauliOperator`                             | none                                 |
| CompHybPBC        | Python list of `2n+1` bits: x part, z part, sign (Aaronson–Gottesman)        | qubit `i`                           | allowed                                       | last bit                                                 | none                                 |

For Pauli algebra inside passes, the harness converts products into
`pbc::PauliString`, a symplectic pair of `llvm::BitVector` over function-wide
*wire numbers* (Section 4.7). Catalyst wraps Stim's `FlexPauliString` and aligns
two operations at a time by their SSA operands. QLX tracks a signed
binary-symplectic Clifford frame (`#qlx.clifford_action`). Qiskit and tket
evolve Paulis through Clifford tableaux. Every project that implements Pauli
algebra uses symplectic bits internally; they differ in what the IR stores.

Two details matter when exchanging programs. Qiskit's labels are little-endian
(`Pauli("XZ")` puts Z on qubit 0), while every other project reads left to
right. And only the harness gives the letter type its own attribute kind, so a
typo is a parse error rather than a verifier question.

### 1.3 Angles and conventions

| Project                           | Representation                                         | Allowed values                                  | Convention       | Litinski's `P_{π/8}` is     |
| --------------------------------- | ------------------------------------------------------ | ----------------------------------------------- | ---------------- | --------------------------- |
| Harness `pbc.ppr`                 | `sign` enum and `angle_exponent` (`i64` attribute)     | `±π/2^k`, `1 ≤ k ≤ 63`                          | `exp(−iPφ)`      | `pbc.ppr P pi_8`            |
| Catalyst `pbc.ppr`                | `rotation_kind`, signed `i8` attribute                 | `θ = π/r` for `r ∈ {±1, ±2, ±4, ±8}`            | `exp(−iθP)`      | `rotation_kind = 8`         |
| Catalyst `pbc.ppr.arbitrary`      | `f64` SSA operand                                      | any, known at run time                          | `exp(−iθP)`      | `θ = π/8`                   |
| Quake `exp_pauli`                 | `f64` operand                                          | any, known at run time                          | `exp(+iθP)`      | `θ = −π/8`                  |
| QLX `pauli_rotation`              | `f64` operand plus `angle_pi_number`, `angle_pi_denom` | any before PBC; normal form only `±π/4`         | `exp(−iθP/2)`    | `θ = π/4`                   |
| Qiskit `PauliProductRotationGate` | `Param`: float or `ParameterExpression`                | any, also symbolic                              | `exp(−iθP/2)`    | `θ = π/4`                   |
| Qiskit MIR `PauliRotation`        | `AngleType(f64)` `a`: the angle in units of π          | any; binary fractions are exact                 | `exp(−iπaP/2)`   | `a = 0.25`                  |
| tket `PauliExpBox`                | SymEngine `Expr` in half-turns                         | any, also symbolic                              | `exp(−iπtP/2)`   | `t = 0.25`                  |
| tket2 Pauli graph                 | `f64` in half-turns                                    | any numeric                                     | as `PauliExpBox` | `0.25`                      |
| PBCCompiler.jl                    | the operation variant                                  | `π/2`, `π/4`, `π/8` (sign from the Pauli phase) | `exp(−iPφ)`      | `ExpEighPiPauli(P, qubits)` |
| CompHybPBC                        | none; the input contains T gates only                  | —                                               | —                | a T gate                    |

The harness's exponent makes equality exact: verifiers, the normal-form check,
and merge arithmetic use only the sign and `k`, never a float. It also covers
every hierarchy level, so `π/16` rotations are first-class non-Clifford
rotations, which no other project offers. The price is that the harness cannot
express an arbitrary angle at all; it needs Clifford+T synthesis before
`qco-to-pbc` (currently Qiskit's Solovay–Kitaev in `synthesize_clifford_t.py`).
Qiskit's MIR reaches a similar exactness differently: an `f64` multiple of π
represents `π/2^k` exactly and keeps arbitrary angles possible. Qiskit's gate
and Catalyst's conversion instead compare floats with a tolerance (Qiskit's
`approximation_degree`, Catalyst's `1e-12`).

Two documentation slips are worth knowing when converting: QLX's
`magic-states-and-protocols.md` writes Litinski's convention as `exp(iφP)`, but
the paper uses `exp(−iPφ)`; and Qiskit's Rust struct comment says
`exp(i θ/2 P)`, while its Python documentation and `to_matrix` use
`exp(−iθP/2)`.

### 1.4 Measurements

| Project           | Operation                                                                                       | Results                    | Notes                                                                              |
| ----------------- | ----------------------------------------------------------------------------------------------- | -------------------------- | ---------------------------------------------------------------------------------- |
| Harness           | `pbc.ppm`                                                                                       | qubits, then `i1`          | All-I products allowed: the outcome is fixed (0 for `+`, 1 for `−`).               |
| Catalyst          | `pbc.ppm`; `pbc.select.ppm` chooses one of two products by an `i1`                              | `i1`, then qubits          | `pbc.ref.ppm` returns only the outcome.                                            |
| Quake             | `quake.mpp`                                                                                     | `!quake.measure` (+ wires) | Pauli word may be a run-time value.                                                |
| QLX               | `qlx.instrument #qlx.instrument<mpp>`; `qlx.measure` (destructive, X/Y/Z)                       | qubits, then `i1`          | Normal form: no preparation after the first MPP; every qubit discarded at the end. |
| Qiskit            | `PauliProductMeasurement` instruction                                                           | one classical bit          | Not invertible; all-I rejected.                                                    |
| Qiskit MIR        | `PauliMeasure`                                                                                  | one boolean symbol         | —                                                                                  |
| tket              | `PauliGraph`: only Z measurements at the end; `GreedyPauliSimp`: mid-circuit `MidMeasure` nodes | classical bit              | `PauliGraph` throws `MidCircuitMeasurementNotAllowed`.                             |
| tket2 Pauli graph | `Op::Measure` (string, sign bit, target bit); `Op::Reset` as two anticommuting strings          | classical bit              | Reset is a Pauli-graph primitive.                                                  |
| PBCCompiler.jl    | `Measurement(pauli, bit, qubits)`                                                               | classical register entry   | Results classified as deterministic, random, or quantum.                           |
| CompHybPBC        | `Pauli_Operator` measured on magic qubits                                                       | outcome list               | Dependent or anticommuting operators are resolved classically.                     |

### 1.5 Groups and layers

| Project           | Construct                                                       | May contain                                        | Carries                                        | Commutation check                                            |
| ----------------- | --------------------------------------------------------------- | -------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------ |
| Harness           | `pbc.layer` region, `pbc.yield` terminator                      | only `pbc.ppr` with `k ≥ 3`                        | qubits only, positional, no capture from above | `pbc::verifyLayers`, separate from the verifier              |
| Catalyst          | `pbc.layer` region, `pbc.yield` terminator                      | anything; used for PPRs and PPMs                   | any types; results not positional              | none; `partition-layers` uses a GF(2) basis for large layers |
| tket              | `PauliExpCommutingSetBox`, `PauliExpPairBox`, `TermSequenceBox` | Pauli exponentials                                 | a box in a circuit                             | the commuting-set constructor throws if a pair anticommutes  |
| tket2 Pauli graph | `Op::SetBoundary` markers in the operation list                 | rotations, measurements, resets, conditional boxes | —                                              | `GroupCommutingOpsPass` inserts them                         |
| Others            | none                                                            | —                                                  | —                                              | —                                                            |

The harness's restriction is deliberate (see
`.agent/plans/pbc-rotation-layers.md`): positional qubits keep QCO's linearity
and wire tracking intact, so the DD simulator and `qco::verifyLinearity` treat a
layer like one gate, and the body never needs dependence edges for classical
outcomes. tket's eager check is the opposite trade-off: no invalid box can
exist, but every construction pays the quadratic check.

### 1.6 How values and operations are created

Harness (textual IR and C++):

```mlir
%a1, %b1 = pbc.ppr XZ -pi_8 %a0, %b0 : !qco.qubit, !qco.qubit
%a2, %b2, %m = pbc.ppm -ZZ %a1, %b1 : !qco.qubit, !qco.qubit
```

```cpp
auto ppr = pbc::PPROp::create(rewriter, loc, qubits, letters,
                              pbc::Sign::Minus, /*angleExponent=*/3);
```

Catalyst (textual IR; C++ builders take `ArrayRef<StringRef>` and `int8_t`;
PennyLane frontends create the operations from `qp.PauliRot`, `qp.PPR_2/4/8`,
and `qp.pauli_measure(pauli_word="ZX", wires=[0, 1])`):

```mlir
%q:2 = pbc.ppr ["X", "Z"](-8) %a, %b : !quantum.bit, !quantum.bit
%r:2 = pbc.ppr.arbitrary ["X", "Z"](%theta) %q#0, %q#1 : !quantum.bit, !quantum.bit
%m, %s:2 = pbc.ppm ["Z", "Z"](-) %r#0, %r#1 : i1, !quantum.bit, !quantum.bit
%t = pbc.fabricate magic : !quantum.bit
```

Quake: `quake.exp_pauli` takes a run-time angle, optional controls and `adj`,
and a Pauli word as a literal or SSA value;
`%m = quake.mpp %q0, %q1 to "XZ" : (!quake.ref, !quake.ref) -> !quake.measure`.

QLX: the generic `qlx.apply #qlx.action<pauli_rotation>(...)` carries the qubits
and a trailing `f64` angle as operands, and `x_mask`, `z_mask`, `sign`,
`angle_pi_number`, and `angle_pi_denom` in its `parameters` dictionary. The op
verifier checks only the operand shape; `qlx-verify-pbc` checks the dictionary.
Programs are usually built through the `cudaq.logical` Python API.

Qiskit:

```python
from qiskit.circuit.library import PauliProductMeasurement, PauliProductRotationGate
from qiskit.quantum_info import Pauli

qc.append(PauliProductRotationGate(Pauli("XZ"), math.pi / 4), [0, 1])  # Z on qubit 0
qc.append(PauliProductMeasurement(Pauli("-ZZ")), [0, 1], [0])
```

tket and tket2:

```python
circ.add_pauliexpbox(PauliExpBox([Pauli.X, Pauli.Z], 0.25), [0, 1])
```

```rust
pg.add_op(Op::Rotation { data: RotationData::new(vec![Pauli::X, Pauli::Z], 0.25) });
```

PBCCompiler.jl and CompHybPBC:

```julia
circuit = [CircuitOp.ExpEighPiPauli(P"XZ", [1, 3]), CircuitOp.Measurement(P"ZZ", 1, [1, 3])]
```

CompHybPBC builds `Pauli_Operator(bin_vec)` objects internally; users supply
only an OpenQASM 2 file.

## 2 Supported operations

### 2.1 Operation inventory

✓ means a dedicated operation or data type exists; "—" means it does not.

| Capability                                     | Harness                                                                                    | Catalyst                   | Quake                 | QLX                                      | Qiskit                       | tket / tket2                              | PBCCompiler.jl         | CompHybPBC             |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------ | -------------------------- | --------------------- | ---------------------------------------- | ---------------------------- | ----------------------------------------- | ---------------------- | ---------------------- |
| Fixed-angle PPR                                | ✓ any `±π/2^k`                                                                             | ✓ `±π/{1,2,4,8}`           | —                     | ✓ numerator/denominator                  | — (float only)               | — (float or symbolic)                     | ✓ `π/2, π/4, π/8`      | —                      |
| Arbitrary-angle PPR                            | —                                                                                          | ✓ `pbc.ppr.arbitrary`      | ✓                     | ✓ (synthesized before PBC)               | ✓                            | ✓                                         | —                      | —                      |
| Symbolic angle                                 | —                                                                                          | run-time SSA value         | run-time value        | run-time value, kept by frame absorption | ✓ `ParameterExpression`      | ✓ `Expr` (tket2 graph: numeric only)      | —                      | —                      |
| PPM                                            | ✓                                                                                          | ✓                          | ✓                     | ✓                                        | ✓                            | tket2 graph ✓; tket only end-of-circuit Z | ✓                      | ✓ (on magic qubits)    |
| Classically conditioned PPR                    | —                                                                                          | ✓ `cond` operand           | via `cc` control flow | `cflow.if` (not in PBC form)             | control-flow ops             | ✓ `ConditionalBlock` / `ConditionalBox`   | ✓ `BitConditional`     | ✓ QASM `if`            |
| Multiplexed PPM                                | —                                                                                          | ✓ `pbc.select.ppm`         | —                     | —                                        | —                            | —                                         | —                      | —                      |
| Controlled or adjoint PPR                      | verifies in `qco.ctrl`/`qco.inv`; passes reject it                                         | adjoint flips the sign     | ✓ controls, `adj`     | —                                        | ✓ `control()`, `inverse()`   | —                                         | Pauli-controlled Pauli | —                      |
| Grouping construct                             | ✓ `pbc.layer`                                                                              | ✓ `pbc.layer`              | —                     | —                                        | —                            | ✓ boxes / `SetBoundary`                   | —                      | —                      |
| Magic-state preparation                        | —                                                                                          | ✓ `pbc.fabricate magic`    | —                     | ✓ resource request/consume               | —                            | —                                         | ✓ `PrepMagic`, gadgets | ✓ `q_magic` register   |
| Other state preparation                        | `qco.alloc` (`\|0⟩`)                                                                       | ✓ `pbc.prepare` six states | —                     | ✓ `qlx.prepare "state"`                  | reset                        | reset as Pauli-graph op                   | input stabilizer state | —                      |
| Mid-circuit measurement or reset in PBC passes | absorption: PPMs anywhere, `qco.reset` ends a qubit; merging and layering need normal form | PPMs anywhere              | —                     | normal form: measurements last           | Litinski: measure ✓, reset ✗ | GreedyPauliSimp, tket2 ✓; `PauliGraph` ✗  | ✓ (gadgets)            | ✓ (adaptive by design) |
| Global phase                                   | ✓ exact `qco.gphase`                                                                       | ✓ `quantum.gphase`         | —                     | —                                        | circuit phase                | circuit phase                             | —                      | —                      |
| Executable lowering                            | — (DD simulation of the unitary part)                                                      | ✓ LLVM runtime calls       | ✓ QIR                 | ✓ Stim, estimates                        | ✓ gate synthesis             | ✓ gate synthesis                          | ✓ stabilizer simulator | ✓ Qiskit simulator     |

### 2.2 Accepted input

| Project           | Entry point                                                                             | Accepted gates and operations                                                                                                                                                                                                                 |
| ----------------- | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Harness           | OpenQASM → QC → QCO → `qco-to-pbc`                                                      | `x`, `y`, `z`, `h`, `s`, `t`, CNOT (`qco.ctrl` with one control and `qco.x`), `qco.measure`, `qco.barrier` (removed). Anything else (`sdg`, `rx`, Toffoli, `qco.inv`, calls) fails before any change.                                         |
| Catalyst `to-ppr` | PennyLane under `qjit`                                                                  | H, S, T, X, Y, Z, I, CNOT, CY, CZ and adjoints; RX, RY, RZ, IsingXX/YY/ZZ, MultiRZ, PauliRot (multiples of `π/8` become `pbc.ppr`, others `pbc.ppr.arbitrary`); PPR operators; measure, `pauli_measure`. Controlled gates fail.               |
| QLX `qlx-to-pbc`  | `cudaq.logical`, or Quake → QLX                                                         | A synthesized Clifford+T program (`{H, S, T, CX}` after `qlx-synthesize-rotations`; T† also accepted). Static `cflow.repeat` loops stay folded.                                                                                               |
| Qiskit            | `generate_preset_pbc_pass_manager`, `ConvertToPauliRotations`, `LitinskiTransformation` | `ConvertToPauliRotations`: every one-, two-, and three-qubit standard gate and measure; keeps barriers, delays, resets; recurses into control flow. `LitinskiTransformation`: 16 Clifford gates, T, T†, RX, RY, RZ, P, U1, measure, PPR, PPM. |
| tket              | `PauliSimp`, `GreedyPauliSimp`, `PauliExponentials`; tket2 `PauliGraphResynthesis`      | Cliffords, Rx/Ry/Rz, PhasedX, T/T†, XX/YY/ZZ phases, phase gadgets, TK1, the Pauli-exponential boxes; `GreedyPauliSimp` also measure, reset, conditionals. tket2's T optimization needs Clifford+T.                                           |
| PBCCompiler.jl    | `parse_input` (OpenQASM 2)                                                              | `h`, `s`, `sdg`, `t`, `tdg`, `x`, `y`, `z`, `cx`, `ccx`, `measure`.                                                                                                                                                                           |
| CompHybPBC        | OpenQASM 2 file                                                                         | `h`, `s`, `cx`, `t`, `measure`, `barrier`; exactly one quantum and one classical register; at least one T gate and one measurement.                                                                                                           |

The harness accepts the narrowest gate set and depends on an external synthesis
step. Catalyst additionally offers `gridsynth` with `ppr_basis=True`, which
synthesizes single-qubit rotations directly into `π/8` PPRs, so no Clifford
gates need to be commuted afterwards.

PBCCompiler.jl's parser maps `ccx` to
`PauliConditional(P"ZZ", controls, P"X", [target])`, which applies X when the
controls have *odd parity*. That is a Clifford operation, not a Toffoli, so
results for circuits with `ccx` are wrong. Keep this in mind if you use it as a
reference.

### 2.3 What is verified where

| Project        | Operation verifier                                                                                                                                                        | Whole-program checks                                                                                                                                           |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Harness        | At least one letter, one letter per operand, `1 ≤ k ≤ 63`; layer: only `k ≥ 3` rotations, positional yield, one use per value, no capture                                 | `pbc::verifyNormalForm` (Litinski's normal form, including commuting measurements across register slots), `pbc::verifyLayers`, `qco::verifyLinearity`          |
| Catalyst       | `pbc.ppr`: non-empty, one letter per qubit (letters not checked); `pbc.ppm`: letters in `{I, X, Y, Z}`; `rotation_kind` range; `prepare` versus `fabricate` state classes | none; `pbc.layer` has no verifier                                                                                                                              |
| Quake          | `mpp`: literal length equals the static qubit count; run-time words unchecked                                                                                             | —                                                                                                                                                              |
| QLX            | `pauli_rotation`: at least one qubit and a trailing `f64`; parameters unchecked                                                                                           | `qlx-verify-pbc`: exact parameter set, exactly `±π/4` (even the `f64` constant), no rotation after a measurement, commuting measurements, all qubits discarded |
| Qiskit         | Constructors: at least one qubit, phase `±1`; PPM not all-I                                                                                                               | MIR `verify()`: no overlapping qids; Litinski raises on unsupported instructions before changing anything                                                      |
| tket           | `PauliExpCommutingSetBox`: non-empty, equal lengths, pairwise commuting                                                                                                   | `PauliGraph::sanity_check`; tket2 checks string length and gate arity at insertion                                                                             |
| PBCCompiler.jl | `validate_CircuitOp`: Pauli length equals the qubit-list length                                                                                                           | —                                                                                                                                                              |
| CompHybPBC     | Input-file rules above                                                                                                                                                    | —                                                                                                                                                              |

The harness and QLX follow the same split: operation verifiers check local
invariants, and a separate check certifies the program-level normal form (the
harness's check follows `qlx-verify-pbc`, but allows every non-Clifford level).
Neither normal form is an operation invariant, because it depends on the order
of the whole program.

## 3 Transformations

### 3.1 Clifford elimination

| Project        | Method                                                                                                                                                                                                                                                                                                                        | What the output keeps                                         |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| Harness        | `pbc-absorb-clifford-rotations` moves each Clifford PPR, last to first, past later PPMs and non-Clifford PPRs using Litinski's rules, and removes it where all its qubits end (`qco.sink`, `qco.reset`, deallocated register slot). Fails with a diagnostic when a QCO gate, call, region, or function result blocks it.      | outcome distribution, not the unitary                         |
| Catalyst       | Rewrite patterns: `commute-ppr` moves a Clifford PPR past the next `π/8` PPR; `merge-ppr-ppm` absorbs it into a following PPM; `RemoveDeadPPR` deletes any PPR whose forward slice holds only `quantum.insert`/`dealloc`. `max-pauli-size` skips rewrites that would make a product too wide.                                 | outcomes of PPMs; QNode terminal measurements are not updated |
| QLX            | `qlx-to-pbc` absorbs all Clifford actions into one signed symplectic frame, turns T/T† into signed `π/4` (Litinski `π/8`) rotations conjugated by the frame, and conjugates the terminal measurements. Loops stay folded when the frame is periodic. `qlx-absorb-clifford-frame` does the same but keeps arbitrary rotations. | outcomes; every qubit must be measured or discarded           |
| Qiskit         | `LitinskiTransformation` accumulates Clifford gates in a tableau and evolves each rotation and measurement through it. `fix_clifford=True` appends the final Clifford; `combine_paulis=True` merges equal axes.                                                                                                               | operator equivalence with `fix_clifford=True`                 |
| tket           | `PauliGraph` keeps the Clifford part as a tableau after all gadgets; tket2's `CanonicalFormPass` commutes Cliffords to the end and may leave several tableaux at obstructions.                                                                                                                                                | operator equivalence                                          |
| PBCCompiler.jl | Pairwise traversals over adjacent operations (`conjugate_noncliff`, `conjugate_measurement`), then gadgetization of each `π/8` rotation and removal of everything after the last measurement.                                                                                                                                 | outcomes                                                      |

The harness and Catalyst move one rotation at a time, which keeps every
intermediate IR valid and debuggable but needs one commutation step per pair.
QLX, Qiskit, and tket fold all Cliffords into a tableau in one sweep, which is
linear in the circuit and naturally supports keeping the Clifford (operator
equivalence) or dropping it.

### 3.2 Rotation merging (T count)

| Project        | Rule                                                                                                                                                                                                                        |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Harness        | `pbc-reduce-layers`: merges whole groups with equal axes that share a layer, sums mixed exponents exactly (`π/8 + π/16 → π/4 − π/16`), cancels opposite signs, absorbs the resulting Cliffords, repeats to a fixed point.   |
| Catalyst       | `reduce-t-depth`: merges only equal pairs of `π/8` rotations by halving the rotation kind; cancellation of opposite signs and arbitrary angles are TODOs.                                                                   |
| Qiskit         | `combine_paulis`: merges equal axes when every operation in between commutes; removes identities; Clifford sums go into the final Clifford. Worst case quadratic.                                                           |
| tket           | `PauliGraph` adds the angles of identical strings while inserting a gadget; tket2's `RotationMergingPass` does the same and folds Clifford sums into tableaux; `TOptimizationPass` runs TODD phase-polynomial optimization. |
| PBCCompiler.jl | Merges adjacent equal fixed-angle rotations only.                                                                                                                                                                           |

### 3.3 Layering (T depth)

The harness computes the fixed point of Litinski's greedy algorithm in one pass
(the layer of a rotation is the length of the longest anticommuting chain ending
at it), which gives the fewest layers for the given rotations, and reports
Litinski's naive partition next to it. Catalyst's `partition-layers` scans
greedily (optionally only disjoint qubits), and `reduce-t-depth` runs Litinski's
loop on flat IR without creating `pbc.layer`; a separate depth analysis reports
"any-commuting" and "qubit-disjoint" depths as resource estimates. tket2's
`GroupCommutingOpsPass` groups greedily and also groups measurements, resets,
and conditional boxes. QLX, Quake, Qiskit, and the research codes have no
layering.

### 3.4 Lowering and execution

Catalyst is the only Litinski-form project that lowers PBC to something
executable: `decompose-non-clifford-ppr` replaces each `π/8` rotation by a
magic-state gadget (three methods: Pauli-corrected, arXiv:2211.15465 Fig. 13a;
auto-corrected, Litinski Fig. 17b; Clifford-corrected), `decompose-clifford-ppr`
uses Y measurements or `|Y⟩` states, `ppr-to-mbqc` lowers to basis changes, a
CNOT ladder, and RZ or a measurement, and `convert-pbc-to-llvm` calls the
runtime functions `__catalyst__qis__PauliRot` and
`__catalyst__qis__PauliMeasure`. QLX lowers towards QEC code layers and Stim;
Qiskit and tket synthesize back into gates. The harness stops at analysis:
`pbc.ppr` and `pbc.layer` provide dense unitary matrices for the QCO DD
simulator, and a test-only state-vector oracle simulates `pbc.ppm` on up to five
qubits.

## 4 Other significant differences

1. **Semantic guarantee of the pipeline.** The harness's absorption keeps the
   joint outcome distribution and gives up the unitary; Qiskit and tket can keep
   both. A tableau operation, as in tket2 (`Op::Tableau`) or QLX
   (`#qlx.clifford_action`), would let the harness keep a blocked Clifford
   instead of failing, and check operator equivalence after absorption.
2. **Exact global phase.** The harness's conversion table gives each gate an
   exact phase (`T = e^{iπ/8}·Z_{π/8}`) and merges record `qco.gphase(π)`.
   Catalyst's `to-ppr` also emits `quantum.gphase`. The Bravyi–Smith–Smolin
   codes drop global phase.
3. **Classical control.** Catalyst puts the condition on the rotation (`cond`
   operand), can unroll it into `scf.if`, and, in reference form, collapses
   `scf.if` on `π/2` rotations back into conditions. tket and PBCCompiler.jl
   wrap operations in conditional blocks. The harness has neither; a rotation
   inside `qco.if` makes absorption fail.
4. **Magic states as resources.** Catalyst models them as allocation-like
   operations (`pbc.fabricate`), QLX as asynchronous resource events and linear
   `!qlx.logical_resource` values, the research codes as extra qubits. The
   harness counts them only implicitly (one per layer member).
5. **Failure behavior.** `pbc-reduce-layers` and `pbc-group-layers` work on a
   copy and change a function only if every step succeeds; absorption and
   `qlx-to-pbc` may leave the IR partially transformed; Catalyst's patterns
   silently leave what does not match; Qiskit raises before changing anything.
6. **Size limits.** QLX limits a product to 63 qubits. Catalyst's
   `max-pauli-size` caps the weight that commutation may create; the harness has
   no such knob, although absorption can produce wide products.
7. **Wire identity across registers.** The harness numbers wires through
   `qtensor` slots at constant indices, so two extractions of the same slot are
   recognized as one qubit, and rejects dynamic indices. Catalyst compares SSA
   values pairwise; QLX maps logical-qubit values to indices within a program.
8. **Scope and maturity.** Catalyst and Qiskit ship PBC to users (PennyLane
   transforms; a preset PBC pass manager, C API, and QPY support in Qiskit). QLX
   is a large preview stack around resource estimation. Qiskit's MIR is new and
   explicitly provisional (its `PauliString` is a "quick and dirty" vector).
   PBCCompiler.jl is at version 0.1.0 with many TODO docstrings; CompHybPBC is a
   paper artifact for Python 3.7 and Qiskit 0.26.

## 5 What this means for the harness

**Unique strengths worth keeping.** Exact multi-level angles and the exact group
merge, the optimal layering with the naive count next to it, the strict
verifiers with separate program-level checks, and wire tracking through register
slots. No other project combines these.

**Gaps, in the order I would close them:**

1. **Magic-state consumption and conditioned corrections.** This is the largest
   functional gap compared with Catalyst and the step towards Litinski's
   Sections 3–5 (lattice-surgery cost). Catalyst's three decomposition methods
   and its `prepare`/`fabricate` split are the closest model. Before choosing
   between a `cond` operand and `qco.if`, check how each interacts with the
   layering, which currently has no dependence edges for classical outcomes
   (decision 2 of `pbc-rotation-layers.md`).
2. **A weight limit for absorption**, as Catalyst's `max-pauli-size`, so that
   experiments can trade T count against product width.
3. **Arbitrary angles.** Either a separate operation, as Catalyst does, or an
   angle in units of π, as Qiskit's MIR does. This would let a synthesis pass
   such as Catalyst's `gridsynth` with `ppr_basis` produce PPRs directly and
   avoid the T-count inflation of Solovay–Kitaev in the current input path.
4. **A Clifford tableau operation**, so that absorption can keep the final
   Clifford (operator equivalence, as Qiskit's `fix_clifford`) and stop at an
   obstruction without failing, as tket2's canonical form does.
5. **Cross-validation with Qiskit.** Qiskit now has native PPR and PPM
   instructions and a Litinski pass, so exporting harness programs to Qiskit (or
   importing Qiskit's output) would give an independent check of absorption and
   merging. Mind the little-endian labels.

## Sources

| Project                                                           | Commit, date          | Files read                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ----------------------------------------------------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Harness (this repository)                                         | `de420ea05`           | [IR/PBCDialect.td](IR/PBCDialect.td), [IR/PBCOps.td](IR/PBCOps.td), [IR/PBCOps.cpp](IR/PBCOps.cpp), [Analysis/](Analysis/), [Conversion/QCOToPBC.td](Conversion/QCOToPBC.td), [Transforms/Passes.td](Transforms/Passes.td), [simple_setup.cpp](simple_setup.cpp), [synthesize_clifford_t.py](synthesize_clifford_t.py)                                                                                                                                                                           |
| [Catalyst](https://github.com/PennyLaneAI/catalyst)               | `cbfabe1`, 2026-12-03 | `mlir/include/PBC/IR/{PBCDialect,PBCAttrDefs,PBCOpInterfaces,PBCOps,PBCRefOps}.td`, `mlir/lib/PBC/IR/PBCOps.cpp`, `mlir/include/PBC/Transforms/Passes.td`, `mlir/include/PBC/Utils/PauliStringWrapper.h`, `mlir/lib/PBC/Transforms/{ToPPR,CommutePPR,MergePPRIntoPPM,TLayerReduction,DecomposeNonCliffordPPR,PPRToMBQC,ConversionPatterns}.cpp`, `frontend/catalyst/passes/builtin_passes.py`                                                                                                    |
| [CUDA-Q](https://github.com/NVIDIA/cuda-quantum)                  | `0a3f625`, 2026-12-03 | `cudaq/include/cudaq/Optimizer/Dialect/Quake/QuakeOps.td`; `preview/logical/ir/include/qlx/Dialect/QLX/IR/{QLXDialect,QLXTypes,QLXAttrs,QLXOps}.td`, `.../QLX/Transforms/Passes.td`, `preview/logical/ir/lib/Dialect/QLX/IR/QLXDialect.cpp`, `.../Transforms/QLXVerifyPBC.cpp`, `preview/logical/python/cudaq/logical/compiler/pbc.py`, `preview/logical/docs/source/use-cases/magic-states-and-protocols.md`                                                                                    |
| [Qiskit](https://github.com/Qiskit/qiskit)                        | `cf7486d`, 2026-12-03 | `qiskit/circuit/library/generalized_gates/pauli_product_rotation.py`, `qiskit/circuit/library/pauli_product_measurement.py`, `crates/circuit/src/operations.rs`, `qiskit/transpiler/passes/optimization/{litinski_transformation,convert_to_pauli_rotations}.py`, `crates/transpiler/src/passes/litinski_transformation.rs`, `qiskit/transpiler/preset_passmanagers/pbc/`, `crates/mir/src/{ops/pbc.rs,ops/mod.rs,qid/mod.rs}`, `crates/mir-passes/src/modularize_pbc.rs`, release notes 2.2–2.5 |
| [tket](https://github.com/CQCL/tket)                              | `5d79bfb`, 2026-12-03 | `tket/include/tket/PauliGraph/PauliGraph.hpp`, `tket/src/PauliGraph/PauliGraph.cpp`, `tket/include/tket/Circuit/PauliExpBoxes.hpp`, `tket/src/Circuit/PauliExpBoxes.cpp`, `tket/include/tket/Utils/PauliTensor.hpp`, `tket/include/tket/Transformations/GreedyPauliOptimisation.hpp`, `tket/src/Transformations/GreedyPauliConverters.cpp`                                                                                                                                                       |
| [tket2](https://github.com/CQCL/tket2)                            | `076a408`, 2026-12-03 | `pg-libs/tk-pg-core/src/{ops,graph}.rs`, `pg-libs/pg-passes/{tk-pg-canonical-form,tk-pg-optimize,tk-pg-t-optimize}/README.md`, `pg-libs/pg-passes/tk-pg-optimize/src/rotation_merging.rs`, `pg-libs/pg-converters/tk-pg-converter/src/converters.rs`, `tket/tket-rs/src/extension/pauli_exp.rs`, `tket/tket-rs/src/passes/pauli_graph_resynthesis.rs`                                                                                                                                            |
| [PBCCompiler.jl](https://github.com/QuantumSavory/PBCCompiler.jl) | `ed0efec`, 2026-09-26 | `src/{type,io,preprocess,pair_transformation,joint_measurement_check,logic}.jl`, `Project.toml`, `CHANGELOG.md`                                                                                                                                                                                                                                                                                                                                                                                  |
| [CompHybPBC](https://github.com/fcrperes/CompHybPBC)              | `8aa1957`, 2026-04-21 | `README.md`, `input_prep_t1.py`, `input_prep_t2.py`, `c_and_c.py`                                                                                                                                                                                                                                                                                                                                                                                                                                |
