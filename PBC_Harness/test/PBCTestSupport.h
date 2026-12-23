/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file PBCTestSupport.h
/// Declares the fixture, program builders, random programs, and checks that
/// several test files of the PBC harness share.
///
/// The random programs are deterministic for a seed: each generator draws its
/// numbers from the given `std::mt19937` in a fixed order, and some tests
/// assert exact counts for them.

#pragma once

#include "Analysis/Layering.h"
#include "IR/PBCDialect.h"
#include "OutcomeSimulator.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>

namespace mlir::pbc::test {

//===----------------------------------------------------------------------===//
// Fixture
//===----------------------------------------------------------------------===//

/// Registers and loads every dialect that the harness tests parse or build:
/// arith, cbit, func, mqt, pbc, qco, qtensor, and scf.
void loadHarnessDialects(MLIRContext& context);

/// A test with a context in which the dialects of `loadHarnessDialects` are
/// loaded.
class PBCHarnessTest : public testing::Test {
protected:
  void SetUp() override { loadHarnessDialects(context); }

  MLIRContext context;
};

//===----------------------------------------------------------------------===//
// Queries and checks
//===----------------------------------------------------------------------===//

/// Returns the function `@main` of @p moduleOp.
[[nodiscard]] func::FuncOp getMain(ModuleOp moduleOp);

/// Returns the number of rotations of `@main` with the angle exponent
/// @p exponent, as `pbc::summarizeLayers` counts them.
[[nodiscard]] size_t countRotations(ModuleOp moduleOp, uint64_t exponent);

/// Returns the number of π/8 rotations of `@main`.
[[nodiscard]] size_t countPi8Rotations(ModuleOp moduleOp);

/// Expects that @p moduleOp is valid, linear, and in PBC normal form.
void expectValidNormalForm(ModuleOp moduleOp);

/// Expects that @p moduleOp is in layered normal form and that each
/// `pbc.layer` of `@main` holds one fixed-point layer, in layer order.
void expectFixedPointLayers(ModuleOp moduleOp);

/// Expects that each `pbc.layer` of `@main` has members and that a member
/// acts on each of its wires, as `writeLayers` creates them.
void expectPrunedLayers(ModuleOp moduleOp);

/// Expects that @p layering is the explicit layering of @p func as a new
/// `computeRotationLayering` call returns it, up to the wire numbers.
///
/// This finds a stale layering, which a pass would otherwise use without an
/// error. Write an inlined layering with `writeLayers` first. The rotations,
/// their layers, and the layer operations must be equal. The products must
/// agree for every pair of rotations on equality of the axes and on
/// commutation, which do not depend on the numbers of the wires. A wire that
/// lost its last rotation keeps its number in @p layering, so `numWires` can be
/// larger.
void expectExplicitLayering(func::FuncOp func,
                            const RotationLayering& layering);

/// Groups `@main` into its fixed-point layers with `pbc-group-layers`.
void groupFixedPointLayers(ModuleOp moduleOp);

/// Wraps each run of contiguous, pairwise commuting non-Clifford rotations
/// of @p func in a `pbc.layer`.
void groupCommutingRuns(func::FuncOp func);

/// Passes the qubit of the allocation @p index of `@main` through each
/// `pbc.layer`, as a wire on which no member acts.
///
/// The layers must directly follow each other, and no rotation may act on the
/// qubit.
void addIdleWire(ModuleOp moduleOp, unsigned index);

/// Adds a `pbc.layer` without qubits and members to `@main` before its layer
/// @p position, or after the last layer if @p position is the number of layers.
///
/// The function stays in layered normal form.
void addEmptyLayer(ModuleOp moduleOp, size_t position);

/// Splits each `pbc.layer` of `@main` into one layer for each member, which
/// keeps layered normal form but is not the fixed point.
///
/// \returns True if a layer had more than one member.
bool splitIntoRotationLayers(ModuleOp moduleOp);

//===----------------------------------------------------------------------===//
// Test rotations and programs
//===----------------------------------------------------------------------===//

/// One rotation of a test program.
struct TestRotation {
  /// The letters, one for each qubit in `qubits`.
  SmallVector<Pauli> letters;
  Sign sign = Sign::Plus;
  uint64_t exponent = 3;
  /// The name of the location, or empty for an unknown location.
  std::string name;
  /// The qubits on which the rotation acts. Empty means all qubits in order.
  SmallVector<unsigned> qubits;
};

/// A measured test program.
struct TestProgram {
  /// The letter of the final measurement of each qubit.
  SmallVector<Pauli> measured;
  SmallVector<TestRotation> rotations;
};

/// Returns a rotation on all qubits with the letters @p letters, such as
/// "XY".
[[nodiscard]] TestRotation makeTestRotation(StringRef letters,
                                            Sign sign = Sign::Plus,
                                            uint64_t exponent = 3,
                                            StringRef name = "");

/// Returns the letters of @p text, such as "XZ".
[[nodiscard]] SmallVector<Pauli> makeTestLetters(StringRef text);

/// Returns a copy of @p rotation with the opposite sign.
[[nodiscard]] TestRotation invertTestRotation(TestRotation rotation);

/// Returns `Sign::Minus` if @p negative is true, else `Sign::Plus`.
[[nodiscard]] Sign makeTestSign(bool negative);

/// Appends @p rotations at the insertion point of @p builder and updates
/// @p qubits, the current value of each qubit.
void appendTestRotations(OpBuilder& builder, ArrayRef<TestRotation> rotations,
                         SmallVector<Value>& qubits);

/// Returns `@main` with @p numQubits qubit arguments that applies
/// @p rotations and returns the qubits.
[[nodiscard]] OwningOpRef<ModuleOp>
buildUnitaryProgram(MLIRContext* context, unsigned numQubits,
                    ArrayRef<TestRotation> rotations);

/// Returns `@main` that applies @p rotations to fresh qubits, one for each
/// letter of @p measured, measures qubit `q` in the letter `measured[q]`, and
/// returns the outcomes. Each qubit ends at `qco.sink`.
[[nodiscard]] OwningOpRef<ModuleOp>
buildMeasuredProgram(MLIRContext* context, ArrayRef<Pauli> measured,
                     ArrayRef<TestRotation> rotations);

/// Returns true if two test rotations with explicit qubits anticommute.
///
/// This counts the shared qubits on which both letters are not I and differ,
/// independently of `PauliString`.
[[nodiscard]] bool anticommuteTestRotations(const TestRotation& a,
                                            const TestRotation& b);

//===----------------------------------------------------------------------===//
// Random programs
//===----------------------------------------------------------------------===//

/// Returns a random order of @p rotations, as indices, that keeps every
/// anticommuting pair in its order. The rotations need explicit qubits.
[[nodiscard]] SmallVector<size_t>
randomValidOrder(ArrayRef<TestRotation> rotations, std::mt19937& rng);

/// Returns a random program on three qubits with Pauli and Clifford rotations.
///
/// The program applies ten random operations, each a measurement with
/// probability 1/4 and otherwise a rotation with `k ∈ {1, 2, 3}`, then
/// measures a random product on all three qubits. Each operation acts on a
/// random nonempty subset of the qubits in random order, with random letters
/// from I, X, Y, and Z and a random sign. `@main` returns every outcome.
[[nodiscard]] OwningOpRef<ModuleOp>
buildRandomCliffordProgram(MLIRContext* context, std::mt19937& rng);

/// Returns a random program on three or four qubits with twelve non-Clifford
/// rotations.
///
/// Each rotation acts on a random nonempty subset of the qubits in random
/// order, with random letters from I, X, Y, and Z, a random sign, and
/// `k ∈ {3, 4}`. A third of the rotations repeat an earlier product, so that
/// some layers contain merge groups. Each qubit gets a random measured letter.
[[nodiscard]] TestProgram makeRandomLayerProgram(std::mt19937& rng);

/// The number of qubits of the random MCR windows.
inline constexpr unsigned MCR_NUM_QUBITS = 3;

/// A Pauli product on the qubits of the random MCR windows, without sign.
using MCRProduct = std::array<Pauli, MCR_NUM_QUBITS>;

/// Four products that satisfy the multi-product commutation relation up to a
/// sign.
struct MCRRandomRelation {
  MCRProduct a;
  MCRProduct b;
  MCRProduct c;
  /// The unsigned product with the axis of `abc`.
  MCRProduct d;
  /// True if `abc = −d`.
  bool negativeProduct;
};

/// Returns a random product other than the identity.
[[nodiscard]] MCRProduct makeRandomMCRProduct(std::mt19937& rng);

/// Returns random commuting products `a` and `b` with different axes, a
/// random `c` that anticommutes with both, and `d = ±abc`.
///
/// The letter algebra of the relation is independent of `PauliString`.
[[nodiscard]] MCRRandomRelation makeRandomMCRRelation(std::mt19937& rng);

/// Returns a rotation with the axis @p product on its support and random
/// other qubits, in random order, with the letter I on the other qubits.
[[nodiscard]] TestRotation makeRandomMCRRotation(const MCRProduct& product,
                                                 Sign sign, uint64_t exponent,
                                                 std::mt19937& rng);

/// Returns a random measured program on three or four qubits: three to six
/// random filler rotations and one or two inserted MCR identities, a third of
/// them with a flipped sign. In half of the programs, a random exchange of
/// commuting rotations hides the identities among the filler rotations, as the
/// exchange step of Algorithm 4 of "Quantum circuit unoptimization" does.
[[nodiscard]] TestProgram makeRandomMCRProgram(uint32_t seed);

/// The number of random programs of each random MCR test.
inline constexpr uint32_t NUM_MCR_RANDOM_PROGRAMS = 30;

//===----------------------------------------------------------------------===//
// MCR programs and checks
//===----------------------------------------------------------------------===//

/// The rotations of Fig. 6 of arXiv:2509.20052 on two qubits, all `+π/8`:
/// `XX, YY, XY, YX, XX, YY, XY, YX`. Its four layers have no two rotations
/// with one axis.
[[nodiscard]] SmallVector<TestRotation> makeMCRFig6Rotations();

/// The rotations `P, A, B, C, D, −A, −B, −C, −D` on three qubits with
/// `A = ZZI`, `B = IZZ`, `C = IXI`, and `D = −ZXZ`, so `D = −ABC`.
///
/// `P = XIX` anticommutes with `A` and `B`, and the axis of `ABP`, `YIY`, is
/// not in a layer after them, so no window with `P` matches. The other
/// rotations are an MCR identity: `A, B, C, D` equals `C, D, A, B`.
[[nodiscard]] SmallVector<TestRotation> makeMCRIdentityAfterRotation();

/// A program on three qubits that only a padded step can lower, all `+π/8`:
/// `YYY, IXX, IIX, XII, IIY, IXY, YII, IXX`, with the letter of qubit 0
/// first.
///
/// The fixed-point layers are `{YYY, IXX} {IIX, XII} {IIY, IXY, YII} {IXX}`.
/// No StandardMCR window satisfies the relation, and the middle layers have
/// more than two rotations, so EndpointMCR does not apply either. The two
/// `IXX` cannot merge, because `IIY` and `IXY` anticommute with them. The
/// padded window `S = IIX`, `P, Q = IIY, IXY` pads with `±IXX`: the
/// compensation merges with the first `IXX`, and the pad with the last one.
[[nodiscard]] SmallVector<TestRotation> makeMCRPaddingRotations();

/// An input that the MCR passes reject before any change.
struct MCRRejectionCase {
  const char* name;
  /// The source, which marks the operation of the expected error with
  /// `loc("offending")`.
  const char* source;
};

/// Returns inputs that fail a check of the MCR passes before any change: a
/// Clifford rotation (not in normal form), an operation between two layers
/// (not in layered normal form), and a register round trip between two
/// rotations (`checkReorderable`).
[[nodiscard]] SmallVector<MCRRejectionCase> makeMCRRejectionCases();

/// Expects a valid result of an MCR pass in layered normal form with the
/// fixed-point layers, the outcome distribution @p expected, and at most
/// @p pi8Before π/8 rotations.
void expectMCRResult(ModuleOp moduleOp, const Distribution& expected,
                     size_t pi8Before);

/// Runs @p pass with the textual options @p options and checks the result
/// with `expectMCRResult`.
void runMCRPass(ModuleOp moduleOp, std::unique_ptr<Pass> pass,
                StringRef options);

/// Runs @p pass with the textual options @p options on @p moduleOp and
/// expects failure with an error at `loc("offending")`.
void expectMCRPassError(ModuleOp moduleOp, std::unique_ptr<Pass> pass,
                        StringRef options);

/// Expects that a pass that @p createPass returns fails on `@main` of
/// @p moduleOp, because an absorption is blocked, as `expectMCRPassError`
/// describes, and checks what it leaves.
///
/// The failed function must be valid, linear, and flat, apply the unitary on
/// @p numQubits qubits that it had before, and contain a Clifford rotation. The
/// function adds a second, valid function to a copy of @p moduleOp, which must
/// get the result of the pass without a failure.
void expectMCRAbsorptionFailure(
    ModuleOp moduleOp, unsigned numQubits,
    function_ref<std::unique_ptr<Pass>()> createPass, StringRef options);

} // namespace mlir::pbc::test
