/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "Analysis/Layering.h"
#include "Analysis/NormalForm.h"
#include "Conversion/QCOToPBC.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "OutcomeSimulator.h"
#include "Support/IRVerification.h"
#include "Transforms/CliffordAbsorption.h"
#include "Transforms/Passes.h"
#include "Transforms/RotationMotion.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <utility>

using namespace mlir;
using pbc::Pauli;
using pbc::PPMOp;
using pbc::PPROp;
using pbc::Sign;
using pbc::test::Distribution;
using pbc::test::expectSameDistribution;
using pbc::test::simulateOutcomes;

//===----------------------------------------------------------------------===//
// Measurement-statistics oracle
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Fixture
//===----------------------------------------------------------------------===//

namespace {

struct OperationCounts {
  size_t cliffordRotations = 0;
  size_t nonCliffordRotations = 0;
  size_t measurements = 0;
  size_t layers = 0;
};

} // namespace

static OperationCounts countOperations(ModuleOp moduleOp) {
  OperationCounts counts;
  moduleOp.walk([&](Operation* op) {
    if (auto rotation = dyn_cast<PPROp>(op)) {
      ++(rotation.isClifford() ? counts.cliffordRotations
                               : counts.nonCliffordRotations);
    } else if (isa<PPMOp>(op)) {
      ++counts.measurements;
    } else if (isa<pbc::LayerOp>(op)) {
      ++counts.layers;
    }
  });
  return counts;
}

static LogicalResult runAbsorption(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(pbc::createAbsorbCliffordRotations());
  return pm.run(moduleOp);
}

namespace {

class CliffordAbsorptionTest : public testing::Test {
protected:
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<arith::ArithDialect, func::FuncDialect, pbc::PBCDialect,
                    qco::QCODialect, qtensor::QTensorDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  /// Parses and verifies @p source and checks QCO linearity.
  OwningOpRef<ModuleOp> parseValid(StringRef source) {
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    EXPECT_TRUE(moduleOp);
    if (moduleOp) {
      EXPECT_TRUE(succeeded(verify(*moduleOp)));
      EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    }
    return moduleOp;
  }

  /// Absorbs the Clifford rotations of @p moduleOp and checks the result.
  ///
  /// The result must verify, contain no Pauli or Clifford rotation, keep
  /// every other rotation, every measurement, and every layer, pass
  /// `pbc::verifyLayers`, and have the outcome distribution of the input.
  ///
  /// \param absorb Absorbs the rotations; by default the pass.
  /// \returns The distribution of the result.
  static std::optional<Distribution>
  expectAbsorbed(ModuleOp moduleOp,
                 function_ref<LogicalResult(ModuleOp)> absorb = runAbsorption) {
    auto expected = simulateOutcomes(moduleOp);
    const auto before = countOperations(moduleOp);
    EXPECT_TRUE(succeeded(absorb(moduleOp)));
    EXPECT_TRUE(succeeded(verify(moduleOp)));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
    const auto after = countOperations(moduleOp);
    EXPECT_EQ(after.cliffordRotations, 0U);
    EXPECT_EQ(after.nonCliffordRotations, before.nonCliffordRotations);
    EXPECT_EQ(after.measurements, before.measurements);
    EXPECT_EQ(after.layers, before.layers);
    EXPECT_TRUE(succeeded(pbc::verifyLayers(moduleOp)));
    auto actual = simulateOutcomes(moduleOp);
    EXPECT_TRUE(expected && actual);
    if (expected && actual) {
      expectSameDistribution(*expected, *actual);
    }
    return actual;
  }

  MLIRContext context;
};

//===----------------------------------------------------------------------===//
// Programs from QCO
//===----------------------------------------------------------------------===//

// The harness pipeline from a Bell pair with T and H on the target to PBC
// normal form.
TEST_F(CliffordAbsorptionTest, ConvertedBellCircuitReachesNormalForm) {
  auto moduleOp = parseValid(R"mlir(
    func.func @main() -> (i1, i1) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
      %r1, %q0 = qtensor.extract %r[%c0] : tensor<2x!qco.qubit>
      %r2, %q1 = qtensor.extract %r1[%c1] : tensor<2x!qco.qubit>
      %q0a = qco.h %q0 : !qco.qubit
      %q0b, %q1a = qco.ctrl(%q0a) targets(%t = %q1) {
        %x = qco.x %t : !qco.qubit
        qco.yield %x : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      %q1b = qco.t %q1a : !qco.qubit
      %q1c = qco.h %q1b : !qco.qubit
      %q0c, %m0 = qco.measure %q0b : !qco.qubit
      %q1d, %m1 = qco.measure %q1c : !qco.qubit
      %r3 = qtensor.insert %q0c into %r2[%c0] : tensor<2x!qco.qubit>
      %r4 = qtensor.insert %q1d into %r3[%c1] : tensor<2x!qco.qubit>
      qtensor.dealloc %r4 : tensor<2x!qco.qubit>
      return %m0, %m1 : i1, i1
    })mlir");
  ASSERT_TRUE(moduleOp);
  PassManager pm(&context);
  pm.addPass(pbc::createQCOToPBC());
  pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
  ASSERT_TRUE(succeeded(pm.run(*moduleOp)));

  auto distribution = expectAbsorbed(*moduleOp);
  EXPECT_TRUE(succeeded(pbc::verifyNormalForm(*moduleOp)));
  ASSERT_TRUE(distribution);
  for (const auto& [key, probability] : *distribution) {
    EXPECT_LT(probability, 1.0 - 1e-6) << "outcome " << key;
  }
}

//===----------------------------------------------------------------------===//
// PBC programs
//===----------------------------------------------------------------------===//

struct AbsorptionCase {
  const char* name;
  const char* source;
};

class CliffordAbsorptionAcceptedTest
    : public CliffordAbsorptionTest,
      public testing::WithParamInterface<AbsorptionCase> {};

TEST_P(CliffordAbsorptionAcceptedTest, KeepsOutcomeDistribution) {
  auto moduleOp = parseValid(GetParam().source);
  ASSERT_TRUE(moduleOp);
  expectAbsorbed(*moduleOp);
}

// The π/8 rotations at the start make the outcome probabilities depend on the
// signs that the pass computes.
INSTANTIATE_TEST_SUITE_P(
    PBC, CliffordAbsorptionAcceptedTest,
    testing::Values(
        // XX passes M_Z(a), which becomes M_YX(a, b), and Z(b), which becomes
        // (YX)(b, a). The sink of a moves after the rotation. M_X(b) does not
        // change, and the rotation ends with both qubits.
        AbsorptionCase{"QubitEndsWhileOtherContinues", R"mlir(
          func.func @main() -> (i1, i1) {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a0 = pbc.ppr Y pi_8 %a : !qco.qubit
            %a1, %b1 = pbc.ppr XX pi_4 %a0, %b : !qco.qubit, !qco.qubit
            %a2, %m0 = pbc.ppm Z %a1 : !qco.qubit
            qco.sink %a2 : !qco.qubit
            %b2 = pbc.ppr Z pi_8 %b1 : !qco.qubit
            %b3, %m1 = pbc.ppm X %b2 : !qco.qubit
            qco.sink %b3 : !qco.qubit
            return %m0, %m1 : i1, i1
          })mlir"},
        // Pauli rotations before and after a ZZ rotation. The Y measurement
        // detects a wrong sign.
        AbsorptionCase{"PauliRotationsAroundRotation", R"mlir(
          func.func @main() -> (i1, i1) {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a1 = pbc.ppr X pi_2 %a : !qco.qubit
            %b1 = pbc.ppr X pi_4 %b : !qco.qubit
            %a2 = pbc.ppr Z -pi_2 %a1 : !qco.qubit
            %a3, %b2 = pbc.ppr ZZ pi_8 %a2, %b1 : !qco.qubit, !qco.qubit
            %b3 = pbc.ppr X -pi_2 %b2 : !qco.qubit
            %b4, %m0 = pbc.ppm Y %b3 : !qco.qubit
            %a4 = pbc.ppr Y pi_2 %a3 : !qco.qubit
            %a5, %m1 = pbc.ppm Z %a4 : !qco.qubit
            qco.sink %a5 : !qco.qubit
            qco.sink %b4 : !qco.qubit
            return %m0, %m1 : i1, i1
          })mlir"},
        // The reset of a moves after the XZ rotation while it passes the
        // operations on b, and then ends the qubit a. The result is not in
        // normal form.
        AbsorptionCase{"ResetQubitIsReused", R"mlir(
          func.func @main() -> (i1, i1, i1) {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a0 = pbc.ppr Y pi_8 %a : !qco.qubit
            %a1, %b1 = pbc.ppr XZ pi_4 %a0, %b : !qco.qubit, !qco.qubit
            %a2, %m0 = pbc.ppm Z %a1 : !qco.qubit
            %a3 = qco.reset %a2 : !qco.qubit
            %b2 = pbc.ppr Y pi_8 %b1 : !qco.qubit
            %b3, %m1 = pbc.ppm X %b2 : !qco.qubit
            qco.sink %b3 : !qco.qubit
            %a4 = pbc.ppr X pi_4 %a3 : !qco.qubit
            %a5 = pbc.ppr Z -pi_8 %a4 : !qco.qubit
            %a6, %m2 = pbc.ppm X %a5 : !qco.qubit
            qco.sink %a6 : !qco.qubit
            return %m0, %m1, %m2 : i1, i1, i1
          })mlir"},
        // Each rotation of the chain waits until the rotation after it has
        // moved away.
        AbsorptionCase{"ChainedRotations", R"mlir(
          func.func @main() -> (i1, i1) {
            %a = qco.alloc : !qco.qubit
            %a1 = pbc.ppr X pi_8 %a : !qco.qubit
            %a2 = pbc.ppr Z pi_4 %a1 : !qco.qubit
            %a3 = pbc.ppr X pi_4 %a2 : !qco.qubit
            %a4 = pbc.ppr Z pi_4 %a3 : !qco.qubit
            %a5 = pbc.ppr Y pi_2 %a4 : !qco.qubit
            %a6 = pbc.ppr Z pi_8 %a5 : !qco.qubit
            %a7, %m0 = pbc.ppm X %a6 : !qco.qubit
            %a8 = pbc.ppr X -pi_4 %a7 : !qco.qubit
            %a9 = pbc.ppr Y pi_8 %a8 : !qco.qubit
            %a10, %m1 = pbc.ppm Z %a9 : !qco.qubit
            qco.sink %a10 : !qco.qubit
            return %m0, %m1 : i1, i1
          })mlir"},
        // XX turns XZ into I⊗Y, which keeps the qubit a with the letter I.
        // The measurement ZI has the letter I on the rotation qubit b.
        AbsorptionCase{"IdentityLetters", R"mlir(
          func.func @main() -> (i1, i1) {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a0 = pbc.ppr Y pi_8 %a : !qco.qubit
            %b0 = pbc.ppr Y -pi_8 %b : !qco.qubit
            %a1, %b1 = pbc.ppr XX pi_4 %a0, %b0 : !qco.qubit, !qco.qubit
            %a2, %b2 = pbc.ppr XZ pi_8 %a1, %b1 : !qco.qubit, !qco.qubit
            %a3, %b3, %m0 = pbc.ppm ZI %a2, %b2 : !qco.qubit, !qco.qubit
            %b4, %m1 = pbc.ppm Y %b3 : !qco.qubit
            qco.sink %a3 : !qco.qubit
            qco.sink %b4 : !qco.qubit
            return %m0, %m1 : i1, i1
          })mlir"},
        // The rotation acts as the identity on slot 1, which the program
        // inserts, extracts again, and measures. Only the X on slot 0 moves.
        AbsorptionCase{"IdentityLetterOnReextractedSlot", R"mlir(
          func.func @main() -> (i1, i1) {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %c2 = arith.constant 2 : index
            %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
            %r1, %q0 = qtensor.extract %r[%c0] : tensor<2x!qco.qubit>
            %r2, %q1 = qtensor.extract %r1[%c1] : tensor<2x!qco.qubit>
            %q0a = pbc.ppr Y pi_8 %q0 : !qco.qubit
            %q1a = pbc.ppr X pi_8 %q1 : !qco.qubit
            %q0b, %q1b = pbc.ppr XI pi_4 %q0a, %q1a : !qco.qubit, !qco.qubit
            %r3 = qtensor.insert %q1b into %r2[%c1] : tensor<2x!qco.qubit>
            %q0c, %m0 = pbc.ppm Z %q0b : !qco.qubit
            %r4, %q1c = qtensor.extract %r3[%c1] : tensor<2x!qco.qubit>
            %q1d, %m1 = pbc.ppm Y %q1c : !qco.qubit
            %r5 = qtensor.insert %q0c into %r4[%c0] : tensor<2x!qco.qubit>
            %r6 = qtensor.insert %q1d into %r5[%c1] : tensor<2x!qco.qubit>
            qtensor.dealloc %r6 : tensor<2x!qco.qubit>
            return %m0, %m1 : i1, i1
          })mlir"},
        // Z enters the layer, turns the member X into a Y rotation, and
        // leaves it.
        AbsorptionCase{"Layer", R"mlir(
          func.func @main() -> i1 {
            %q = qco.alloc : !qco.qubit
            %q1 = pbc.ppr Z pi_4 %q : !qco.qubit
            %q2 = pbc.layer (%a = %q1) {
              %a1 = pbc.ppr X pi_8 %a : !qco.qubit
              pbc.yield %a1 : !qco.qubit
            } : {!qco.qubit} -> {!qco.qubit}
            %q3, %m = pbc.ppm Z %q2 : !qco.qubit
            qco.sink %q3 : !qco.qubit
            return %m : i1
          })mlir"},
        // XZ anticommutes with the member Z on a, which then also acts on b,
        // so the layer keeps the wire b that it gains when XZ enters. The
        // member on c does not share a qubit with XZ.
        AbsorptionCase{"LayerGainsWire", R"mlir(
          func.func @main() -> (i1, i1) {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %c = qco.alloc : !qco.qubit
            %a0 = pbc.ppr Y pi_8 %a : !qco.qubit
            %b0 = pbc.ppr X pi_8 %b : !qco.qubit
            %a1, %b1 = pbc.ppr XZ pi_4 %a0, %b0 : !qco.qubit, !qco.qubit
            %a2, %c1 = pbc.layer (%x = %a1, %z = %c) {
              %x1 = pbc.ppr Z pi_8 %x : !qco.qubit
              %z1 = pbc.ppr X -pi_8 %z : !qco.qubit
              pbc.yield %x1, %z1 : !qco.qubit, !qco.qubit
            } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
            %a3, %b3, %m0 = pbc.ppm XY %a2, %b1 : !qco.qubit, !qco.qubit
            %c2, %m1 = pbc.ppm Z %c1 : !qco.qubit
            qco.sink %a3 : !qco.qubit
            qco.sink %b3 : !qco.qubit
            qco.sink %c2 : !qco.qubit
            return %m0, %m1 : i1, i1
          })mlir"},
        // The sink of b depends on XX and moves after each layer that XX
        // enters. XX commutes with the member of the first layer, which
        // loses the wire b again, and anticommutes with the member of the
        // second, which keeps it.
        AbsorptionCase{"DependentMovesAfterLayers", R"mlir(
          func.func @main() -> i1 {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a0 = pbc.ppr Y pi_8 %a : !qco.qubit
            %a1, %b1 = pbc.ppr XX pi_4 %a0, %b : !qco.qubit, !qco.qubit
            qco.sink %b1 : !qco.qubit
            %a2 = pbc.layer (%x = %a1) {
              %x1 = pbc.ppr X pi_8 %x : !qco.qubit
              pbc.yield %x1 : !qco.qubit
            } : {!qco.qubit} -> {!qco.qubit}
            %a3 = pbc.layer (%x = %a2) {
              %x1 = pbc.ppr Z pi_8 %x : !qco.qubit
              pbc.yield %x1 : !qco.qubit
            } : {!qco.qubit} -> {!qco.qubit}
            %a4, %m = pbc.ppm X %a3 : !qco.qubit
            qco.sink %a4 : !qco.qubit
            return %m : i1
          })mlir"}),
    [](const testing::TestParamInfo<AbsorptionCase>& info) {
      return std::string(info.param.name);
    });

// A Clifford member that commutes with the later members of its layer, such
// as the Clifford rotation of a merge, leaves the layer and is absorbed. The
// flat program with the same rotations is the reference.
TEST_F(CliffordAbsorptionTest, CliffordMemberMatchesFlatProgram) {
  auto layered = parseValid(R"mlir(
    func.func @main() -> (i1, i1) {
      %a = qco.alloc : !qco.qubit
      %b = qco.alloc : !qco.qubit
      %a0 = pbc.ppr Y pi_8 %a : !qco.qubit
      %a1, %b1 = pbc.layer (%x = %a0, %y = %b) {
        %x1 = pbc.ppr Z pi_8 %x : !qco.qubit
        %x2 = pbc.ppr Z pi_4 %x1 : !qco.qubit
        %y1 = pbc.ppr X pi_8 %y : !qco.qubit
        %x3, %y2 = pbc.ppr ZX -pi_8 %x2, %y1 : !qco.qubit, !qco.qubit
        pbc.yield %x3, %y2 : !qco.qubit, !qco.qubit
      } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
      %a2, %m0 = pbc.ppm X %a1 : !qco.qubit
      %b2, %m1 = pbc.ppm Y %b1 : !qco.qubit
      qco.sink %a2 : !qco.qubit
      qco.sink %b2 : !qco.qubit
      return %m0, %m1 : i1, i1
    })mlir");
  auto flat = parseValid(R"mlir(
    func.func @main() -> (i1, i1) {
      %a = qco.alloc : !qco.qubit
      %b = qco.alloc : !qco.qubit
      %a0 = pbc.ppr Y pi_8 %a : !qco.qubit
      %a1 = pbc.ppr Z pi_8 %a0 : !qco.qubit
      %a2 = pbc.ppr Z pi_4 %a1 : !qco.qubit
      %b1 = pbc.ppr X pi_8 %b : !qco.qubit
      %a3, %b2 = pbc.ppr ZX -pi_8 %a2, %b1 : !qco.qubit, !qco.qubit
      %a4, %m0 = pbc.ppm X %a3 : !qco.qubit
      %b3, %m1 = pbc.ppm Y %b2 : !qco.qubit
      qco.sink %a4 : !qco.qubit
      qco.sink %b3 : !qco.qubit
      return %m0, %m1 : i1, i1
    })mlir");
  ASSERT_TRUE(layered && flat);
  // The qubit of the Clifford member reaches its end through pbc.yield.
  PPROp member;
  layered->walk([&](PPROp rotation) {
    if (rotation.isClifford()) {
      member = rotation;
    }
  });
  ASSERT_TRUE(member);
  EXPECT_TRUE(pbc::reachesQubitEnd(member.getQubitsOut()[0]));
  auto expected = simulateOutcomes(*flat);
  auto actual = expectAbsorbed(*layered);
  ASSERT_TRUE(expected && actual);
  expectSameDistribution(*expected, *actual);
}

//===----------------------------------------------------------------------===//
// Random programs
//===----------------------------------------------------------------------===//

} // namespace

/// Returns a random program on three qubits.
///
/// The program applies ten random operations, each a measurement with
/// probability 1/4 and otherwise a rotation with `k ∈ {1, 2, 3}`, then
/// measures a random product on all three qubits. Each operation acts on a
/// random nonempty subset of the qubits in random order, with random letters
/// from I, X, Y, and Z and a random sign. `@main` returns every outcome.
static OwningOpRef<ModuleOp> buildRandomProgram(MLIRContext* context,
                                                std::mt19937& rng) {
  static constexpr size_t NUM_QUBITS = 3;
  static constexpr size_t NUM_OPERATIONS = 10;
  static constexpr std::array LETTERS = {
      Pauli::I,
      Pauli::X,
      Pauli::Y,
      Pauli::Z,
  };
  // `std::uniform_int_distribution` differs between standard libraries.
  auto random = [&](size_t n) { return static_cast<size_t>(rng() % n); };

  OpBuilder builder(context);
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> moduleOp = ModuleOp::create(loc);
  builder.setInsertionPointToEnd(moduleOp->getBody());
  auto main = func::FuncOp::create(builder, loc, "main",
                                   builder.getFunctionType({}, {}));
  builder.setInsertionPointToStart(main.addEntryBlock());

  SmallVector<Value> qubits;
  for (size_t i = 0; i < NUM_QUBITS; ++i) {
    qubits.push_back(qco::AllocOp::create(builder, loc).getResult());
  }
  SmallVector<Value> outcomes;
  for (size_t step = 0; step <= NUM_OPERATIONS; ++step) {
    const bool last = step == NUM_OPERATIONS;
    // A Fisher–Yates shuffle orders the qubits.
    std::array<size_t, NUM_QUBITS> order = {0, 1, 2};
    for (size_t i = NUM_QUBITS - 1; i > 0; --i) {
      std::swap(order.at(i), order.at(random(i + 1)));
    }
    const size_t size = last ? NUM_QUBITS : 1 + random(NUM_QUBITS);
    SmallVector<Value> operands;
    SmallVector<Pauli> letters;
    for (size_t i = 0; i < size; ++i) {
      operands.push_back(qubits[order.at(i)]);
      letters.push_back(LETTERS.at(random(LETTERS.size())));
    }
    const Sign sign = random(2) == 0 ? Sign::Plus : Sign::Minus;
    SmallVector<Value> results;
    if (last || random(4) == 0) {
      auto measurement = PPMOp::create(builder, loc, operands, letters, sign);
      outcomes.push_back(measurement.getResult());
      llvm::append_range(results, measurement.getQubitsOut());
    } else {
      auto rotation =
          PPROp::create(builder, loc, operands, letters, sign, 1 + random(3));
      llvm::append_range(results, rotation.getQubitsOut());
    }
    for (size_t i = 0; i < size; ++i) {
      qubits[order.at(i)] = results[i];
    }
  }
  for (Value qubit : qubits) {
    qco::SinkOp::create(builder, loc, qubit);
  }
  func::ReturnOp::create(builder, loc, outcomes);
  main.setFunctionType(
      builder.getFunctionType({}, ValueRange(outcomes).getTypes()));
  return moduleOp;
}

/// Wraps each run of contiguous, pairwise commuting non-Clifford rotations
/// of @p func in a `pbc.layer`.
static void groupCommutingRuns(func::FuncOp func) {
  auto layering = pbc::computeRotationLayering(func);
  ASSERT_TRUE(succeeded(layering));
  SmallVector<PPROp>& rotations = layering->rotations;
  SmallVector<SmallVector<size_t>> runs;
  for (size_t i = 0; i < rotations.size(); ++i) {
    if (rotations[i].isClifford()) {
      continue;
    }
    const bool extends =
        !runs.empty() &&
        rotations[runs.back().back()]->getNextNode() ==
            rotations[i].getOperation() &&
        llvm::none_of(runs.back(), [&](size_t j) {
          return layering->products[i].anticommutes(layering->products[j]);
        });
    if (!extends) {
      runs.emplace_back();
    }
    runs.back().push_back(i);
  }
  IRRewriter rewriter(func.getContext());
  for (const auto& run : runs) {
    SmallVector<PPROp> members =
        llvm::map_to_vector(run, [&](size_t i) { return rotations[i]; });
    EXPECT_TRUE(succeeded(pbc::groupLayer(members, rewriter)));
  }
}

namespace {

// Random products, operand orders, signs, and exponents check the sign and
// phase bookkeeping of every rule. Each program runs flat and with its runs of
// commuting non-Clifford rotations in layers.
TEST_F(CliffordAbsorptionTest, RandomProgramsKeepOutcomeDistribution) {
  for (uint32_t seed = 0; seed < 40; ++seed) {
    for (const bool layered : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "seed " << seed << (layered ? ", layered" : ""));
      std::mt19937 rng(seed);
      auto moduleOp = buildRandomProgram(&context, rng);
      if (layered) {
        groupCommutingRuns(moduleOp->lookupSymbol<func::FuncOp>("main"));
      }
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
      ASSERT_TRUE(succeeded(pbc::verifyLayers(*moduleOp)));
      expectAbsorbed(*moduleOp);
    }
  }
}

//===----------------------------------------------------------------------===//
// Library functions
//===----------------------------------------------------------------------===//

} // namespace

/// Returns the Pauli and Clifford rotations of @p moduleOp in program order.
static SmallVector<PPROp> collectCliffordRotations(ModuleOp moduleOp) {
  SmallVector<PPROp> rotations;
  moduleOp.walk([&](PPROp rotation) {
    if (rotation.isClifford()) {
      rotations.push_back(rotation);
    }
  });
  return rotations;
}

namespace {

// absorbCliffordRotation removes one rotation and leaves the earlier one,
// which the later one blocks, where it is.
TEST_F(CliffordAbsorptionTest, AbsorbsOneRotation) {
  auto moduleOp = parseValid(R"mlir(
    func.func @main() -> (i1, i1) {
      %a = qco.alloc : !qco.qubit
      %b = qco.alloc : !qco.qubit
      %a0 = pbc.ppr Y pi_8 %a : !qco.qubit
      %b0 = pbc.ppr X pi_8 %b : !qco.qubit
      %a1, %b1 = pbc.ppr XZ pi_4 %a0, %b0 : !qco.qubit, !qco.qubit
      %a2 = pbc.ppr Z pi_8 %a1 : !qco.qubit
      %a3 = pbc.ppr Y pi_4 %a2 : !qco.qubit
      %a4, %m0 = pbc.ppm X %a3 : !qco.qubit
      %b2, %m1 = pbc.ppm Y %b1 : !qco.qubit
      qco.sink %a4 : !qco.qubit
      qco.sink %b2 : !qco.qubit
      return %m0, %m1 : i1, i1
    })mlir");
  ASSERT_TRUE(moduleOp);
  auto expected = simulateOutcomes(*moduleOp);
  ASSERT_TRUE(expected);
  auto rotations = collectCliffordRotations(*moduleOp);
  ASSERT_EQ(rotations.size(), 2U);
  PPROp earlier = rotations[0];
  IRRewriter rewriter(&context);

  ASSERT_TRUE(succeeded(pbc::absorbCliffordRotation(rotations[1], rewriter)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_EQ(collectCliffordRotations(*moduleOp), SmallVector<PPROp>({earlier}));
  auto afterOne = simulateOutcomes(*moduleOp);
  ASSERT_TRUE(afterOne);
  expectSameDistribution(*expected, *afterOne);

  ASSERT_TRUE(succeeded(pbc::absorbCliffordRotation(earlier, rewriter)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(pbc::verifyNormalForm(*moduleOp)));
  auto afterBoth = simulateOutcomes(*moduleOp);
  ASSERT_TRUE(afterBoth);
  expectSameDistribution(*expected, *afterBoth);
}

// absorbCliffordRotations sorts the seeds itself, so the order in which the
// caller passes them does not change the result.
TEST_F(CliffordAbsorptionTest, SeedOrderDoesNotChangeResult) {
  for (uint32_t seed = 0; seed < 40; ++seed) {
    for (const bool layered : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "seed " << seed << (layered ? ", layered" : ""));
      std::array<OwningOpRef<ModuleOp>, 2> modules;
      for (auto& moduleOp : modules) {
        std::mt19937 rng(seed);
        moduleOp = buildRandomProgram(&context, rng);
        if (layered) {
          groupCommutingRuns(moduleOp->lookupSymbol<func::FuncOp>("main"));
        }
      }
      SmallVector<PPROp> inOrder = collectCliffordRotations(*modules[0]);
      SmallVector<PPROp> reversed =
          llvm::to_vector(llvm::reverse(collectCliffordRotations(*modules[1])));
      IRRewriter rewriter(&context);
      ASSERT_TRUE(succeeded(pbc::absorbCliffordRotations(inOrder, rewriter)));
      ASSERT_TRUE(succeeded(pbc::absorbCliffordRotations(reversed, rewriter)));
      EXPECT_TRUE(areModulesStructurallyEquivalent(*modules[0], *modules[1]));
    }
  }
}

// A pass that applies its own patterns can absorb the rotations with the
// pattern of populateAbsorbCliffordRotationPatterns.
TEST_F(CliffordAbsorptionTest, PatternKeepsOutcomeDistribution) {
  auto absorbWithPatterns = [](ModuleOp moduleOp) {
    RewritePatternSet patterns(moduleOp.getContext());
    pbc::populateAbsorbCliffordRotationPatterns(patterns);
    return applyPatternsGreedily(moduleOp, std::move(patterns));
  };
  for (uint32_t seed = 0; seed < 40; ++seed) {
    for (const bool layered : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "seed " << seed << (layered ? ", layered" : ""));
      std::mt19937 rng(seed);
      auto moduleOp = buildRandomProgram(&context, rng);
      if (layered) {
        groupCommutingRuns(moduleOp->lookupSymbol<func::FuncOp>("main"));
      }
      expectAbsorbed(*moduleOp, absorbWithPatterns);
    }
  }
}

//===----------------------------------------------------------------------===//
// Unsupported input
//===----------------------------------------------------------------------===//

// A blocked rotation stays, with an error on it and a note at the user that
// blocks it.
TEST_F(CliffordAbsorptionTest, ReportsBlockedRotation) {
  auto moduleOp = parseValid(R"mlir(
    func.func @main(%q: !qco.qubit) -> !qco.qubit {
      %q1 = pbc.ppr X pi_4 %q : !qco.qubit loc("offending")
      return %q1 : !qco.qubit loc("blocker")
    })mlir");
  ASSERT_TRUE(moduleOp);
  auto rotations = collectCliffordRotations(*moduleOp);
  ASSERT_EQ(rotations.size(), 1U);

  auto hasName = [](Location loc, StringRef name) {
    auto nameLoc = dyn_cast<NameLoc>(loc);
    return nameLoc && nameLoc.getName() == name;
  };
  size_t numErrors = 0;
  bool noteAtBlocker = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    if (diagnostic.getSeverity() == DiagnosticSeverity::Error &&
        hasName(diagnostic.getLocation(), "offending")) {
      ++numErrors;
      for (const Diagnostic& note : diagnostic.getNotes()) {
        noteAtBlocker |= hasName(note.getLocation(), "blocker");
      }
    }
    return success();
  });
  IRRewriter rewriter(&context);
  EXPECT_TRUE(failed(pbc::absorbCliffordRotation(rotations[0], rewriter)));
  EXPECT_EQ(numErrors, 1U);
  EXPECT_TRUE(noteAtBlocker);
  EXPECT_EQ(collectCliffordRotations(*moduleOp).size(), 1U);
}

struct RejectionCase {
  const char* name;
  const char* source;
  /// True if the pass must fail before it changes the IR.
  bool keepsIR;
};

class CliffordAbsorptionRejectedTest
    : public CliffordAbsorptionTest,
      public testing::WithParamInterface<RejectionCase> {};

/// Each source marks the rotation that remains with `loc("offending")`.
TEST_P(CliffordAbsorptionRejectedTest, ReportsOffendingRotation) {
  auto moduleOp = parseValid(GetParam().source);
  ASSERT_TRUE(moduleOp);
  auto original = parseValid(GetParam().source);
  ASSERT_TRUE(original);

  std::string diagnostics;
  bool onOffendingOp = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str() + "\n";
    if (auto name = dyn_cast<NameLoc>(diagnostic.getLocation())) {
      onOffendingOp |= name.getName() == "offending";
    }
    return success();
  });
  EXPECT_TRUE(failed(runAbsorption(*moduleOp)));
  EXPECT_TRUE(onOffendingOp) << diagnostics;
  if (GetParam().keepsIR) {
    EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));
  }
}

INSTANTIATE_TEST_SUITE_P(
    PBC, CliffordAbsorptionRejectedTest,
    testing::Values(
        RejectionCase{"QCOGate", R"mlir(
          func.func @main() -> i1 {
            %q = qco.alloc : !qco.qubit
            %q1 = pbc.ppr Z pi_4 %q : !qco.qubit loc("offending")
            %q2 = qco.h %q1 : !qco.qubit
            %q3, %m = pbc.ppm Z %q2 : !qco.qubit
            qco.sink %q3 : !qco.qubit
            return %m : i1
          })mlir",
                      false},
        RejectionCase{"FunctionResult", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %q1 = pbc.ppr X pi_4 %q : !qco.qubit loc("offending")
            return %q1 : !qco.qubit
          })mlir",
                      false},
        // The slot is extracted again and measured, so the insert does not
        // end the qubit.
        RejectionCase{"ReextractedSlot", R"mlir(
          func.func @main() -> i1 {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %r = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
            %r1, %q = qtensor.extract %r[%c0] : tensor<1x!qco.qubit>
            %q1 = pbc.ppr X pi_4 %q : !qco.qubit loc("offending")
            %r2 = qtensor.insert %q1 into %r1[%c0] : tensor<1x!qco.qubit>
            %r3, %p = qtensor.extract %r2[%c0] : tensor<1x!qco.qubit>
            %p1, %m = pbc.ppm Z %p : !qco.qubit
            %r4 = qtensor.insert %p1 into %r3[%c0] : tensor<1x!qco.qubit>
            qtensor.dealloc %r4 : tensor<1x!qco.qubit>
            return %m : i1
          })mlir",
                      false},
        // The measurement uses a slot that is extracted after the insert of
        // the rotation qubit %q0, so the insert cannot move after the
        // measurement.
        RejectionCase{"RegisterAccessFeedsNextOperation", R"mlir(
          func.func @main() -> i1 {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %c2 = arith.constant 2 : index
            %a = qco.alloc : !qco.qubit
            %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
            %r1, %q0 = qtensor.extract %r[%c0] : tensor<2x!qco.qubit>
            %a1, %q0a = pbc.ppr XX pi_4 %a, %q0 : !qco.qubit, !qco.qubit
                loc("offending")
            %r2 = qtensor.insert %q0a into %r1[%c0] : tensor<2x!qco.qubit>
            %r3, %q1 = qtensor.extract %r2[%c1] : tensor<2x!qco.qubit>
            %a2, %q1a, %m = pbc.ppm ZZ %a1, %q1 : !qco.qubit, !qco.qubit
            %r4 = qtensor.insert %q1a into %r3[%c1] : tensor<2x!qco.qubit>
            qtensor.dealloc %r4 : tensor<2x!qco.qubit>
            qco.sink %a2 : !qco.qubit
            return %m : i1
          })mlir",
                      false},
        // qco-to-pbc converts a classically controlled X to this branch. The
        // rotation on %c could be absorbed, but the pass fails first.
        RejectionCase{"ClassicallyControlledGate", R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %c = qco.alloc : !qco.qubit
            %c1 = pbc.ppr Z pi_4 %c : !qco.qubit
            qco.sink %c1 : !qco.qubit
            %a1, %m = pbc.ppm Z %a : !qco.qubit
            %b1 = qco.if %m args(%u = %b) -> !qco.qubit {
              %phase = arith.constant 1.5707963267948966 : f64
              qco.gphase(%phase)
              %u1 = pbc.ppr X pi_2 %u : !qco.qubit loc("offending")
              qco.yield %u1 : !qco.qubit
            } else args(%u = %b) {
              qco.yield %u : !qco.qubit
            }
            return %a1, %b1 : !qco.qubit, !qco.qubit
          })mlir",
                      true}),
    [](const testing::TestParamInfo<RejectionCase>& info) {
      return std::string(info.param.name);
    });

} // namespace
