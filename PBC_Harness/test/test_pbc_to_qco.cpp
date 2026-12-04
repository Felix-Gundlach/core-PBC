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

#include "Conversion/PBCToQCO.h"
#include "Conversion/QCOToPBC.h"
#include "ExactUnitaryTest.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "OutcomeSimulator.h"
#include "Transforms/Passes.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>

using namespace mlir;
using pbc::Pauli;
using pbc::PPMOp;
using pbc::PPROp;
using pbc::Sign;
using pbc::test::expectSameDistribution;
using pbc::test::simulateOutcomes;

/// Runs `pbc-to-qco` and then `normalize-global-phases` on @p moduleOp.
static LogicalResult runLowering(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(pbc::createPBCToQCO());
  pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
  return pm.run(moduleOp);
}

static std::string printLowered(ModuleOp moduleOp) {
  std::string text;
  llvm::raw_string_ostream os(text);
  moduleOp.print(os);
  return text;
}

/// Returns the number of operations in @p moduleOp for which @p predicate
/// is true.
static size_t countLoweredOps(ModuleOp moduleOp,
                              function_ref<bool(Operation*)> predicate) {
  size_t count = 0;
  moduleOp.walk([&](Operation* op) {
    if (predicate(op)) {
      ++count;
    }
  });
  return count;
}

static bool isPBCOp(Operation* op) {
  return isa_and_present<pbc::PBCDialect>(op->getDialect());
}

/// Returns the sign and letters of a product such as `-XIZ`.
static std::pair<Sign, SmallVector<Pauli>> parseProduct(StringRef text) {
  const Sign sign = text.consume_front("-") ? Sign::Minus : Sign::Plus;
  SmallVector<Pauli> letters;
  for (const char letter : text) {
    const auto pauli = pbc::symbolizePauli(StringRef(&letter, 1));
    EXPECT_TRUE(pauli) << "not a Pauli letter: " << letter;
    letters.push_back(pauli.value_or(Pauli::I));
  }
  return {sign, letters};
}

static bool isTGate(Operation* op) { return isa<qco::TOp, qco::TdgOp>(op); }

/// Builds `@main`, which prepares a state with rotations, measures
/// @p product twice and then an anticommuting product, and returns the three
/// outcomes.
///
/// The anticommuting product has an anticommuting letter on the first qubit
/// in the support of @p product and I elsewhere; for a product of only I, it
/// is Z on the first qubit. The preparation includes a rotation with `k = 4`.
static OwningOpRef<ModuleOp> buildMeasurementProgram(MLIRContext* context,
                                                     StringRef product) {
  const auto [sign, letters] = parseProduct(product);
  const size_t numQubits = letters.size();
  OpBuilder builder(context);
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> moduleOp(ModuleOp::create(loc));
  builder.setInsertionPointToEnd(moduleOp->getBody());
  auto i1 = builder.getI1Type();
  auto func = func::FuncOp::create(builder, loc, "main",
                                   builder.getFunctionType({}, {i1, i1, i1}));
  builder.setInsertionPointToStart(func.addEntryBlock());

  SmallVector<Value> qubits;
  for (size_t i = 0; i < numQubits; ++i) {
    qubits.push_back(qco::AllocOp::create(builder, loc).getResult());
  }
  auto rotate = [&](ArrayRef<size_t> positions, ArrayRef<Pauli> paulis,
                    Sign rotationSign, uint64_t exponent) {
    SmallVector<Value> operands;
    for (const size_t position : positions) {
      operands.push_back(qubits[position]);
    }
    auto rotation =
        PPROp::create(builder, loc, operands, paulis, rotationSign, exponent);
    for (auto [position, qubit] :
         llvm::zip_equal(positions, rotation.getQubitsOut())) {
      qubits[position] = qubit;
    }
  };
  auto measure = [&](ArrayRef<Pauli> paulis, Sign measurementSign) {
    auto measurement =
        PPMOp::create(builder, loc, qubits, paulis, measurementSign);
    llvm::copy(measurement.getQubitsOut(), qubits.begin());
    return measurement.getResult();
  };

  for (size_t i = 0; i < numQubits; ++i) {
    rotate({i}, {Pauli::Y}, Sign::Plus, 3);
    rotate({i}, {Pauli::X}, Sign::Minus, 4);
  }
  for (size_t i = 0; i + 1 < numQubits; ++i) {
    rotate({i, i + 1}, {Pauli::Z, Pauli::X}, Sign::Plus, 3);
  }

  SmallVector<Pauli> anticommuting(numQubits, Pauli::I);
  const auto* first =
      llvm::find_if(letters, [](Pauli letter) { return letter != Pauli::I; });
  if (first == letters.end()) {
    anticommuting.front() = Pauli::Z;
  } else {
    anticommuting[first - letters.begin()] =
        *first == Pauli::X ? Pauli::Z : Pauli::X;
  }
  SmallVector<Value> outcomes = {
      measure(letters, sign),
      measure(letters, sign),
      measure(anticommuting, Sign::Plus),
  };
  for (Value qubit : qubits) {
    qco::SinkOp::create(builder, loc, qubit);
  }
  func::ReturnOp::create(builder, loc, outcomes);
  return moduleOp;
}

namespace {

class LoweringTest : public testing::Test {
protected:
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<arith::ArithDialect, func::FuncDialect, pbc::PBCDialect,
                    qco::QCODialect>();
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

  /// Returns a lowered copy of @p moduleOp and checks that it is valid QCO
  /// without PBC operations.
  static OwningOpRef<ModuleOp> lowerValid(ModuleOp moduleOp) {
    OwningOpRef<ModuleOp> lowered(moduleOp.clone());
    EXPECT_TRUE(succeeded(runLowering(*lowered)));
    EXPECT_TRUE(succeeded(verify(*lowered)));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(*lowered)));
    EXPECT_EQ(countLoweredOps(*lowered, isPBCOp), 0U) << printLowered(*lowered);
    return lowered;
  }

  MLIRContext context;
};

//===----------------------------------------------------------------------===//
// Rotations
//===----------------------------------------------------------------------===//

/// A product, a sign, and an angle exponent.
using LoweringRotationCase = std::tuple<const char*, Sign, uint64_t>;

class LoweringRotationTest
    : public LoweringTest,
      public testing::WithParamInterface<LoweringRotationCase> {};

// The products cover each letter, letter order (ZX against XZ), I letters on
// the wires that map directly to the results, and a support that does not end
// on the last operand (IYI).
TEST_P(LoweringRotationTest, KeepsUnitaryWithPhase) {
  const auto [product, sign, exponent] = GetParam();
  const size_t numQubits = StringRef(product).size();
  std::string source;
  llvm::raw_string_ostream os(source);
  os << "func.func @main(";
  llvm::interleaveComma(llvm::seq<size_t>(numQubits), os,
                        [&](size_t i) { os << "%q" << i << ": !qco.qubit"; });
  os << ") -> (";
  llvm::interleaveComma(llvm::seq<size_t>(numQubits), os,
                        [&](size_t) { os << "!qco.qubit"; });
  os << ") {\n  %r:" << numQubits << " = pbc.ppr " << product << " "
     << (sign == Sign::Minus ? "-" : "") << "pi_" << (uint64_t{1} << exponent)
     << " ";
  llvm::interleaveComma(llvm::seq<size_t>(numQubits), os,
                        [&](size_t i) { os << "%q" << i; });
  os << " : ";
  llvm::interleaveComma(llvm::seq<size_t>(numQubits), os,
                        [&](size_t) { os << "!qco.qubit"; });
  os << "\n  return ";
  llvm::interleaveComma(llvm::seq<size_t>(numQubits), os,
                        [&](size_t i) { os << "%r#" << i; });
  os << " : ";
  llvm::interleaveComma(llvm::seq<size_t>(numQubits), os,
                        [&](size_t) { os << "!qco.qubit"; });
  os << "\n}\n";

  auto input = parseValid(source);
  ASSERT_TRUE(input);
  auto lowered = lowerValid(*input);
  ::mqt::test::expectFullUnitaryEqual(*input, *lowered, numQubits);
  // Rotations with k ≤ 3 become Clifford+T gates.
  if (exponent <= 3) {
    EXPECT_EQ(countLoweredOps(*lowered,
                              [](Operation* op) { return isa<qco::RZOp>(op); }),
              0U)
        << printLowered(*lowered);
  }
}

INSTANTIATE_TEST_SUITE_P(
    PBC, LoweringRotationTest,
    testing::Combine(testing::Values("Z", "X", "Y", "ZX", "XZ", "YY", "XIZ",
                                     "IYI", "XYZ", "III"),
                     testing::Values(Sign::Plus, Sign::Minus),
                     testing::Values(1, 2, 3, 4)),
    [](const testing::TestParamInfo<LoweringRotationCase>& info) {
      return std::string(std::get<0>(info.param)) +
             (std::get<1>(info.param) == Sign::Minus ? "Minus" : "Plus") +
             "Pi" + std::to_string(uint64_t{1} << std::get<2>(info.param));
    });

//===----------------------------------------------------------------------===//
// Round trips through the harness passes
//===----------------------------------------------------------------------===//

// The clifford-t program of pbc-simple-setup without its measurements.
static constexpr const char* CLIFFORD_T_WITHOUT_MEASUREMENTS = R"mlir(
  func.func @main(%a: !qco.qubit, %b: !qco.qubit, %c: !qco.qubit)
      -> (!qco.qubit, !qco.qubit, !qco.qubit) {
    %a1 = qco.h %a : !qco.qubit
    %a2 = qco.t %a1 : !qco.qubit
    %a3, %b1 = qco.ctrl(%a2) targets(%u = %b) {
      %x = qco.x %u : !qco.qubit
      qco.yield %x : !qco.qubit
    } : ({!qco.qubit}, {!qco.qubit})
    %a4 = qco.t %a3 : !qco.qubit
    %b2 = qco.t %b1 : !qco.qubit
    %b3 = qco.h %b2 : !qco.qubit
    %b4 = qco.t %b3 : !qco.qubit
    %c1 = qco.t %c : !qco.qubit
    %c2 = qco.h %c1 : !qco.qubit
    %c3 = qco.t %c2 : !qco.qubit
    return %a4, %b4, %c3 : !qco.qubit, !qco.qubit, !qco.qubit
  })mlir";

// The six π/8 rotations of Litinski's Fig. 6, a program in PBC normal form.
static constexpr const char* LITINSKI_FIG6_FOR_LOWERING = R"mlir(
  func.func @main(%q1: !qco.qubit, %q2: !qco.qubit, %q3: !qco.qubit,
                  %q4: !qco.qubit)
      -> (!qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit) {
    %a:4 = pbc.ppr IZII -pi_8 %q1, %q2, %q3, %q4
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    %b:4 = pbc.ppr XYZY pi_8 %a#0, %a#1, %a#2, %a#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    %c:4 = pbc.ppr XIYZ pi_8 %b#0, %b#1, %b#2, %b#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    %d:4 = pbc.ppr XZIX -pi_8 %c#0, %c#1, %c#2, %c#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    %e:4 = pbc.ppr XZYI pi_8 %d#0, %d#1, %d#2, %d#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    %f:4 = pbc.ppr YIYY pi_8 %e#0, %e#1, %e#2, %e#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    return %f#0, %f#1, %f#2, %f#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
  })mlir";

// QCO to PBC and back keeps the unitary, and each π/8 rotation becomes one T
// gate.
TEST_F(LoweringTest, CliffordTProgramRoundTripKeepsUnitary) {
  auto input = parseValid(CLIFFORD_T_WITHOUT_MEASUREMENTS);
  ASSERT_TRUE(input);
  OwningOpRef<ModuleOp> pbcModule(input->clone());
  PassManager pm(&context);
  pm.addPass(pbc::createQCOToPBC());
  pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
  ASSERT_TRUE(succeeded(pm.run(*pbcModule)));
  const size_t numPi8 = countLoweredOps(*pbcModule, [](Operation* op) {
    auto rotation = dyn_cast<PPROp>(op);
    return rotation && rotation.getAngleExponent() == 3;
  });
  EXPECT_EQ(numPi8, 6U);

  auto lowered = lowerValid(*pbcModule);
  ::mqt::test::expectFullUnitaryEqual(*input, *lowered, 3);
  EXPECT_EQ(countLoweredOps(*lowered, isTGate), numPi8);
}

// The layers of pbc-group-layers, inlined again, lower to the unitary of the
// flat program.
TEST_F(LoweringTest, GroupedAndInlinedLayersKeepUnitary) {
  auto input = parseValid(LITINSKI_FIG6_FOR_LOWERING);
  ASSERT_TRUE(input);
  OwningOpRef<ModuleOp> grouped(input->clone());
  PassManager pm(&context);
  pm.addPass(pbc::createGroupLayers());
  pm.addPass(pbc::createInlineLayers());
  ASSERT_TRUE(succeeded(pm.run(*grouped)));

  auto lowered = lowerValid(*grouped);
  ::mqt::test::expectFullUnitaryEqual(*input, *lowered, 4);
  EXPECT_EQ(countLoweredOps(*lowered, isTGate), 6U);
}

//===----------------------------------------------------------------------===//
// Measurements
//===----------------------------------------------------------------------===//

class LoweringMeasurementTest
    : public LoweringTest,
      public testing::WithParamInterface<const char*> {};

// Equal distributions of all three outcomes show that the lowered
// measurement has the outcome distribution and post-measurement state of
// the PBC measurement.
TEST_P(LoweringMeasurementTest, KeepsDistributionAndPostMeasurementState) {
  auto input = buildMeasurementProgram(&context, GetParam());
  ASSERT_TRUE(succeeded(verify(*input)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*input)));
  auto lowered = lowerValid(*input);

  auto expected = simulateOutcomes(*input);
  auto actual = simulateOutcomes(*lowered);
  ASSERT_TRUE(expected && actual);
  expectSameDistribution(*expected, *actual);
  // A repeated measurement repeats the outcome.
  for (const auto& [key, probability] : *actual) {
    if (probability > 1e-12) {
      EXPECT_EQ(key & 1U, (key >> 1U) & 1U) << "outcome " << key;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(PBC, LoweringMeasurementTest,
                         testing::Values("Z", "X", "Y", "-Z", "ZZ", "-XY",
                                         "XIZ", "III", "-III"),
                         [](const testing::TestParamInfo<const char*>& info) {
                           StringRef product(info.param);
                           std::string name =
                               product.consume_front("-") ? "Minus" : "";
                           return name + product.str();
                         });

// The clifford-t program after Clifford absorption: the measurements carry
// the Clifford gates, so only the outcome distribution of the input remains.
TEST_F(LoweringTest, AbsorbedCliffordTProgramKeepsDistribution) {
  auto input = parseValid(R"mlir(
    func.func @main() -> (i1, i1, i1) {
      %a = qco.alloc : !qco.qubit
      %b = qco.alloc : !qco.qubit
      %c = qco.alloc : !qco.qubit
      %a1 = qco.h %a : !qco.qubit
      %a2 = qco.t %a1 : !qco.qubit
      %a3, %b1 = qco.ctrl(%a2) targets(%u = %b) {
        %x = qco.x %u : !qco.qubit
        qco.yield %x : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      %a4 = qco.t %a3 : !qco.qubit
      %b2 = qco.t %b1 : !qco.qubit
      %b3 = qco.h %b2 : !qco.qubit
      %b4 = qco.t %b3 : !qco.qubit
      %c1 = qco.t %c : !qco.qubit
      %c2 = qco.h %c1 : !qco.qubit
      %c3 = qco.t %c2 : !qco.qubit
      %a5, %ma = qco.measure %a4 : !qco.qubit
      %b5, %mb = qco.measure %b4 : !qco.qubit
      %c4, %mc = qco.measure %c3 : !qco.qubit
      qco.sink %a5 : !qco.qubit
      qco.sink %b5 : !qco.qubit
      qco.sink %c4 : !qco.qubit
      return %ma, %mb, %mc : i1, i1, i1
    })mlir");
  ASSERT_TRUE(input);
  OwningOpRef<ModuleOp> absorbed(input->clone());
  PassManager pm(&context);
  pm.addPass(pbc::createQCOToPBC());
  pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
  pm.addPass(pbc::createAbsorbCliffordRotations());
  ASSERT_TRUE(succeeded(pm.run(*absorbed)));
  auto lowered = lowerValid(*absorbed);

  auto expected = simulateOutcomes(*input);
  auto absorbedDistribution = simulateOutcomes(*absorbed);
  auto actual = simulateOutcomes(*lowered);
  ASSERT_TRUE(expected && absorbedDistribution && actual);
  expectSameDistribution(*expected, *absorbedDistribution);
  expectSameDistribution(*expected, *actual);
}

//===----------------------------------------------------------------------===//
// Layers
//===----------------------------------------------------------------------===//

// The pass checks for layers before it changes the rotation outside the
// layer.
TEST_F(LoweringTest, RejectsLayerWithOneDiagnosticAndKeepsIR) {
  auto moduleOp = parseValid(R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %a1 = pbc.ppr X pi_4 %a : !qco.qubit
      %a2, %b1 = pbc.layer (%u = %a1, %v = %b) {
        %u1, %v1 = pbc.ppr ZZ pi_8 %u, %v : !qco.qubit, !qco.qubit
        pbc.yield %u1, %v1 : !qco.qubit, !qco.qubit
      } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
      return %a2, %b1 : !qco.qubit, !qco.qubit
    })mlir");
  ASSERT_TRUE(moduleOp);
  const auto before = printLowered(*moduleOp);

  SmallVector<std::string> diagnostics;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    diagnostics.push_back(diagnostic.str());
    return success();
  });
  PassManager pm(&context);
  pm.addPass(pbc::createPBCToQCO());
  EXPECT_TRUE(failed(pm.run(*moduleOp)));
  ASSERT_EQ(diagnostics.size(), 1U);
  EXPECT_TRUE(StringRef(diagnostics.front()).contains("pbc-inline-layers"))
      << diagnostics.front();
  EXPECT_EQ(printLowered(*moduleOp), before);
}

} // namespace
