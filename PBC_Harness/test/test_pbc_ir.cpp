/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Support/Passes.h"

#include "ExactUnitaryTest.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"

#include "gtest/gtest.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

using namespace mlir;
using namespace mlir::pbc;

static std::string print(Operation* op, bool generic = false) {
  std::string text;
  llvm::raw_string_ostream os(text);
  op->print(os, OpPrintingFlags().printGenericOpForm(generic));
  return text;
}

template <typename OpTy> static OpTy firstOp(ModuleOp moduleOp) {
  OpTy found;
  moduleOp.walk([&](OpTy op) {
    found = op;
    return WalkResult::interrupt();
  });
  return found;
}

static std::string lettersOf(ArrayAttr paulis) {
  std::string letters;
  for (auto pauli : paulis.getAsValueRange<PauliAttr, Pauli>()) {
    letters += stringifyPauli(pauli);
  }
  return letters;
}

/// Returns a module whose function applies @p op to `numQubits` arguments.
///
/// The operation text receives the operands `%q0, %q1, ...` and their types,
/// and its results are `%r:N` followed by an optional outcome.
static std::string singleOpModule(StringRef op, size_t numQubits,
                                  bool measures) {
  std::string args;
  std::string types;
  std::string operands;
  std::string results;
  for (size_t i = 0; i < numQubits; ++i) {
    const std::string sep = i == 0 ? "" : ", ";
    args += sep + "%q" + std::to_string(i) + ": !qco.qubit";
    types += sep + "!qco.qubit";
    operands += sep + "%q" + std::to_string(i);
    results += sep + "%r#" + std::to_string(i);
  }
  const std::string outcome = measures ? ", %m" : "";
  return "func.func @main(" + args + ") -> (" + types +
         ") {\n  %r:" + std::to_string(numQubits) + outcome + " = " + op.str() +
         " " + operands + " : " + types + "\n  return " + results + " : " +
         types + "\n}";
}

namespace {

class PBCTest : public testing::Test {
protected:
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<PBCDialect, qco::QCODialect, qtensor::QTensorDialect,
                    arith::ArithDialect, func::FuncDialect, scf::SCFDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  OwningOpRef<ModuleOp> parse(StringRef source) {
    return parseSourceString<ModuleOp>(source, &context);
  }

  /// Parses and verifies @p source, and returns the emitted diagnostics.
  ///
  /// Fails the test if the source parses and verifies.
  std::string parseError(StringRef source) {
    std::string diagnostics;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str() + "\n";
      return success();
    });
    EXPECT_FALSE(parse(source));
    return diagnostics;
  }

  MLIRContext context;
};

//===----------------------------------------------------------------------===//
// Dialect and enumerations
//===----------------------------------------------------------------------===//

TEST_F(PBCTest, DialectLoadsQCO) {
  MLIRContext fresh;
  fresh.loadDialect<PBCDialect>();
  EXPECT_NE(fresh.getLoadedDialect<PBCDialect>(), nullptr);
  EXPECT_NE(fresh.getLoadedDialect<qco::QCODialect>(), nullptr);
}

TEST_F(PBCTest, EnumAttributesRoundTrip) {
  for (StringRef text : {
           "#pbc.pauli<I>",
           "#pbc.pauli<X>",
           "#pbc.pauli<Y>",
           "#pbc.pauli<Z>",
           "#pbc.sign<plus>",
           "#pbc.sign<minus>",
       }) {
    SCOPED_TRACE(text.str());
    auto attr = parseAttribute(text, &context);
    ASSERT_TRUE(attr);
    std::string printed;
    llvm::raw_string_ostream os(printed);
    attr.print(os);
    EXPECT_EQ(printed, text);
  }
  EXPECT_EQ(
      cast<PauliAttr>(parseAttribute("#pbc.pauli<Y>", &context)).getValue(),
      Pauli::Y);
  EXPECT_EQ(
      cast<SignAttr>(parseAttribute("#pbc.sign<minus>", &context)).getValue(),
      Sign::Minus);
}

TEST_F(PBCTest, UnknownEnumKeywordFails) {
  for (StringRef text : {"#pbc.pauli<W>", "#pbc.sign<positive>"}) {
    SCOPED_TRACE(text.str());
    std::string diagnostics;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str();
      return success();
    });
    EXPECT_FALSE(parseAttribute(text, &context));
    EXPECT_FALSE(diagnostics.empty());
  }
}

//===----------------------------------------------------------------------===//
// pbc.ppr
//===----------------------------------------------------------------------===//

struct RotationCase {
  const char* name;
  const char* letters;
  const char* angle;
  Sign sign;
  uint64_t exponent;
};

class PPRRoundTripTest : public PBCTest,
                         public testing::WithParamInterface<RotationCase> {};

TEST_P(PPRRoundTripTest, CustomAndGenericFormsRoundTrip) {
  const auto& param = GetParam();
  const StringRef letters = param.letters;
  const std::string op =
      "pbc.ppr " + letters.str() + " " + std::string(param.angle);
  auto moduleOp = parse(singleOpModule(op, letters.size(), false));
  ASSERT_TRUE(moduleOp);
  auto rotation = firstOp<PPROp>(*moduleOp);
  ASSERT_TRUE(rotation);
  EXPECT_EQ(lettersOf(rotation.getPaulis()), letters);
  EXPECT_EQ(rotation.getSign(), param.sign);
  EXPECT_EQ(rotation.getAngleExponent(), param.exponent);
  EXPECT_EQ(rotation.isPauli(), param.exponent == 1);
  EXPECT_EQ(rotation.isClifford(), param.exponent <= 2);

  const std::string custom = print(rotation);
  EXPECT_NE(custom.find(op + " %"), std::string::npos) << custom;

  for (bool generic : {false, true}) {
    SCOPED_TRACE(generic ? "generic" : "custom");
    auto reparsed = parse(print(*moduleOp, generic));
    ASSERT_TRUE(reparsed);
    auto copy = firstOp<PPROp>(*reparsed);
    ASSERT_TRUE(copy);
    EXPECT_EQ(copy.getPaulisAttr(), rotation.getPaulisAttr());
    EXPECT_EQ(copy.getSignAttr(), rotation.getSignAttr());
    EXPECT_EQ(copy.getAngleExponentAttr(), rotation.getAngleExponentAttr());
    EXPECT_EQ(print(copy), custom);
  }
}

INSTANTIATE_TEST_SUITE_P(
    PBC, PPRRoundTripTest,
    testing::Values(
        RotationCase{"Pauli", "Y", "pi_2", Sign::Plus, 1},
        RotationCase{"NegativePauli", "Y", "-pi_2", Sign::Minus, 1},
        RotationCase{"Clifford", "Z", "pi_4", Sign::Plus, 2},
        RotationCase{"NegativeClifford", "ZX", "-pi_4", Sign::Minus, 2},
        RotationCase{"T", "XZ", "pi_8", Sign::Plus, 3},
        RotationCase{"NegativeT", "XZ", "-pi_8", Sign::Minus, 3},
        RotationCase{"Level10", "XYZ", "-pi_1024", Sign::Minus, 10},
        RotationCase{"IdentityLetters", "IXI", "pi_8", Sign::Plus, 3},
        RotationCase{"AllIdentity", "I", "-pi_2", Sign::Minus, 1},
        RotationCase{"Level63", "Z", "pi_9223372036854775808", Sign::Plus, 63}),
    [](const testing::TestParamInfo<RotationCase>& info) {
      return std::string(info.param.name);
    });

struct InvalidCase {
  const char* name;
  const char* source;
  const char* diagnostic;
};

class PBCInvalidTest : public PBCTest,
                       public testing::WithParamInterface<InvalidCase> {};

TEST_P(PBCInvalidTest, FailsWithDiagnostic) {
  const auto diagnostics = parseError(GetParam().source);
  EXPECT_NE(diagnostics.find(GetParam().diagnostic), std::string::npos)
      << diagnostics;
}

INSTANTIATE_TEST_SUITE_P(
    PBC, PBCInvalidTest,
    testing::Values(
        InvalidCase{"EmptyProduct", R"mlir(
          func.func @main() {
            "pbc.ppr"() <{angle_exponent = 3 : i64, paulis = [],
                          sign = #pbc.sign<plus>}> : () -> ()
            return
          })mlir",
                    "with at least 1 elements"},
        InvalidCase{"UnknownLetter", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr Q pi_8 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                    "expected a Pauli product of the letters I, X, Y, and Z"},
        InvalidCase{"TooManyLetters", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr XZ pi_8 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                    "requires one Pauli letter for each qubit, but found 2 "
                    "letters and 1 qubits"},
        InvalidCase{"Pi1", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr Z pi_1 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                    "expected an angle 'pi_N'"},
        InvalidCase{"Pi12", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr Z pi_12 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                    "expected an angle 'pi_N'"},
        InvalidCase{"Pi2To64", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr Z pi_18446744073709551616 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                    "expected an angle 'pi_N'"},
        InvalidCase{"GenericExponent0", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = "pbc.ppr"(%q) <{angle_exponent = 0 : i64,
                                 paulis = [#pbc.pauli<Z>],
                                 sign = #pbc.sign<plus>}>
                : (!qco.qubit) -> !qco.qubit
            return %r : !qco.qubit
          })mlir",
                    "whose minimum value is 1"},
        InvalidCase{"GenericExponent64", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = "pbc.ppr"(%q) <{angle_exponent = 64 : i64,
                                 paulis = [#pbc.pauli<Z>],
                                 sign = #pbc.sign<plus>}>
                : (!qco.qubit) -> !qco.qubit
            return %r : !qco.qubit
          })mlir",
                    "whose maximum value is 63"},
        InvalidCase{"MeasurementTooFewLetters", R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %a1, %b1, %m = pbc.ppm Z %a, %b : !qco.qubit, !qco.qubit
            return %a1, %b1 : !qco.qubit, !qco.qubit
          })mlir",
                    "requires one Pauli letter for each qubit, but found 1 "
                    "letters and 2 qubits"}),
    [](const testing::TestParamInfo<InvalidCase>& info) {
      return std::string(info.param.name);
    });

TEST_F(PBCTest, LinearityTiesRotationWiresThroughRegisters) {
  auto moduleOp = parse(R"mlir(
    func.func @main() {
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
      %r1, %q = qtensor.extract %r[%c0] : tensor<2x!qco.qubit>
      %q1 = pbc.ppr Y pi_8 %q : !qco.qubit
      %q2, %b = qco.measure %q1 : !qco.qubit
      %r2 = qtensor.insert %q2 into %r1[%c0] : tensor<2x!qco.qubit>
      qtensor.dealloc %r2 : tensor<2x!qco.qubit>
      return
    })mlir");
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
}

TEST_F(PBCTest, LinearityRejectsQubitWithTwoUses) {
  auto moduleOp = parse(R"mlir(
    func.func @main() {
      %q = qco.alloc : !qco.qubit
      %q1 = pbc.ppr Z pi_8 %q : !qco.qubit
      %q2 = pbc.ppr X pi_8 %q : !qco.qubit
      qco.sink %q1 : !qco.qubit
      qco.sink %q2 : !qco.qubit
      return
    })mlir");
  ASSERT_TRUE(moduleOp);
  std::string diagnostics;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str();
    return success();
  });
  EXPECT_TRUE(failed(qco::verifyLinearity(*moduleOp)));
  EXPECT_NE(diagnostics.find("exactly one use"), std::string::npos)
      << diagnostics;
}

TEST_F(PBCTest, BuildersCreateVerifiedOperations) {
  auto moduleOp = parse(R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      return %a, %b : !qco.qubit, !qco.qubit
    })mlir");
  ASSERT_TRUE(moduleOp);
  auto function = firstOp<func::FuncOp>(*moduleOp);
  Operation* returnOp = function.getBody().front().getTerminator();
  OpBuilder builder(returnOp);

  const std::array rotationLetters = {Pauli::X, Pauli::Z};
  auto rotation = PPROp::create(builder, returnOp->getLoc(),
                                ValueRange(function.getArguments()),
                                rotationLetters, Sign::Minus, uint64_t{3});
  const std::array measurementLetters = {Pauli::Y, Pauli::Y};
  auto measurement =
      PPMOp::create(builder, returnOp->getLoc(), rotation.getQubitsOut(),
                    measurementLetters, Sign::Plus);
  returnOp->setOperands(measurement.getQubitsOut());

  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  EXPECT_EQ(lettersOf(rotation.getPaulis()), "XZ");
  EXPECT_EQ(rotation.getSign(), Sign::Minus);
  EXPECT_EQ(rotation.getAngleExponent(), 3U);
  EXPECT_EQ(lettersOf(measurement.getPaulis()), "YY");
  EXPECT_EQ(measurement.getSign(), Sign::Plus);
  EXPECT_EQ(measurement.getQubitsOut().size(), 2U);
  EXPECT_TRUE(measurement.getResult().getType().isInteger(1));
}

//===----------------------------------------------------------------------===//
// Exact unitaries
//===----------------------------------------------------------------------===//

struct UnitaryCase {
  const char* name;
  size_t numQubits;
  const char* pbc;
  const char* qco;
};

class PPRUnitaryTest : public PBCTest,
                       public testing::WithParamInterface<UnitaryCase> {};

TEST_P(PPRUnitaryTest, MatchesQCOCircuitExactly) {
  auto actual = parse(GetParam().pbc);
  auto expected = parse(GetParam().qco);
  ASSERT_TRUE(actual);
  ASSERT_TRUE(expected);
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*actual)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*expected)));
  ::mqt::test::expectFullUnitaryEqual(*expected, *actual, GetParam().numQubits);
}

INSTANTIATE_TEST_SUITE_P(
    PBC, PPRUnitaryTest,
    testing::Values(UnitaryCase{"T", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr Z pi_8 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %phase = arith.constant -0.39269908169872414 : f64
            qco.gphase(%phase)
            %r = qco.t %q : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    UnitaryCase{"Tdg", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr Z -pi_8 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %phase = arith.constant 0.39269908169872414 : f64
            qco.gphase(%phase)
            %r = qco.tdg %q : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    UnitaryCase{"Level4", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr Z pi_16 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %phase = arith.constant -0.19634954084936207 : f64
            %lambda = arith.constant 0.39269908169872414 : f64
            qco.gphase(%phase)
            %r = qco.p(%lambda) %q : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    UnitaryCase{"RX", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr X pi_4 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %theta = arith.constant 1.5707963267948966 : f64
            %r = qco.rx(%theta) %q : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    UnitaryCase{"ComputedAngleLevel10", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr X -pi_1024 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %theta = arith.constant -0.006135923151542565 : f64
            %r = qco.rx(%theta) %q : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    UnitaryCase{"PauliLevel", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr Y pi_2 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %phase = arith.constant -1.5707963267948966 : f64
            qco.gphase(%phase)
            %r = qco.y %q : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    UnitaryCase{"OperandOrder", 2, R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %a1, %b1 = pbc.ppr ZX pi_4 %a, %b : !qco.qubit, !qco.qubit
            return %a1, %b1 : !qco.qubit, !qco.qubit
          })mlir",
                                R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %theta = arith.constant 1.5707963267948966 : f64
            %a1, %b1 = qco.rzx(%theta) %a, %b : !qco.qubit, !qco.qubit
            return %a1, %b1 : !qco.qubit, !qco.qubit
          })mlir"},
                    // I leaves %b unchanged and keeps the other letters on
                    // their operands.
                    UnitaryCase{"IdentityLetter", 3, R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit, %c: !qco.qubit)
              -> (!qco.qubit, !qco.qubit, !qco.qubit) {
            %r:3 = pbc.ppr ZIX pi_4 %a, %b, %c
                : !qco.qubit, !qco.qubit, !qco.qubit
            return %r#0, %r#1, %r#2 : !qco.qubit, !qco.qubit, !qco.qubit
          })mlir",
                                R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit, %c: !qco.qubit)
              -> (!qco.qubit, !qco.qubit, !qco.qubit) {
            %theta = arith.constant 1.5707963267948966 : f64
            %a1, %c1 = qco.rzx(%theta) %a, %c : !qco.qubit, !qco.qubit
            return %a1, %b, %c1 : !qco.qubit, !qco.qubit, !qco.qubit
          })mlir"},
                    UnitaryCase{"AllIdentity", 2, R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %a1, %b1 = pbc.ppr II -pi_8 %a, %b : !qco.qubit, !qco.qubit
            return %a1, %b1 : !qco.qubit, !qco.qubit
          })mlir",
                                R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %phase = arith.constant 0.39269908169872414 : f64
            qco.gphase(%phase)
            return %a, %b : !qco.qubit, !qco.qubit
          })mlir"},
                    UnitaryCase{"YAndSign", 3, R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit, %c: !qco.qubit)
              -> (!qco.qubit, !qco.qubit, !qco.qubit) {
            %r:3 = pbc.ppr XYZ -pi_8 %a, %b, %c
                : !qco.qubit, !qco.qubit, !qco.qubit
            return %r#0, %r#1, %r#2 : !qco.qubit, !qco.qubit, !qco.qubit
          })mlir",
                                // Map X and Y to Z, collect the parity on %c,
                                // rotate it with rz(2φ), and undo both steps.
                                R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit, %c: !qco.qubit)
              -> (!qco.qubit, !qco.qubit, !qco.qubit) {
            %theta = arith.constant -0.7853981633974483 : f64
            %a1 = qco.h %a : !qco.qubit
            %b1 = qco.sdg %b : !qco.qubit
            %b2 = qco.h %b1 : !qco.qubit
            %a2, %b3 = qco.ctrl(%a1) targets(%t0 = %b2) {
              %x = qco.x %t0 : !qco.qubit
              qco.yield %x : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            %b4, %c1 = qco.ctrl(%b3) targets(%t1 = %c) {
              %x = qco.x %t1 : !qco.qubit
              qco.yield %x : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            %c2 = qco.rz(%theta) %c1 : !qco.qubit
            %b5, %c3 = qco.ctrl(%b4) targets(%t2 = %c2) {
              %x = qco.x %t2 : !qco.qubit
              qco.yield %x : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            %a3, %b6 = qco.ctrl(%a2) targets(%t3 = %b5) {
              %x = qco.x %t3 : !qco.qubit
              qco.yield %x : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            %a4 = qco.h %a3 : !qco.qubit
            %b7 = qco.h %b6 : !qco.qubit
            %b8 = qco.s %b7 : !qco.qubit
            return %a4, %b8, %c3 : !qco.qubit, !qco.qubit, !qco.qubit
          })mlir"},
                    UnitaryCase{"LitinskiCNOT", 2, R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %a1, %b1 = pbc.ppr ZX pi_4 %a, %b : !qco.qubit, !qco.qubit
            %b2 = pbc.ppr X -pi_4 %b1 : !qco.qubit
            %a2 = pbc.ppr Z -pi_4 %a1 : !qco.qubit
            return %a2, %b2 : !qco.qubit, !qco.qubit
          })mlir",
                                R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %phase = arith.constant 0.7853981633974483 : f64
            qco.gphase(%phase)
            %a1, %b1 = qco.ctrl(%a) targets(%t = %b) {
              %x = qco.x %t : !qco.qubit
              qco.yield %x : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            return %a1, %b1 : !qco.qubit, !qco.qubit
          })mlir"}),
    [](const testing::TestParamInfo<UnitaryCase>& info) {
      return std::string(info.param.name);
    });

//===----------------------------------------------------------------------===//
// QCO interoperability
//===----------------------------------------------------------------------===//

TEST_F(PBCTest, QCOCleanupPipelinePreservesMixedProgram) {
  constexpr StringRef source = R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %phase = arith.constant 0.39269908169872414 : f64
      qco.gphase(%phase)
      %a1 = qco.h %a : !qco.qubit
      %a2, %b1 = pbc.ppr ZX pi_8 %a1, %b : !qco.qubit, !qco.qubit
      qco.gphase(%phase)
      %b2 = qco.x %b1 : !qco.qubit
      %b3 = qco.x %b2 : !qco.qubit
      %b4 = pbc.ppr Y -pi_4 %b3 : !qco.qubit
      %a3, %b5 = pbc.ppr ZZ -pi_2 %a2, %b4 : !qco.qubit, !qco.qubit
      return %a3, %b5 : !qco.qubit, !qco.qubit
    })mlir";
  auto original = parse(source);
  auto cleaned = parse(source);
  ASSERT_TRUE(original);
  ASSERT_TRUE(cleaned);
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*cleaned)));

  ASSERT_TRUE(succeeded(runQCOCleanupPipeline(*cleaned)));
  EXPECT_TRUE(succeeded(verify(*cleaned)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*cleaned)));
  ::mqt::test::expectFullUnitaryEqual(*original, *cleaned, 2);
}

//===----------------------------------------------------------------------===//
// pbc.ppm
//===----------------------------------------------------------------------===//

struct MeasurementCase {
  const char* name;
  const char* product;
  Sign sign;
};

class PPMRoundTripTest : public PBCTest,
                         public testing::WithParamInterface<MeasurementCase> {};

TEST_P(PPMRoundTripTest, CustomAndGenericFormsRoundTrip) {
  const auto& param = GetParam();
  StringRef letters = param.product;
  letters.consume_front("-");
  const std::string op = "pbc.ppm " + std::string(param.product);
  auto moduleOp = parse(singleOpModule(op, letters.size(), true));
  ASSERT_TRUE(moduleOp);
  auto measurement = firstOp<PPMOp>(*moduleOp);
  ASSERT_TRUE(measurement);
  EXPECT_EQ(lettersOf(measurement.getPaulis()), letters);
  EXPECT_EQ(measurement.getSign(), param.sign);
  EXPECT_EQ(measurement.getQubitsOut().size(), letters.size());
  EXPECT_TRUE(measurement.getResult().getType().isInteger(1));

  const std::string custom = print(measurement);
  EXPECT_NE(custom.find(op + " %"), std::string::npos) << custom;

  for (bool generic : {false, true}) {
    SCOPED_TRACE(generic ? "generic" : "custom");
    auto reparsed = parse(print(*moduleOp, generic));
    ASSERT_TRUE(reparsed);
    auto copy = firstOp<PPMOp>(*reparsed);
    ASSERT_TRUE(copy);
    EXPECT_EQ(copy.getPaulisAttr(), measurement.getPaulisAttr());
    EXPECT_EQ(copy.getSignAttr(), measurement.getSignAttr());
    EXPECT_EQ(print(copy), custom);
  }
}

INSTANTIATE_TEST_SUITE_P(
    PBC, PPMRoundTripTest,
    testing::Values(MeasurementCase{"Plus", "ZZ", Sign::Plus},
                    MeasurementCase{"Minus", "-ZZ", Sign::Minus},
                    MeasurementCase{"ThreeQubits", "-XYZ", Sign::Minus},
                    MeasurementCase{"IdentityLetter", "XIZ", Sign::Plus},
                    MeasurementCase{"AllIdentity", "-II", Sign::Minus}),
    [](const testing::TestParamInfo<MeasurementCase>& info) {
      return std::string(info.param.name);
    });

TEST_F(PBCTest, LinearityTiesMeasurementWiresPositionally) {
  constexpr StringRef inOrderSource = R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %a1, %b1, %m = pbc.ppm ZZ %a, %b : !qco.qubit, !qco.qubit
      return %a1, %b1 : !qco.qubit, !qco.qubit
    })mlir";
  constexpr StringRef swappedSource = R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %a1, %b1, %m = pbc.ppm ZZ %a, %b : !qco.qubit, !qco.qubit
      return %b1, %a1 : !qco.qubit, !qco.qubit
    })mlir";
  auto inOrder = parse(inOrderSource);
  auto swapped = parse(swappedSource);
  ASSERT_TRUE(inOrder);
  ASSERT_TRUE(swapped);
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*inOrder)));

  std::string diagnostics;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str();
    return success();
  });
  EXPECT_TRUE(failed(qco::verifyLinearity(*swapped)));
  EXPECT_NE(diagnostics.find("positionally"), std::string::npos) << diagnostics;
}

} // namespace
