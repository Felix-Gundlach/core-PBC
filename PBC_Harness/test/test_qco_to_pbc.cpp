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
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"

#include "Conversion/QCOToPBC.h"
#include "ExactUnitaryTest.h"
#include "IR/PBCDialect.h"
#include "Support/IRVerification.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <string>

using namespace mlir;

/// Runs `qco-to-pbc` on @p moduleOp, then `normalize-global-phases` if
/// @p normalizePhases is set.
static LogicalResult runQCOToPBC(ModuleOp moduleOp,
                                 bool normalizePhases = false) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(pbc::createQCOToPBC());
  if (normalizePhases) {
    pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
  }
  return pm.run(moduleOp);
}

static std::string printModule(ModuleOp moduleOp) {
  std::string text;
  llvm::raw_string_ostream os(text);
  moduleOp.print(os);
  return text;
}

namespace {

class QCOToPBCTest : public testing::Test {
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
      EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    }
    return moduleOp;
  }

  /// Converts @p source and checks that the result is valid.
  OwningOpRef<ModuleOp> convertValid(StringRef source,
                                     bool normalizePhases = false) {
    auto moduleOp = parseValid(source);
    if (!moduleOp) {
      return moduleOp;
    }
    EXPECT_TRUE(succeeded(runQCOToPBC(*moduleOp, normalizePhases)));
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    return moduleOp;
  }

  MLIRContext context;
};

//===----------------------------------------------------------------------===//
// Litinski's rotations for each gate
//===----------------------------------------------------------------------===//

struct QCOToPBCGateCase {
  const char* name;
  size_t numQubits;
  const char* qco;
  /// The expected rotations and phase. Rotations on disjoint qubits may
  /// appear in either order.
  const char* pbc;
};

class QCOToPBCGateTest : public QCOToPBCTest,
                         public testing::WithParamInterface<QCOToPBCGateCase> {
};

TEST_P(QCOToPBCGateTest, EmitsLitinskiRotationsWithExactPhase) {
  auto input = parseValid(GetParam().qco);
  auto expected = parseValid(GetParam().pbc);
  auto actual = convertValid(GetParam().qco);
  ASSERT_TRUE(input && expected && actual);
  EXPECT_TRUE(areModulesEquivalentWithPermutations(*expected, *actual))
      << printModule(*actual);
  ::mqt::test::expectFullUnitaryEqual(*input, *actual, GetParam().numQubits);
}

INSTANTIATE_TEST_SUITE_P(
    PBC, QCOToPBCGateTest,
    testing::Values(QCOToPBCGateCase{"X", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = qco.x %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                     R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %phase = arith.constant 1.5707963267948966 : f64
            qco.gphase(%phase)
            %r = pbc.ppr X pi_2 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    QCOToPBCGateCase{"Y", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = qco.y %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                     R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %phase = arith.constant 1.5707963267948966 : f64
            qco.gphase(%phase)
            %r = pbc.ppr Y pi_2 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    QCOToPBCGateCase{"Z", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = qco.z %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                     R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %phase = arith.constant 1.5707963267948966 : f64
            qco.gphase(%phase)
            %r = pbc.ppr Z pi_2 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    QCOToPBCGateCase{"H", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = qco.h %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                     R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %phase = arith.constant 1.5707963267948966 : f64
            qco.gphase(%phase)
            %q1 = pbc.ppr Z pi_4 %q : !qco.qubit
            %q2 = pbc.ppr X pi_4 %q1 : !qco.qubit
            %r = pbc.ppr Z pi_4 %q2 : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    QCOToPBCGateCase{"S", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = qco.s %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                     R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %phase = arith.constant 0.7853981633974483 : f64
            qco.gphase(%phase)
            %r = pbc.ppr Z pi_4 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    QCOToPBCGateCase{"T", 1, R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = qco.t %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                                     R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %phase = arith.constant 0.39269908169872414 : f64
            qco.gphase(%phase)
            %r = pbc.ppr Z pi_8 %q : !qco.qubit
            return %r : !qco.qubit
          })mlir"},
                    QCOToPBCGateCase{"CNOT", 2, R"mlir(
          func.func @main(%c: !qco.qubit, %t: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %c1, %t1 = qco.ctrl(%c) targets(%a = %t) {
              %x = qco.x %a : !qco.qubit
              qco.yield %x : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            return %c1, %t1 : !qco.qubit, !qco.qubit
          })mlir",
                                     R"mlir(
          func.func @main(%c: !qco.qubit, %t: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %phase = arith.constant -0.7853981633974483 : f64
            qco.gphase(%phase)
            %c1, %t1 = pbc.ppr ZX pi_4 %c, %t : !qco.qubit, !qco.qubit
            %t2 = pbc.ppr X -pi_4 %t1 : !qco.qubit
            %c2 = pbc.ppr Z -pi_4 %c1 : !qco.qubit
            return %c2, %t2 : !qco.qubit, !qco.qubit
          })mlir"},
                    // Z and X must follow the control and target, not the
                    // argument order.
                    QCOToPBCGateCase{"CNOTControlOnSecondQubit", 2, R"mlir(
          func.func @main(%t: !qco.qubit, %c: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %c1, %t1 = qco.ctrl(%c) targets(%a = %t) {
              %x = qco.x %a : !qco.qubit
              qco.yield %x : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            return %t1, %c1 : !qco.qubit, !qco.qubit
          })mlir",
                                     R"mlir(
          func.func @main(%t: !qco.qubit, %c: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %phase = arith.constant -0.7853981633974483 : f64
            qco.gphase(%phase)
            %c1, %t1 = pbc.ppr ZX pi_4 %c, %t : !qco.qubit, !qco.qubit
            %t2 = pbc.ppr X -pi_4 %t1 : !qco.qubit
            %c2 = pbc.ppr Z -pi_4 %c1 : !qco.qubit
            return %t2, %c2 : !qco.qubit, !qco.qubit
          })mlir"}),
    [](const testing::TestParamInfo<QCOToPBCGateCase>& info) {
      return std::string(info.param.name);
    });

//===----------------------------------------------------------------------===//
// Programs
//===----------------------------------------------------------------------===//

// The harness pipeline on a circuit with every supported gate, CNOTs in both
// directions, a barrier, and an input phase.
TEST_F(QCOToPBCTest, CircuitKeepsItsUnitaryWithOnePhase) {
  constexpr StringRef source = R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit, %c: !qco.qubit)
        -> (!qco.qubit, !qco.qubit, !qco.qubit) {
      %phase = arith.constant 0.25 : f64
      qco.gphase(%phase)
      %a1 = qco.h %a : !qco.qubit
      %b1 = qco.t %b : !qco.qubit
      %a2, %b2 = qco.ctrl(%a1) targets(%u = %b1) {
        %x = qco.x %u : !qco.qubit
        qco.yield %x : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      %c1 = qco.s %c : !qco.qubit
      %a3, %b3, %c2 = qco.barrier %a2, %b2, %c1
          : !qco.qubit, !qco.qubit, !qco.qubit
      %c3, %a4 = qco.ctrl(%c2) targets(%v = %a3) {
        %x = qco.x %v : !qco.qubit
        qco.yield %x : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      %a5 = qco.x %a4 : !qco.qubit
      %b4 = qco.y %b3 : !qco.qubit
      %c4 = qco.z %c3 : !qco.qubit
      %b5 = qco.t %b4 : !qco.qubit
      return %a5, %b5, %c4 : !qco.qubit, !qco.qubit, !qco.qubit
    })mlir";
  auto input = parseValid(source);
  auto actual = convertValid(source, /*normalizePhases=*/true);
  ASSERT_TRUE(input && actual);

  size_t numPhases = 0;
  actual->walk([&](Operation* op) {
    if (isa<qco::GPhaseOp>(op)) {
      ++numPhases;
    } else if (isa<qco::QCODialect>(op->getDialect())) {
      EXPECT_FALSE(isa<qco::UnitaryOpInterface>(op))
          << op->getName().getStringRef().str() << " remains";
    }
  });
  EXPECT_LE(numPhases, 1U);
  ::mqt::test::expectFullUnitaryEqual(*input, *actual, 3);
}

// A measurement stays in place, and its outcome still controls a branch whose
// gate is converted. The DD simulator does not support `pbc.ppm`, so this
// test compares structure only.
TEST_F(QCOToPBCTest, MeasurementBecomesZMeasurementInPlace) {
  auto actual = convertValid(R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (i1, !qco.qubit, !qco.qubit) {
      %a1 = qco.h %a : !qco.qubit
      %a2, %m = qco.measure %a1 : !qco.qubit
      %b1 = qco.if %m args(%u = %b) -> !qco.qubit {
        %x = qco.x %u : !qco.qubit
        qco.yield %x : !qco.qubit
      } else args(%u = %b) {
        qco.yield %u : !qco.qubit
      }
      %a3 = qco.s %a2 : !qco.qubit
      return %m, %a3, %b1 : i1, !qco.qubit, !qco.qubit
    })mlir");
  auto expected = parseValid(R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (i1, !qco.qubit, !qco.qubit) {
      %h = arith.constant 1.5707963267948966 : f64
      qco.gphase(%h)
      %a1 = pbc.ppr Z pi_4 %a : !qco.qubit
      %a2 = pbc.ppr X pi_4 %a1 : !qco.qubit
      %a3 = pbc.ppr Z pi_4 %a2 : !qco.qubit
      %a4, %m = pbc.ppm Z %a3 : !qco.qubit
      %b1 = qco.if %m args(%u = %b) -> !qco.qubit {
        %x = arith.constant 1.5707963267948966 : f64
        qco.gphase(%x)
        %u1 = pbc.ppr X pi_2 %u : !qco.qubit
        qco.yield %u1 : !qco.qubit
      } else args(%u = %b) {
        qco.yield %u : !qco.qubit
      }
      %s = arith.constant 0.7853981633974483 : f64
      qco.gphase(%s)
      %a5 = pbc.ppr Z pi_4 %a4 : !qco.qubit
      return %m, %a5, %b1 : i1, !qco.qubit, !qco.qubit
    })mlir");
  ASSERT_TRUE(actual && expected);
  EXPECT_TRUE(areModulesEquivalentWithPermutations(*expected, *actual))
      << printModule(*actual);
}

//===----------------------------------------------------------------------===//
// Unsupported operations
//===----------------------------------------------------------------------===//

struct QCOToPBCRejectionCase {
  const char* name;
  const char* source;
  const char* diagnostic;
};

class QCOToPBCRejectionTest
    : public QCOToPBCTest,
      public testing::WithParamInterface<QCOToPBCRejectionCase> {};

TEST_P(QCOToPBCRejectionTest, FailsWithOneDiagnosticAndKeepsIR) {
  auto moduleOp = parseValid(GetParam().source);
  ASSERT_TRUE(moduleOp);
  const auto before = printModule(*moduleOp);

  SmallVector<std::string> diagnostics;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    diagnostics.push_back(diagnostic.str());
    return success();
  });
  EXPECT_TRUE(failed(runQCOToPBC(*moduleOp)));
  ASSERT_EQ(diagnostics.size(), 1U);
  EXPECT_TRUE(StringRef(diagnostics.front()).contains(GetParam().diagnostic))
      << diagnostics.front();
  EXPECT_EQ(printModule(*moduleOp), before);
}

INSTANTIATE_TEST_SUITE_P(
    PBC, QCOToPBCRejectionTest,
    testing::Values(
        QCOToPBCRejectionCase{"RX", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %theta = arith.constant 0.5 : f64
            %q1 = qco.h %q : !qco.qubit
            %r = qco.rx(%theta) %q1 : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                              "'qco.rx' op cannot be converted to PBC: the "
                              "supported gates are X, Y, Z, H, S, T, and CNOT"},
        QCOToPBCRejectionCase{"Sdg", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = qco.sdg %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                              "'qco.sdg' op cannot be converted to PBC"},
        QCOToPBCRejectionCase{"Tdg", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = qco.tdg %q : !qco.qubit
            return %r : !qco.qubit
          })mlir",
                              "'qco.tdg' op cannot be converted to PBC"},
        QCOToPBCRejectionCase{"InverseT", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = qco.inv (%a = %q) {
              %t = qco.t %a : !qco.qubit
              qco.yield %t : !qco.qubit
            } : {!qco.qubit} -> {!qco.qubit}
            return %r : !qco.qubit
          })mlir",
                              "'qco.inv' op cannot be converted to PBC"},
        QCOToPBCRejectionCase{"Toffoli", R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit, %c: !qco.qubit)
              -> (!qco.qubit, !qco.qubit, !qco.qubit) {
            %ab:2, %c1 = qco.ctrl(%a, %b) targets(%u = %c) {
              %x = qco.x %u : !qco.qubit
              qco.yield %x : !qco.qubit
            } : ({!qco.qubit, !qco.qubit}, {!qco.qubit})
            return %ab#0, %ab#1, %c1 : !qco.qubit, !qco.qubit, !qco.qubit
          })mlir",
                              "'qco.ctrl' op cannot be converted to PBC: the "
                              "only supported controlled gate is CNOT"},
        QCOToPBCRejectionCase{"CZ", R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %a1, %b1 = qco.ctrl(%a) targets(%u = %b) {
              %z = qco.z %u : !qco.qubit
              qco.yield %z : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            return %a1, %b1 : !qco.qubit, !qco.qubit
          })mlir",
                              "'qco.ctrl' op cannot be converted to PBC"},
        // A controlled phase is a relative phase, so the body is not a CNOT.
        QCOToPBCRejectionCase{"ControlledXWithPhase", R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %phase = arith.constant 0.5 : f64
            %a1, %b1 = qco.ctrl(%a) targets(%u = %b) {
              qco.gphase(%phase)
              %x = qco.x %u : !qco.qubit
              qco.yield %x : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            return %a1, %b1 : !qco.qubit, !qco.qubit
          })mlir",
                              "'qco.ctrl' op cannot be converted to PBC"}),
    [](const testing::TestParamInfo<QCOToPBCRejectionCase>& info) {
      return std::string(info.param.name);
    });

} // namespace
