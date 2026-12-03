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

#include "Analysis/NormalForm.h"
#include "IR/PBCDialect.h"
#include "Support/IRVerification.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/StringRef.h"

#include <string>

using namespace mlir;

namespace {

struct NormalFormCase {
  const char* name;
  const char* source;
};

class NormalFormTest : public testing::TestWithParam<NormalFormCase> {
protected:
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<pbc::PBCDialect, qco::QCODialect, qtensor::QTensorDialect,
                    arith::ArithDialect, func::FuncDialect, scf::SCFDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  /// Parses @p source and checks the preconditions of the normal-form check.
  OwningOpRef<ModuleOp> parseValid(StringRef source) {
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    EXPECT_TRUE(moduleOp);
    if (moduleOp) {
      EXPECT_TRUE(succeeded(verify(*moduleOp)));
      EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    }
    return moduleOp;
  }

  MLIRContext context;
};

class NormalFormAcceptedTest : public NormalFormTest {};

TEST_P(NormalFormAcceptedTest, IsInNormalForm) {
  auto moduleOp = parseValid(GetParam().source);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(pbc::verifyNormalForm(*moduleOp)));
}

INSTANTIATE_TEST_SUITE_P(
    PBC, NormalFormAcceptedTest,
    testing::Values(
        // XX and ZZ differ on both shared wires, so they commute.
        NormalFormCase{"RotationsThenCommutingMeasurements", R"mlir(
          func.func @main() {
            %phase = arith.constant 0.39269908169872414 : f64
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a1, %b1 = pbc.ppr XZ pi_8 %a, %b : !qco.qubit, !qco.qubit
            %b2 = pbc.ppr Y -pi_32 %b1 : !qco.qubit
            qco.gphase(%phase)
            %a2, %b3, %m0 = pbc.ppm XX %a1, %b2 : !qco.qubit, !qco.qubit
            %a3, %b4, %m1 = pbc.ppm ZZ %a2, %b3 : !qco.qubit, !qco.qubit
            %parity = arith.xori %m0, %m1 : i1
            qco.sink %a3 : !qco.qubit
            qco.sink %b4 : !qco.qubit
            return
          })mlir"},
        // ZI and ZX differ only where one letter is I, so they commute. -I
        // commutes with every product and always gives outcome 1.
        NormalFormCase{"IdentityLettersCommute", R"mlir(
          func.func @main() -> i1 {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a1, %b1 = pbc.ppr ZI pi_8 %a, %b : !qco.qubit, !qco.qubit
            %a2, %b2, %m0 = pbc.ppm ZI %a1, %b1 : !qco.qubit, !qco.qubit
            %a3, %b3, %m1 = pbc.ppm ZX %a2, %b2 : !qco.qubit, !qco.qubit
            %a4, %m2 = pbc.ppm -I %a3 : !qco.qubit
            qco.sink %a4 : !qco.qubit
            qco.sink %b3 : !qco.qubit
            return %m2 : i1
          })mlir"},
        NormalFormCase{"MeasurementsOnDistinctRegisterSlots", R"mlir(
          func.func @main() {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %c2 = arith.constant 2 : index
            %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
            %r1, %q0 = qtensor.extract %r[%c0] : tensor<2x!qco.qubit>
            %r2, %q1 = qtensor.extract %r1[%c1] : tensor<2x!qco.qubit>
            %q0a, %m0 = pbc.ppm X %q0 : !qco.qubit
            %q1a, %m1 = pbc.ppm Z %q1 : !qco.qubit
            %r3 = qtensor.insert %q0a into %r2[%c0] : tensor<2x!qco.qubit>
            %r4 = qtensor.insert %q1a into %r3[%c1] : tensor<2x!qco.qubit>
            qtensor.dealloc %r4 : tensor<2x!qco.qubit>
            return
          })mlir"}),
    [](const testing::TestParamInfo<NormalFormCase>& info) {
      return std::string(info.param.name);
    });

/// Each rejected source marks the offending operation with `loc("offending")`.
class NormalFormRejectedTest : public NormalFormTest {};

TEST_P(NormalFormRejectedTest, ReportsOffendingOperationAndKeepsIR) {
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
  EXPECT_TRUE(failed(pbc::verifyNormalForm(*moduleOp)));
  EXPECT_TRUE(onOffendingOp) << diagnostics;
  EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));
}

INSTANTIATE_TEST_SUITE_P(
    PBC, NormalFormRejectedTest,
    testing::Values(
        NormalFormCase{"PauliRotation", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr Z pi_2 %q : !qco.qubit loc("offending")
            return %r : !qco.qubit
          })mlir"},
        NormalFormCase{"CliffordRotation", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.ppr X -pi_4 %q : !qco.qubit loc("offending")
            return %r : !qco.qubit
          })mlir"},
        NormalFormCase{"RotationAfterMeasurement", R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %a1, %m = pbc.ppm Z %a : !qco.qubit
            %b1 = pbc.ppr Z pi_8 %b : !qco.qubit loc("offending")
            return %a1, %b1 : !qco.qubit, !qco.qubit
          })mlir"},
        // XZ and ZZ differ only on the first wire, so they anticommute.
        NormalFormCase{"AnticommutingMeasurements", R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %a1, %b1, %m0 = pbc.ppm XZ %a, %b : !qco.qubit, !qco.qubit
            %a2, %b2, %m1 = pbc.ppm ZZ %a1, %b1 : !qco.qubit, !qco.qubit
                loc("offending")
            return %a2, %b2 : !qco.qubit, !qco.qubit
          })mlir"},
        // XI and ZX have different letters on both wires, but I commutes with
        // X, so the products anticommute.
        NormalFormCase{"AnticommutingMeasurementsWithIdentityLetter", R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %a1, %b1, %m0 = pbc.ppm XI %a, %b : !qco.qubit, !qco.qubit
            %a2, %b2, %m1 = pbc.ppm ZX %a1, %b1 : !qco.qubit, !qco.qubit
                loc("offending")
            return %a2, %b2 : !qco.qubit, !qco.qubit
          })mlir"},
        // A slot extracted twice is the same wire both times.
        NormalFormCase{"AnticommutingMeasurementsOnReextractedSlot", R"mlir(
          func.func @main() {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %r = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
            %r1, %q = qtensor.extract %r[%c0] : tensor<1x!qco.qubit>
            %q1, %m0 = pbc.ppm X %q : !qco.qubit
            %r2 = qtensor.insert %q1 into %r1[%c0] : tensor<1x!qco.qubit>
            %r3, %p = qtensor.extract %r2[%c0] : tensor<1x!qco.qubit>
            %p1, %m1 = pbc.ppm Z %p : !qco.qubit loc("offending")
            %r4 = qtensor.insert %p1 into %r3[%c0] : tensor<1x!qco.qubit>
            qtensor.dealloc %r4 : tensor<1x!qco.qubit>
            return
          })mlir"},
        // Slot 0 of a register built from %q1 continues the wire of %q.
        NormalFormCase{"AnticommutingMeasurementsThroughFromElements", R"mlir(
          func.func @main() {
            %c0 = arith.constant 0 : index
            %q = qco.alloc : !qco.qubit
            %q1, %m0 = pbc.ppm X %q : !qco.qubit
            %r = qtensor.from_elements %q1 : tensor<1x!qco.qubit>
            %r1, %p = qtensor.extract %r[%c0] : tensor<1x!qco.qubit>
            %p1, %m1 = pbc.ppm Z %p : !qco.qubit loc("offending")
            %r2 = qtensor.insert %p1 into %r1[%c0] : tensor<1x!qco.qubit>
            qtensor.dealloc %r2 : tensor<1x!qco.qubit>
            return
          })mlir"},
        NormalFormCase{"QCOGate", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = qco.h %q : !qco.qubit loc("offending")
            return %r : !qco.qubit
          })mlir"},
        NormalFormCase{"QCOMeasurement", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r, %m = qco.measure %q : !qco.qubit loc("offending")
            return %r : !qco.qubit
          })mlir"},
        // The controlled rotation is valid IR but not in normal form.
        NormalFormCase{"ControlledRotation", R"mlir(
          func.func @main(%c: !qco.qubit, %t: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %c1, %t1 = qco.ctrl(%c) targets(%a = %t) {
              %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
              qco.yield %a1 : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit}) loc("offending")
            return %c1, %t1 : !qco.qubit, !qco.qubit
          })mlir"},
        NormalFormCase{"Loop", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %c2 = arith.constant 2 : index
            %r = scf.for %i = %c0 to %c2 step %c1 iter_args(%a = %q)
                -> (!qco.qubit) {
              %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
              scf.yield %a1 : !qco.qubit
            } loc("offending")
            return %r : !qco.qubit
          })mlir"},
        NormalFormCase{"DynamicExtraction", R"mlir(
          func.func @main(%i: index) {
            %c2 = arith.constant 2 : index
            %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
            %r1, %q = qtensor.extract %r[%i] : tensor<2x!qco.qubit>
                loc("offending")
            %q1, %m = pbc.ppm Z %q : !qco.qubit
            %r2 = qtensor.insert %q1 into %r1[%i] : tensor<2x!qco.qubit>
            qtensor.dealloc %r2 : tensor<2x!qco.qubit>
            return
          })mlir"}),
    [](const testing::TestParamInfo<NormalFormCase>& info) {
      return std::string(info.param.name);
    });

} // namespace
