/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"

#include "Export/CircuitJSON.h"
#include "IR/PBCDialect.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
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
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

using namespace mlir;
namespace json = llvm::json;

namespace {

class CircuitJSONTest : public testing::Test {
protected:
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<arith::ArithDialect, cbit::CBitDialect, func::FuncDialect,
                    mqt::MQTDialect, pbc::PBCDialect, qco::QCODialect,
                    qtensor::QTensorDialect>();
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

  /// Exports @p source and returns the parsed JSON. Fails the test if the
  /// export fails or does not write valid JSON.
  json::Value exportValid(StringRef source) {
    auto moduleOp = parseValid(source);
    if (!moduleOp) {
      return nullptr;
    }
    std::string text;
    llvm::raw_string_ostream os(text);
    EXPECT_TRUE(succeeded(pbc::exportCircuitJSON(*moduleOp, "test", os)));
    auto value = json::parse(text);
    if (!value) {
      ADD_FAILURE() << llvm::toString(value.takeError()) << "\n" << text;
      return nullptr;
    }
    return std::move(*value);
  }

  MLIRContext context;
};

} // namespace

/// Returns the complete file for the given members. The stage is "test".
static json::Value makeCircuitFile(json::Value qubitRegisters,
                                   json::Value clbitRegisters,
                                   double globalPhase, json::Value operations) {
  return json::Object{
      {"format", "pbc-harness-circuit"},
      {"version", 1},
      {"stage", "test"},
      {"qubit_registers", std::move(qubitRegisters)},
      {"clbit_registers", std::move(clbitRegisters)},
      {"global_phase", globalPhase},
      {"operations", std::move(operations)},
  };
}

static json::Value makeRegister(StringRef name, int64_t size) {
  return json::Object{{"name", name}, {"size", size}};
}

static json::Value makeBit(StringRef reg, int64_t index) {
  return json::Array{reg, index};
}

static json::Value makeRotation(StringRef paulis, json::Value qubits,
                                int64_t sign, int64_t angleExponent) {
  return json::Object{
      {"kind", "ppr"},
      {"paulis", paulis},
      {"qubits", std::move(qubits)},
      {"sign", sign},
      {"angle_exponent", angleExponent},
  };
}

static json::Value makeMeasurement(StringRef paulis, json::Value qubits,
                                   int64_t sign, json::Value clbit) {
  return json::Object{
      {"kind", "ppm"},
      {"paulis", paulis},
      {"qubits", std::move(qubits)},
      {"sign", sign},
      {"clbit", std::move(clbit)},
  };
}

static std::string formatJSON(const json::Value& value) {
  return llvm::formatv("{0:2}", value).str();
}

// The letters of the product stay in operand order, and each qubit is the slot
// that it was extracted from, not the order of extraction.
TEST_F(CircuitJSONTest, ExportsRotations) {
  auto actual = exportValid(R"mlir(
    func.func @main() attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %q = qtensor.alloc(%c3) {mqt.register_name = "q"} : tensor<3x!qco.qubit>
      %t0, %b0 = qtensor.extract %q[%c1] : tensor<3x!qco.qubit>
      %t1, %a0 = qtensor.extract %t0[%c0] : tensor<3x!qco.qubit>
      %b1, %a1 = pbc.ppr ZX pi_8 %b0, %a0 : !qco.qubit, !qco.qubit
      %t2, %c0q = qtensor.extract %t1[%c2] : tensor<3x!qco.qubit>
      %a2, %b2, %c1q = pbc.ppr XIZ -pi_2 %a1, %b1, %c0q
          : !qco.qubit, !qco.qubit, !qco.qubit
      %c2q = pbc.ppr Y pi_16 %c1q : !qco.qubit
      %t3 = qtensor.insert %a2 into %t2[%c0] : tensor<3x!qco.qubit>
      %t4 = qtensor.insert %b2 into %t3[%c1] : tensor<3x!qco.qubit>
      %t5 = qtensor.insert %c2q into %t4[%c2] : tensor<3x!qco.qubit>
      qtensor.dealloc %t5 : tensor<3x!qco.qubit>
      return
    })mlir");
  auto expected = makeCircuitFile(
      {makeRegister("q", 3)}, {}, 0.0,
      {
          makeRotation("ZX", {makeBit("q", 1), makeBit("q", 0)}, 1, 3),
          makeRotation("XIZ",
                       {makeBit("q", 0), makeBit("q", 1), makeBit("q", 2)}, -1,
                       1),
          makeRotation("Y", {makeBit("q", 2)}, 1, 4),
      });
  EXPECT_EQ(actual, expected) << formatJSON(actual);
}

// Registers keep their order of allocation. A register without a name gets
// the first free name, so the scalar qubit skips the name `q1` of a later
// register. A qubit that the program inserts and extracts again keeps its
// slot.
TEST_F(CircuitJSONTest, ExportsRegisters) {
  auto actual = exportValid(R"mlir(
    func.func @main() attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %a = qtensor.alloc(%c2) {mqt.register_name = "a"} : tensor<2x!qco.qubit>
      %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
      %s0 = qco.alloc : !qco.qubit
      %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %n = qtensor.alloc(%c1) {mqt.register_name = "q1"} : tensor<1x!qco.qubit>
      %r1, %r_1 = qtensor.extract %r[%c1] : tensor<2x!qco.qubit>
      %a1, %a_1 = qtensor.extract %a[%c1] : tensor<2x!qco.qubit>
      %a2, %a_0 = qtensor.extract %a1[%c0] : tensor<2x!qco.qubit>
      %x:3 = pbc.ppr ZXY pi_8 %r_1, %a_0, %s0
          : !qco.qubit, !qco.qubit, !qco.qubit
      %a3 = qtensor.insert %a_1 into %a2[%c1] : tensor<2x!qco.qubit>
      %a4, %a_1b = qtensor.extract %a3[%c1] : tensor<2x!qco.qubit>
      %y:2 = pbc.ppr XZ pi_8 %a_1b, %x#0 : !qco.qubit, !qco.qubit
      %a5 = qtensor.insert %y#0 into %a4[%c1] : tensor<2x!qco.qubit>
      %a6 = qtensor.insert %x#1 into %a5[%c0] : tensor<2x!qco.qubit>
      qtensor.dealloc %a6 : tensor<2x!qco.qubit>
      %r2 = qtensor.insert %y#1 into %r1[%c1] : tensor<2x!qco.qubit>
      qtensor.dealloc %r2 : tensor<2x!qco.qubit>
      qco.sink %x#2 : !qco.qubit
      qtensor.dealloc %n : tensor<1x!qco.qubit>
      return
    })mlir");
  auto expected = makeCircuitFile(
      {
          makeRegister("a", 2),
          makeRegister("q0", 2),
          makeRegister("q2", 1),
          makeRegister("q1", 1),
      },
      {makeRegister("c0", 1)}, 0.0,
      {
          makeRotation("ZXY",
                       {makeBit("q0", 1), makeBit("a", 0), makeBit("q2", 0)}, 1,
                       3),
          makeRotation("XZ", {makeBit("a", 1), makeBit("q0", 1)}, 1, 3),
      });
  EXPECT_EQ(actual, expected) << formatJSON(actual);
}

// The outcome goes to the bit of its cbit.store. The classical register may
// be allocated after the measurement.
TEST_F(CircuitJSONTest, ExportsMeasurements) {
  auto actual = exportValid(R"mlir(
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %q = qtensor.alloc(%c2) {mqt.register_name = "q"} : tensor<2x!qco.qubit>
      %t0, %q0 = qtensor.extract %q[%c0] : tensor<2x!qco.qubit>
      %t1, %q1 = qtensor.extract %t0[%c1] : tensor<2x!qco.qubit>
      %m1, %m0, %bit = pbc.ppm -XZ %q1, %q0 : !qco.qubit, !qco.qubit
      %c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"}
          : !cbit.reg<2>
      cbit.store %bit, %c[%c1] : !cbit.reg<2>
      %t2 = qtensor.insert %m0 into %t1[%c0] : tensor<2x!qco.qubit>
      %t3 = qtensor.insert %m1 into %t2[%c1] : tensor<2x!qco.qubit>
      qtensor.dealloc %t3 : tensor<2x!qco.qubit>
      return %c : !cbit.reg<2>
    })mlir");
  auto expected = makeCircuitFile(
      {makeRegister("q", 2)}, {makeRegister("c", 2)}, 0.0,
      {
          makeMeasurement("XZ", {makeBit("q", 1), makeBit("q", 0)}, -1,
                          makeBit("c", 1)),
      });
  EXPECT_EQ(actual, expected) << formatJSON(actual);
}

// The `layers` stage of the harness program `clifford-t`, with a second
// global phase.
TEST_F(CircuitJSONTest, ExportsLayersAndGlobalPhase) {
  auto actual = exportValid(R"mlir(
    func.func @main() -> !cbit.reg<3> attributes {mqt.entry_point} {
      %cst = arith.constant -4.4408920985006262E-16 : f64
      %cst_0 = arith.constant 0.25 : f64
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %c0 = arith.constant 0 : index
      %c3 = arith.constant 3 : index
      %q = qtensor.alloc(%c3) {mqt.register_name = "q"} : tensor<3x!qco.qubit>
      %c = cbit.alloc(#cbit.init<undefined>) {mqt.register_name = "c"} : !cbit.reg<3>
      %qs, %q_0 = qtensor.extract %q[%c0] : tensor<3x!qco.qubit>
      %qs_1, %q_2 = qtensor.extract %qs[%c1] : tensor<3x!qco.qubit>
      %qs_3, %q_4 = qtensor.extract %qs_1[%c2] : tensor<3x!qco.qubit>
      qco.gphase(%cst)
      %q_5, %q_6, %q_7 = pbc.layer (%q_18 = %q_2, %q_19 = %q_0, %q_20 = %q_4) {
        %q_21, %q_22 = pbc.ppr ZX pi_8 %q_18, %q_19 : !qco.qubit, !qco.qubit
        %q_23 = pbc.ppr Z pi_8 %q_20 : !qco.qubit
        pbc.yield %q_21, %q_22, %q_23 : !qco.qubit, !qco.qubit, !qco.qubit
      } : {!qco.qubit, !qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit, !qco.qubit}
      %q_8, %q_9 = pbc.layer (%q_18 = %q_5, %q_19 = %q_7) {
        %q_20 = pbc.ppr X pi_8 %q_18 : !qco.qubit
        %q_21 = pbc.ppr X pi_8 %q_19 : !qco.qubit
        pbc.yield %q_20, %q_21 : !qco.qubit, !qco.qubit
      } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
      qco.gphase(%cst_0)
      %q_10, %b = pbc.ppm X %q_6 : !qco.qubit
      cbit.store %b, %c[%c0] : !cbit.reg<3>
      %q_11, %b_12 = pbc.ppm X %q_8 : !qco.qubit
      cbit.store %b_12, %c[%c1] : !cbit.reg<3>
      %q_13, %b_14 = pbc.ppm X %q_9 : !qco.qubit
      cbit.store %b_14, %c[%c2] : !cbit.reg<3>
      %qs_15 = qtensor.insert %q_10 into %qs_3[%c0] : tensor<3x!qco.qubit>
      %qs_16 = qtensor.insert %q_11 into %qs_15[%c1] : tensor<3x!qco.qubit>
      %qs_17 = qtensor.insert %q_13 into %qs_16[%c2] : tensor<3x!qco.qubit>
      qtensor.dealloc %qs_17 : tensor<3x!qco.qubit>
      return %c : !cbit.reg<3>
    })mlir");
  auto layer = [](json::Value members) -> json::Value {
    return json::Object{{"kind", "layer"}, {"operations", std::move(members)}};
  };
  auto expected = makeCircuitFile(
      {makeRegister("q", 3)}, {makeRegister("c", 3)},
      -4.4408920985006262E-16 + 0.25,
      {
          layer({
              makeRotation("ZX", {makeBit("q", 1), makeBit("q", 0)}, 1, 3),
              makeRotation("Z", {makeBit("q", 2)}, 1, 3),
          }),
          layer({
              makeRotation("X", {makeBit("q", 1)}, 1, 3),
              makeRotation("X", {makeBit("q", 2)}, 1, 3),
          }),
          makeMeasurement("X", {makeBit("q", 0)}, 1, makeBit("c", 0)),
          makeMeasurement("X", {makeBit("q", 1)}, 1, makeBit("c", 1)),
          makeMeasurement("X", {makeBit("q", 2)}, 1, makeBit("c", 2)),
      });
  EXPECT_EQ(actual, expected) << formatJSON(actual);
}

//===----------------------------------------------------------------------===//
// Rejected input
//===----------------------------------------------------------------------===//

namespace {

struct CircuitJSONRejectedCase {
  const char* name;
  /// A program with one unsupported construct. Its diagnostic must be at
  /// `loc("offending")`.
  const char* source;
};

class CircuitJSONRejectedTest
    : public CircuitJSONTest,
      public testing::WithParamInterface<CircuitJSONRejectedCase> {};

} // namespace

TEST_P(CircuitJSONRejectedTest, FailsWithOneDiagnosticAndNoOutput) {
  auto moduleOp = parseValid(GetParam().source);
  ASSERT_TRUE(moduleOp);
  std::string diagnostics;
  unsigned numDiagnostics = 0;
  bool onOffendingOp = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str() + "\n";
    ++numDiagnostics;
    if (auto name = dyn_cast<NameLoc>(diagnostic.getLocation())) {
      onOffendingOp |= name.getName() == "offending";
    }
    return success();
  });
  std::string text;
  llvm::raw_string_ostream os(text);
  EXPECT_TRUE(failed(pbc::exportCircuitJSON(*moduleOp, "test", os)));
  EXPECT_EQ(numDiagnostics, 1U) << diagnostics;
  EXPECT_TRUE(onOffendingOp) << diagnostics;
  EXPECT_TRUE(text.empty()) << text;
}

INSTANTIATE_TEST_SUITE_P(
    CircuitJSON, CircuitJSONRejectedTest,
    testing::Values(CircuitJSONRejectedCase{"QCOGate", R"mlir(
          func.func @main() attributes {mqt.entry_point} {
            %a0 = qco.alloc : !qco.qubit
            %a1 = qco.h %a0 : !qco.qubit loc("offending")
            qco.sink %a1 : !qco.qubit
            return
          })mlir"},
                    // Only `arith.constant` is supported, so a computed global
                    // phase fails at the operation that computes it.
                    CircuitJSONRejectedCase{"ComputedGlobalPhase", R"mlir(
          func.func @main() attributes {mqt.entry_point} {
            %x = arith.constant 0.5 : f64
            %y = arith.addf %x, %x : f64 loc("offending")
            qco.gphase(%y)
            return
          })mlir"},
                    // A function argument could be a dynamic register index.
                    CircuitJSONRejectedCase{"EntryArguments", R"mlir(
          func.func @main(%i: index) attributes {mqt.entry_point} {
            %c1 = arith.constant 1 : index
            %q = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
            %t0, %a0 = qtensor.extract %q[%i] : tensor<1x!qco.qubit>
            %t1 = qtensor.insert %a0 into %t0[%i] : tensor<1x!qco.qubit>
            qtensor.dealloc %t1 : tensor<1x!qco.qubit>
            return
          } loc("offending"))mlir"},
                    CircuitJSONRejectedCase{"OutcomeFeedsIf", R"mlir(
          func.func @main() attributes {mqt.entry_point} {
            %a0 = qco.alloc : !qco.qubit
            %b0 = qco.alloc : !qco.qubit
            %a1, %m = pbc.ppm Z %a0 : !qco.qubit loc("offending")
            %b1 = qco.if %m args(%t = %b0) -> !qco.qubit {
              %x = qco.x %t : !qco.qubit
              qco.yield %x : !qco.qubit
            } else args(%t = %b0) {
              qco.yield %t : !qco.qubit
            }
            qco.sink %a1 : !qco.qubit
            qco.sink %b1 : !qco.qubit
            return
          })mlir"},
                    CircuitJSONRejectedCase{"UnusedOutcome", R"mlir(
          func.func @main() attributes {mqt.entry_point} {
            %a0 = qco.alloc : !qco.qubit
            %a1, %m = pbc.ppm Z %a0 : !qco.qubit loc("offending")
            qco.sink %a1 : !qco.qubit
            return
          })mlir"},
                    CircuitJSONRejectedCase{"AllIdentityMeasurement", R"mlir(
          func.func @main() attributes {mqt.entry_point} {
            %c0 = arith.constant 0 : index
            %a0 = qco.alloc : !qco.qubit
            %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
            %a1, %m = pbc.ppm -I %a0 : !qco.qubit loc("offending")
            cbit.store %m, %c[%c0] : !cbit.reg<1>
            qco.sink %a1 : !qco.qubit
            return
          })mlir"},
                    CircuitJSONRejectedCase{"StoreOfConstant", R"mlir(
          func.func @main() attributes {mqt.entry_point} {
            %c0 = arith.constant 0 : index
            %true = arith.constant true
            %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
            cbit.store %true, %c[%c0] : !cbit.reg<1> loc("offending")
            return
          })mlir"}),
    [](const testing::TestParamInfo<CircuitJSONRejectedCase>& info) {
      return std::string(info.param.name);
    });
