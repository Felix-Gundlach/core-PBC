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
#include "ExactUnitaryTest.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "OutcomeSimulator.h"
#include "Support/IRVerification.h"
#include "Transforms/Passes.h"
#include "Transforms/ReduceLayers.h"
#include "Transforms/RotationMotion.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <utility>

using namespace mlir;
using namespace mlir::pbc;
using mlir::pbc::test::Distribution;
using mlir::pbc::test::expectSameDistribution;
using mlir::pbc::test::simulateOutcomes;

static func::FuncOp mainOf(ModuleOp moduleOp) {
  return moduleOp.lookupSymbol<func::FuncOp>("main");
}

/// Returns the number of rotations of `@main` with the angle exponent
/// @p exponent.
static size_t countRotations(ModuleOp moduleOp, uint64_t exponent) {
  auto summary = summarizeLayers(mainOf(moduleOp));
  EXPECT_TRUE(succeeded(summary));
  if (failed(summary)) {
    return 0;
  }
  const auto it = summary->rotationsPerExponent.find(exponent);
  return it == summary->rotationsPerExponent.end() ? 0 : it->second;
}

static LogicalResult runPass(ModuleOp moduleOp, std::unique_ptr<Pass> pass) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(std::move(pass));
  return pm.run(moduleOp);
}

static std::string printReduced(ModuleOp moduleOp) {
  std::string text;
  llvm::raw_string_ostream os(text);
  moduleOp.print(os);
  return text;
}

/// Expects that the pass that @p createPass returns does not change
/// @p moduleOp.
static void
expectPassKeepsIR(ModuleOp moduleOp,
                  function_ref<std::unique_ptr<Pass>()> createPass) {
  OwningOpRef<ModuleOp> again = moduleOp.clone();
  ASSERT_TRUE(succeeded(runPass(*again, createPass())));
  EXPECT_TRUE(areModulesStructurallyEquivalent(*again, moduleOp))
      << "before the pass:\n"
      << printReduced(moduleOp) << "\nafter the pass:\n"
      << printReduced(*again);
}

/// Expects that @p moduleOp is valid and in normal form.
static void expectValidNormalForm(ModuleOp moduleOp) {
  EXPECT_TRUE(succeeded(verify(moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
  EXPECT_TRUE(succeeded(verifyNormalForm(moduleOp)));
}

/// Expects that @p moduleOp is in layered normal form and that each
/// `pbc.layer` holds one fixed-point layer, in layer order.
static void expectFixedPointLayers(ModuleOp moduleOp) {
  expectValidNormalForm(moduleOp);
  EXPECT_TRUE(succeeded(verifyLayeredNormalForm(moduleOp)));
  func::FuncOp main = mainOf(moduleOp);
  auto layering = computeRotationLayering(main);
  ASSERT_TRUE(succeeded(layering));
  SmallVector<LayerOp> layers =
      llvm::to_vector(main.getBody().front().getOps<LayerOp>());
  ASSERT_EQ(layers.size(), layering->layers.size());
  for (auto [layer, indices] : llvm::zip_equal(layers, layering->layers)) {
    EXPECT_EQ(llvm::to_vector(layer.getMembers()),
              llvm::map_to_vector(
                  indices, [&](unsigned i) { return layering->rotations[i]; }));
  }
}

/// Expects that @p moduleOp has the properties of a `pbc-reduce-layers`
/// result: it holds the fixed-point layers, and neither a second run nor
/// `pbc-group-layers` changes it.
static void expectReduced(ModuleOp moduleOp) {
  expectFixedPointLayers(moduleOp);
  expectPassKeepsIR(moduleOp, [] { return createReduceLayers(); });
  expectPassKeepsIR(moduleOp, [] { return createGroupLayers(); });
}

/// Expects that @p moduleOp has the properties of a `pbc-group-layers`
/// result: it holds the fixed-point layers, and a second run does not change
/// it.
static void expectGrouped(ModuleOp moduleOp) {
  expectFixedPointLayers(moduleOp);
  expectPassKeepsIR(moduleOp, [] { return createGroupLayers(); });
}

/// Splits each `pbc.layer` of `@main` into one layer for each member, which
/// keeps layered normal form but is not the fixed point.
///
/// \returns True if a layer had more than one member.
static bool splitIntoRotationLayers(ModuleOp moduleOp) {
  IRRewriter rewriter(moduleOp.getContext());
  bool split = false;
  for (LayerOp layer :
       llvm::to_vector(mainOf(moduleOp).getBody().front().getOps<LayerOp>())) {
    SmallVector<unsigned> parts(layer.getNumMembers());
    std::iota(parts.begin(), parts.end(), 0U);
    split |= parts.size() > 1;
    EXPECT_TRUE(succeeded(splitLayer(layer, parts, rewriter)));
  }
  return split;
}

namespace {

class LayerReductionTest : public testing::Test {
protected:
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<arith::ArithDialect, func::FuncDialect, PBCDialect,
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

  /// Reduces @p moduleOp and checks the result against the outcome oracle.
  ///
  /// The same program, grouped and then split into one layer per rotation,
  /// must reach the same rotation counts and the same distribution.
  ///
  /// \returns The reduction counts of `@main`.
  static FailureOr<LayerReductionCounts> expectSameOutcomes(ModuleOp moduleOp) {
    auto expected = simulateOutcomes(moduleOp);
    auto expectSame = [&](ModuleOp result) {
      auto actual = simulateOutcomes(result);
      EXPECT_TRUE(expected && actual);
      if (expected && actual) {
        expectSameDistribution(*expected, *actual);
      }
    };
    OwningOpRef<ModuleOp> split = moduleOp.clone();
    EXPECT_TRUE(succeeded(runPass(*split, createGroupLayers())));
    const bool notFixedPoint = splitIntoRotationLayers(*split);
    EXPECT_TRUE(succeeded(verifyLayeredNormalForm(*split)));

    auto counts = reduceLayers(mainOf(moduleOp));
    EXPECT_TRUE(succeeded(counts));
    expectReduced(moduleOp);
    expectSame(moduleOp);
    if (succeeded(counts)) {
      EXPECT_LE(counts->numRotationsAfter, counts->numRotationsBefore);
      EXPECT_LE(counts->numLayersAfter, counts->numLayersBefore);
      // The flat input is grouped first.
      EXPECT_GE(counts->numRegroups, 1U);
    }

    SCOPED_TRACE("one layer per rotation");
    auto splitCounts = reduceLayers(mainOf(*split));
    EXPECT_TRUE(succeeded(splitCounts));
    expectReduced(*split);
    expectSame(*split);
    if (succeeded(counts) && succeeded(splitCounts)) {
      EXPECT_GE(splitCounts->numRegroups, notFixedPoint ? 1U : 0U);
      auto summary = summarizeLayers(mainOf(moduleOp));
      auto splitSummary = summarizeLayers(mainOf(*split));
      EXPECT_TRUE(succeeded(summary) && succeeded(splitSummary));
      if (succeeded(summary) && succeeded(splitSummary)) {
        EXPECT_EQ(splitSummary->rotationsPerExponent,
                  summary->rotationsPerExponent);
        EXPECT_EQ(splitSummary->rotationsPerLayer, summary->rotationsPerLayer);
      }
    }
    return counts;
  }

  MLIRContext context;
};

//===----------------------------------------------------------------------===//
// Programs from QCO
//===----------------------------------------------------------------------===//

// After absorption, both T gates are X rotations on a, because a T gate on the
// control commutes with the CNOT. They merge into a π/4 rotation, which the
// measurements absorb.
TEST_F(LayerReductionTest, ConvertedCircuitLosesBothTGates) {
  auto moduleOp = parseValid(R"mlir(
    func.func @main() -> (i1, i1) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
      %r1, %a = qtensor.extract %r[%c0] : tensor<2x!qco.qubit>
      %r2, %b = qtensor.extract %r1[%c1] : tensor<2x!qco.qubit>
      %a1 = qco.h %a : !qco.qubit
      %a2 = qco.t %a1 : !qco.qubit
      %a3, %b1 = qco.ctrl(%a2) targets(%t = %b) {
        %x = qco.x %t : !qco.qubit
        qco.yield %x : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      %a4 = qco.t %a3 : !qco.qubit
      %a5, %m0 = qco.measure %a4 : !qco.qubit
      %b2, %m1 = qco.measure %b1 : !qco.qubit
      %r3 = qtensor.insert %a5 into %r2[%c0] : tensor<2x!qco.qubit>
      %r4 = qtensor.insert %b2 into %r3[%c1] : tensor<2x!qco.qubit>
      qtensor.dealloc %r4 : tensor<2x!qco.qubit>
      return %m0, %m1 : i1, i1
    })mlir");
  ASSERT_TRUE(moduleOp);
  PassManager pm(&context);
  pm.addPass(createQCOToPBC());
  pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
  pm.addPass(createAbsorbCliffordRotations());
  ASSERT_TRUE(succeeded(pm.run(*moduleOp)));
  ASSERT_TRUE(succeeded(verifyNormalForm(*moduleOp)));
  EXPECT_EQ(countRotations(*moduleOp, 3), 2U);

  auto counts = expectSameOutcomes(*moduleOp);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->numMerges, 1U);
  EXPECT_EQ(countRotations(*moduleOp, 3), 0U);
  auto distribution = simulateOutcomes(*moduleOp);
  ASSERT_TRUE(distribution);
  for (const auto& [key, probability] : *distribution) {
    EXPECT_LT(probability, 1.0 - 1e-6) << "outcome " << key;
  }
}

//===----------------------------------------------------------------------===//
// Merges
//===----------------------------------------------------------------------===//

struct MergeCase {
  const char* name;
  const char* source;
  /// The number of rotations for each angle exponent after the pass.
  std::map<uint64_t, size_t> rotationsAfter;
  size_t numMerges;
};

class LayerReductionMergeTest : public LayerReductionTest,
                                public testing::WithParamInterface<MergeCase> {
};

TEST_P(LayerReductionMergeTest, KeepsOutcomeDistribution) {
  auto moduleOp = parseValid(GetParam().source);
  ASSERT_TRUE(moduleOp);
  auto counts = expectSameOutcomes(*moduleOp);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->numMerges, GetParam().numMerges);
  EXPECT_EQ(counts->numSkippedMerges, 0U);
  auto summary = summarizeLayers(mainOf(*moduleOp));
  ASSERT_TRUE(succeeded(summary));
  EXPECT_EQ(summary->rotationsPerExponent, GetParam().rotationsAfter);
}

INSTANTIATE_TEST_SUITE_P(
    PBC, LayerReductionMergeTest,
    testing::Values(
        // ZZ, XX, and ZZ commute, so the ZZ pair merges across XX on shared
        // wires. The T count drops from 3 to 1.
        MergeCase{"MergesAcrossCommutingRotation",
                  R"mlir(
          func.func @main() -> (i1, i1) {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a1, %b1 = pbc.ppr ZZ pi_8 %a, %b : !qco.qubit, !qco.qubit
            %a2, %b2 = pbc.ppr XX pi_8 %a1, %b1 : !qco.qubit, !qco.qubit
            %a3, %b3 = pbc.ppr ZZ pi_8 %a2, %b2 : !qco.qubit, !qco.qubit
            %a4, %m0 = pbc.ppm X %a3 : !qco.qubit
            %b4, %m1 = pbc.ppm Y %b3 : !qco.qubit
            qco.sink %a4 : !qco.qubit
            qco.sink %b4 : !qco.qubit
            return %m0, %m1 : i1, i1
          })mlir",
                  {{3, 1}},
                  1},
        // Three Z rotations give −π/8 and a π/2 rotation, which flips the
        // sign of the X rotation and of the Y measurement. The Y measurement
        // detects a wrong sign.
        MergeCase{"PauliRemainderFlipsSigns",
                  R"mlir(
          func.func @main() -> i1 {
            %q = qco.alloc : !qco.qubit
            %q0 = pbc.ppr Y pi_8 %q : !qco.qubit
            %q1 = pbc.ppr Z pi_8 %q0 : !qco.qubit
            %q2 = pbc.ppr Z pi_8 %q1 : !qco.qubit
            %q3 = pbc.ppr Z pi_8 %q2 : !qco.qubit
            %q4 = pbc.ppr X pi_8 %q3 : !qco.qubit
            %q5, %m = pbc.ppm Y %q4 : !qco.qubit
            qco.sink %q5 : !qco.qubit
            return %m : i1
          })mlir",
                  {{3, 3}},
                  1},
        // Round 1 merges the Z pair. Absorbing the π/4 rotation turns X into
        // −Y, which round 2 cancels against the first Y. The T count drops
        // from 4 to 0.
        MergeCase{"SecondRoundCancels",
                  R"mlir(
          func.func @main() -> i1 {
            %q = qco.alloc : !qco.qubit
            %q1 = pbc.ppr Y pi_8 %q : !qco.qubit
            %q2 = pbc.ppr Z pi_8 %q1 : !qco.qubit
            %q3 = pbc.ppr Z pi_8 %q2 : !qco.qubit
            %q4 = pbc.ppr X pi_8 %q3 : !qco.qubit
            %q5, %m = pbc.ppm Z %q4 : !qco.qubit
            qco.sink %q5 : !qco.qubit
            return %m : i1
          })mlir",
                  {},
                  2},
        // π/8 + π/16 gives π/4 and −π/16. The register slot ends at the
        // deallocation.
        MergeCase{"MixedExponents",
                  R"mlir(
          func.func @main() -> i1 {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %r = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
            %r1, %q = qtensor.extract %r[%c0] : tensor<1x!qco.qubit>
            %q0 = pbc.ppr X pi_8 %q : !qco.qubit
            %q1 = pbc.ppr Z pi_8 %q0 : !qco.qubit
            %q2 = pbc.ppr Z pi_16 %q1 : !qco.qubit
            %q3, %m = pbc.ppm X %q2 : !qco.qubit
            %r2 = qtensor.insert %q3 into %r1[%c0] : tensor<1x!qco.qubit>
            qtensor.dealloc %r2 : tensor<1x!qco.qubit>
            return %m : i1
          })mlir",
                  {{3, 1}, {4, 1}},
                  1}),
    [](const testing::TestParamInfo<MergeCase>& info) {
      return std::string(info.param.name);
    });

// Merges without a Clifford rotation keep the unitary, including global
// phase: opposite signs cancel, two π/16 rotations give π/8, and eight π/8
// rotations give P_π = −I.
TEST_F(LayerReductionTest, MergesWithoutCliffordPartKeepUnitary) {
  static constexpr const char* SOURCE = R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
      %a2, %b1 = pbc.ppr ZX pi_16 %a1, %b : !qco.qubit, !qco.qubit
      %a3 = pbc.ppr Z -pi_8 %a2 : !qco.qubit
      %a4, %b2 = pbc.ppr ZX pi_16 %a3, %b1 : !qco.qubit, !qco.qubit
      %b3 = pbc.ppr Y pi_8 %b2 : !qco.qubit
      %b4 = pbc.ppr Y pi_8 %b3 : !qco.qubit
      %b5 = pbc.ppr Y pi_8 %b4 : !qco.qubit
      %b6 = pbc.ppr Y pi_8 %b5 : !qco.qubit
      %b7 = pbc.ppr Y pi_8 %b6 : !qco.qubit
      %b8 = pbc.ppr Y pi_8 %b7 : !qco.qubit
      %b9 = pbc.ppr Y pi_8 %b8 : !qco.qubit
      %b10 = pbc.ppr Y pi_8 %b9 : !qco.qubit
      return %a4, %b10 : !qco.qubit, !qco.qubit
    })mlir";
  auto moduleOp = parseValid(SOURCE);
  auto original = parseValid(SOURCE);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(original);
  auto counts = reduceLayers(mainOf(*moduleOp));
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->numRotationsBefore, 12U);
  EXPECT_EQ(counts->numRotationsAfter, 1U);
  EXPECT_EQ(counts->numMerges, 3U);
  EXPECT_EQ(countRotations(*moduleOp, 3), 1U);
  expectReduced(*moduleOp);
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 2);
}

// pbc-group-layers keeps the unitary and does not merge the two X rotations on
// b, although they share a layer. The naive partition needs four layers.
TEST_F(LayerReductionTest, GroupingKeepsUnitary) {
  static constexpr const char* SOURCE = R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
      %b0 = pbc.ppr X pi_8 %b : !qco.qubit
      %b1 = pbc.ppr X pi_8 %b0 : !qco.qubit
      %a2, %b2 = pbc.ppr XZ pi_8 %a1, %b1 : !qco.qubit, !qco.qubit
      %a3 = pbc.ppr Z pi_8 %a2 : !qco.qubit
      %b3 = pbc.ppr Z pi_8 %b2 : !qco.qubit
      %b4 = pbc.ppr X pi_8 %b3 : !qco.qubit
      return %a3, %b4 : !qco.qubit, !qco.qubit
    })mlir";
  auto moduleOp = parseValid(SOURCE);
  auto original = parseValid(SOURCE);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(original);
  auto before = summarizeLayers(mainOf(*moduleOp));
  ASSERT_TRUE(succeeded(before));
  EXPECT_EQ(before->numNaiveLayers, 4U);
  ASSERT_TRUE(succeeded(runPass(*moduleOp, createGroupLayers())));
  expectGrouped(*moduleOp);
  auto after = summarizeLayers(mainOf(*moduleOp));
  ASSERT_TRUE(succeeded(after));
  EXPECT_EQ(after->getNumRotations(), 7U);
  EXPECT_EQ(after->rotationsPerLayer, (SmallVector<size_t>{3, 2, 2}));
  EXPECT_EQ(after->numLayerOps, 3U);
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 2);

  // pbc-inline-layers flattens the layers in layer order.
  ASSERT_TRUE(succeeded(runPass(*moduleOp, createInlineLayers())));
  expectValidNormalForm(*moduleOp);
  auto layering = computeRotationLayering(mainOf(*moduleOp));
  ASSERT_TRUE(succeeded(layering));
  EXPECT_EQ(layering->naiveLayerOf, layering->layerOf);
  EXPECT_TRUE(mainOf(*moduleOp).getBody().front().getOps<LayerOp>().empty());
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 2);
}

// The function returns the qubit, so the π/4 rotation of the sum cannot be
// absorbed. Both rotations stay in one layer.
TEST_F(LayerReductionTest, SkipsMergeOnReturnedQubit) {
  static constexpr const char* SOURCE = R"mlir(
    func.func @main(%q: !qco.qubit) -> !qco.qubit {
      %q1 = pbc.ppr Z pi_8 %q : !qco.qubit
      %q2 = pbc.ppr Z pi_8 %q1 : !qco.qubit
      return %q2 : !qco.qubit
    })mlir";
  auto moduleOp = parseValid(SOURCE);
  auto original = parseValid(SOURCE);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(original);
  auto counts = reduceLayers(mainOf(*moduleOp));
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->numMerges, 0U);
  EXPECT_EQ(counts->numSkippedMerges, 1U);
  EXPECT_EQ(counts->numRotationsAfter, 2U);
  expectReduced(*moduleOp);
  auto layers = mainOf(*moduleOp).getBody().front().getOps<LayerOp>();
  ASSERT_EQ(llvm::range_size(layers), 1U);
  EXPECT_EQ((*layers.begin()).getNumMembers(), 2U);
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 1);
}

//===----------------------------------------------------------------------===//
// Unsupported input
//===----------------------------------------------------------------------===//

struct ReductionRejectionCase {
  const char* name;
  const char* source;
  /// True if `pbc-group-layers` accepts the source, which then has another
  /// grouping.
  bool groupAccepts;
};

class LayerReductionRejectedTest
    : public LayerReductionTest,
      public testing::WithParamInterface<ReductionRejectionCase> {};

/// Each source marks the operation of the diagnostic with `loc("offending")`.
TEST_P(LayerReductionRejectedTest, ReportsOffendingOperationAndKeepsIR) {
  auto original = parseValid(GetParam().source);
  ASSERT_TRUE(original);
  auto expectRejected = [&](std::unique_ptr<Pass> pass) {
    auto moduleOp = parseValid(GetParam().source);
    ASSERT_TRUE(moduleOp);
    std::string diagnostics;
    bool onOffendingOp = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str() + "\n";
      if (auto name = dyn_cast<NameLoc>(diagnostic.getLocation())) {
        onOffendingOp |= name.getName() == "offending";
      }
      return success();
    });
    EXPECT_TRUE(failed(runPass(*moduleOp, std::move(pass))));
    EXPECT_TRUE(onOffendingOp) << diagnostics;
    EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));
  };
  expectRejected(createReduceLayers());
  if (!GetParam().groupAccepts) {
    expectRejected(createGroupLayers());
    return;
  }
  auto moduleOp = parseValid(GetParam().source);
  ASSERT_TRUE(moduleOp);
  EXPECT_TRUE(succeeded(runPass(*moduleOp, createGroupLayers())));
  expectGrouped(*moduleOp);
}

INSTANTIATE_TEST_SUITE_P(
    PBC, LayerReductionRejectedTest,
    testing::Values(
        // The input must be in normal form.
        ReductionRejectionCase{"CliffordRotation", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %q1 = pbc.layer (%a = %q) {
              %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
              pbc.yield %a1 : !qco.qubit
            } : {!qco.qubit} -> {!qco.qubit}
            %q2 = pbc.ppr X pi_4 %q1 : !qco.qubit loc("offending")
            return %q2 : !qco.qubit
          })mlir",
                               false},
        // The second rotation depends on the first through the register, so
        // the rotations cannot be grouped.
        ReductionRejectionCase{"RegisterRoundTrip", R"mlir(
          func.func @main() -> i1 {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %r = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
            %r1, %q = qtensor.extract %r[%c0] : tensor<1x!qco.qubit>
            %q1 = pbc.ppr Z pi_8 %q : !qco.qubit
            %r2 = qtensor.insert %q1 into %r1[%c0] : tensor<1x!qco.qubit>
            %r3, %p = qtensor.extract %r2[%c0] : tensor<1x!qco.qubit>
            %p1 = pbc.ppr X pi_8 %p : !qco.qubit loc("offending")
            %p2, %m = pbc.ppm Z %p1 : !qco.qubit
            %r4 = qtensor.insert %p2 into %r3[%c0] : tensor<1x!qco.qubit>
            qtensor.dealloc %r4 : tensor<1x!qco.qubit>
            return %m : i1
          })mlir",
                               false},
        // The sink of a must follow every rotation, and the allocation of b
        // must stay after the sink.
        ReductionRejectionCase{"AllocationAfterSink", R"mlir(
          func.func @main() -> i1 {
            %a = qco.alloc : !qco.qubit
            %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
            qco.sink %a1 : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %b1 = pbc.ppr X pi_8 %b : !qco.qubit loc("offending")
            %b2, %m = pbc.ppm Z %b1 : !qco.qubit
            qco.sink %b2 : !qco.qubit
            return %m : i1
          })mlir",
                               false},
        // pbc-reduce-layers accepts layers only in layered normal form, in
        // which no operation lies between two layers. pbc-group-layers
        // regroups them.
        ReductionRejectionCase{"OperationBetweenLayers", R"mlir(
          func.func @main() -> (i1, i1) {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %r = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
            %a = qco.alloc : !qco.qubit
            %a1 = pbc.layer (%x = %a) {
              %x1 = pbc.ppr Z pi_8 %x : !qco.qubit
              pbc.yield %x1 : !qco.qubit
            } : {!qco.qubit} -> {!qco.qubit}
            %r1, %b = qtensor.extract %r[%c0] : tensor<1x!qco.qubit>
                loc("offending")
            %a2, %b1 = pbc.layer (%x = %a1, %y = %b) {
              %x1, %y1 = pbc.ppr XX pi_8 %x, %y : !qco.qubit, !qco.qubit
              pbc.yield %x1, %y1 : !qco.qubit, !qco.qubit
            } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
            %a3, %m0 = pbc.ppm Z %a2 : !qco.qubit
            %b2, %m1 = pbc.ppm Z %b1 : !qco.qubit
            qco.sink %a3 : !qco.qubit
            %r2 = qtensor.insert %b2 into %r1[%c0] : tensor<1x!qco.qubit>
            qtensor.dealloc %r2 : tensor<1x!qco.qubit>
            return %m0, %m1 : i1, i1
          })mlir",
                               true}),
    [](const testing::TestParamInfo<ReductionRejectionCase>& info) {
      return std::string(info.param.name);
    });

} // namespace

//===----------------------------------------------------------------------===//
// Random programs
//===----------------------------------------------------------------------===//

namespace {

struct RandomRotation {
  SmallVector<unsigned> qubits;
  SmallVector<Pauli> letters;
  Sign sign;
  uint64_t exponent;
};

struct RandomProgram {
  unsigned numQubits;
  SmallVector<RandomRotation> rotations;
  /// The letter of the final measurement of each qubit.
  SmallVector<Pauli> measured;
};

} // namespace

/// Returns true if two random rotations anticommute.
///
/// This counts the shared qubits on which both letters are not I and differ,
/// independently of `PauliString`.
static bool anticommute(const RandomRotation& a, const RandomRotation& b) {
  size_t differing = 0;
  for (auto [qa, la] : llvm::zip_equal(a.qubits, a.letters)) {
    for (auto [qb, lb] : llvm::zip_equal(b.qubits, b.letters)) {
      if (qa == qb && la != Pauli::I && lb != Pauli::I && la != lb) {
        ++differing;
      }
    }
  }
  return differing % 2 == 1;
}

/// Returns a random program on three or four qubits with twelve rotations.
///
/// Each rotation acts on a random nonempty subset of the qubits in random
/// order, with random letters from I, X, Y, and Z, a random sign, and
/// `k ∈ {3, 4}`. A third of the rotations repeat an earlier product, so that
/// some layers contain merge groups.
static RandomProgram makeRandomProgram(std::mt19937& rng) {
  static constexpr size_t NUM_ROTATIONS = 12;
  static constexpr std::array LETTERS = {
      Pauli::I,
      Pauli::X,
      Pauli::Y,
      Pauli::Z,
  };
  static constexpr std::array MEASURED = {Pauli::X, Pauli::Y, Pauli::Z};
  // `std::uniform_int_distribution` differs between standard libraries.
  auto random = [&](size_t n) { return static_cast<size_t>(rng() % n); };

  RandomProgram program;
  program.numQubits = 3 + static_cast<unsigned>(random(2));
  for (size_t step = 0; step < NUM_ROTATIONS; ++step) {
    RandomRotation rotation;
    if (step > 0 && random(3) == 0) {
      rotation = program.rotations[random(step)];
    } else {
      // A Fisher–Yates shuffle orders the qubits.
      SmallVector<unsigned> order;
      for (unsigned q = 0; q < program.numQubits; ++q) {
        order.push_back(q);
      }
      for (size_t i = order.size() - 1; i > 0; --i) {
        std::swap(order[i], order[random(i + 1)]);
      }
      const size_t size = 1 + random(program.numQubits);
      for (size_t i = 0; i < size; ++i) {
        rotation.qubits.push_back(order[i]);
        rotation.letters.push_back(LETTERS.at(random(LETTERS.size())));
      }
    }
    rotation.sign = random(2) == 0 ? Sign::Plus : Sign::Minus;
    rotation.exponent = 3 + random(2);
    program.rotations.push_back(std::move(rotation));
  }
  for (unsigned q = 0; q < program.numQubits; ++q) {
    program.measured.push_back(MEASURED.at(random(MEASURED.size())));
  }
  return program;
}

/// Appends the rotations of @p program to the builder's block.
static void buildRotations(OpBuilder& builder, const RandomProgram& program,
                           SmallVector<Value>& qubits) {
  auto loc = builder.getUnknownLoc();
  for (const RandomRotation& rotation : program.rotations) {
    SmallVector<Value> operands = llvm::map_to_vector(
        rotation.qubits, [&](unsigned q) { return qubits[q]; });
    auto op = PPROp::create(builder, loc, operands, rotation.letters,
                            rotation.sign, rotation.exponent);
    for (auto [q, result] :
         llvm::zip_equal(rotation.qubits, op.getQubitsOut())) {
      qubits[q] = result;
    }
  }
}

/// Returns `@main` with qubit arguments that applies the rotations and
/// returns the qubits.
static OwningOpRef<ModuleOp> buildUnitaryProgram(MLIRContext* context,
                                                 const RandomProgram& program) {
  OpBuilder builder(context);
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> moduleOp = ModuleOp::create(loc);
  builder.setInsertionPointToEnd(moduleOp->getBody());
  SmallVector<Type> types(program.numQubits, qco::QubitType::get(context));
  auto main = func::FuncOp::create(builder, loc, "main",
                                   builder.getFunctionType(types, types));
  Block* body = main.addEntryBlock();
  builder.setInsertionPointToStart(body);
  SmallVector<Value> qubits(body->getArguments());
  buildRotations(builder, program, qubits);
  func::ReturnOp::create(builder, loc, qubits);
  return moduleOp;
}

/// Returns `@main` that applies the rotations to fresh qubits and measures
/// each qubit.
///
/// The even qubits come from `qco.alloc` and end with `qco.sink`. The odd
/// qubits are slots of a register that the program deallocates.
static OwningOpRef<ModuleOp>
buildMeasuredProgram(MLIRContext* context, const RandomProgram& program) {
  OpBuilder builder(context);
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> moduleOp = ModuleOp::create(loc);
  builder.setInsertionPointToEnd(moduleOp->getBody());
  auto main = func::FuncOp::create(builder, loc, "main",
                                   builder.getFunctionType({}, {}));
  builder.setInsertionPointToStart(main.addEntryBlock());

  const unsigned numSlots = program.numQubits / 2;
  SmallVector<Value> indices;
  for (unsigned i = 0; i <= numSlots; ++i) {
    indices.push_back(arith::ConstantIndexOp::create(builder, loc, i));
  }
  Value reg = qtensor::AllocOp::create(builder, loc, indices[numSlots]);
  SmallVector<Value> qubits;
  for (unsigned q = 0; q < program.numQubits; ++q) {
    if (q % 2 == 0) {
      qubits.push_back(qco::AllocOp::create(builder, loc).getResult());
    } else {
      auto extract =
          qtensor::ExtractOp::create(builder, loc, reg, indices[q / 2]);
      reg = extract.getOutTensor();
      qubits.push_back(extract.getResult());
    }
  }
  buildRotations(builder, program, qubits);
  SmallVector<Value> outcomes;
  for (unsigned q = 0; q < program.numQubits; ++q) {
    auto measurement = PPMOp::create(builder, loc, ValueRange{qubits[q]},
                                     {program.measured[q]}, Sign::Plus);
    qubits[q] = measurement.getQubitsOut()[0];
    outcomes.push_back(measurement.getResult());
  }
  for (unsigned q = 0; q < program.numQubits; ++q) {
    if (q % 2 == 0) {
      qco::SinkOp::create(builder, loc, qubits[q]);
    } else {
      reg = qtensor::InsertOp::create(builder, loc, qubits[q], reg,
                                      indices[q / 2])
                .getResult();
    }
  }
  qtensor::DeallocOp::create(builder, loc, reg);
  func::ReturnOp::create(builder, loc, outcomes);
  main.setFunctionType(
      builder.getFunctionType({}, ValueRange(outcomes).getTypes()));
  return moduleOp;
}

/// Runs Litinski's algorithm literally (arXiv:1808.02892, Sec. 1).
///
/// It starts from the naive partition and, until the partition no longer
/// changes, moves every rotation of layer `i + 1` that commutes with all
/// rotations of layer `i` to layer `i`.
///
/// \returns The naive and the final layer of each rotation.
static std::pair<SmallVector<unsigned>, SmallVector<unsigned>>
runLitinskiLoop(const RandomProgram& program) {
  const auto& rotations = program.rotations;
  auto commutesWithAll = [&](size_t r, ArrayRef<size_t> layer) {
    return llvm::none_of(layer, [&](size_t other) {
      return anticommute(rotations[r], rotations[other]);
    });
  };
  SmallVector<SmallVector<size_t>> layers;
  for (size_t r = 0; r < rotations.size(); ++r) {
    if (layers.empty() || !commutesWithAll(r, layers.back())) {
      layers.emplace_back();
    }
    layers.back().push_back(r);
  }
  auto layerNumbers = [&] {
    SmallVector<unsigned> layerOf(rotations.size());
    for (auto [number, layer] : llvm::enumerate(layers)) {
      for (const size_t r : layer) {
        layerOf[r] = number;
      }
    }
    return layerOf;
  };
  SmallVector<unsigned> naive = layerNumbers();

  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t i = 0; i + 1 < layers.size(); ++i) {
      SmallVector<size_t> stays;
      for (const size_t r : layers[i + 1]) {
        if (commutesWithAll(r, layers[i])) {
          layers[i].push_back(r);
          changed = true;
        } else {
          stays.push_back(r);
        }
      }
      layers[i + 1] = std::move(stays);
    }
  }
  while (!layers.empty() && layers.back().empty()) {
    layers.pop_back();
  }
  return {naive, layerNumbers()};
}

/// Returns a random order of the rotations that keeps every anticommuting
/// pair in its order.
static SmallVector<size_t> randomValidOrder(const RandomProgram& program,
                                            std::mt19937& rng) {
  const auto& rotations = program.rotations;
  SmallVector<bool> placed(rotations.size(), false);
  SmallVector<size_t> order;
  while (order.size() < rotations.size()) {
    SmallVector<size_t> ready;
    for (size_t j = 0; j < rotations.size(); ++j) {
      bool isReady = !placed[j];
      for (size_t i = 0; isReady && i < j; ++i) {
        isReady = placed[i] || !anticommute(rotations[i], rotations[j]);
      }
      if (isReady) {
        ready.push_back(j);
      }
    }
    const size_t next = ready[rng() % ready.size()];
    placed[next] = true;
    order.push_back(next);
  }
  return order;
}

namespace {

// The analysis matches the literal loop, reordering and grouping keep the
// unitary, and reducing and grouping keep the outcome distribution and reach a
// fixed point.
TEST_F(LayerReductionTest, RandomPrograms) {
  for (uint32_t seed = 0; seed < 40; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    std::mt19937 rng(seed);
    const RandomProgram program = makeRandomProgram(rng);

    auto unitary = buildUnitaryProgram(&context, program);
    ASSERT_TRUE(succeeded(verify(*unitary)));
    auto layering = computeRotationLayering(mainOf(*unitary));
    ASSERT_TRUE(succeeded(layering));
    const auto [naive, fixedPoint] = runLitinskiLoop(program);
    EXPECT_EQ(layering->naiveLayerOf, naive);
    EXPECT_EQ(layering->layerOf, fixedPoint);

    OwningOpRef<ModuleOp> reordered = unitary->clone();
    auto reorderedLayering = computeRotationLayering(mainOf(*reordered));
    ASSERT_TRUE(succeeded(reorderedLayering));
    SmallVector<PPROp> order =
        llvm::map_to_vector(randomValidOrder(program, rng), [&](size_t i) {
          return reorderedLayering->rotations[i];
        });
    IRRewriter rewriter(&context);
    ASSERT_TRUE(
        succeeded(reorderRotations(mainOf(*reordered), order, rewriter)));
    EXPECT_TRUE(succeeded(verify(*reordered)));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(*reordered)));
    ::mqt::test::expectFullUnitaryEqual(*unitary, *reordered,
                                        program.numQubits);

    // The fixed point depends only on the anticommuting pairs, not on the
    // order of commuting rotations.
    auto afterReorder = computeRotationLayering(mainOf(*reordered));
    ASSERT_TRUE(succeeded(afterReorder));
    EXPECT_EQ(afterReorder->layers.size(), layering->layers.size());

    ASSERT_TRUE(succeeded(runPass(*reordered, createGroupLayers())));
    expectGrouped(*reordered);
    ::mqt::test::expectFullUnitaryEqual(*unitary, *reordered,
                                        program.numQubits);

    auto measured = buildMeasuredProgram(&context, program);
    ASSERT_TRUE(succeeded(verify(*measured)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*measured)));
    ASSERT_TRUE(succeeded(verifyNormalForm(*measured)));
    EXPECT_TRUE(succeeded(expectSameOutcomes(*measured)));
  }
}

} // namespace
