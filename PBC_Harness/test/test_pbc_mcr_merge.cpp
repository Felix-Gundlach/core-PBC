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
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"

#include "Analysis/Layering.h"
#include "Analysis/NormalForm.h"
#include "ExactUnitaryTest.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "OutcomeSimulator.h"
#include "PBCTestSupport.h"
#include "Support/IRVerification.h"
#include "Transforms/LayerEditing.h"
#include "Transforms/MCRMerge.h"
#include "Transforms/MCRSweep.h"
#include "Transforms/MultiProductCommutation.h"
#include "Transforms/Passes.h"
#include "Transforms/ReduceLayers.h"
#include "Transforms/RotationMotion.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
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

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>

using namespace mlir;
using namespace mlir::pbc;
using namespace mlir::pbc::test;

//===----------------------------------------------------------------------===//
// MCR merge steps
//===----------------------------------------------------------------------===//

static MCRMergeOptions makeMCRMergeOptions(bool standard, bool endpoint,
                                           bool padded = false) {
  MCRMergeOptions options;
  options.standard = standard;
  options.endpoint = endpoint;
  options.padded = padded;
  return options;
}

/// The settings of the option `rewrites` for the tests over many programs:
/// each rewrite alone, StandardMCR and EndpointMCR, and all three.
static constexpr std::array<std::array<bool, 3>, 5> MCR_REWRITE_SETTINGS = {
    std::array{true, false, false}, std::array{false, true, false},
    std::array{false, false, true}, std::array{true, true, false},
    std::array{true, true, true},
};

/// Returns the options of a setting of `MCR_REWRITE_SETTINGS`.
static MCRMergeOptions makeMCRMergeOptions(const std::array<bool, 3>& setting) {
  return makeMCRMergeOptions(setting[0], setting[1], setting[2]);
}

/// Returns @p options as the value of the option `rewrites`.
static std::string describeMCRMergeOptions(const MCRMergeOptions& options) {
  std::string text;
  for (auto [enabled, name] : {
           std::pair{options.standard, "standard"},
           std::pair{options.endpoint, "endpoint"},
           std::pair{options.padded, "padded"},
       }) {
    if (enabled) {
      text += text.empty() ? "" : ",";
      text += name;
    }
  }
  return text;
}

namespace {

/// A program in which one rewrite splits a rotation.
struct MCRSplitCase {
  const char* name;
  SmallVector<Pauli> measured;
  SmallVector<TestRotation> rotations;
  MCRMergeOptions options;
};

} // namespace

/// Returns programs in which StandardMCR or EndpointMCR splits a rotation.
static SmallVector<MCRSplitCase, 3> makeMCRSplitCases() {
  // Fig. 6 with the first YX negated: StandardMCR on the first two layers
  // has `D = +ABC`.
  SmallVector<TestRotation> fig6 = makeMCRFig6Rotations();
  fig6[3] = invertTestRotation(fig6[3]);
  // The identity with D negated: StandardMCR on layers 1 and 2 has
  // `D = +ABC`.
  SmallVector<TestRotation> standardIdentity = makeMCRIdentityAfterRotation();
  standardIdentity[4] = invertTestRotation(standardIdentity[4]);
  standardIdentity[8] = invertTestRotation(standardIdentity[8]);
  // The identity with −B negated: EndpointMCR around {C, D} has `D = −ABC`
  // for the window A, C, D, B.
  SmallVector<TestRotation> endpointIdentity = makeMCRIdentityAfterRotation();
  endpointIdentity[6] = invertTestRotation(endpointIdentity[6]);

  return {
      {
          .name = "StandardMCR on Fig. 6",
          .measured = makeTestLetters("XZ"),
          .rotations = fig6,
          .options = makeMCRMergeOptions(true, false),
      },
      {
          .name = "StandardMCR on the identity",
          .measured = makeTestLetters("XYZ"),
          .rotations = standardIdentity,
          .options = makeMCRMergeOptions(true, false),
      },
      {
          .name = "EndpointMCR on the identity",
          .measured = makeTestLetters("XYZ"),
          .rotations = endpointIdentity,
          .options = makeMCRMergeOptions(false, true),
      },
  };
}

namespace {

class MCRMergeTest : public pbc::test::PBCHarnessTest {
protected:
  /// Runs `mergeWithMCR` on `@main` and checks the result.
  ///
  /// The same program, grouped into its fixed-point layers and split into one
  /// layer per rotation, must reach the same number of π/8 rotations.
  ///
  /// \returns The counts of the run on @p moduleOp.
  static FailureOr<MCRMergeCounts>
  runMergeWithMCR(ModuleOp moduleOp, const MCRMergeOptions& options) {
    auto expected = test::simulateOutcomes(moduleOp);
    EXPECT_TRUE(expected);
    if (!expected) {
      return failure();
    }
    const size_t pi8Before = countPi8Rotations(moduleOp);
    OwningOpRef<ModuleOp> grouped = moduleOp.clone();
    groupFixedPointLayers(*grouped);
    OwningOpRef<ModuleOp> split = grouped->clone();
    splitIntoRotationLayers(*split);

    auto run = [&](ModuleOp input) -> FailureOr<MCRMergeCounts> {
      auto counts = mergeWithMCR(getMain(input), options);
      EXPECT_TRUE(succeeded(counts));
      if (failed(counts)) {
        return failure();
      }
      expectMCRResult(input, *expected, pi8Before);
      if (!options.standard) {
        EXPECT_EQ(counts->numStandardSteps, 0U);
      }
      if (!options.endpoint) {
        EXPECT_EQ(counts->numEndpointSteps, 0U);
      }
      if (!options.padded) {
        EXPECT_EQ(counts->numPaddedSteps, 0U);
      }
      // Each step removes at least two π/8 rotations, and a padded step needs
      // two merges for it.
      const size_t numSteps = counts->numStandardSteps +
                              counts->numEndpointSteps + counts->numPaddedSteps;
      EXPECT_GE(counts->numStepMerges, numSteps + counts->numPaddedSteps);
      EXPECT_LE(countPi8Rotations(input) + (2 * numSteps), pi8Before);
      EXPECT_EQ(
          counts->numLayersAfter,
          llvm::range_size(getMain(input).getBody().front().getOps<LayerOp>()));
      return counts;
    };
    auto counts = run(moduleOp);
    if (succeeded(counts)) {
      // The flat input is grouped first.
      EXPECT_GE(counts->numRegroups, 1U);
    }
    for (auto [input, name] : {
             std::pair{*grouped, "fixed-point layers"},
             std::pair{*split, "one layer per rotation"},
         }) {
      SCOPED_TRACE(name);
      EXPECT_TRUE(succeeded(run(input)));
      EXPECT_EQ(countPi8Rotations(input), countPi8Rotations(moduleOp));
    }
    return counts;
  }

  /// Runs the strategy of `mergeWithMCR` with single calls of the library
  /// functions and checks the function after each change.
  ///
  /// After the grouping, each plain merging, each step, and each regrouping,
  /// the function must be in layered normal form and keep the outcome
  /// distribution, and from the first change on, it must have pruned layers.
  /// The layering that each call updates must describe the function, and the
  /// next call starts from it. Each step, padded or not, must remove at least
  /// two π/8 rotations. The result must hold the fixed-point layers.
  ///
  /// \param numSteps Gets the number of steps added.
  static void runMCRStepsChecked(ModuleOp moduleOp,
                                 const MCRMergeOptions& options,
                                 size_t& numSteps) {
    auto expected = test::simulateOutcomes(moduleOp);
    ASSERT_TRUE(expected);
    func::FuncOp main = getMain(moduleOp);
    IRRewriter rewriter(moduleOp.getContext());
    bool changed = false;
    auto check = [&] {
      EXPECT_TRUE(succeeded(verify(moduleOp)));
      EXPECT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
      EXPECT_TRUE(succeeded(verifyLayeredNormalForm(moduleOp)));
      if (changed) {
        expectPrunedLayers(moduleOp);
      }
      auto actual = test::simulateOutcomes(moduleOp);
      EXPECT_TRUE(actual);
      if (actual) {
        test::expectSameDistribution(*expected, *actual);
      }
    };
    if (main.getBody().front().getOps<LayerOp>().empty()) {
      groupFixedPointLayers(moduleOp);
    }
    check();
    MCRMergeOptions unpadded = options;
    unpadded.padded = false;
    auto layering = computeRotationLayering(main, LayeringKind::Explicit);
    ASSERT_TRUE(succeeded(layering));
    while (true) {
      // With a stale layering, the loop might not end.
      if (HasFailure()) {
        return;
      }
      LayerReductionCounts reduction;
      ASSERT_TRUE(
          succeeded(mergeWithinLayers(main, *layering, rewriter, reduction)));
      changed |= reduction.numMerges > 0;
      ASSERT_TRUE(succeeded(writeLayers(*layering, rewriter)));
      check();
      expectExplicitLayering(main, *layering);
      auto step = findMCRMergeStep(*layering, unpadded);
      if (!step) {
        if (regroupLayers(*layering, rewriter)) {
          changed = true;
          ASSERT_TRUE(succeeded(writeLayers(*layering, rewriter)));
          check();
          expectExplicitLayering(main, *layering);
          continue;
        }
        if (options.padded) {
          step = findMCRMergeStep(*layering, options);
          EXPECT_TRUE(!step || step->rewrite == MCRRewrite::Padded);
        }
      }
      if (!step) {
        break;
      }
      SCOPED_TRACE(testing::Message() << "step " << numSteps);
      const size_t pi8Before = countPi8Rotations(moduleOp);
      ASSERT_TRUE(
          succeeded(applyMCRMergeStep(main, *layering, *step, rewriter)));
      ASSERT_TRUE(succeeded(writeLayers(*layering, rewriter)));
      ++numSteps;
      changed = true;
      check();
      expectExplicitLayering(main, *layering);
      EXPECT_LE(countPi8Rotations(moduleOp) + 2, pi8Before);
    }
    expectFixedPointLayers(moduleOp);
  }

  /// Runs `pbc-mcr-merge` with the textual options @p options and checks the
  /// result.
  static void runMCRMergePass(ModuleOp moduleOp, StringRef options) {
    runMCRPass(moduleOp, createMergeWithMCR(), options);
  }

  /// Runs `pbc-mcr-merge` on @p moduleOp and expects failure with an error
  /// at `loc("offending")`.
  static void expectMCRMergeError(ModuleOp moduleOp, StringRef options = "") {
    expectMCRPassError(moduleOp, createMergeWithMCR(), options);
  }
};

// Fig. 6 of arXiv:2509.20052: pbc-reduce-layers alone keeps all eight π/8
// rotations. pbc-mcr-merge removes all of them, as Fig. 8 shows, with each
// rewrite alone and with both. With StandardMCR, the first exchange lets XX
// and YY merge with the third layer, and the π/4 rotations of the merges turn
// the last layer into rotations that merge with the new first layer. With
// EndpointMCR, the split of XX lets YY merge with the first layer and the rest
// of XX cancel against the third layer.
TEST_F(MCRMergeTest, RemovesAllRotationsOfFig6) {
  const SmallVector<Pauli> measured = makeTestLetters("XZ");
  const SmallVector<TestRotation> rotations = makeMCRFig6Rotations();

  auto reduced = buildMeasuredProgram(&context, measured, rotations);
  auto reduction = reduceLayers(getMain(*reduced));
  ASSERT_TRUE(succeeded(reduction));
  EXPECT_EQ(reduction->numRotationsAfter, 8U);

  for (const char* options : {
           "rewrites=standard",
           "rewrites=endpoint",
           "",
           "rewrites=standard,endpoint",
       }) {
    SCOPED_TRACE(options);
    // Flat input, its fixed-point layers, and one layer per rotation. From
    // the fixed point, the pass gets stuck after one StandardMCR step with
    // two layers that commute as a whole, and only a regroup merges them.
    for (const char* input : {"flat", "fixed point", "split"}) {
      SCOPED_TRACE(input);
      auto moduleOp = buildMeasuredProgram(&context, measured, rotations);
      ASSERT_TRUE(succeeded(verifyNormalForm(*moduleOp)));
      if (StringRef(input) != "flat") {
        groupFixedPointLayers(*moduleOp);
      }
      if (StringRef(input) == "split") {
        splitIntoRotationLayers(*moduleOp);
      }
      runMCRMergePass(*moduleOp, options);
      EXPECT_EQ(countPi8Rotations(*moduleOp), 0U);
    }
  }
}

// An MCR identity after a rotation P, the benchmark construction of Table 2
// of arXiv:2509.20052 without the exchange step. pbc-reduce-layers alone
// keeps all nine rotations. Each rewrite alone leaves only P. StandardMCR
// exchanges layers 1 and 2, so that A and B cancel against −A and −B.
// EndpointMCR exchanges A and −B around the layer {C, D}, because
// `CDA = −B`, so that A and B cancel. Plain merging then cancels C and D.
TEST_F(MCRMergeTest, RemovesMCRIdentityAfterRotation) {
  const SmallVector<Pauli> measured = makeTestLetters("XYZ");
  const SmallVector<TestRotation> rotations = makeMCRIdentityAfterRotation();

  auto reduced = buildMeasuredProgram(&context, measured, rotations);
  auto reduction = reduceLayers(getMain(*reduced));
  ASSERT_TRUE(succeeded(reduction));
  EXPECT_EQ(reduction->numRotationsAfter, 9U);

  for (const bool standard : {true, false}) {
    SCOPED_TRACE(standard ? "StandardMCR" : "EndpointMCR");
    auto moduleOp = buildMeasuredProgram(&context, measured, rotations);
    auto counts =
        runMergeWithMCR(*moduleOp, makeMCRMergeOptions(standard, !standard));
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(countPi8Rotations(*moduleOp), 1U);
    EXPECT_EQ(counts->numSplits, 0U);
    EXPECT_GE(standard ? counts->numStandardSteps : counts->numEndpointSteps,
              1U);
  }
}

// The split cases of both rewrites lower the T count and keep the outcome
// distribution.
TEST_F(MCRMergeTest, SplitsKeepOutcomeDistribution) {
  for (const MCRSplitCase& testCase : makeMCRSplitCases()) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp =
        buildMeasuredProgram(&context, testCase.measured, testCase.rotations);
    const size_t pi8Before = countPi8Rotations(*moduleOp);
    auto counts = runMergeWithMCR(*moduleOp, testCase.options);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_GE(counts->numSplits, 1U);
    EXPECT_LT(countPi8Rotations(*moduleOp), pi8Before);
  }
}

// In the split case of StandardMCR, the Clifford rotation of A precedes C and
// anticommutes with it. A rotation Q with the axis of C before the window
// therefore must not merge with C, although every other rotation between
// them commutes with C.
TEST_F(MCRMergeTest, SplitCliffordRotationStopsScan) {
  // P, Q, A, B, C, D, −A, −B, −C, −D with Q = IXI and D = +ABC.
  SmallVector<TestRotation> rotations = makeMCRIdentityAfterRotation();
  rotations[4] = invertTestRotation(rotations[4]);
  rotations[8] = invertTestRotation(rotations[8]);
  rotations.insert(rotations.begin() + 1, makeTestRotation("IXI"));
  const unsigned indexQ = 1;
  const std::array<unsigned, 4> window = {2, 3, 4, 5};

  auto moduleOp =
      buildMeasuredProgram(&context, makeTestLetters("XYZ"), rotations);
  auto layering = computeRotationLayering(getMain(*moduleOp));
  ASSERT_TRUE(succeeded(layering));
  EXPECT_EQ(layering->layerOf[indexQ], 0U);
  const auto step = matchMCRMergeStep(*layering, MCRRewrite::Standard, window);
  ASSERT_TRUE(step);
  EXPECT_TRUE(step->splits);
  for (const auto& [position, partner] : step->merges) {
    EXPECT_NE(partner, indexQ) << "window position " << position;
  }

  auto counts = runMergeWithMCR(*moduleOp, makeMCRMergeOptions(true, false));
  ASSERT_TRUE(succeeded(counts));
  EXPECT_GE(counts->numSplits, 1U);
}

// A scan stops at the first rotation that anticommutes with its axis, also at
// another member of a window layer. Otherwise, it takes the nearest rotation
// with its axis, which must be a π/8 rotation. In each case, only a scan from C
// or A could find a partner.
TEST_F(MCRMergeTest, ScanFindsNearestPartner) {
  struct ScanCase {
    const char* name;
    SmallVector<TestRotation> rotations;
    std::array<unsigned, 4> window;
    std::optional<unsigned> partner;
  };
  const TestRotation a = makeTestRotation("XXI");
  const TestRotation b = makeTestRotation("YYI");
  const TestRotation c = makeTestRotation("XYI");
  const TestRotation d = makeTestRotation("YXI");
  const TestRotation finerC =
      makeTestRotation("XYI", Sign::Plus, /*exponent=*/4);
  const SmallVector<ScanCase> cases = {
      {
          .name = "one candidate",
          .rotations = {c, a, b, c, d},
          .window = {1, 2, 3, 4},
          .partner = 0,
      },
      {
          .name = "two candidates in one layer",
          .rotations = {c, c, a, b, c, d},
          .window = {2, 3, 4, 5},
          .partner = 1,
      },
      {
          .name = "π/16 rotation with the same axis",
          .rotations = {finerC, a, b, c, d},
          .window = {1, 2, 3, 4},
          .partner = std::nullopt,
      },
      {
          .name = "blocked in the first window layer",
          .rotations = {c, a, b, makeTestRotation("XXZ"), c, d},
          .window = {1, 2, 4, 5},
          .partner = std::nullopt,
      },
      {
          .name = "blocked in the second window layer",
          .rotations = {a, b, c, d, makeTestRotation("XYZ"), a},
          .window = {0, 1, 2, 3},
          .partner = std::nullopt,
      },
  };
  for (const ScanCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = buildMeasuredProgram(&context, makeTestLetters("XYZ"),
                                         testCase.rotations);
    auto layering = computeRotationLayering(getMain(*moduleOp));
    ASSERT_TRUE(succeeded(layering));
    const auto step =
        matchMCRMergeStep(*layering, MCRRewrite::Standard, testCase.window);
    ASSERT_EQ(step.has_value(), testCase.partner.has_value());
    if (step) {
      ASSERT_EQ(step->merges.size(), 1U);
      EXPECT_EQ(step->merges.front().second, *testCase.partner);
    }
  }
}

// Windows that satisfy the relation but enable no merge: neither rewrite
// applies, and the pass only groups the program.
TEST_F(MCRMergeTest, KeepsProgramWithoutEnabledMerge) {
  struct NoMergeCase {
    const char* name;
    MCRRewrite rewrite;
    SmallVector<StringRef> rotations;
  };
  const SmallVector<NoMergeCase> cases = {
      {
          .name = "StandardMCR window",
          .rewrite = MCRRewrite::Standard,
          .rotations = {"XX", "YY", "XY", "YX"},
      },
      {
          .name = "EndpointMCR window",
          .rewrite = MCRRewrite::Endpoint,
          .rotations = {"XX", "XY", "YX", "YY"},
      },
  };
  for (const NoMergeCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    const SmallVector<TestRotation> rotations =
        llvm::map_to_vector(testCase.rotations, [](StringRef letters) {
          return makeTestRotation(letters);
        });
    auto moduleOp =
        buildMeasuredProgram(&context, makeTestLetters("XZ"), rotations);
    OwningOpRef<ModuleOp> original = moduleOp->clone();

    // The window satisfies the relation.
    auto layering = computeRotationLayering(getMain(*moduleOp));
    ASSERT_TRUE(succeeded(layering));
    IRRewriter rewriter(&context);
    {
      OwningOpRef<ModuleOp> rewritten = moduleOp->clone();
      SmallVector<PPROp> ops = llvm::to_vector(
          getMain(*rewritten).getBody().front().getOps<PPROp>());
      auto apply = testCase.rewrite == MCRRewrite::Standard ? applyStandardMCR
                                                            : applyEndpointMCR;
      EXPECT_TRUE(succeeded(apply(ops[0], ops[1], ops[2], ops[3], rewriter)));
    }
    ASSERT_FALSE(matchMCRMergeStep(*layering, testCase.rewrite, {0, 1, 2, 3}));

    // The pass groups the flat input and changes nothing else.
    auto counts = mergeWithMCR(getMain(*moduleOp), MCRMergeOptions());
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(counts->numStandardSteps + counts->numEndpointSteps, 0U);
    groupFixedPointLayers(*original);
    EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));
  }
}

// The program of `makeMCRPaddingRotations` and its reverse. Without padded
// steps, the pass takes no step and keeps all eight π/8 rotations. The first
// window, with S before the pair, enables the merges of the compensation with
// the first IXX and of the pad with the last one. In the reverse program, the
// fixed-point layers are `{IXX, YII} {IXY, IIY, XII} {IIX, IXX} {YYY}`, and
// the window with S = IIX after the pair enables the merges of the pad with
// the first IXX and of the compensation with the second one.
TEST_F(MCRMergeTest, PaddedStepLowersProgramWithoutOtherStep) {
  struct PaddingCase {
    const char* name;
    SmallVector<TestRotation> rotations;
    std::array<unsigned, 4> window;
    /// The partners of the window, in ascending order.
    SmallVector<unsigned> partners;
  };
  SmallVector<TestRotation> rotations = makeMCRPaddingRotations();
  const SmallVector<PaddingCase, 2> cases = {
      {
          .name = "pad before the window",
          .rotations = rotations,
          .window = {2, 4, 5, NO_MCR_ROTATION},
          .partners = {1, 7},
      },
      {
          .name = "pad after the window",
          .rotations = SmallVector<TestRotation>(llvm::reverse(rotations)),
          .window = {2, 3, 5, NO_MCR_ROTATION},
          .partners = {0, 6},
      },
  };
  const SmallVector<Pauli> measured = makeTestLetters("XYZ");
  for (const PaddingCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp =
        buildMeasuredProgram(&context, measured, testCase.rotations);
    auto layering = computeRotationLayering(getMain(*moduleOp));
    ASSERT_TRUE(succeeded(layering));
    ASSERT_FALSE(findMCRMergeStep(*layering, MCRMergeOptions()));
    const auto step =
        matchMCRMergeStep(*layering, MCRRewrite::Padded, testCase.window);
    ASSERT_TRUE(step);
    EXPECT_FALSE(step->splits);
    SmallVector<unsigned> partners = llvm::map_to_vector(
        step->merges, [](const auto& merge) { return merge.second; });
    llvm::sort(partners);
    EXPECT_EQ(partners, testCase.partners);
    const auto found =
        findMCRMergeStep(*layering, makeMCRMergeOptions(true, true, true));
    ASSERT_TRUE(found);
    EXPECT_EQ(found->rewrite, MCRRewrite::Padded);

    {
      SCOPED_TRACE("without padded steps");
      OwningOpRef<ModuleOp> unpadded = moduleOp->clone();
      auto counts = runMergeWithMCR(*unpadded, MCRMergeOptions());
      ASSERT_TRUE(succeeded(counts));
      EXPECT_EQ(counts->numStandardSteps + counts->numEndpointSteps, 0U);
      EXPECT_EQ(countPi8Rotations(*unpadded), 8U);
    }
    for (const char* options : {
             "rewrites=standard,endpoint,padded",
             "rewrites=padded",
         }) {
      SCOPED_TRACE(options);
      OwningOpRef<ModuleOp> padded = moduleOp->clone();
      runMCRMergePass(*padded, options);
      EXPECT_LE(countPi8Rotations(*padded), 6U);
    }
    auto counts =
        runMergeWithMCR(*moduleOp, makeMCRMergeOptions(true, true, true));
    ASSERT_TRUE(succeeded(counts));
    EXPECT_GE(counts->numPaddedSteps, 1U);
    EXPECT_LE(countPi8Rotations(*moduleOp), 6U);
  }
}

// In a padded step, the compensation Y anticommutes with P and Q, so it stops
// their scans away from the pair. A rotation R with the axis of P or Q on the
// other side of Y therefore must not merge with them, although every other
// rotation between them commutes with that axis. The pad axis is YX for
// S = XY and the pair XX, YY.
//
// - Pad before the window: `R = XX, S = XY, P = XX, Q = YY, YX, XY` gives
//   `R, Y, P, Q, X, S, YX, XY`. X merges with YX and S with XY; P must not
//   merge with R.
// - Pad after the window, the reverse program: `XY, YX, P = YY, Q = XX,
//   S = XY, R = XX` gives `XY, YX, S, X, P, Q, Y, R`. X merges with YX and S
//   with XY; Q must not merge with R.
TEST_F(MCRMergeTest, PaddedCompensationStopsScan) {
  struct BlockedScanCase {
    const char* name;
    SmallVector<StringRef> rotations;
    std::array<unsigned, 4> window;
    /// The partners of the window, in ascending order.
    SmallVector<unsigned> partners;
    /// The rotation with the axis of P or Q that Y separates from it.
    unsigned blocked;
  };
  const SmallVector<BlockedScanCase, 2> cases = {
      {
          .name = "pad before the window",
          .rotations = {"XX", "XY", "XX", "YY", "YX", "XY"},
          .window = {1, 2, 3, NO_MCR_ROTATION},
          .partners = {4, 5},
          .blocked = 0,
      },
      {
          .name = "pad after the window",
          .rotations = {"XY", "YX", "YY", "XX", "XY", "XX"},
          .window = {2, 3, 4, NO_MCR_ROTATION},
          .partners = {0, 1},
          .blocked = 5,
      },
  };
  for (const BlockedScanCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    const SmallVector<TestRotation> rotations =
        llvm::map_to_vector(testCase.rotations, [](StringRef letters) {
          return makeTestRotation(letters);
        });
    auto moduleOp =
        buildMeasuredProgram(&context, makeTestLetters("XZ"), rotations);
    auto layering = computeRotationLayering(getMain(*moduleOp));
    ASSERT_TRUE(succeeded(layering));
    const auto step =
        matchMCRMergeStep(*layering, MCRRewrite::Padded, testCase.window);
    ASSERT_TRUE(step);
    SmallVector<unsigned> partners = llvm::map_to_vector(
        step->merges, [](const auto& merge) { return merge.second; });
    llvm::sort(partners);
    EXPECT_EQ(partners, testCase.partners);
    EXPECT_FALSE(llvm::is_contained(partners, testCase.blocked));

    auto counts =
        runMergeWithMCR(*moduleOp, makeMCRMergeOptions(false, false, true));
    ASSERT_TRUE(succeeded(counts));
    EXPECT_GE(counts->numPaddedSteps, 1U);
  }
}

// Without the first IXX of `makeMCRPaddingRotations`, the padded window
// enables only the merge of the pad with the last IXX. That does not pay for
// the two rotations of the identity, so the window does not match, and the
// pass with padded steps gives the same module as without them.
TEST_F(MCRMergeTest, KeepsProgramWithOnePaddedMerge) {
  SmallVector<TestRotation> rotations = makeMCRPaddingRotations();
  rotations.erase(rotations.begin() + 1);
  auto moduleOp =
      buildMeasuredProgram(&context, makeTestLetters("XYZ"), rotations);
  auto layering = computeRotationLayering(getMain(*moduleOp));
  ASSERT_TRUE(succeeded(layering));
  // S = IIX, P, Q = IIY, IXY. A step without a gain could repeat forever, so
  // the test stops here if the window matches.
  ASSERT_FALSE(matchMCRMergeStep(*layering, MCRRewrite::Padded,
                                 {1, 3, 4, NO_MCR_ROTATION}));

  OwningOpRef<ModuleOp> unpadded = moduleOp->clone();
  ASSERT_TRUE(succeeded(mergeWithMCR(getMain(*unpadded))));
  auto counts =
      mergeWithMCR(getMain(*moduleOp), makeMCRMergeOptions(true, true, true));
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->numPaddedSteps, 0U);
  EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *unpadded));
}

// Padded steps alone reach the π/8 counts of EndpointMCR on Fig. 6 and on the
// MCR identity after a rotation. An EndpointMCR window `C | A, B | D` is the
// padded window with S = C and the pair A, B, whose pad merges with D.
TEST_F(MCRMergeTest, PaddedStepsReachEndpointCounts) {
  struct EndpointCase {
    const char* name;
    SmallVector<Pauli> measured;
    SmallVector<TestRotation> rotations;
  };
  const SmallVector<EndpointCase, 2> cases = {
      {
          .name = "Fig. 6",
          .measured = makeTestLetters("XZ"),
          .rotations = makeMCRFig6Rotations(),
      },
      {
          .name = "MCR identity after a rotation",
          .measured = makeTestLetters("XYZ"),
          .rotations = makeMCRIdentityAfterRotation(),
      },
  };
  for (const EndpointCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto endpoint =
        buildMeasuredProgram(&context, testCase.measured, testCase.rotations);
    runMCRMergePass(*endpoint, "rewrites=endpoint");
    auto padded =
        buildMeasuredProgram(&context, testCase.measured, testCase.rotations);
    runMCRMergePass(*padded, "rewrites=padded");
    EXPECT_EQ(countPi8Rotations(*padded), countPi8Rotations(*endpoint));
  }
}

} // namespace

//===----------------------------------------------------------------------===//
// Random programs
//===----------------------------------------------------------------------===//

namespace {

// Random measured programs (`makeRandomMCRProgram`) with each rewrite alone and
// with both. Every result keeps the outcome distribution, and across the
// seeds, each rewrite and a split apply.
TEST_F(MCRMergeTest, RandomProgramsKeepOutcomeDistribution) {
  size_t numStandardSteps = 0;
  size_t numEndpointSteps = 0;
  size_t numPaddedSteps = 0;
  size_t numSplits = 0;
  for (uint32_t seed = 0; seed < NUM_MCR_RANDOM_PROGRAMS; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    const TestProgram program = makeRandomMCRProgram(seed);
    // The π/8 count without padded steps, which padded steps never exceed.
    std::optional<size_t> pi8Unpadded;
    for (const auto& setting : MCR_REWRITE_SETTINGS) {
      const MCRMergeOptions options = makeMCRMergeOptions(setting);
      SCOPED_TRACE(describeMCRMergeOptions(options));
      auto moduleOp =
          buildMeasuredProgram(&context, program.measured, program.rotations);
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      ASSERT_TRUE(succeeded(verifyNormalForm(*moduleOp)));
      auto counts = runMergeWithMCR(*moduleOp, options);
      ASSERT_TRUE(succeeded(counts));
      numStandardSteps += counts->numStandardSteps;
      numEndpointSteps += counts->numEndpointSteps;
      numPaddedSteps += counts->numPaddedSteps;
      numSplits += counts->numSplits;
      if (options.standard && options.endpoint && !options.padded) {
        pi8Unpadded = countPi8Rotations(*moduleOp);
      } else if (options.standard && options.endpoint) {
        ASSERT_TRUE(pi8Unpadded);
        EXPECT_LE(countPi8Rotations(*moduleOp), *pi8Unpadded);
      }
    }
  }
  EXPECT_GT(numStandardSteps, 0U);
  EXPECT_GT(numEndpointSteps, 0U);
  EXPECT_GT(numPaddedSteps, 0U);
  EXPECT_GT(numSplits, 0U);
}

// Single MCR merge steps keep layered normal form, remove the layers and wires
// that they empty, update the layering, and keep the outcome distribution, on
// Fig. 6, the split cases, two programs without an absorption, and the random
// programs. Absorption must keep the layers consecutive, and the placement of
// the result of a rewrite must keep each layer commuting.
TEST_F(MCRMergeTest, StepsKeepLayeredNormalForm) {
  size_t numSteps = 0;
  for (const auto& setting : MCR_REWRITE_SETTINGS) {
    const MCRMergeOptions options = makeMCRMergeOptions(setting);
    SCOPED_TRACE("Fig. 6, " + describeMCRMergeOptions(options));
    auto moduleOp = buildMeasuredProgram(&context, makeTestLetters("XZ"),
                                         makeMCRFig6Rotations());
    runMCRStepsChecked(*moduleOp, options, numSteps);
    EXPECT_EQ(countPi8Rotations(*moduleOp), 0U);
  }
  for (const MCRSplitCase& testCase : makeMCRSplitCases()) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp =
        buildMeasuredProgram(&context, testCase.measured, testCase.rotations);
    runMCRStepsChecked(*moduleOp, testCase.options, numSteps);
  }
  // Steps that absorb no Clifford rotation, also with an empty layer on both
  // sides of the window, which is then the previous and the next layer. The
  // fixed-point layers would hold the first partner of "distant partners" next
  // to the window.
  struct LocalStepCase {
    const char* name;
    SmallVector<TestRotation> rotations;
    /// The first of the two layers of the window.
    size_t windowLayer;
    size_t pi8After;
  };
  const SmallVector<LocalStepCase, 2> localCases = {
      {
          // C and A cancel with partners several layers before and after the
          // window.
          .name = "distant partners",
          .rotations =
              {
                  makeTestRotation("XYI", Sign::Minus),
                  makeTestRotation("IIZ"),
                  makeTestRotation("IIX"),
                  makeTestRotation("IYZ"),
                  makeTestRotation("XXI"),
                  makeTestRotation("YYI"),
                  makeTestRotation("XYI"),
                  makeTestRotation("YXI"),
                  makeTestRotation("IXZ"),
                  makeTestRotation("IIX"),
                  makeTestRotation("IIZ"),
                  makeTestRotation("XXI", Sign::Minus),
              },
          .windowLayer = 3,
          .pi8After = 8,
      },
      {
          // C cancels with the partner before the window, and A and B join
          // the layer after the window, which has no partner.
          .name = "placement after the window",
          .rotations =
              {
                  makeTestRotation("XYI", Sign::Minus),
                  makeTestRotation("XXI"),
                  makeTestRotation("YYI"),
                  makeTestRotation("XYI"),
                  makeTestRotation("YXI"),
                  makeTestRotation("XXZ"),
              },
          .windowLayer = 1,
          .pi8After = 4,
      },
  };
  for (const LocalStepCase& testCase : localCases) {
    SCOPED_TRACE(testCase.name);
    for (const bool emptyLayers : {false, true}) {
      SCOPED_TRACE(emptyLayers ? "with empty layers" : "without empty layers");
      auto moduleOp = buildMeasuredProgram(&context, makeTestLetters("XZX"),
                                           testCase.rotations);
      groupCommutingRuns(getMain(*moduleOp));
      if (emptyLayers) {
        addEmptyLayer(*moduleOp, testCase.windowLayer + 2);
        addEmptyLayer(*moduleOp, testCase.windowLayer);
      }
      MCRMergeOptions options;
      options.endpoint = false;
      auto layering =
          computeRotationLayering(getMain(*moduleOp), LayeringKind::Explicit);
      ASSERT_TRUE(succeeded(layering));
      const auto step = findMCRMergeStep(*layering, options);
      ASSERT_TRUE(step);
      EXPECT_EQ(layering->layerOf[step->window.front()],
                testCase.windowLayer + (emptyLayers ? 1 : 0));
      runMCRStepsChecked(*moduleOp, options, numSteps);
      EXPECT_EQ(countPi8Rotations(*moduleOp), testCase.pi8After);
    }
  }
  for (uint32_t seed = 0; seed < NUM_MCR_RANDOM_PROGRAMS; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    const TestProgram program = makeRandomMCRProgram(seed);
    for (const auto& setting : MCR_REWRITE_SETTINGS) {
      const MCRMergeOptions options = makeMCRMergeOptions(setting);
      SCOPED_TRACE(describeMCRMergeOptions(options));
      auto moduleOp =
          buildMeasuredProgram(&context, program.measured, program.rotations);
      runMCRStepsChecked(*moduleOp, options, numSteps);
    }
  }
  EXPECT_GT(numSteps, 0U);
}

// Layered input can have wires on which no member acts, here one in every
// layer. The first step removes them from all layers, also from those that it
// does not change. Its merges cancel, so no absorption visits the later layers.
TEST_F(MCRMergeTest, StepRemovesIdleWiresOfAllLayers) {
  SmallVector<TestRotation> rotations = {
      makeTestRotation("XY", Sign::Minus),
      makeTestRotation("XX"),
      makeTestRotation("YY"),
      makeTestRotation("XY"),
      makeTestRotation("YX"),
      makeTestRotation("ZI"),
      makeTestRotation("XI"),
      makeTestRotation("ZI"),
      makeTestRotation("XI"),
      makeTestRotation("ZI"),
  };
  for (TestRotation& rotation : rotations) {
    rotation.qubits = {0, 1};
  }
  auto plain =
      buildMeasuredProgram(&context, makeTestLetters("XZX"), rotations);
  groupFixedPointLayers(*plain);
  OwningOpRef<ModuleOp> idle = plain->clone();
  addIdleWire(*idle, 2);
  ASSERT_TRUE(succeeded(verifyLayeredNormalForm(*idle)));
  ASSERT_FALSE(areModulesStructurallyEquivalent(*idle, *plain));

  MCRMergeOptions options;
  options.endpoint = false;
  for (ModuleOp moduleOp : {*idle, *plain}) {
    auto counts = mergeWithMCR(getMain(moduleOp), options);
    ASSERT_TRUE(succeeded(counts));
    // Neither an absorption nor a regroup hides wires that the step leaves.
    EXPECT_EQ(counts->numStandardSteps, 1U);
    EXPECT_EQ(counts->numSplits, 0U);
    EXPECT_EQ(counts->numRegroups, 0U);
    expectPrunedLayers(moduleOp);
  }
  EXPECT_TRUE(areModulesStructurallyEquivalent(*idle, *plain));
}

//===----------------------------------------------------------------------===//
// Unsupported input
//===----------------------------------------------------------------------===//

} // namespace

namespace {

// Input that fails a check before any change. Each source marks the
// operation of the expected error with `loc("offending")`, and the IR stays
// unchanged.
TEST_F(MCRMergeTest, RejectsUnsupportedInputWithoutChange) {
  for (const MCRRejectionCase& testCase : makeMCRRejectionCases()) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = parseSourceString<ModuleOp>(testCase.source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    expectMCRMergeError(*moduleOp);
    EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));
  }
}

// Layers in layered normal form are accepted input. Layers that hold the fixed
// point and allow neither a merge nor a step stay unchanged, also with a wire
// on which no member acts.
TEST_F(MCRMergeTest, AcceptsLayeredInput) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @main() -> i1 {
      %q = qco.alloc : !qco.qubit
      %q1 = pbc.layer (%a = %q) {
        %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
        pbc.yield %a1 : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      %q2, %m = pbc.ppm X %q1 : !qco.qubit
      qco.sink %q2 : !qco.qubit
      return %m : i1
    })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  OwningOpRef<ModuleOp> original = moduleOp->clone();
  runMCRMergePass(*moduleOp, "");
  EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));

  SmallVector<TestRotation> rotations = {
      makeTestRotation("XX"),
      makeTestRotation("YY"),
      makeTestRotation("XY"),
      makeTestRotation("YX"),
  };
  for (TestRotation& rotation : rotations) {
    rotation.qubits = {0, 1};
  }
  auto idle = buildMeasuredProgram(&context, makeTestLetters("XZX"), rotations);
  groupFixedPointLayers(*idle);
  addIdleWire(*idle, 2);
  original = idle->clone();
  runMCRMergePass(*idle, "");
  EXPECT_TRUE(areModulesStructurallyEquivalent(*idle, *original));
}

// The option rewrites accepts only the names of the three rewrites.
TEST_F(MCRMergeTest, RejectsUnknownRewrite) {
  auto moduleOp = buildMeasuredProgram(&context, makeTestLetters("XZ"),
                                       makeMCRFig6Rotations());
  OwningOpRef<ModuleOp> original = moduleOp->clone();
  std::string diagnostics;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str() + "\n";
    return success();
  });
  std::unique_ptr<Pass> pass = createMergeWithMCR();
  ASSERT_TRUE(succeeded(pass->initializeOptions(
      "rewrites=standard,sideways", [](const Twine&) { return failure(); })));
  PassManager pm(&context);
  pm.addPass(std::move(pass));
  EXPECT_TRUE(failed(pm.run(*moduleOp)));
  EXPECT_NE(diagnostics.find("sideways"), std::string::npos) << diagnostics;
  EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));
}

// The function returns its qubits, which breaks the input contract: the
// Clifford rotation of the split of A cannot be absorbed, so the pass fails
// with the error of the absorption on it. The function is then flat, and the
// pass still transforms the other functions.
TEST_F(MCRMergeTest, FailsWhenSplitCannotBeAbsorbed) {
  SmallVector<TestRotation> rotations = makeMCRFig6Rotations();
  rotations[0].name = "offending";
  rotations[3] = invertTestRotation(rotations[3]);
  auto moduleOp = buildUnitaryProgram(&context, 2, rotations);
  ASSERT_TRUE(succeeded(verifyNormalForm(*moduleOp)));
  expectMCRAbsorptionFailure(
      *moduleOp, 2, [] { return createMergeWithMCR(); }, "rewrites=standard");
}

} // namespace
