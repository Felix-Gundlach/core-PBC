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
// MCR sweeps
//===----------------------------------------------------------------------===//

/// A program in which a StandardMCR exchange leaves the trailing rotations
/// before a remainder that does not commute with them, on three qubits:
/// `A, B, C, D, C2, D2` with `A = ZZI`, `B = IZZ`, `C = IXI`, `D = −ZXZ`,
/// `C2 = XIX`, and `D2 = YIY`, all π/8 rotations.
///
/// The T layers are `{A, B} {C, D, C2, D2}`. `C2` commutes with `C` and
/// anticommutes with `A` and `B`, and `D2` has the axis of `ABC2`, so both
/// `A, B, C, D` and `A, B, C2, D2` satisfy the relation. The sweep takes the
/// first window, with `D = −ABC`, which gives `{C, D} {A, B} {C2, D2}`: `A`
/// and `B` anticommute with the remainder `C2, D2`. The window `A, B, C2, D2`
/// at the trailing layer satisfies the relation, but the authors' code skips
/// it, because the changed list `A, B, C2, D2` does not commute.
static SmallVector<TestRotation> makeMCRStandardRemainderRotations() {
  return {
      makeTestRotation("ZZI"), makeTestRotation("IZZ"),
      makeTestRotation("IXI"), makeTestRotation("ZXZ", Sign::Minus),
      makeTestRotation("XIX"), makeTestRotation("YIY"),
  };
}

/// A program in which an EndpointMCR exchange leaves the trailing rotation
/// before a remainder that does not commute with it, on three qubits:
/// `C, A, B, D, R1, R2, D3` with `C = IXI`, `A = ZZI`, `B = IZZ`, `D = ZXZ`,
/// `R1 = IZX`, `R2 = XZI`, and `D3 = XXX`, all `+π/8`.
///
/// The T layers are `{C} {A, B} {D, R1, R2} {D3}`. The sweep exchanges `C`
/// and `D` directly (`D = +ABC`), which gives `{D} {A, B} {C} {R1, R2} {D3}`:
/// `C` anticommutes with the remainder `R1, R2`. The triple `{C} {R1, R2}
/// {D3}` satisfies the relation, because `D3` has the axis of `R1·R2·C`, but
/// the authors' code skips it, because the changed list `C, R1, R2` does not
/// commute.
static SmallVector<TestRotation> makeMCREndpointRemainderRotations() {
  return llvm::map_to_vector(
      ArrayRef<StringRef>{"IXI", "ZZI", "IZZ", "ZXZ", "IZX", "XZI", "XXX"},
      [](StringRef letters) { return makeTestRotation(letters); });
}

/// A program on three qubits in which only the third sweep of the schedule
/// finds an exchange: `G, P, C, A, B, E, −E, D` with `G = ZXI`, `P = YYI`,
/// `C = XXI`, `A = XYI`, `B = YXI`, `E = XYZ`, and `D = YYI`, all π/8
/// rotations.
///
/// The T layers are `{G, P} {C} {A, B, E, −E} {D}`. The first EndpointMCR
/// sweep finds no triple, because the middle layer `{A, B, E, −E}` has four
/// members. The merging after it cancels `E` and `−E`. The StandardMCR sweep
/// then finds no pair, because no layer after the first has two members.
/// The second EndpointMCR sweep exchanges `C` and `D` around `{A, B}`, and
/// the merging after it merges `D` with `P`.
static SmallVector<TestRotation> makeMCRQuietSweepsRotations() {
  SmallVector<TestRotation> rotations = llvm::map_to_vector(
      ArrayRef<StringRef>{
          "ZXI",
          "YYI",
          "XXI",
          "XYI",
          "YXI",
          "XYZ",
          "XYZ",
          "YYI",
      },
      [](StringRef letters) { return makeTestRotation(letters); });
  rotations[6] = invertTestRotation(rotations[6]);
  return rotations;
}

/// A program on two qubits that only padding lowers, built from Section III.3
/// of arXiv:2509.20052: `P, Q1, a, b, c, Q3` with `P = XZ`, `Q1 = YY`,
/// `a = XX`, `b = XY`, `c = YX`, and `Q3 = XX`, all `+π/8`.
///
/// The T layers are `{P, Q1} {a} {b, c} {Q3}`, with no window and no two
/// rotations with one axis in a layer. `a` anticommutes with `b` and `c`, so
/// the padding of layer `{a}` has the axis `M = YY` of `abc`: `{a, X, Y}`. The
/// first StandardMCR sweep then exchanges `a, X` with `b, c`. `Y` stays
/// behind, commutes with `P`, and cancels against `Q1`; `a` merges with
/// `Q3`. `makeMCRPaddingRotations` does not show this, because its useful
/// pair is in a layer of three rotations, which the authors do not pad.
static SmallVector<TestRotation> makeMCRSweepPaddingRotations() {
  return llvm::map_to_vector(
      ArrayRef<StringRef>{"XZ", "YY", "XX", "XY", "YX", "XX"},
      [](StringRef letters) { return makeTestRotation(letters); });
}

/// A program on two qubits whose padding position has a first member `a`
/// that anticommutes with only one of `b` and `c`: `XI, XX, XZ, ZX`, all
/// `+π/8`.
///
/// The T layers are `{XI, XX} {XZ, ZX}`. With `a = XI`, `b = XZ`, and
/// `c = ZX`, `a` commutes with `b`, and the pads have the axis `M = ZY`, which
/// anticommutes with `a` and commutes with `XX`. The padded layers are
/// `{XI} {XX, X, Y} {XZ, ZX}`.
static SmallVector<TestRotation> makeMCRUnpairedPaddingRotations() {
  return llvm::map_to_vector(
      ArrayRef<StringRef>{"XI", "XX", "XZ", "ZX"},
      [](StringRef letters) { return makeTestRotation(letters); });
}

/// Returns the options of `sweepWithMCR` with @p rounds rounds and
/// @p paddingAttempts padding attempts.
static MCRSweepOptions makeMCRSweepOptions(unsigned rounds,
                                           unsigned paddingAttempts = 0) {
  MCRSweepOptions options;
  options.rounds = rounds;
  options.paddingAttempts = paddingAttempts;
  return options;
}

namespace {

class MCRSweepTest : public pbc::test::PBCHarnessTest {
protected:
  /// Expects a valid function in layered normal form with pruned layers and
  /// the outcome distribution @p expected, as a sweep leaves it.
  static void expectMCRSweptLayers(ModuleOp moduleOp,
                                   const test::Distribution& expected) {
    EXPECT_TRUE(succeeded(verify(moduleOp)));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
    EXPECT_TRUE(succeeded(verifyLayeredNormalForm(moduleOp)));
    expectPrunedLayers(moduleOp);
    auto actual = test::simulateOutcomes(moduleOp);
    EXPECT_TRUE(actual);
    if (actual) {
      test::expectSameDistribution(expected, *actual);
    }
  }

  /// Runs `sweepWithMCR` on `@main` and checks the result.
  ///
  /// The pass regroups its input first, so the same program, grouped into
  /// its fixed-point layers and split into one layer per rotation, must give
  /// the same module.
  ///
  /// \returns The counts of the run on @p moduleOp.
  static FailureOr<MCRSweepCounts>
  runSweepWithMCR(ModuleOp moduleOp, const MCRSweepOptions& options) {
    auto expected = test::simulateOutcomes(moduleOp);
    EXPECT_TRUE(expected);
    if (!expected) {
      return failure();
    }
    const size_t pi8Before = countPi8Rotations(moduleOp);
    OwningOpRef<ModuleOp> split = moduleOp.clone();
    groupFixedPointLayers(*split);
    splitIntoRotationLayers(*split);

    auto run = [&](ModuleOp input) -> FailureOr<MCRSweepCounts> {
      auto counts = sweepWithMCR(getMain(input), options);
      EXPECT_TRUE(succeeded(counts));
      if (failed(counts)) {
        return failure();
      }
      expectMCRResult(input, *expected, pi8Before);
      // The schedule runs once and at most once more after each kept
      // attempt, and each kept attempt adds its padded schedule.
      const size_t numSchedules = 1 + counts->numKeptPaddingAttempts;
      EXPECT_GE(counts->numSweeps, 1U);
      EXPECT_LE(counts->numSweeps, (numSchedules * ((2 * options.rounds) + 1)) +
                                       (counts->numKeptPaddingAttempts * 2 *
                                        std::max(options.rounds, 1U)));
      EXPECT_LE(counts->numKeptPaddingAttempts, counts->numPaddingAttempts);
      EXPECT_LE(counts->numPaddingAttempts, options.paddingAttempts);
      EXPECT_EQ(
          counts->numLayersAfter,
          llvm::range_size(getMain(input).getBody().front().getOps<LayerOp>()));
      return counts;
    };
    auto counts = run(moduleOp);
    {
      SCOPED_TRACE("one layer per rotation");
      EXPECT_TRUE(succeeded(run(*split)));
      EXPECT_TRUE(areModulesStructurallyEquivalent(*split, moduleOp));
    }
    return counts;
  }

  /// Runs `pbc-mcr-sweep` with the textual options @p options and checks the
  /// result.
  static void runMCRSweepPass(ModuleOp moduleOp, StringRef options) {
    runMCRPass(moduleOp, createSweepWithMCR(), options);
  }
};

// Fig. 6 of arXiv:2509.20052 in its T layers `{XX, YY} {XY, YX} {XX, YY}
// {XY, YX}`. One StandardMCR sweep exchanges the first pair. Its trailing
// layer `{XX, YY}` shares both axes with the third layer, so the merge guard
// skips the pair at the third layer, which would move XX and YY away again.
// The merging then removes all eight rotations, as Fig. 8 shows: XX and YY
// merge, and the absorption of their π/4 rotations turns the last layer into
// rotations that merge with the first. The counts are the contract here,
// because the guard is the behavior under test.
TEST_F(MCRSweepTest, StandardSweepGuardsMergeOfFig6) {
  auto moduleOp = buildMeasuredProgram(&context, makeTestLetters("XZ"),
                                       makeMCRFig6Rotations());
  auto expected = test::simulateOutcomes(*moduleOp);
  ASSERT_TRUE(expected);
  groupFixedPointLayers(*moduleOp);
  func::FuncOp main = getMain(*moduleOp);
  IRRewriter rewriter(&context);

  MCRSweepCounts counts;
  ASSERT_TRUE(
      succeeded(runMCRSweep(main, MCRRewrite::Standard, rewriter, counts)));
  EXPECT_EQ(counts.numStandardExchanges, 1U);
  EXPECT_EQ(counts.numSkippedPairs, 1U);
  EXPECT_EQ(counts.numSplits, 0U);
  expectMCRSweptLayers(*moduleOp, *expected);
  EXPECT_EQ(countPi8Rotations(*moduleOp), 8U);

  LayerReductionCounts reduction;
  ASSERT_TRUE(succeeded(mergeToFixedPoint(main, rewriter, reduction)));
  expectMCRResult(*moduleOp, *expected, 8);
  EXPECT_EQ(countPi8Rotations(*moduleOp), 0U);
}

// After an exchange whose trailing rotations anticommute with the remainder,
// the sweep skips the window that starts with the authors' changed list,
// although a window there satisfies the relation. One sweep takes exactly
// one exchange and reports one skip.
TEST_F(MCRSweepTest, SkipsWindowAfterSeparateRemainder) {
  struct RemainderCase {
    const char* name;
    MCRRewrite rewrite;
    SmallVector<TestRotation> rotations;
    /// The level of the skipped window after the exchange.
    size_t skippedLevel;
  };
  const SmallVector<RemainderCase, 2> cases = {
      {
          .name = "StandardMCR",
          .rewrite = MCRRewrite::Standard,
          .rotations = makeMCRStandardRemainderRotations(),
          .skippedLevel = 1,
      },
      {
          .name = "EndpointMCR",
          .rewrite = MCRRewrite::Endpoint,
          .rotations = makeMCREndpointRemainderRotations(),
          .skippedLevel = 2,
      },
  };
  for (const RemainderCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = buildMeasuredProgram(&context, makeTestLetters("XYZ"),
                                         testCase.rotations);
    auto expected = test::simulateOutcomes(*moduleOp);
    ASSERT_TRUE(expected);
    groupFixedPointLayers(*moduleOp);
    func::FuncOp main = getMain(*moduleOp);
    IRRewriter rewriter(&context);

    MCRSweepCounts counts;
    ASSERT_TRUE(
        succeeded(runMCRSweep(main, testCase.rewrite, rewriter, counts)));
    const bool standard = testCase.rewrite == MCRRewrite::Standard;
    EXPECT_EQ(counts.numStandardExchanges, standard ? 1U : 0U);
    EXPECT_EQ(counts.numEndpointExchanges, standard ? 0U : 1U);
    EXPECT_EQ(counts.numSkippedPairs, standard ? 1U : 0U);
    EXPECT_EQ(counts.numSkippedTriples, standard ? 0U : 1U);
    expectMCRSweptLayers(*moduleOp, *expected);

    // The skipped window satisfies the relation.
    auto layering = computeRotationLayering(main, LayeringKind::Explicit);
    ASSERT_TRUE(succeeded(layering));
    EXPECT_TRUE(
        findMCRExchange(*layering, testCase.rewrite, testCase.skippedLevel));
  }
}

// Fig. 6 through the pass. The default schedule removes all eight rotations,
// as the paper reports. `rounds=0` runs one EndpointMCR sweep, which splits
// XX, and its merging also removes all rotations.
TEST_F(MCRSweepTest, RemovesAllRotationsOfFig6) {
  const SmallVector<Pauli> measured = makeTestLetters("XZ");
  for (const char* options : {"", "rounds=0"}) {
    SCOPED_TRACE(options);
    auto moduleOp =
        buildMeasuredProgram(&context, measured, makeMCRFig6Rotations());
    runMCRSweepPass(*moduleOp, options);
    EXPECT_EQ(countPi8Rotations(*moduleOp), 0U);
  }
  auto moduleOp =
      buildMeasuredProgram(&context, measured, makeMCRFig6Rotations());
  auto counts = runSweepWithMCR(*moduleOp, makeMCRSweepOptions(0));
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->numSweeps, 1U);
  EXPECT_EQ(counts->numStandardExchanges, 0U);
  EXPECT_GE(counts->numSplits, 1U);
}

// An MCR identity after a rotation P, the construction of Table II of
// arXiv:2509.20052: the pass leaves only P, as the MCR compiler does there.
TEST_F(MCRSweepTest, RemovesMCRIdentityAfterRotation) {
  auto moduleOp = buildMeasuredProgram(&context, makeTestLetters("XYZ"),
                                       makeMCRIdentityAfterRotation());
  auto counts = runSweepWithMCR(*moduleOp, MCRSweepOptions());
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(countPi8Rotations(*moduleOp), 1U);
}

// The first sweep starts before any merge, so two quiet sweeps at the start
// do not end the schedule: the third sweep still finds an exchange, and the
// merging after it lowers the π/8 count from six to four.
TEST_F(MCRSweepTest, SweepsAfterQuietFirstSweeps) {
  auto moduleOp = buildMeasuredProgram(&context, makeTestLetters("XYZ"),
                                       makeMCRQuietSweepsRotations());
  auto counts = runSweepWithMCR(*moduleOp, MCRSweepOptions());
  ASSERT_TRUE(succeeded(counts));
  EXPECT_GE(counts->numSweeps, 3U);
  EXPECT_GE(counts->numEndpointExchanges, 1U);
  EXPECT_LE(countPi8Rotations(*moduleOp), 4U);
}

// Random measured programs (`makeRandomMCRProgram`) with the default
// schedule. Every result keeps the outcome distribution, and across the
// seeds, each rewrite, a split, and each kind of skip occur.
TEST_F(MCRSweepTest, RandomProgramsKeepOutcomeDistribution) {
  MCRSweepCounts total;
  for (uint32_t seed = 0; seed < NUM_MCR_RANDOM_PROGRAMS; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    const TestProgram program = makeRandomMCRProgram(seed);
    auto moduleOp =
        buildMeasuredProgram(&context, program.measured, program.rotations);
    ASSERT_TRUE(succeeded(verifyNormalForm(*moduleOp)));
    auto counts = runSweepWithMCR(*moduleOp, MCRSweepOptions());
    ASSERT_TRUE(succeeded(counts));
    total.numStandardExchanges += counts->numStandardExchanges;
    total.numEndpointExchanges += counts->numEndpointExchanges;
    total.numSplits += counts->numSplits;
    total.numSkippedPairs += counts->numSkippedPairs;
    total.numSkippedTriples += counts->numSkippedTriples;
  }
  EXPECT_GT(total.numStandardExchanges, 0U);
  EXPECT_GT(total.numEndpointExchanges, 0U);
  EXPECT_GT(total.numSplits, 0U);
  EXPECT_GT(total.numSkippedPairs, 0U);
  EXPECT_GT(total.numSkippedTriples, 0U);
}

// The inputs that pbc-mcr-merge rejects fail through pbc-mcr-sweep with the
// same diagnostics and without a change.
TEST_F(MCRSweepTest, RejectsUnsupportedInputWithoutChange) {
  for (const MCRRejectionCase& testCase : makeMCRRejectionCases()) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = parseSourceString<ModuleOp>(testCase.source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    expectMCRPassError(*moduleOp, createSweepWithMCR(), "");
    EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));
  }
}

// The input of `MCRMergeTest.FailsWhenSplitCannotBeAbsorbed`, whose function
// returns its qubits, which breaks the input contract. The first EndpointMCR
// sweep exchanges directly, and the merging skips the sums that it cannot
// absorb. The StandardMCR sweep then splits the first XY, whose Clifford
// rotation cannot be absorbed, so the pass fails with the error of the
// absorption on it.
TEST_F(MCRSweepTest, FailsWhenSplitCannotBeAbsorbed) {
  SmallVector<TestRotation> rotations = makeMCRFig6Rotations();
  rotations[2].name = "offending";
  rotations[3] = invertTestRotation(rotations[3]);
  auto moduleOp = buildUnitaryProgram(&context, 2, rotations);
  ASSERT_TRUE(succeeded(verifyNormalForm(*moduleOp)));
  expectMCRPassError(*moduleOp, createSweepWithMCR(), "");
}

//===----------------------------------------------------------------------===//
// Padding
//===----------------------------------------------------------------------===//

// `padMCRSweepLayers` pads a position whose first member `a` does not
// anticommute with both members of the next layer, as the authors' code
// does. The pads go into a layer without the members that anticommute with
// their axis, and the padded function keeps the outcome distribution. The
// pass with padding keeps it too.
TEST_F(MCRSweepTest, PadsPositionWithUnpairedFirstMember) {
  const SmallVector<Pauli> measured = makeTestLetters("XZ");
  auto moduleOp = buildMeasuredProgram(&context, measured,
                                       makeMCRUnpairedPaddingRotations());
  auto expected = test::simulateOutcomes(*moduleOp);
  ASSERT_TRUE(expected);
  groupFixedPointLayers(*moduleOp);
  func::FuncOp main = getMain(*moduleOp);
  IRRewriter rewriter(&context);
  auto pads = padMCRSweepLayers(main, rewriter);
  ASSERT_TRUE(succeeded(pads));
  EXPECT_EQ(*pads, 1U);
  expectMCRSweptLayers(*moduleOp, *expected);
  auto layering = computeRotationLayering(main, LayeringKind::Explicit);
  ASSERT_TRUE(succeeded(layering));
  const SmallVector<size_t> sizes = llvm::map_to_vector(
      layering->layers, [](const auto& layer) { return layer.size(); });
  EXPECT_EQ(sizes, (SmallVector<size_t>{1, 3, 2}));
  EXPECT_EQ(countPi8Rotations(*moduleOp), 6U);

  auto padded = buildMeasuredProgram(&context, measured,
                                     makeMCRUnpairedPaddingRotations());
  auto counts = runSweepWithMCR(*padded, makeMCRSweepOptions(3, 3));
  ASSERT_TRUE(succeeded(counts));
  EXPECT_GE(counts->numPaddingAttempts, 1U);
}

// A program that only padding lowers (`makeMCRSweepPaddingRotations`).
// Without padding, the pass keeps all six rotations. One padding attempt
// lets StandardMCR exchange `a` and the pad with `b` and `c`, and the merging
// removes two pairs, so the attempt is kept.
TEST_F(MCRSweepTest, PaddingLowersProgramWithoutWindow) {
  const SmallVector<Pauli> measured = makeTestLetters("XZ");
  auto unpadded =
      buildMeasuredProgram(&context, measured, makeMCRSweepPaddingRotations());
  auto plain = runSweepWithMCR(*unpadded, MCRSweepOptions());
  ASSERT_TRUE(succeeded(plain));
  EXPECT_EQ(plain->numStandardExchanges + plain->numEndpointExchanges, 0U);
  EXPECT_EQ(countPi8Rotations(*unpadded), 6U);

  auto padded =
      buildMeasuredProgram(&context, measured, makeMCRSweepPaddingRotations());
  auto counts = runSweepWithMCR(*padded, makeMCRSweepOptions(3, 3));
  ASSERT_TRUE(succeeded(counts));
  EXPECT_GE(counts->numKeptPaddingAttempts, 1U);
  EXPECT_GE(counts->numPads, 1U);
  EXPECT_LT(countPi8Rotations(*padded), 6U);

  auto pass =
      buildMeasuredProgram(&context, measured, makeMCRSweepPaddingRotations());
  runMCRSweepPass(*pass, "padding-attempts=3");
  EXPECT_LT(countPi8Rotations(*pass), 6U);
}

// On the random programs, padding never leaves more rotations than the pass
// without padding. A discarded attempt leaves no trace: with one attempt, a
// program whose attempt is discarded gives the module of the pass without
// padding. Across the seeds, attempts are kept and discarded.
TEST_F(MCRSweepTest, PaddingIsNeverWorse) {
  size_t numKept = 0;
  size_t numDiscarded = 0;
  for (uint32_t seed = 0; seed < NUM_MCR_RANDOM_PROGRAMS; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    const TestProgram program = makeRandomMCRProgram(seed);
    auto build = [&] {
      return buildMeasuredProgram(&context, program.measured,
                                  program.rotations);
    };
    auto unpadded = build();
    ASSERT_TRUE(succeeded(runSweepWithMCR(*unpadded, MCRSweepOptions())));
    {
      SCOPED_TRACE("padding-attempts=3");
      auto padded = build();
      ASSERT_TRUE(
          succeeded(runSweepWithMCR(*padded, makeMCRSweepOptions(3, 3))));
      EXPECT_LE(countPi8Rotations(*padded), countPi8Rotations(*unpadded));
    }
    SCOPED_TRACE("padding-attempts=1");
    auto once = build();
    auto counts = runSweepWithMCR(*once, makeMCRSweepOptions(3, 1));
    ASSERT_TRUE(succeeded(counts));
    numKept += counts->numKeptPaddingAttempts;
    if (counts->numKeptPaddingAttempts < counts->numPaddingAttempts) {
      ++numDiscarded;
      EXPECT_TRUE(areModulesStructurallyEquivalent(*once, *unpadded));
    }
  }
  EXPECT_GT(numKept, 0U);
  EXPECT_GT(numDiscarded, 0U);
}

} // namespace
