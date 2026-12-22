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

namespace {

/// `applyStandardMCR` or `applyEndpointMCR`.
using MCRApply = FailureOr<MultiProductRewrite> (*)(PPROp, PPROp, PPROp, PPROp,
                                                    RewriterBase&);

} // namespace

/// Returns the rotations of `@main` in block order.
static SmallVector<PPROp> getMCRRotations(ModuleOp moduleOp) {
  auto main = moduleOp.lookupSymbol<func::FuncOp>("main");
  return llvm::to_vector(main.getBody().front().getOps<PPROp>());
}

/// Applies @p apply to the rotations of `@main` at @p window in block order.
static FailureOr<MultiProductRewrite>
applyMCRToWindow(MCRApply apply, ModuleOp moduleOp,
                 const std::array<size_t, 4>& window, RewriterBase& rewriter) {
  SmallVector<PPROp> rotations = getMCRRotations(moduleOp);
  return apply(rotations[window[0]], rotations[window[1]], rotations[window[2]],
               rotations[window[3]], rewriter);
}

/// Returns a rotation in the custom syntax of `pbc.ppr`, such as
/// "XY -pi_8".
static std::string describeMCRRotation(PPROp rotation) {
  std::string text;
  for (const Pauli letter : rotation.getLetters()) {
    text += stringifyPauli(letter).str();
  }
  text += rotation.getSign() == Sign::Minus ? " -" : " ";
  text += "pi_" + std::to_string(uint64_t{1} << rotation.getAngleExponent());
  return text;
}

/// Returns the name of @p loc, or an empty string if it is not a `NameLoc`.
static std::string getMCRLocationName(Location loc) {
  auto name = dyn_cast<NameLoc>(loc);
  return name ? name.getName().str() : std::string();
}

/// Expects that the Clifford rotation of @p result, if any, and its four
/// rotations follow one another in block order.
static void expectContiguousMCRResult(const MultiProductRewrite& result) {
  Operation* previous = result.clifford;
  for (PPROp rotation : result.rotations) {
    ASSERT_TRUE(rotation);
    if (previous != nullptr) {
      EXPECT_EQ(previous->getNextNode(), rotation.getOperation());
    }
    previous = rotation;
  }
}

namespace {

class MCRRewriteTest : public pbc::test::PBCHarnessTest {
protected:
  /// Applies @p apply to @p window of @p moduleOp and expects success, a
  /// contiguous result, valid linear IR, and the unitary of @p original.
  FailureOr<MultiProductRewrite>
  expectUnitaryKept(MCRApply apply, ModuleOp moduleOp, ModuleOp original,
                    const std::array<size_t, 4>& window, unsigned numQubits) {
    IRRewriter rewriter(&context);
    auto result = applyMCRToWindow(apply, moduleOp, window, rewriter);
    EXPECT_TRUE(succeeded(result));
    if (failed(result)) {
      return failure();
    }
    expectContiguousMCRResult(*result);
    EXPECT_TRUE(succeeded(verify(moduleOp)));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
    ::mqt::test::expectFullUnitaryEqual(original, moduleOp, numQubits);
    return result;
  }
};

//===----------------------------------------------------------------------===//
// Fig. 6
//===----------------------------------------------------------------------===//

// The rotations of Fig. 6 of arXiv:2509.20052 in all four cases. Each
// location names the role of the rotation in the window. The result has the
// documented order, keeps the locations, and keeps the unitary.
TEST_F(MCRRewriteTest, RewritesFig6Windows) {
  struct Fig6Case {
    const char* name;
    MCRApply apply;
    SmallVector<TestRotation> window;
    /// The roles of the result rotations, in order.
    StringRef newRoles;
    /// The rotations in block order after the rewrite.
    SmallVector<std::string> expected;
  };
  const SmallVector<Fig6Case, 4> cases = {
      {
          .name = "StandardMCR, D = -ABC",
          .apply = applyStandardMCR,
          .window =
              {
                  makeTestRotation("XX", Sign::Plus, 3, "A"),
                  makeTestRotation("YY", Sign::Plus, 3, "B"),
                  makeTestRotation("XY", Sign::Plus, 3, "C"),
                  makeTestRotation("YX", Sign::Plus, 3, "D"),
              },
          .newRoles = "CDAB",
          .expected = {"XY pi_8", "YX pi_8", "XX pi_8", "YY pi_8"},
      },
      {
          .name = "StandardMCR, D = +ABC",
          .apply = applyStandardMCR,
          .window =
              {
                  makeTestRotation("XX", Sign::Plus, 3, "A"),
                  makeTestRotation("YY", Sign::Plus, 3, "B"),
                  makeTestRotation("XY", Sign::Plus, 3, "C"),
                  makeTestRotation("YX", Sign::Minus, 3, "D"),
              },
          .newRoles = "CDAB",
          .expected = {"XX pi_4", "XY pi_8", "YX -pi_8", "XX -pi_8", "YY pi_8"},
      },
      {
          .name = "EndpointMCR, D = -ABC",
          .apply = applyEndpointMCR,
          .window =
              {
                  makeTestRotation("XX", Sign::Plus, 3, "C"),
                  makeTestRotation("XY", Sign::Plus, 3, "A"),
                  makeTestRotation("YX", Sign::Plus, 3, "B"),
                  makeTestRotation("YY", Sign::Plus, 3, "D"),
              },
          .newRoles = "DABC",
          .expected = {"XX pi_4", "YY pi_8", "XY pi_8", "YX pi_8", "XX -pi_8"},
      },
      {
          .name = "EndpointMCR, D = +ABC",
          .apply = applyEndpointMCR,
          .window =
              {
                  makeTestRotation("XX", Sign::Plus, 3, "C"),
                  makeTestRotation("XY", Sign::Plus, 3, "A"),
                  makeTestRotation("YX", Sign::Plus, 3, "B"),
                  makeTestRotation("YY", Sign::Minus, 3, "D"),
              },
          .newRoles = "DABC",
          .expected = {"YY -pi_8", "XY pi_8", "YX pi_8", "XX pi_8"},
      },
  };

  for (const Fig6Case& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = buildUnitaryProgram(&context, 2, testCase.window);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    auto result = expectUnitaryKept(testCase.apply, *moduleOp, *original,
                                    {0, 1, 2, 3}, 2);
    ASSERT_TRUE(succeeded(result));

    EXPECT_EQ(
        llvm::map_to_vector(getMCRRotations(*moduleOp), describeMCRRotation),
        testCase.expected);
    // A split has five rotations, with the Clifford rotation first.
    EXPECT_EQ(bool(result->clifford), testCase.expected.size() == 5);
    for (auto [rotation, role] :
         llvm::zip_equal(result->rotations, testCase.newRoles)) {
      EXPECT_EQ(getMCRLocationName(rotation.getLoc()), std::string(1, role));
    }
    if (result->clifford) {
      // The split rotation is the first rotation of the window.
      EXPECT_EQ(getMCRLocationName(result->clifford.getLoc()),
                testCase.window.front().name);
    }
  }
}

} // namespace

//===----------------------------------------------------------------------===//
// Random windows
//===----------------------------------------------------------------------===//

namespace {

// Random windows on three qubits with random signs, exponents, operand orders,
// and rotations before and after the window. The test computes the sign of
// the relation with its own letter table and chooses the case. Every result
// keeps the unitary, and each of the four cases occurs.
TEST_F(MCRRewriteTest, RewritesRandomWindows) {
  // The number of results for each rewrite (0: StandardMCR, 1: EndpointMCR)
  // without and with a split.
  std::array<std::array<unsigned, 2>, 2> counts{};
  for (uint32_t seed = 0; seed < 40; ++seed) {
    std::mt19937 rng(seed);
    for (const unsigned rewrite : {0U, 1U}) {
      SCOPED_TRACE(testing::Message()
                   << "seed " << seed << ", rewrite " << rewrite);
      const bool isStandard = rewrite == 0;
      const auto [a, b, c, d, negativeProduct] = makeRandomMCRRelation(rng);

      // Choose σ of D = σ·ABC, and the sign of D to match it.
      const bool negativeA = rng() % 2 == 1;
      const bool negativeB = rng() % 2 == 1;
      const bool negativeC = rng() % 2 == 1;
      const bool negativeSigma = rng() % 2 == 1;
      // s_D = σ·s·s_A·s_B·s_C, where d = s·abc.
      bool negativeD = negativeSigma;
      for (const bool negative :
           {negativeProduct, negativeA, negativeB, negativeC}) {
        negativeD = negativeD != negative;
      }
      const bool splits = isStandard ? !negativeSigma : negativeSigma;
      uint64_t exponentAB = 3 + (rng() % 2);
      uint64_t exponentCD = 3 + (rng() % 2);
      if (splits && isStandard) {
        exponentAB = 3;
      } else if (splits) {
        exponentCD = 3;
      }
      TestRotation rotationA =
          makeRandomMCRRotation(a, makeTestSign(negativeA), exponentAB, rng);
      TestRotation rotationB =
          makeRandomMCRRotation(b, makeTestSign(negativeB), exponentAB, rng);
      TestRotation rotationC =
          makeRandomMCRRotation(c, makeTestSign(negativeC), exponentCD, rng);
      TestRotation rotationD =
          makeRandomMCRRotation(d, makeTestSign(negativeD), exponentCD, rng);

      SmallVector<TestRotation> rotations;
      auto addFiller = [&] {
        rotations.push_back(makeRandomMCRRotation(makeRandomMCRProduct(rng),
                                                  makeTestSign(rng() % 2 == 1),
                                                  3 + (rng() % 2), rng));
      };
      const size_t numBefore = rng() % 3;
      for (size_t i = 0; i < numBefore; ++i) {
        addFiller();
      }
      if (isStandard) {
        rotations.append({rotationA, rotationB, rotationC, rotationD});
      } else {
        rotations.append({rotationC, rotationA, rotationB, rotationD});
      }
      const size_t numAfter = rng() % 3;
      for (size_t i = 0; i < numAfter; ++i) {
        addFiller();
      }

      auto moduleOp = buildUnitaryProgram(&context, MCR_NUM_QUBITS, rotations);
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      OwningOpRef<ModuleOp> original = moduleOp->clone();
      auto result = expectUnitaryKept(
          isStandard ? applyStandardMCR : applyEndpointMCR, *moduleOp,
          *original, {numBefore, numBefore + 1, numBefore + 2, numBefore + 3},
          MCR_NUM_QUBITS);
      ASSERT_TRUE(succeeded(result));
      EXPECT_EQ(bool(result->clifford), splits);
      ++counts[rewrite][splits ? 1 : 0];
    }
  }
  for (const auto& rewriteCounts : counts) {
    for (const unsigned count : rewriteCounts) {
      EXPECT_GT(count, 0U);
    }
  }
}

//===----------------------------------------------------------------------===//
// Rejections
//===----------------------------------------------------------------------===//

// Windows that break a condition. Each program names the rotation of the
// expected error with `loc("offending")`, and the IR stays unchanged.
TEST_F(MCRRewriteTest, RejectsInvalidWindows) {
  struct RejectedMCRCase {
    const char* name;
    MCRApply apply;
    SmallVector<TestRotation> rotations;
    std::array<size_t, 4> window;
  };
  const SmallVector<RejectedMCRCase, 7> cases = {
      {
          .name = "rotation between window rotations",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeTestRotation("XX"),
                  makeTestRotation("YY"),
                  makeTestRotation("ZZ"),
                  makeTestRotation("XY", Sign::Plus, 3, "offending"),
                  makeTestRotation("YX"),
              },
          .window = {0, 1, 3, 4},
      },
      {
          .name = "Clifford rotation",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeTestRotation("XX", Sign::Plus, 2, "offending"),
                  makeTestRotation("YY"),
                  makeTestRotation("XY"),
                  makeTestRotation("YX"),
              },
          .window = {0, 1, 2, 3},
      },
      {
          .name = "exponents of a pair differ",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeTestRotation("XX"),
                  makeTestRotation("YY"),
                  makeTestRotation("XY"),
                  makeTestRotation("YX", Sign::Plus, 4, "offending"),
              },
          .window = {0, 1, 2, 3},
      },
      {
          .name = "A and B anticommute",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeTestRotation("XX"),
                  makeTestRotation("YI", Sign::Plus, 3, "offending"),
                  makeTestRotation("XY"),
                  makeTestRotation("YX"),
              },
          .window = {0, 1, 2, 3},
      },
      {
          .name = "D with another axis",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeTestRotation("XX"),
                  makeTestRotation("YY"),
                  makeTestRotation("XY"),
                  makeTestRotation("ZZ", Sign::Plus, 3, "offending"),
              },
          .window = {0, 1, 2, 3},
      },
      {
          .name = "StandardMCR splits a rotation with k = 4",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeTestRotation("XX", Sign::Plus, 4, "offending"),
                  makeTestRotation("YY", Sign::Plus, 4),
                  makeTestRotation("XY"),
                  makeTestRotation("YX", Sign::Minus),
              },
          .window = {0, 1, 2, 3},
      },
      {
          .name = "EndpointMCR splits a rotation with k = 4",
          .apply = applyEndpointMCR,
          .rotations =
              {
                  makeTestRotation("XX", Sign::Plus, 4, "offending"),
                  makeTestRotation("XY"),
                  makeTestRotation("YX"),
                  makeTestRotation("YY", Sign::Plus, 4),
              },
          .window = {0, 1, 2, 3},
      },
  };

  for (const RejectedMCRCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = buildUnitaryProgram(&context, 2, testCase.rotations);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    std::string diagnostics;
    bool onOffendingOp = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str() + "\n";
      if (auto name = dyn_cast<NameLoc>(diagnostic.getLocation())) {
        onOffendingOp |= name.getName() == "offending";
      }
      return success();
    });
    IRRewriter rewriter(&context);
    EXPECT_TRUE(failed(applyMCRToWindow(testCase.apply, *moduleOp,
                                        testCase.window, rewriter)));
    EXPECT_TRUE(onOffendingOp) << diagnostics;
    EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));
  }
}

} // namespace

//===----------------------------------------------------------------------===//
// Padded StandardMCR
//===----------------------------------------------------------------------===//

/// Applies `applyPaddedStandardMCR` to the rotations of `@main` at @p window
/// in block order.
static FailureOr<PaddedMultiProductRewrite>
applyPaddedMCRToWindow(ModuleOp moduleOp, const std::array<size_t, 3>& window,
                       RewriterBase& rewriter) {
  SmallVector<PPROp> rotations = getMCRRotations(moduleOp);
  return applyPaddedStandardMCR(rotations[window[0]], rotations[window[1]],
                                rotations[window[2]], rewriter);
}

/// Applies `applyPaddedStandardMCR` to @p window of @p moduleOp and expects
/// success, five contiguous rotations without a Clifford rotation, valid
/// linear IR, and the unitary of @p original.
static FailureOr<PaddedMultiProductRewrite>
expectPaddedUnitaryKept(ModuleOp moduleOp, ModuleOp original,
                        const std::array<size_t, 3>& window,
                        unsigned numQubits) {
  IRRewriter rewriter(moduleOp.getContext());
  auto result = applyPaddedMCRToWindow(moduleOp, window, rewriter);
  EXPECT_TRUE(succeeded(result));
  if (failed(result)) {
    return failure();
  }
  for (size_t i = 1; i < result->rotations.size(); ++i) {
    PPROp rotation = result->rotations[i];
    EXPECT_EQ(result->rotations[i - 1]->getNextNode(), rotation.getOperation());
  }
  EXPECT_TRUE(llvm::none_of(getMCRRotations(moduleOp), [](PPROp rotation) {
    return rotation.isClifford();
  }));
  EXPECT_TRUE(succeeded(verify(moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
  ::mqt::test::expectFullUnitaryEqual(original, moduleOp, numQubits);
  return result;
}

namespace {

// The pair XX, YY of Fig. 6 with S = XY before and after it. Here
// PQS = −YX, so the pad X is `YX pi_8` and the compensation Y is
// `YX -pi_8`. The result has the documented order, keeps the unitary, and
// gives the pad and the compensation the location of S.
TEST_F(MCRRewriteTest, RewritesPaddedFig6Windows) {
  struct PaddedCase {
    const char* name;
    SmallVector<TestRotation> window;
    /// The rotations in block order after the rewrite.
    SmallVector<std::string> expected;
    /// The location names of the result rotations.
    SmallVector<std::string> locations;
  };
  const SmallVector<PaddedCase, 2> cases = {
      {
          .name = "pad before the window",
          .window =
              {
                  makeTestRotation("XY", Sign::Plus, 3, "S"),
                  makeTestRotation("XX", Sign::Plus, 3, "P"),
                  makeTestRotation("YY", Sign::Plus, 3, "Q"),
              },
          .expected = {"YX -pi_8", "XX pi_8", "YY pi_8", "YX pi_8", "XY pi_8"},
          .locations = {"S", "P", "Q", "S", "S"},
      },
      {
          .name = "pad after the window",
          .window =
              {
                  makeTestRotation("XX", Sign::Plus, 3, "P"),
                  makeTestRotation("YY", Sign::Plus, 3, "Q"),
                  makeTestRotation("XY", Sign::Plus, 3, "S"),
              },
          .expected = {"XY pi_8", "YX pi_8", "XX pi_8", "YY pi_8", "YX -pi_8"},
          .locations = {"S", "S", "P", "Q", "S"},
      },
  };

  for (const PaddedCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = buildUnitaryProgram(&context, 2, testCase.window);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    auto result = expectPaddedUnitaryKept(*moduleOp, *original, {0, 1, 2}, 2);
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(
        llvm::map_to_vector(getMCRRotations(*moduleOp), describeMCRRotation),
        testCase.expected);
    EXPECT_EQ(llvm::map_to_vector(result->rotations,
                                  [](PPROp rotation) {
                                    return getMCRLocationName(
                                        rotation.getLoc());
                                  }),
              testCase.locations);
  }
}

// Random windows on three qubits, with S before or after the pair, random
// signs, exponents, operand orders, and rotations before and after the window.
// Every result keeps the unitary without a split, and the pad and the
// compensation have one axis, opposite signs, and the exponent of S.
TEST_F(MCRRewriteTest, RewritesRandomPaddedWindows) {
  std::array<unsigned, 2> counts{};
  for (uint32_t seed = 0; seed < 40; ++seed) {
    std::mt19937 rng(seed);
    for (const bool padsBefore : {true, false}) {
      SCOPED_TRACE(testing::Message()
                   << "seed " << seed << ", pad before " << padsBefore);
      // P = a and Q = b commute, and S = c anticommutes with both.
      const MCRRandomRelation relation = makeRandomMCRRelation(rng);
      const uint64_t exponentPQ = 3 + (rng() % 2);
      const uint64_t exponentS = 3 + (rng() % 2);
      TestRotation rotationP = makeRandomMCRRotation(
          relation.a, makeTestSign(rng() % 2 == 1), exponentPQ, rng);
      TestRotation rotationQ = makeRandomMCRRotation(
          relation.b, makeTestSign(rng() % 2 == 1), exponentPQ, rng);
      TestRotation rotationS = makeRandomMCRRotation(
          relation.c, makeTestSign(rng() % 2 == 1), exponentS, rng);

      SmallVector<TestRotation> rotations;
      auto addFiller = [&] {
        rotations.push_back(makeRandomMCRRotation(makeRandomMCRProduct(rng),
                                                  makeTestSign(rng() % 2 == 1),
                                                  3 + (rng() % 2), rng));
      };
      const size_t numBefore = rng() % 3;
      for (size_t i = 0; i < numBefore; ++i) {
        addFiller();
      }
      if (padsBefore) {
        rotations.append({rotationS, rotationP, rotationQ});
      } else {
        rotations.append({rotationP, rotationQ, rotationS});
      }
      const size_t numAfter = rng() % 3;
      for (size_t i = 0; i < numAfter; ++i) {
        addFiller();
      }

      auto moduleOp = buildUnitaryProgram(&context, MCR_NUM_QUBITS, rotations);
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      OwningOpRef<ModuleOp> original = moduleOp->clone();
      auto result = expectPaddedUnitaryKept(
          *moduleOp, *original, {numBefore, numBefore + 1, numBefore + 2},
          MCR_NUM_QUBITS);
      ASSERT_TRUE(succeeded(result));
      EXPECT_EQ(getMCRRotations(*moduleOp).size(), rotations.size() + 2);
      // Y, P, Q, X, S or S, X, P, Q, Y.
      PPROp pad = result->rotations[padsBefore ? 3 : 1];
      PPROp compensation = result->rotations[padsBefore ? 0 : 4];
      EXPECT_EQ(pad.getPaulis(), compensation.getPaulis());
      EXPECT_NE(pad.getSign(), compensation.getSign());
      EXPECT_EQ(pad.getAngleExponent(), exponentS);
      EXPECT_EQ(compensation.getAngleExponent(), exponentS);
      ++counts[padsBefore ? 0 : 1];
    }
  }
  EXPECT_GT(counts[0], 0U);
  EXPECT_GT(counts[1], 0U);
}

// Windows that break a condition of the padded rewrite. Each program names the
// rotation of the expected error with `loc("offending")`, and the IR stays
// unchanged.
TEST_F(MCRRewriteTest, RejectsInvalidPaddedWindows) {
  struct RejectedPaddedCase {
    const char* name;
    SmallVector<TestRotation> rotations;
    std::array<size_t, 3> window;
  };
  const SmallVector<RejectedPaddedCase, 7> cases = {
      {
          .name = "no rotation anticommutes with both others",
          .rotations =
              {
                  makeTestRotation("XY", Sign::Plus, 3, "offending"),
                  makeTestRotation("XX"),
                  makeTestRotation("ZZ"),
              },
          .window = {0, 1, 2},
      },
      {
          .name = "the pair anticommutes",
          .rotations =
              {
                  makeTestRotation("XI"),
                  makeTestRotation("YI"),
                  makeTestRotation("ZI", Sign::Plus, 3, "offending"),
              },
          .window = {0, 1, 2},
      },
      {
          .name = "the pair has one axis",
          .rotations =
              {
                  makeTestRotation("XY"),
                  makeTestRotation("XX"),
                  makeTestRotation("XX", Sign::Minus, 3, "offending"),
              },
          .window = {0, 1, 2},
      },
      {
          .name = "rotation between window rotations",
          .rotations =
              {
                  makeTestRotation("XY"),
                  makeTestRotation("ZZ"),
                  makeTestRotation("XX", Sign::Plus, 3, "offending"),
                  makeTestRotation("YY"),
              },
          .window = {0, 2, 3},
      },
      {
          .name = "Clifford rotation",
          .rotations =
              {
                  makeTestRotation("XY", Sign::Plus, 2, "offending"),
                  makeTestRotation("XX"),
                  makeTestRotation("YY"),
              },
          .window = {0, 1, 2},
      },
      {
          .name = "exponents of the pair differ, pad before",
          .rotations =
              {
                  makeTestRotation("XY"),
                  makeTestRotation("XX"),
                  makeTestRotation("YY", Sign::Plus, 4, "offending"),
              },
          .window = {0, 1, 2},
      },
      {
          .name = "exponents of the pair differ, pad after",
          .rotations =
              {
                  makeTestRotation("XX"),
                  makeTestRotation("YY", Sign::Plus, 4, "offending"),
                  makeTestRotation("XY"),
              },
          .window = {0, 1, 2},
      },
  };

  for (const RejectedPaddedCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = buildUnitaryProgram(&context, 2, testCase.rotations);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    std::string diagnostics;
    bool onOffendingOp = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str() + "\n";
      if (auto name = dyn_cast<NameLoc>(diagnostic.getLocation())) {
        onOffendingOp |= name.getName() == "offending";
      }
      return success();
    });
    IRRewriter rewriter(&context);
    EXPECT_TRUE(
        failed(applyPaddedMCRToWindow(*moduleOp, testCase.window, rewriter)));
    EXPECT_TRUE(onOffendingOp) << diagnostics;
    EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));
  }
}

} // namespace
