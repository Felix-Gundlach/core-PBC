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
#include "Support/IRVerification.h"
#include "Transforms/MCRMerge.h"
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

namespace {

/// `applyStandardMCR` or `applyEndpointMCR`.
using MCRApply = FailureOr<MultiProductRewrite> (*)(PPROp, PPROp, PPROp, PPROp,
                                                    RewriterBase&);

/// One rotation of a test program.
struct MCRTestRotation {
  /// The letters, one for each qubit in `qubits`.
  SmallVector<Pauli> letters;
  Sign sign = Sign::Plus;
  uint64_t exponent = 3;
  /// The name of the location, or empty for an unknown location.
  std::string name;
  /// The qubits on which the rotation acts. Empty means all qubits in order.
  SmallVector<unsigned> qubits;
};

} // namespace

/// Returns a rotation on all qubits with the letters @p letters, such as
/// "XY".
static MCRTestRotation makeMCRRotation(StringRef letters,
                                       Sign sign = Sign::Plus,
                                       uint64_t exponent = 3,
                                       StringRef name = "") {
  MCRTestRotation rotation;
  for (const char letter : letters) {
    rotation.letters.push_back(*symbolizePauli(StringRef(&letter, 1)));
  }
  rotation.sign = sign;
  rotation.exponent = exponent;
  rotation.name = name.str();
  return rotation;
}

/// Appends @p rotations at the insertion point of @p builder and updates
/// @p qubits, the current value of each qubit.
static void appendMCRRotations(OpBuilder& builder,
                               ArrayRef<MCRTestRotation> rotations,
                               SmallVector<Value>& qubits) {
  const Location unknown = builder.getUnknownLoc();
  for (const MCRTestRotation& rotation : rotations) {
    SmallVector<unsigned> targets = rotation.qubits;
    if (targets.empty()) {
      for (unsigned q = 0; q < qubits.size(); ++q) {
        targets.push_back(q);
      }
    }
    const Location loc =
        rotation.name.empty()
            ? unknown
            : Location(NameLoc::get(builder.getStringAttr(rotation.name)));
    SmallVector<Value> operands =
        llvm::map_to_vector(targets, [&](unsigned q) { return qubits[q]; });
    auto op = PPROp::create(builder, loc, operands, rotation.letters,
                            rotation.sign, rotation.exponent);
    for (auto [q, result] : llvm::zip_equal(targets, op.getQubitsOut())) {
      qubits[q] = result;
    }
  }
}

/// Returns `@main` with @p numQubits qubit arguments that applies
/// @p rotations and returns the qubits.
static OwningOpRef<ModuleOp>
buildMCRProgram(MLIRContext* context, unsigned numQubits,
                ArrayRef<MCRTestRotation> rotations) {
  OpBuilder builder(context);
  const Location unknown = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> moduleOp = ModuleOp::create(unknown);
  builder.setInsertionPointToEnd(moduleOp->getBody());
  SmallVector<Type> types(numQubits, qco::QubitType::get(context));
  auto main = func::FuncOp::create(builder, unknown, "main",
                                   builder.getFunctionType(types, types));
  Block* body = main.addEntryBlock();
  builder.setInsertionPointToStart(body);
  SmallVector<Value> qubits(body->getArguments());
  appendMCRRotations(builder, rotations, qubits);
  func::ReturnOp::create(builder, unknown, qubits);
  return moduleOp;
}

/// Returns `@main` that applies @p rotations to fresh qubits, one for each
/// letter of @p measured, measures qubit `q` in the letter `measured[q]`, and
/// returns the outcomes. Each qubit ends at `qco.sink`.
static OwningOpRef<ModuleOp>
buildMeasuredMCRProgram(MLIRContext* context, ArrayRef<Pauli> measured,
                        ArrayRef<MCRTestRotation> rotations) {
  OpBuilder builder(context);
  const Location unknown = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> moduleOp = ModuleOp::create(unknown);
  builder.setInsertionPointToEnd(moduleOp->getBody());
  auto main = func::FuncOp::create(builder, unknown, "main",
                                   builder.getFunctionType({}, {}));
  builder.setInsertionPointToStart(main.addEntryBlock());
  SmallVector<Value> qubits;
  for (size_t q = 0; q < measured.size(); ++q) {
    qubits.push_back(qco::AllocOp::create(builder, unknown).getResult());
  }
  appendMCRRotations(builder, rotations, qubits);
  SmallVector<Value> outcomes;
  for (auto [qubit, letter] : llvm::zip_equal(qubits, measured)) {
    auto measurement = PPMOp::create(builder, unknown, ValueRange{qubit},
                                     {letter}, Sign::Plus);
    qubit = measurement.getQubitsOut()[0];
    outcomes.push_back(measurement.getResult());
  }
  for (Value qubit : qubits) {
    qco::SinkOp::create(builder, unknown, qubit);
  }
  func::ReturnOp::create(builder, unknown, outcomes);
  main.setFunctionType(
      builder.getFunctionType({}, ValueRange(outcomes).getTypes()));
  return moduleOp;
}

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
  for (const Pauli letter :
       rotation.getPaulis().getAsValueRange<PauliAttr, Pauli>()) {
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

class MCRRewriteTest : public testing::Test {
protected:
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<func::FuncDialect, PBCDialect, qco::QCODialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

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

  MLIRContext context;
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
    SmallVector<MCRTestRotation> window;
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
                  makeMCRRotation("XX", Sign::Plus, 3, "A"),
                  makeMCRRotation("YY", Sign::Plus, 3, "B"),
                  makeMCRRotation("XY", Sign::Plus, 3, "C"),
                  makeMCRRotation("YX", Sign::Plus, 3, "D"),
              },
          .newRoles = "CDAB",
          .expected = {"XY pi_8", "YX pi_8", "XX pi_8", "YY pi_8"},
      },
      {
          .name = "StandardMCR, D = +ABC",
          .apply = applyStandardMCR,
          .window =
              {
                  makeMCRRotation("XX", Sign::Plus, 3, "A"),
                  makeMCRRotation("YY", Sign::Plus, 3, "B"),
                  makeMCRRotation("XY", Sign::Plus, 3, "C"),
                  makeMCRRotation("YX", Sign::Minus, 3, "D"),
              },
          .newRoles = "CDAB",
          .expected = {"XX pi_4", "XY pi_8", "YX -pi_8", "XX -pi_8", "YY pi_8"},
      },
      {
          .name = "EndpointMCR, D = -ABC",
          .apply = applyEndpointMCR,
          .window =
              {
                  makeMCRRotation("XX", Sign::Plus, 3, "C"),
                  makeMCRRotation("XY", Sign::Plus, 3, "A"),
                  makeMCRRotation("YX", Sign::Plus, 3, "B"),
                  makeMCRRotation("YY", Sign::Plus, 3, "D"),
              },
          .newRoles = "DABC",
          .expected = {"XX pi_4", "YY pi_8", "XY pi_8", "YX pi_8", "XX -pi_8"},
      },
      {
          .name = "EndpointMCR, D = +ABC",
          .apply = applyEndpointMCR,
          .window =
              {
                  makeMCRRotation("XX", Sign::Plus, 3, "C"),
                  makeMCRRotation("XY", Sign::Plus, 3, "A"),
                  makeMCRRotation("YX", Sign::Plus, 3, "B"),
                  makeMCRRotation("YY", Sign::Minus, 3, "D"),
              },
          .newRoles = "DABC",
          .expected = {"YY -pi_8", "XY pi_8", "YX pi_8", "XX pi_8"},
      },
  };

  for (const Fig6Case& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = buildMCRProgram(&context, 2, testCase.window);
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

/// The number of qubits of the random windows.
static constexpr unsigned MCR_NUM_QUBITS = 3;

/// A Pauli product on the qubits of the random windows, without sign.
using MCRProduct = std::array<Pauli, MCR_NUM_QUBITS>;

/// Returns `a·b = i^e·p` as `(p, e)` for two letters.
///
/// The table is independent of `PauliString`: `XY = iZ`, `YZ = iX`, and
/// `ZX = iY`, and the reverse order gives `−i`.
static std::pair<Pauli, unsigned> multiplyMCRLetters(Pauli a, Pauli b) {
  if (a == Pauli::I) {
    return {b, 0};
  }
  if (b == Pauli::I) {
    return {a, 0};
  }
  if (a == b) {
    return {Pauli::I, 0};
  }
  static constexpr std::array CYCLE = {Pauli::X, Pauli::Y, Pauli::Z};
  const auto indexA =
      static_cast<unsigned>(llvm::find(CYCLE, a) - CYCLE.begin());
  const auto indexB =
      static_cast<unsigned>(llvm::find(CYCLE, b) - CYCLE.begin());
  return {CYCLE.at(3 - indexA - indexB), indexB == (indexA + 1) % 3 ? 1U : 3U};
}

/// Returns true if two products anticommute.
static bool anticommuteMCR(const MCRProduct& a, const MCRProduct& b) {
  unsigned differing = 0;
  for (auto [x, y] : llvm::zip_equal(a, b)) {
    if (x != Pauli::I && y != Pauli::I && x != y) {
      ++differing;
    }
  }
  return differing % 2 == 1;
}

/// Returns a random product other than the identity.
static MCRProduct makeRandomMCRProduct(std::mt19937& rng) {
  static constexpr std::array LETTERS = {
      Pauli::I,
      Pauli::X,
      Pauli::Y,
      Pauli::Z,
  };
  MCRProduct product{};
  do {
    for (Pauli& letter : product) {
      letter = LETTERS.at(rng() % LETTERS.size());
    }
  } while (llvm::all_of(product, [](Pauli p) { return p == Pauli::I; }));
  return product;
}

/// Returns a rotation with the axis @p product on its support and random
/// other qubits, in random order, with the letter I on the other qubits.
static MCRTestRotation makeRandomMCRRotation(const MCRProduct& product,
                                             Sign sign, uint64_t exponent,
                                             std::mt19937& rng) {
  MCRTestRotation rotation;
  rotation.sign = sign;
  rotation.exponent = exponent;
  for (unsigned q = 0; q < MCR_NUM_QUBITS; ++q) {
    if (product[q] != Pauli::I || rng() % 2 == 0) {
      rotation.qubits.push_back(q);
    }
  }
  // A Fisher–Yates shuffle orders the qubits.
  for (size_t i = rotation.qubits.size(); i > 1; --i) {
    std::swap(rotation.qubits[i - 1], rotation.qubits[rng() % i]);
  }
  for (const unsigned q : rotation.qubits) {
    rotation.letters.push_back(product[q]);
  }
  return rotation;
}

static Sign makeMCRSign(bool negative) {
  return negative ? Sign::Minus : Sign::Plus;
}

namespace {

/// Four products that satisfy the relation up to a sign.
struct MCRRandomRelation {
  MCRProduct a;
  MCRProduct b;
  MCRProduct c;
  /// The unsigned product with the axis of `abc`.
  MCRProduct d;
  /// True if `abc = −d`.
  bool negativeProduct;
};

} // namespace

/// Returns random commuting products `a` and `b` with different axes, a
/// random `c` that anticommutes with both, and `d = ±abc`.
static MCRRandomRelation makeRandomMCRRelation(std::mt19937& rng) {
  MCRRandomRelation relation{};
  relation.a = makeRandomMCRProduct(rng);
  do {
    relation.b = makeRandomMCRProduct(rng);
  } while (relation.b == relation.a || anticommuteMCR(relation.a, relation.b));
  do {
    relation.c = makeRandomMCRProduct(rng);
  } while (!anticommuteMCR(relation.c, relation.a) ||
           !anticommuteMCR(relation.c, relation.b));
  // abc = i^e·d for the unsigned product d, with an even e.
  unsigned phase = 0;
  for (unsigned q = 0; q < MCR_NUM_QUBITS; ++q) {
    const auto [ab, phaseAB] = multiplyMCRLetters(relation.a[q], relation.b[q]);
    const auto [abc, phaseABC] = multiplyMCRLetters(ab, relation.c[q]);
    relation.d[q] = abc;
    phase += phaseAB + phaseABC;
  }
  EXPECT_EQ(phase % 2, 0U);
  relation.negativeProduct = phase % 4 == 2;
  return relation;
}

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
      MCRTestRotation rotationA =
          makeRandomMCRRotation(a, makeMCRSign(negativeA), exponentAB, rng);
      MCRTestRotation rotationB =
          makeRandomMCRRotation(b, makeMCRSign(negativeB), exponentAB, rng);
      MCRTestRotation rotationC =
          makeRandomMCRRotation(c, makeMCRSign(negativeC), exponentCD, rng);
      MCRTestRotation rotationD =
          makeRandomMCRRotation(d, makeMCRSign(negativeD), exponentCD, rng);

      SmallVector<MCRTestRotation> rotations;
      auto addFiller = [&] {
        rotations.push_back(makeRandomMCRRotation(makeRandomMCRProduct(rng),
                                                  makeMCRSign(rng() % 2 == 1),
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

      auto moduleOp = buildMCRProgram(&context, MCR_NUM_QUBITS, rotations);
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
    SmallVector<MCRTestRotation> rotations;
    std::array<size_t, 4> window;
  };
  const SmallVector<RejectedMCRCase, 7> cases = {
      {
          .name = "rotation between window rotations",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeMCRRotation("XX"),
                  makeMCRRotation("YY"),
                  makeMCRRotation("ZZ"),
                  makeMCRRotation("XY", Sign::Plus, 3, "offending"),
                  makeMCRRotation("YX"),
              },
          .window = {0, 1, 3, 4},
      },
      {
          .name = "Clifford rotation",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeMCRRotation("XX", Sign::Plus, 2, "offending"),
                  makeMCRRotation("YY"),
                  makeMCRRotation("XY"),
                  makeMCRRotation("YX"),
              },
          .window = {0, 1, 2, 3},
      },
      {
          .name = "exponents of a pair differ",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeMCRRotation("XX"),
                  makeMCRRotation("YY"),
                  makeMCRRotation("XY"),
                  makeMCRRotation("YX", Sign::Plus, 4, "offending"),
              },
          .window = {0, 1, 2, 3},
      },
      {
          .name = "A and B anticommute",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeMCRRotation("XX"),
                  makeMCRRotation("YI", Sign::Plus, 3, "offending"),
                  makeMCRRotation("XY"),
                  makeMCRRotation("YX"),
              },
          .window = {0, 1, 2, 3},
      },
      {
          .name = "D with another axis",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeMCRRotation("XX"),
                  makeMCRRotation("YY"),
                  makeMCRRotation("XY"),
                  makeMCRRotation("ZZ", Sign::Plus, 3, "offending"),
              },
          .window = {0, 1, 2, 3},
      },
      {
          .name = "StandardMCR splits a rotation with k = 4",
          .apply = applyStandardMCR,
          .rotations =
              {
                  makeMCRRotation("XX", Sign::Plus, 4, "offending"),
                  makeMCRRotation("YY", Sign::Plus, 4),
                  makeMCRRotation("XY"),
                  makeMCRRotation("YX", Sign::Minus),
              },
          .window = {0, 1, 2, 3},
      },
      {
          .name = "EndpointMCR splits a rotation with k = 4",
          .apply = applyEndpointMCR,
          .rotations =
              {
                  makeMCRRotation("XX", Sign::Plus, 4, "offending"),
                  makeMCRRotation("XY"),
                  makeMCRRotation("YX"),
                  makeMCRRotation("YY", Sign::Plus, 4),
              },
          .window = {0, 1, 2, 3},
      },
  };

  for (const RejectedMCRCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = buildMCRProgram(&context, 2, testCase.rotations);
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
    SmallVector<MCRTestRotation> window;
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
                  makeMCRRotation("XY", Sign::Plus, 3, "S"),
                  makeMCRRotation("XX", Sign::Plus, 3, "P"),
                  makeMCRRotation("YY", Sign::Plus, 3, "Q"),
              },
          .expected = {"YX -pi_8", "XX pi_8", "YY pi_8", "YX pi_8", "XY pi_8"},
          .locations = {"S", "P", "Q", "S", "S"},
      },
      {
          .name = "pad after the window",
          .window =
              {
                  makeMCRRotation("XX", Sign::Plus, 3, "P"),
                  makeMCRRotation("YY", Sign::Plus, 3, "Q"),
                  makeMCRRotation("XY", Sign::Plus, 3, "S"),
              },
          .expected = {"XY pi_8", "YX pi_8", "XX pi_8", "YY pi_8", "YX -pi_8"},
          .locations = {"S", "S", "P", "Q", "S"},
      },
  };

  for (const PaddedCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = buildMCRProgram(&context, 2, testCase.window);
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
      MCRTestRotation rotationP = makeRandomMCRRotation(
          relation.a, makeMCRSign(rng() % 2 == 1), exponentPQ, rng);
      MCRTestRotation rotationQ = makeRandomMCRRotation(
          relation.b, makeMCRSign(rng() % 2 == 1), exponentPQ, rng);
      MCRTestRotation rotationS = makeRandomMCRRotation(
          relation.c, makeMCRSign(rng() % 2 == 1), exponentS, rng);

      SmallVector<MCRTestRotation> rotations;
      auto addFiller = [&] {
        rotations.push_back(makeRandomMCRRotation(makeRandomMCRProduct(rng),
                                                  makeMCRSign(rng() % 2 == 1),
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

      auto moduleOp = buildMCRProgram(&context, MCR_NUM_QUBITS, rotations);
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
    SmallVector<MCRTestRotation> rotations;
    std::array<size_t, 3> window;
  };
  const SmallVector<RejectedPaddedCase, 7> cases = {
      {
          .name = "no rotation anticommutes with both others",
          .rotations =
              {
                  makeMCRRotation("XY", Sign::Plus, 3, "offending"),
                  makeMCRRotation("XX"),
                  makeMCRRotation("ZZ"),
              },
          .window = {0, 1, 2},
      },
      {
          .name = "the pair anticommutes",
          .rotations =
              {
                  makeMCRRotation("XI"),
                  makeMCRRotation("YI"),
                  makeMCRRotation("ZI", Sign::Plus, 3, "offending"),
              },
          .window = {0, 1, 2},
      },
      {
          .name = "the pair has one axis",
          .rotations =
              {
                  makeMCRRotation("XY"),
                  makeMCRRotation("XX"),
                  makeMCRRotation("XX", Sign::Minus, 3, "offending"),
              },
          .window = {0, 1, 2},
      },
      {
          .name = "rotation between window rotations",
          .rotations =
              {
                  makeMCRRotation("XY"),
                  makeMCRRotation("ZZ"),
                  makeMCRRotation("XX", Sign::Plus, 3, "offending"),
                  makeMCRRotation("YY"),
              },
          .window = {0, 2, 3},
      },
      {
          .name = "Clifford rotation",
          .rotations =
              {
                  makeMCRRotation("XY", Sign::Plus, 2, "offending"),
                  makeMCRRotation("XX"),
                  makeMCRRotation("YY"),
              },
          .window = {0, 1, 2},
      },
      {
          .name = "exponents of the pair differ, pad before",
          .rotations =
              {
                  makeMCRRotation("XY"),
                  makeMCRRotation("XX"),
                  makeMCRRotation("YY", Sign::Plus, 4, "offending"),
              },
          .window = {0, 1, 2},
      },
      {
          .name = "exponents of the pair differ, pad after",
          .rotations =
              {
                  makeMCRRotation("XX"),
                  makeMCRRotation("YY", Sign::Plus, 4, "offending"),
                  makeMCRRotation("XY"),
              },
          .window = {0, 1, 2},
      },
  };

  for (const RejectedPaddedCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = buildMCRProgram(&context, 2, testCase.rotations);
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

//===----------------------------------------------------------------------===//
// MCR merge steps
//===----------------------------------------------------------------------===//

static func::FuncOp getMCRMain(ModuleOp moduleOp) {
  return moduleOp.lookupSymbol<func::FuncOp>("main");
}

/// Returns the number of π/8 rotations of `@main`.
static size_t countMCRPi8Rotations(ModuleOp moduleOp) {
  auto summary = summarizeLayers(getMCRMain(moduleOp));
  EXPECT_TRUE(succeeded(summary));
  if (failed(summary)) {
    return 0;
  }
  const auto it = summary->rotationsPerExponent.find(3);
  return it == summary->rotationsPerExponent.end() ? 0 : it->second;
}

/// Returns the letters of @p text, such as "XZ".
static SmallVector<Pauli> makeMCRLetters(StringRef text) {
  return makeMCRRotation(text).letters;
}

/// Returns a copy of @p rotation with the opposite sign.
static MCRTestRotation invertMCRRotation(MCRTestRotation rotation) {
  rotation.sign = rotation.sign == Sign::Plus ? Sign::Minus : Sign::Plus;
  return rotation;
}

/// The rotations of Fig. 6 of arXiv:2509.20052 on two qubits, all `+π/8`:
/// `XX, YY, XY, YX, XX, YY, XY, YX`. Its four layers have no two rotations
/// with one axis.
static SmallVector<MCRTestRotation> makeMCRFig6Rotations() {
  SmallVector<MCRTestRotation> rotations;
  for (size_t repetition = 0; repetition < 2; ++repetition) {
    for (const StringRef letters : {"XX", "YY", "XY", "YX"}) {
      rotations.push_back(makeMCRRotation(letters));
    }
  }
  return rotations;
}

/// The rotations `P, A, B, C, D, −A, −B, −C, −D` on three qubits with
/// `A = ZZI`, `B = IZZ`, `C = IXI`, and `D = −ZXZ`, so `D = −ABC`.
///
/// `P = XIX` anticommutes with `A` and `B`, and the axis of `ABP`, `YIY`, is
/// not in a layer after them, so no window with `P` matches. The other
/// rotations are an MCR identity: `A, B, C, D` equals `C, D, A, B`.
static SmallVector<MCRTestRotation> makeMCRIdentityAfterRotation() {
  const SmallVector<MCRTestRotation> identity = {
      makeMCRRotation("ZZI"),
      makeMCRRotation("IZZ"),
      makeMCRRotation("IXI"),
      makeMCRRotation("ZXZ", Sign::Minus),
  };
  SmallVector<MCRTestRotation> rotations = {makeMCRRotation("XIX")};
  llvm::append_range(rotations, identity);
  for (const MCRTestRotation& rotation : identity) {
    rotations.push_back(invertMCRRotation(rotation));
  }
  return rotations;
}

/// A program on three qubits that only a padded step can lower, all `+π/8`:
/// `YYY, IXX, IIX, XII, IIY, IXY, YII, IXX`, with the letter of qubit 0
/// first.
///
/// The fixed-point layers are `{YYY, IXX} {IIX, XII} {IIY, IXY, YII} {IXX}`.
/// No StandardMCR window satisfies the relation, and the middle layers have
/// more than two rotations, so EndpointMCR does not apply either. The two
/// `IXX` cannot merge, because `IIY` and `IXY` anticommute with them. The
/// padded window `S = IIX`, `P, Q = IIY, IXY` pads with `±IXX`: the
/// compensation merges with the first `IXX`, and the pad with the last one.
static SmallVector<MCRTestRotation> makeMCRPaddingRotations() {
  return llvm::map_to_vector(
      ArrayRef<StringRef>{
          "YYY",
          "IXX",
          "IIX",
          "XII",
          "IIY",
          "IXY",
          "YII",
          "IXX",
      },
      [](StringRef letters) { return makeMCRRotation(letters); });
}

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

/// Groups `@main` into its fixed-point layers with `pbc-group-layers`.
static void groupMCRLayers(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(createGroupLayers());
  EXPECT_TRUE(succeeded(pm.run(moduleOp)));
}

/// Splits each `pbc.layer` of `@main` into one layer for each member, which
/// keeps layered normal form but is not the fixed point.
static void splitMCRLayersIntoRotations(ModuleOp moduleOp) {
  IRRewriter rewriter(moduleOp.getContext());
  for (LayerOp layer : llvm::to_vector(
           getMCRMain(moduleOp).getBody().front().getOps<LayerOp>())) {
    SmallVector<unsigned> parts(layer.getNumMembers());
    std::iota(parts.begin(), parts.end(), 0U);
    EXPECT_TRUE(succeeded(splitLayer(layer, parts, rewriter)));
  }
}

/// Expects that each `pbc.layer` of `@main` has members and that a member
/// acts on each of its wires, as `pruneLayers` leaves them.
static void expectMCRPrunedLayers(ModuleOp moduleOp) {
  for (LayerOp layer :
       getMCRMain(moduleOp).getBody().front().getOps<LayerOp>()) {
    EXPECT_GT(layer.getNumMembers(), 0U);
    for (BlockArgument argument : layer.getBody()->getArguments()) {
      EXPECT_FALSE(isa<YieldOp>(*argument.user_begin()));
    }
  }
}

/// Expects that each `pbc.layer` of `@main` holds one fixed-point layer, in
/// layer order.
static void expectMCRFixedPointLayers(ModuleOp moduleOp) {
  func::FuncOp main = getMCRMain(moduleOp);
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

namespace {

/// A program in which one rewrite splits a rotation.
struct MCRSplitCase {
  const char* name;
  SmallVector<Pauli> measured;
  SmallVector<MCRTestRotation> rotations;
  MCRMergeOptions options;
};

} // namespace

/// Returns programs in which StandardMCR or EndpointMCR splits a rotation.
static SmallVector<MCRSplitCase, 3> makeMCRSplitCases() {
  // Fig. 6 with the first YX negated: StandardMCR on the first two layers
  // has `D = +ABC`.
  SmallVector<MCRTestRotation> fig6 = makeMCRFig6Rotations();
  fig6[3] = invertMCRRotation(fig6[3]);
  // The identity with D negated: StandardMCR on layers 1 and 2 has
  // `D = +ABC`.
  SmallVector<MCRTestRotation> standardIdentity =
      makeMCRIdentityAfterRotation();
  standardIdentity[4] = invertMCRRotation(standardIdentity[4]);
  standardIdentity[8] = invertMCRRotation(standardIdentity[8]);
  // The identity with −B negated: EndpointMCR around {C, D} has `D = −ABC`
  // for the window A, C, D, B.
  SmallVector<MCRTestRotation> endpointIdentity =
      makeMCRIdentityAfterRotation();
  endpointIdentity[6] = invertMCRRotation(endpointIdentity[6]);

  return {
      {
          .name = "StandardMCR on Fig. 6",
          .measured = makeMCRLetters("XZ"),
          .rotations = fig6,
          .options = makeMCRMergeOptions(true, false),
      },
      {
          .name = "StandardMCR on the identity",
          .measured = makeMCRLetters("XYZ"),
          .rotations = standardIdentity,
          .options = makeMCRMergeOptions(true, false),
      },
      {
          .name = "EndpointMCR on the identity",
          .measured = makeMCRLetters("XYZ"),
          .rotations = endpointIdentity,
          .options = makeMCRMergeOptions(false, true),
      },
  };
}

namespace {

class MCRMergeTest : public testing::Test {
protected:
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<arith::ArithDialect, func::FuncDialect, PBCDialect,
                    qco::QCODialect, qtensor::QTensorDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  /// Expects a valid result in layered normal form with the fixed-point
  /// layers, the outcome distribution @p expected, and at most @p pi8Before
  /// π/8 rotations.
  static void expectMCRMergeResult(ModuleOp moduleOp,
                                   const test::Distribution& expected,
                                   size_t pi8Before) {
    EXPECT_TRUE(succeeded(verify(moduleOp)));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
    EXPECT_TRUE(succeeded(verifyLayeredNormalForm(moduleOp)));
    expectMCRFixedPointLayers(moduleOp);
    EXPECT_LE(countMCRPi8Rotations(moduleOp), pi8Before);
    auto actual = test::simulateOutcomes(moduleOp);
    EXPECT_TRUE(actual);
    if (actual) {
      test::expectSameDistribution(expected, *actual);
    }
  }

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
    const size_t pi8Before = countMCRPi8Rotations(moduleOp);
    OwningOpRef<ModuleOp> grouped = moduleOp.clone();
    groupMCRLayers(*grouped);
    OwningOpRef<ModuleOp> split = grouped->clone();
    splitMCRLayersIntoRotations(*split);

    auto run = [&](ModuleOp input) -> FailureOr<MCRMergeCounts> {
      auto counts = mergeWithMCR(getMCRMain(input), options);
      EXPECT_TRUE(succeeded(counts));
      if (failed(counts)) {
        return failure();
      }
      expectMCRMergeResult(input, *expected, pi8Before);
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
      EXPECT_LE(countMCRPi8Rotations(input) + (2 * numSteps), pi8Before);
      EXPECT_EQ(counts->numLayersAfter,
                llvm::range_size(
                    getMCRMain(input).getBody().front().getOps<LayerOp>()));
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
      EXPECT_EQ(countMCRPi8Rotations(input), countMCRPi8Rotations(moduleOp));
    }
    return counts;
  }

  /// Runs the strategy of `mergeWithMCR` with single calls of the library
  /// functions and checks the function after each change.
  ///
  /// After the grouping, each plain merging, each step, and each regrouping,
  /// the function must be in layered normal form with pruned layers and keep
  /// the outcome distribution. Each step, padded or not, must remove at least
  /// two π/8 rotations. The result must hold the fixed-point layers.
  ///
  /// \param numSteps Gets the number of steps added.
  static void runMCRStepsChecked(ModuleOp moduleOp,
                                 const MCRMergeOptions& options,
                                 size_t& numSteps) {
    auto expected = test::simulateOutcomes(moduleOp);
    ASSERT_TRUE(expected);
    func::FuncOp main = getMCRMain(moduleOp);
    IRRewriter rewriter(moduleOp.getContext());
    auto check = [&] {
      EXPECT_TRUE(succeeded(verify(moduleOp)));
      EXPECT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
      EXPECT_TRUE(succeeded(verifyLayeredNormalForm(moduleOp)));
      expectMCRPrunedLayers(moduleOp);
      auto actual = test::simulateOutcomes(moduleOp);
      EXPECT_TRUE(actual);
      if (actual) {
        test::expectSameDistribution(*expected, *actual);
      }
    };
    ASSERT_TRUE(succeeded(ensureLayeredNormalForm(main, rewriter)));
    check();
    MCRMergeOptions unpadded = options;
    unpadded.padded = false;
    while (true) {
      LayerReductionCounts reduction;
      ASSERT_TRUE(succeeded(mergeWithinLayers(main, rewriter, reduction)));
      check();
      auto layering = computeRotationLayering(main, LayeringKind::Explicit);
      ASSERT_TRUE(succeeded(layering));
      auto step = findMCRMergeStep(*layering, unpadded);
      if (!step) {
        auto regrouped = regroupLayers(main, rewriter);
        ASSERT_TRUE(succeeded(regrouped));
        if (*regrouped) {
          check();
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
      const size_t pi8Before = countMCRPi8Rotations(moduleOp);
      ASSERT_TRUE(
          succeeded(applyMCRMergeStep(main, *layering, *step, rewriter)));
      ++numSteps;
      check();
      EXPECT_LE(countMCRPi8Rotations(moduleOp) + 2, pi8Before);
    }
    expectMCRFixedPointLayers(moduleOp);
  }

  /// Runs `pbc-mcr-merge` with the textual options @p options and checks the
  /// result.
  void runMCRMergePass(ModuleOp moduleOp, StringRef options) {
    auto expected = test::simulateOutcomes(moduleOp);
    ASSERT_TRUE(expected);
    const size_t pi8Before = countMCRPi8Rotations(moduleOp);
    std::unique_ptr<Pass> pass = createMergeWithMCR();
    ASSERT_TRUE(succeeded(pass->initializeOptions(
        options, [](const Twine&) { return failure(); })));
    PassManager pm(&context);
    pm.addPass(std::move(pass));
    ASSERT_TRUE(succeeded(pm.run(moduleOp)));
    expectMCRMergeResult(moduleOp, *expected, pi8Before);
  }

  /// Runs `pbc-mcr-merge` on @p moduleOp and expects failure with an error
  /// at `loc("offending")`.
  void expectMCRMergeError(ModuleOp moduleOp, StringRef options = "") {
    std::string diagnostics;
    bool onOffendingOp = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str() + "\n";
      if (auto name = dyn_cast<NameLoc>(diagnostic.getLocation())) {
        onOffendingOp |=
            diagnostic.getSeverity() == DiagnosticSeverity::Error &&
            name.getName() == "offending";
      }
      return success();
    });
    std::unique_ptr<Pass> pass = createMergeWithMCR();
    ASSERT_TRUE(succeeded(pass->initializeOptions(
        options, [](const Twine&) { return failure(); })));
    PassManager pm(&context);
    pm.addPass(std::move(pass));
    EXPECT_TRUE(failed(pm.run(moduleOp)));
    EXPECT_TRUE(onOffendingOp) << diagnostics;
  }

  MLIRContext context;
};

// Fig. 6 of arXiv:2509.20052: pbc-reduce-layers alone keeps all eight π/8
// rotations. pbc-mcr-merge removes all of them, as Fig. 8 shows, with each
// rewrite alone and with both. With StandardMCR, the first exchange lets XX
// and YY merge with the third layer, and the π/4 rotations of the merges turn
// the last layer into rotations that merge with the new first layer. With
// EndpointMCR, the split of XX lets YY merge with the first layer and the rest
// of XX cancel against the third layer.
TEST_F(MCRMergeTest, RemovesAllRotationsOfFig6) {
  const SmallVector<Pauli> measured = makeMCRLetters("XZ");
  const SmallVector<MCRTestRotation> rotations = makeMCRFig6Rotations();

  auto reduced = buildMeasuredMCRProgram(&context, measured, rotations);
  auto reduction = reduceLayers(getMCRMain(*reduced));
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
      auto moduleOp = buildMeasuredMCRProgram(&context, measured, rotations);
      ASSERT_TRUE(succeeded(verifyNormalForm(*moduleOp)));
      if (StringRef(input) != "flat") {
        groupMCRLayers(*moduleOp);
      }
      if (StringRef(input) == "split") {
        splitMCRLayersIntoRotations(*moduleOp);
      }
      runMCRMergePass(*moduleOp, options);
      EXPECT_EQ(countMCRPi8Rotations(*moduleOp), 0U);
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
  const SmallVector<Pauli> measured = makeMCRLetters("XYZ");
  const SmallVector<MCRTestRotation> rotations = makeMCRIdentityAfterRotation();

  auto reduced = buildMeasuredMCRProgram(&context, measured, rotations);
  auto reduction = reduceLayers(getMCRMain(*reduced));
  ASSERT_TRUE(succeeded(reduction));
  EXPECT_EQ(reduction->numRotationsAfter, 9U);

  for (const bool standard : {true, false}) {
    SCOPED_TRACE(standard ? "StandardMCR" : "EndpointMCR");
    auto moduleOp = buildMeasuredMCRProgram(&context, measured, rotations);
    auto counts =
        runMergeWithMCR(*moduleOp, makeMCRMergeOptions(standard, !standard));
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(countMCRPi8Rotations(*moduleOp), 1U);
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
    auto moduleOp = buildMeasuredMCRProgram(&context, testCase.measured,
                                            testCase.rotations);
    const size_t pi8Before = countMCRPi8Rotations(*moduleOp);
    auto counts = runMergeWithMCR(*moduleOp, testCase.options);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_GE(counts->numSplits, 1U);
    EXPECT_LT(countMCRPi8Rotations(*moduleOp), pi8Before);
  }
}

// In the split case of StandardMCR, the Clifford rotation of A precedes C and
// anticommutes with it. A rotation Q with the axis of C before the window
// therefore must not merge with C, although every other rotation between
// them commutes with C.
TEST_F(MCRMergeTest, SplitCliffordRotationStopsScan) {
  // P, Q, A, B, C, D, −A, −B, −C, −D with Q = IXI and D = +ABC.
  SmallVector<MCRTestRotation> rotations = makeMCRIdentityAfterRotation();
  rotations[4] = invertMCRRotation(rotations[4]);
  rotations[8] = invertMCRRotation(rotations[8]);
  rotations.insert(rotations.begin() + 1, makeMCRRotation("IXI"));
  const unsigned indexQ = 1;
  const std::array<unsigned, 4> window = {2, 3, 4, 5};

  auto moduleOp =
      buildMeasuredMCRProgram(&context, makeMCRLetters("XYZ"), rotations);
  auto layering = computeRotationLayering(getMCRMain(*moduleOp));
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
    const SmallVector<MCRTestRotation> rotations =
        llvm::map_to_vector(testCase.rotations, [](StringRef letters) {
          return makeMCRRotation(letters);
        });
    auto moduleOp =
        buildMeasuredMCRProgram(&context, makeMCRLetters("XZ"), rotations);
    OwningOpRef<ModuleOp> original = moduleOp->clone();

    // The window satisfies the relation.
    auto layering = computeRotationLayering(getMCRMain(*moduleOp));
    ASSERT_TRUE(succeeded(layering));
    IRRewriter rewriter(&context);
    {
      OwningOpRef<ModuleOp> rewritten = moduleOp->clone();
      SmallVector<PPROp> ops = llvm::to_vector(
          getMCRMain(*rewritten).getBody().front().getOps<PPROp>());
      auto apply = testCase.rewrite == MCRRewrite::Standard ? applyStandardMCR
                                                            : applyEndpointMCR;
      EXPECT_TRUE(succeeded(apply(ops[0], ops[1], ops[2], ops[3], rewriter)));
    }
    ASSERT_FALSE(matchMCRMergeStep(*layering, testCase.rewrite, {0, 1, 2, 3}));

    // The pass groups the flat input and changes nothing else.
    auto counts = mergeWithMCR(getMCRMain(*moduleOp), MCRMergeOptions());
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(counts->numStandardSteps + counts->numEndpointSteps, 0U);
    groupMCRLayers(*original);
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
    SmallVector<MCRTestRotation> rotations;
    std::array<unsigned, 4> window;
    /// The partners of the window, in ascending order.
    SmallVector<unsigned> partners;
  };
  SmallVector<MCRTestRotation> rotations = makeMCRPaddingRotations();
  const SmallVector<PaddingCase, 2> cases = {
      {
          .name = "pad before the window",
          .rotations = rotations,
          .window = {2, 4, 5, NO_MCR_ROTATION},
          .partners = {1, 7},
      },
      {
          .name = "pad after the window",
          .rotations = SmallVector<MCRTestRotation>(llvm::reverse(rotations)),
          .window = {2, 3, 5, NO_MCR_ROTATION},
          .partners = {0, 6},
      },
  };
  const SmallVector<Pauli> measured = makeMCRLetters("XYZ");
  for (const PaddingCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp =
        buildMeasuredMCRProgram(&context, measured, testCase.rotations);
    auto layering = computeRotationLayering(getMCRMain(*moduleOp));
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
      EXPECT_EQ(countMCRPi8Rotations(*unpadded), 8U);
    }
    for (const char* options : {
             "rewrites=standard,endpoint,padded",
             "rewrites=padded",
         }) {
      SCOPED_TRACE(options);
      OwningOpRef<ModuleOp> padded = moduleOp->clone();
      runMCRMergePass(*padded, options);
      EXPECT_LE(countMCRPi8Rotations(*padded), 6U);
    }
    auto counts =
        runMergeWithMCR(*moduleOp, makeMCRMergeOptions(true, true, true));
    ASSERT_TRUE(succeeded(counts));
    EXPECT_GE(counts->numPaddedSteps, 1U);
    EXPECT_LE(countMCRPi8Rotations(*moduleOp), 6U);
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
    const SmallVector<MCRTestRotation> rotations =
        llvm::map_to_vector(testCase.rotations, [](StringRef letters) {
          return makeMCRRotation(letters);
        });
    auto moduleOp =
        buildMeasuredMCRProgram(&context, makeMCRLetters("XZ"), rotations);
    auto layering = computeRotationLayering(getMCRMain(*moduleOp));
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
  SmallVector<MCRTestRotation> rotations = makeMCRPaddingRotations();
  rotations.erase(rotations.begin() + 1);
  auto moduleOp =
      buildMeasuredMCRProgram(&context, makeMCRLetters("XYZ"), rotations);
  auto layering = computeRotationLayering(getMCRMain(*moduleOp));
  ASSERT_TRUE(succeeded(layering));
  // S = IIX, P, Q = IIY, IXY. A step without a gain could repeat forever, so
  // the test stops here if the window matches.
  ASSERT_FALSE(matchMCRMergeStep(*layering, MCRRewrite::Padded,
                                 {1, 3, 4, NO_MCR_ROTATION}));

  OwningOpRef<ModuleOp> unpadded = moduleOp->clone();
  ASSERT_TRUE(succeeded(mergeWithMCR(getMCRMain(*unpadded))));
  auto counts = mergeWithMCR(getMCRMain(*moduleOp),
                             makeMCRMergeOptions(true, true, true));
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
    SmallVector<MCRTestRotation> rotations;
  };
  const SmallVector<EndpointCase, 2> cases = {
      {
          .name = "Fig. 6",
          .measured = makeMCRLetters("XZ"),
          .rotations = makeMCRFig6Rotations(),
      },
      {
          .name = "MCR identity after a rotation",
          .measured = makeMCRLetters("XYZ"),
          .rotations = makeMCRIdentityAfterRotation(),
      },
  };
  for (const EndpointCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto endpoint = buildMeasuredMCRProgram(&context, testCase.measured,
                                            testCase.rotations);
    runMCRMergePass(*endpoint, "rewrites=endpoint");
    auto padded = buildMeasuredMCRProgram(&context, testCase.measured,
                                          testCase.rotations);
    runMCRMergePass(*padded, "rewrites=padded");
    EXPECT_EQ(countMCRPi8Rotations(*padded), countMCRPi8Rotations(*endpoint));
  }
}

} // namespace

//===----------------------------------------------------------------------===//
// Random programs
//===----------------------------------------------------------------------===//

/// Returns true if two test rotations with explicit qubits anticommute.
static bool anticommuteMCRRotations(const MCRTestRotation& a,
                                    const MCRTestRotation& b) {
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

/// Returns a π/8 rotation with random letters X, Y, or Z on a random
/// nonempty subset of @p numQubits qubits, and a random sign.
static MCRTestRotation makeRandomMCRFiller(unsigned numQubits,
                                           std::mt19937& rng) {
  static constexpr std::array LETTERS = {Pauli::X, Pauli::Y, Pauli::Z};
  MCRTestRotation rotation;
  rotation.sign = makeMCRSign(rng() % 2 == 1);
  while (rotation.qubits.empty()) {
    for (unsigned q = 0; q < numQubits; ++q) {
      if (rng() % 2 == 0) {
        rotation.qubits.push_back(q);
        rotation.letters.push_back(LETTERS.at(rng() % LETTERS.size()));
      }
    }
  }
  return rotation;
}

/// Returns `A, B, C, D, −A, −B, −C, −D` for random products on three random
/// qubits of @p numQubits, with random signs.
///
/// With `D = −ABC`, the rotations are an MCR identity. With @p flipped, `D`
/// has the opposite sign, so StandardMCR on `A, B, C, D` splits `A`.
static SmallVector<MCRTestRotation>
makeRandomMCRIdentity(unsigned numQubits, bool flipped, std::mt19937& rng) {
  const auto [a, b, c, d, negativeProduct] = makeRandomMCRRelation(rng);
  const bool negativeA = rng() % 2 == 1;
  const bool negativeB = rng() % 2 == 1;
  const bool negativeC = rng() % 2 == 1;
  // s_D = σ·s·s_A·s_B·s_C with σ = −1, or σ = +1 if flipped.
  bool negativeD = !flipped;
  for (const bool negative :
       {negativeProduct, negativeA, negativeB, negativeC}) {
    negativeD = negativeD != negative;
  }
  // The qubits of the products, as a random injective map. A Fisher–Yates
  // shuffle orders all qubits.
  SmallVector<unsigned> targets;
  for (unsigned q = 0; q < numQubits; ++q) {
    targets.push_back(q);
  }
  for (size_t i = targets.size(); i > 1; --i) {
    std::swap(targets[i - 1], targets[rng() % i]);
  }
  auto place = [&](const MCRProduct& product, bool negative) {
    MCRTestRotation rotation =
        makeRandomMCRRotation(product, makeMCRSign(negative), 3, rng);
    for (unsigned& q : rotation.qubits) {
      q = targets[q];
    }
    return rotation;
  };
  SmallVector<MCRTestRotation> rotations = {
      place(a, negativeA),
      place(b, negativeB),
      place(c, negativeC),
      place(d, negativeD),
  };
  for (size_t i = 0; i < 4; ++i) {
    rotations.push_back(invertMCRRotation(rotations[i]));
  }
  return rotations;
}

/// Returns a random order of @p rotations that keeps every anticommuting
/// pair in its order.
static SmallVector<MCRTestRotation>
shuffleMCRRotations(ArrayRef<MCRTestRotation> rotations, std::mt19937& rng) {
  SmallVector<bool> placed(rotations.size(), false);
  SmallVector<MCRTestRotation> order;
  while (order.size() < rotations.size()) {
    SmallVector<size_t> ready;
    for (size_t j = 0; j < rotations.size(); ++j) {
      bool isReady = !placed[j];
      for (size_t i = 0; isReady && i < j; ++i) {
        isReady =
            placed[i] || !anticommuteMCRRotations(rotations[i], rotations[j]);
      }
      if (isReady) {
        ready.push_back(j);
      }
    }
    const size_t next = ready[rng() % ready.size()];
    placed[next] = true;
    order.push_back(rotations[next]);
  }
  return order;
}

namespace {

/// A random measured program.
struct MCRRandomProgram {
  /// The letter of the final measurement of each qubit.
  SmallVector<Pauli> measured;
  SmallVector<MCRTestRotation> rotations;
};

} // namespace

/// Returns a random measured program on three or four qubits: three to six
/// random filler rotations and one or two inserted MCR identities, a third of
/// them with a flipped sign. In half of the programs, a random exchange of
/// commuting rotations hides the identities among the filler rotations, as the
/// exchange step of Algorithm 4 of "Quantum circuit unoptimization" does.
static MCRRandomProgram makeRandomMCRProgram(uint32_t seed) {
  std::mt19937 rng(seed);
  const unsigned numQubits = 3 + (rng() % 2);
  MCRRandomProgram program;
  const size_t numFillers = 3 + (rng() % 4);
  for (size_t i = 0; i < numFillers; ++i) {
    program.rotations.push_back(makeRandomMCRFiller(numQubits, rng));
  }
  const size_t numIdentities = 1 + (rng() % 2);
  for (size_t i = 0; i < numIdentities; ++i) {
    const bool flipped = rng() % 3 == 0;
    const size_t position = rng() % (program.rotations.size() + 1);
    const SmallVector<MCRTestRotation> identity =
        makeRandomMCRIdentity(numQubits, flipped, rng);
    program.rotations.insert(program.rotations.begin() +
                                 static_cast<ptrdiff_t>(position),
                             identity.begin(), identity.end());
  }
  if (rng() % 2 == 0) {
    program.rotations = shuffleMCRRotations(program.rotations, rng);
  }
  static constexpr std::array MEASURED = {Pauli::X, Pauli::Y, Pauli::Z};
  for (unsigned q = 0; q < numQubits; ++q) {
    program.measured.push_back(MEASURED.at(rng() % MEASURED.size()));
  }
  return program;
}

/// The number of random programs of each random test.
static constexpr uint32_t NUM_MCR_RANDOM_PROGRAMS = 30;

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
    const MCRRandomProgram program = makeRandomMCRProgram(seed);
    // The π/8 count without padded steps, which padded steps never exceed.
    std::optional<size_t> pi8Unpadded;
    for (const auto& setting : MCR_REWRITE_SETTINGS) {
      const MCRMergeOptions options = makeMCRMergeOptions(setting);
      SCOPED_TRACE(describeMCRMergeOptions(options));
      auto moduleOp = buildMeasuredMCRProgram(&context, program.measured,
                                              program.rotations);
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      ASSERT_TRUE(succeeded(verifyNormalForm(*moduleOp)));
      auto counts = runMergeWithMCR(*moduleOp, options);
      ASSERT_TRUE(succeeded(counts));
      numStandardSteps += counts->numStandardSteps;
      numEndpointSteps += counts->numEndpointSteps;
      numPaddedSteps += counts->numPaddedSteps;
      numSplits += counts->numSplits;
      if (options.standard && options.endpoint && !options.padded) {
        pi8Unpadded = countMCRPi8Rotations(*moduleOp);
      } else if (options.standard && options.endpoint) {
        ASSERT_TRUE(pi8Unpadded);
        EXPECT_LE(countMCRPi8Rotations(*moduleOp), *pi8Unpadded);
      }
    }
  }
  EXPECT_GT(numStandardSteps, 0U);
  EXPECT_GT(numEndpointSteps, 0U);
  EXPECT_GT(numPaddedSteps, 0U);
  EXPECT_GT(numSplits, 0U);
}

// Single MCR merge steps keep layered normal form, remove the layers and wires
// that they empty, and keep the outcome distribution, on Fig. 6, the split
// cases, and the random programs. Absorption must keep the layers
// consecutive, and the placement of the result of a rewrite must keep each
// layer commuting.
TEST_F(MCRMergeTest, StepsKeepLayeredNormalForm) {
  size_t numSteps = 0;
  for (const auto& setting : MCR_REWRITE_SETTINGS) {
    const MCRMergeOptions options = makeMCRMergeOptions(setting);
    SCOPED_TRACE("Fig. 6, " + describeMCRMergeOptions(options));
    auto moduleOp = buildMeasuredMCRProgram(&context, makeMCRLetters("XZ"),
                                            makeMCRFig6Rotations());
    runMCRStepsChecked(*moduleOp, options, numSteps);
    EXPECT_EQ(countMCRPi8Rotations(*moduleOp), 0U);
  }
  for (const MCRSplitCase& testCase : makeMCRSplitCases()) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = buildMeasuredMCRProgram(&context, testCase.measured,
                                            testCase.rotations);
    runMCRStepsChecked(*moduleOp, testCase.options, numSteps);
  }
  for (uint32_t seed = 0; seed < NUM_MCR_RANDOM_PROGRAMS; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    const MCRRandomProgram program = makeRandomMCRProgram(seed);
    for (const auto& setting : MCR_REWRITE_SETTINGS) {
      const MCRMergeOptions options = makeMCRMergeOptions(setting);
      SCOPED_TRACE(describeMCRMergeOptions(options));
      auto moduleOp = buildMeasuredMCRProgram(&context, program.measured,
                                              program.rotations);
      runMCRStepsChecked(*moduleOp, options, numSteps);
    }
  }
  EXPECT_GT(numSteps, 0U);
}

//===----------------------------------------------------------------------===//
// Unsupported input
//===----------------------------------------------------------------------===//

// Input that fails a check before any change. Each source marks the
// operation of the expected error with `loc("offending")`, and the IR stays
// unchanged.
TEST_F(MCRMergeTest, RejectsUnsupportedInputWithoutChange) {
  struct MCRRejectionCase {
    const char* name;
    const char* source;
  };
  const SmallVector<MCRRejectionCase> cases = {
      {
          .name = "Clifford rotation",
          .source = R"mlir(
          func.func @main() -> i1 {
            %q = qco.alloc : !qco.qubit
            %q1 = pbc.ppr Z pi_8 %q : !qco.qubit
            %q2 = pbc.ppr X pi_4 %q1 : !qco.qubit loc("offending")
            %q3, %m = pbc.ppm Z %q2 : !qco.qubit
            qco.sink %q3 : !qco.qubit
            return %m : i1
          })mlir",
      },
      {
          .name = "operation between layers",
          .source = R"mlir(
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
      },
      {
          .name = "register round trip",
          .source = R"mlir(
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
      },
  };
  for (const MCRRejectionCase& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto moduleOp = parseSourceString<ModuleOp>(testCase.source, &context);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    expectMCRMergeError(*moduleOp);
    EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));
  }
}

// Layers in layered normal form are accepted input. A layer that holds the
// fixed point and allows no merge stays unchanged.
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
}

// The option rewrites accepts only the names of the three rewrites.
TEST_F(MCRMergeTest, RejectsUnknownRewrite) {
  auto moduleOp = buildMeasuredMCRProgram(&context, makeMCRLetters("XZ"),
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
// with the error of the absorption on it.
TEST_F(MCRMergeTest, FailsWhenSplitCannotBeAbsorbed) {
  SmallVector<MCRTestRotation> rotations = makeMCRFig6Rotations();
  rotations[0].name = "offending";
  rotations[3] = invertMCRRotation(rotations[3]);
  auto moduleOp = buildMCRProgram(&context, 2, rotations);
  ASSERT_TRUE(succeeded(verifyNormalForm(*moduleOp)));
  expectMCRMergeError(*moduleOp, "rewrites=standard");
}

} // namespace
