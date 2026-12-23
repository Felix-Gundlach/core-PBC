/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "PBCTestSupport.h"

#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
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
#include "Transforms/LayerEditing.h"
#include "Transforms/Passes.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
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
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>

namespace mlir::pbc::test {

//===----------------------------------------------------------------------===//
// Fixture
//===----------------------------------------------------------------------===//

void loadHarnessDialects(MLIRContext& context) {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, cbit::CBitDialect, func::FuncDialect,
                  mqt::MQTDialect, PBCDialect, qco::QCODialect,
                  qtensor::QTensorDialect, scf::SCFDialect>();
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();
}

//===----------------------------------------------------------------------===//
// Queries and checks
//===----------------------------------------------------------------------===//

func::FuncOp getMain(ModuleOp moduleOp) {
  return moduleOp.lookupSymbol<func::FuncOp>("main");
}

size_t countRotations(ModuleOp moduleOp, uint64_t exponent) {
  auto summary = summarizeLayers(getMain(moduleOp));
  EXPECT_TRUE(succeeded(summary));
  if (failed(summary)) {
    return 0;
  }
  const auto it = summary->rotationsPerExponent.find(exponent);
  return it == summary->rotationsPerExponent.end() ? 0 : it->second;
}

size_t countPi8Rotations(ModuleOp moduleOp) {
  return countRotations(moduleOp, 3);
}

void expectValidNormalForm(ModuleOp moduleOp) {
  EXPECT_TRUE(succeeded(verify(moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
  EXPECT_TRUE(succeeded(verifyNormalForm(moduleOp)));
}

void expectFixedPointLayers(ModuleOp moduleOp) {
  expectValidNormalForm(moduleOp);
  EXPECT_TRUE(succeeded(verifyLayeredNormalForm(moduleOp)));
  func::FuncOp main = getMain(moduleOp);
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

void expectPrunedLayers(ModuleOp moduleOp) {
  for (LayerOp layer : getMain(moduleOp).getBody().front().getOps<LayerOp>()) {
    EXPECT_GT(layer.getNumMembers(), 0U);
    for (BlockArgument argument : layer.getBody()->getArguments()) {
      EXPECT_FALSE(isa<YieldOp>(*argument.user_begin()));
    }
  }
}

void expectExplicitLayering(func::FuncOp func,
                            const RotationLayering& layering) {
  const auto expected = computeRotationLayering(func, LayeringKind::Explicit);
  ASSERT_TRUE(succeeded(expected));
  EXPECT_EQ(layering.rotations, expected->rotations);
  EXPECT_EQ(layering.layerOf, expected->layerOf);
  EXPECT_EQ(layering.layers, expected->layers);
  EXPECT_EQ(layering.layerOps, expected->layerOps);
  EXPECT_GE(layering.numWires, expected->numWires);
  ASSERT_EQ(layering.products.size(), expected->products.size());
  for (size_t j = 0; j < layering.products.size(); ++j) {
    for (size_t i = 0; i < j; ++i) {
      SCOPED_TRACE(testing::Message() << "rotations " << i << " and " << j);
      EXPECT_EQ(layering.products[i] == layering.products[j],
                expected->products[i] == expected->products[j]);
      EXPECT_EQ(layering.products[i].anticommutes(layering.products[j]),
                expected->products[i].anticommutes(expected->products[j]));
    }
  }
}

void groupFixedPointLayers(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(createGroupLayers());
  EXPECT_TRUE(succeeded(pm.run(moduleOp)));
}

void groupCommutingRuns(func::FuncOp func) {
  auto layering = pbc::computeRotationLayering(func);
  ASSERT_TRUE(succeeded(layering));
  SmallVector<PPROp>& rotations = layering->rotations;
  SmallVector<SmallVector<size_t>> runs;
  for (size_t i = 0; i < rotations.size(); ++i) {
    if (rotations[i].isClifford()) {
      continue;
    }
    const bool extends =
        !runs.empty() &&
        rotations[runs.back().back()]->getNextNode() ==
            rotations[i].getOperation() &&
        llvm::none_of(runs.back(), [&](size_t j) {
          return layering->products[i].anticommutes(layering->products[j]);
        });
    if (!extends) {
      runs.emplace_back();
    }
    runs.back().push_back(i);
  }
  IRRewriter rewriter(func.getContext());
  for (const auto& run : runs) {
    SmallVector<PPROp> members =
        llvm::map_to_vector(run, [&](size_t i) { return rotations[i]; });
    EXPECT_TRUE(succeeded(pbc::groupLayer(members, rewriter)));
  }
}

void addIdleWire(ModuleOp moduleOp, unsigned index) {
  Block& body = getMain(moduleOp).getBody().front();
  IRRewriter rewriter(moduleOp.getContext());
  const SmallVector<qco::AllocOp> allocations =
      llvm::to_vector(body.getOps<qco::AllocOp>());
  ASSERT_LT(index, allocations.size());
  Value qubit = allocations[index]->getResult(0);
  const SmallVector<LayerOp> layers = llvm::to_vector(body.getOps<LayerOp>());
  // The last layer comes first, so each result goes to the layers after it.
  for (LayerOp layer : llvm::reverse(layers)) {
    LayerOp rebuilt = rebuildLayer(layer, llvm::BitVector(layer.getNumQubits()),
                                   {qubit}, rewriter);
    rewriter.replaceAllUsesExcept(qubit, rebuilt.getQubitsOut().back(),
                                  rebuilt);
  }
}

void addEmptyLayer(ModuleOp moduleOp, size_t position) {
  IRRewriter rewriter(moduleOp.getContext());
  const SmallVector<LayerOp> layers =
      llvm::to_vector(getMain(moduleOp).getBody().front().getOps<LayerOp>());
  ASSERT_FALSE(layers.empty());
  ASSERT_LE(position, layers.size());
  if (position < layers.size()) {
    rewriter.setInsertionPoint(layers[position]);
  } else {
    rewriter.setInsertionPointAfter(layers.back());
  }
  auto layer =
      LayerOp::create(rewriter, rewriter.getUnknownLoc(), ValueRange{});
  rewriter.setInsertionPointToEnd(layer.getBody());
  YieldOp::create(rewriter, layer.getLoc(), ValueRange{});
}

bool splitIntoRotationLayers(ModuleOp moduleOp) {
  IRRewriter rewriter(moduleOp.getContext());
  bool split = false;
  for (LayerOp layer :
       llvm::to_vector(getMain(moduleOp).getBody().front().getOps<LayerOp>())) {
    SmallVector<unsigned> parts(layer.getNumMembers());
    std::iota(parts.begin(), parts.end(), 0U);
    split |= parts.size() > 1;
    EXPECT_TRUE(succeeded(splitLayer(layer, parts, rewriter)));
  }
  return split;
}

//===----------------------------------------------------------------------===//
// Test rotations and programs
//===----------------------------------------------------------------------===//

TestRotation makeTestRotation(StringRef letters, Sign sign, uint64_t exponent,
                              StringRef name) {
  TestRotation rotation;
  for (const char letter : letters) {
    rotation.letters.push_back(*symbolizePauli(StringRef(&letter, 1)));
  }
  rotation.sign = sign;
  rotation.exponent = exponent;
  rotation.name = name.str();
  return rotation;
}

SmallVector<Pauli> makeTestLetters(StringRef text) {
  return makeTestRotation(text).letters;
}

TestRotation invertTestRotation(TestRotation rotation) {
  rotation.sign = rotation.sign == Sign::Plus ? Sign::Minus : Sign::Plus;
  return rotation;
}

Sign makeTestSign(bool negative) { return negative ? Sign::Minus : Sign::Plus; }

void appendTestRotations(OpBuilder& builder, ArrayRef<TestRotation> rotations,
                         SmallVector<Value>& qubits) {
  const Location unknown = builder.getUnknownLoc();
  for (const TestRotation& rotation : rotations) {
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

OwningOpRef<ModuleOp> buildUnitaryProgram(MLIRContext* context,
                                          unsigned numQubits,
                                          ArrayRef<TestRotation> rotations) {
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
  appendTestRotations(builder, rotations, qubits);
  func::ReturnOp::create(builder, unknown, qubits);
  return moduleOp;
}

OwningOpRef<ModuleOp> buildMeasuredProgram(MLIRContext* context,
                                           ArrayRef<Pauli> measured,
                                           ArrayRef<TestRotation> rotations) {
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
  appendTestRotations(builder, rotations, qubits);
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

bool anticommuteTestRotations(const TestRotation& a, const TestRotation& b) {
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

//===----------------------------------------------------------------------===//
// Random programs
//===----------------------------------------------------------------------===//

SmallVector<size_t> randomValidOrder(ArrayRef<TestRotation> rotations,
                                     std::mt19937& rng) {
  SmallVector<bool> placed(rotations.size(), false);
  SmallVector<size_t> order;
  while (order.size() < rotations.size()) {
    SmallVector<size_t> ready;
    for (size_t j = 0; j < rotations.size(); ++j) {
      bool isReady = !placed[j];
      for (size_t i = 0; isReady && i < j; ++i) {
        isReady =
            placed[i] || !anticommuteTestRotations(rotations[i], rotations[j]);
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

OwningOpRef<ModuleOp> buildRandomCliffordProgram(MLIRContext* context,
                                                 std::mt19937& rng) {
  static constexpr size_t NUM_QUBITS = 3;
  static constexpr size_t NUM_OPERATIONS = 10;
  static constexpr std::array LETTERS = {
      Pauli::I,
      Pauli::X,
      Pauli::Y,
      Pauli::Z,
  };
  // `std::uniform_int_distribution` differs between standard libraries.
  auto random = [&](size_t n) { return static_cast<size_t>(rng() % n); };

  OpBuilder builder(context);
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> moduleOp = ModuleOp::create(loc);
  builder.setInsertionPointToEnd(moduleOp->getBody());
  auto main = func::FuncOp::create(builder, loc, "main",
                                   builder.getFunctionType({}, {}));
  builder.setInsertionPointToStart(main.addEntryBlock());

  SmallVector<Value> qubits;
  for (size_t i = 0; i < NUM_QUBITS; ++i) {
    qubits.push_back(qco::AllocOp::create(builder, loc).getResult());
  }
  SmallVector<Value> outcomes;
  for (size_t step = 0; step <= NUM_OPERATIONS; ++step) {
    const bool last = step == NUM_OPERATIONS;
    // A Fisher–Yates shuffle orders the qubits.
    std::array<size_t, NUM_QUBITS> order = {0, 1, 2};
    for (size_t i = NUM_QUBITS - 1; i > 0; --i) {
      std::swap(order.at(i), order.at(random(i + 1)));
    }
    const size_t size = last ? NUM_QUBITS : 1 + random(NUM_QUBITS);
    SmallVector<Value> operands;
    SmallVector<Pauli> letters;
    for (size_t i = 0; i < size; ++i) {
      operands.push_back(qubits[order.at(i)]);
      letters.push_back(LETTERS.at(random(LETTERS.size())));
    }
    const Sign sign = random(2) == 0 ? Sign::Plus : Sign::Minus;
    SmallVector<Value> results;
    if (last || random(4) == 0) {
      auto measurement = PPMOp::create(builder, loc, operands, letters, sign);
      outcomes.push_back(measurement.getResult());
      llvm::append_range(results, measurement.getQubitsOut());
    } else {
      auto rotation =
          PPROp::create(builder, loc, operands, letters, sign, 1 + random(3));
      llvm::append_range(results, rotation.getQubitsOut());
    }
    for (size_t i = 0; i < size; ++i) {
      qubits[order.at(i)] = results[i];
    }
  }
  for (Value qubit : qubits) {
    qco::SinkOp::create(builder, loc, qubit);
  }
  func::ReturnOp::create(builder, loc, outcomes);
  main.setFunctionType(
      builder.getFunctionType({}, ValueRange(outcomes).getTypes()));
  return moduleOp;
}

TestProgram makeRandomLayerProgram(std::mt19937& rng) {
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

  TestProgram program;
  const unsigned numQubits = 3 + static_cast<unsigned>(random(2));
  for (size_t step = 0; step < NUM_ROTATIONS; ++step) {
    TestRotation rotation;
    if (step > 0 && random(3) == 0) {
      rotation = program.rotations[random(step)];
    } else {
      // A Fisher–Yates shuffle orders the qubits.
      SmallVector<unsigned> order;
      for (unsigned q = 0; q < numQubits; ++q) {
        order.push_back(q);
      }
      for (size_t i = order.size() - 1; i > 0; --i) {
        std::swap(order[i], order[random(i + 1)]);
      }
      const size_t size = 1 + random(numQubits);
      for (size_t i = 0; i < size; ++i) {
        rotation.qubits.push_back(order[i]);
        rotation.letters.push_back(LETTERS.at(random(LETTERS.size())));
      }
    }
    rotation.sign = random(2) == 0 ? Sign::Plus : Sign::Minus;
    rotation.exponent = 3 + random(2);
    program.rotations.push_back(std::move(rotation));
  }
  for (unsigned q = 0; q < numQubits; ++q) {
    program.measured.push_back(MEASURED.at(random(MEASURED.size())));
  }
  return program;
}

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

MCRProduct makeRandomMCRProduct(std::mt19937& rng) {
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

MCRRandomRelation makeRandomMCRRelation(std::mt19937& rng) {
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

TestRotation makeRandomMCRRotation(const MCRProduct& product, Sign sign,
                                   uint64_t exponent, std::mt19937& rng) {
  TestRotation rotation;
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

/// Returns a π/8 rotation with random letters X, Y, or Z on a random
/// nonempty subset of @p numQubits qubits, and a random sign.
static TestRotation makeRandomMCRFiller(unsigned numQubits, std::mt19937& rng) {
  static constexpr std::array LETTERS = {Pauli::X, Pauli::Y, Pauli::Z};
  TestRotation rotation;
  rotation.sign = makeTestSign(rng() % 2 == 1);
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
static SmallVector<TestRotation>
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
    TestRotation rotation =
        makeRandomMCRRotation(product, makeTestSign(negative), 3, rng);
    for (unsigned& q : rotation.qubits) {
      q = targets[q];
    }
    return rotation;
  };
  SmallVector<TestRotation> rotations = {
      place(a, negativeA),
      place(b, negativeB),
      place(c, negativeC),
      place(d, negativeD),
  };
  for (size_t i = 0; i < 4; ++i) {
    rotations.push_back(invertTestRotation(rotations[i]));
  }
  return rotations;
}

TestProgram makeRandomMCRProgram(uint32_t seed) {
  std::mt19937 rng(seed);
  const unsigned numQubits = 3 + (rng() % 2);
  TestProgram program;
  const size_t numFillers = 3 + (rng() % 4);
  for (size_t i = 0; i < numFillers; ++i) {
    program.rotations.push_back(makeRandomMCRFiller(numQubits, rng));
  }
  const size_t numIdentities = 1 + (rng() % 2);
  for (size_t i = 0; i < numIdentities; ++i) {
    const bool flipped = rng() % 3 == 0;
    const size_t position = rng() % (program.rotations.size() + 1);
    const SmallVector<TestRotation> identity =
        makeRandomMCRIdentity(numQubits, flipped, rng);
    program.rotations.insert(program.rotations.begin() +
                                 static_cast<ptrdiff_t>(position),
                             identity.begin(), identity.end());
  }
  if (rng() % 2 == 0) {
    const SmallVector<size_t> order = randomValidOrder(program.rotations, rng);
    program.rotations = llvm::map_to_vector(
        order, [&](size_t i) { return program.rotations[i]; });
  }
  static constexpr std::array MEASURED = {Pauli::X, Pauli::Y, Pauli::Z};
  for (unsigned q = 0; q < numQubits; ++q) {
    program.measured.push_back(MEASURED.at(rng() % MEASURED.size()));
  }
  return program;
}

//===----------------------------------------------------------------------===//
// MCR programs and checks
//===----------------------------------------------------------------------===//

SmallVector<TestRotation> makeMCRFig6Rotations() {
  SmallVector<TestRotation> rotations;
  for (size_t repetition = 0; repetition < 2; ++repetition) {
    for (const StringRef letters : {"XX", "YY", "XY", "YX"}) {
      rotations.push_back(makeTestRotation(letters));
    }
  }
  return rotations;
}

SmallVector<TestRotation> makeMCRIdentityAfterRotation() {
  const SmallVector<TestRotation> identity = {
      makeTestRotation("ZZI"),
      makeTestRotation("IZZ"),
      makeTestRotation("IXI"),
      makeTestRotation("ZXZ", Sign::Minus),
  };
  SmallVector<TestRotation> rotations = {makeTestRotation("XIX")};
  llvm::append_range(rotations, identity);
  for (const TestRotation& rotation : identity) {
    rotations.push_back(invertTestRotation(rotation));
  }
  return rotations;
}

SmallVector<TestRotation> makeMCRPaddingRotations() {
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
      [](StringRef letters) { return makeTestRotation(letters); });
}

SmallVector<MCRRejectionCase> makeMCRRejectionCases() {
  return {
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
}

void expectMCRResult(ModuleOp moduleOp, const Distribution& expected,
                     size_t pi8Before) {
  EXPECT_TRUE(succeeded(verify(moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
  EXPECT_TRUE(succeeded(verifyLayeredNormalForm(moduleOp)));
  expectFixedPointLayers(moduleOp);
  EXPECT_LE(countPi8Rotations(moduleOp), pi8Before);
  auto actual = simulateOutcomes(moduleOp);
  EXPECT_TRUE(actual);
  if (actual) {
    expectSameDistribution(expected, *actual);
  }
}

void runMCRPass(ModuleOp moduleOp, std::unique_ptr<Pass> pass,
                StringRef options) {
  auto expected = simulateOutcomes(moduleOp);
  ASSERT_TRUE(expected);
  const size_t pi8Before = countPi8Rotations(moduleOp);
  ASSERT_TRUE(succeeded(pass->initializeOptions(
      options, [](const Twine&) { return failure(); })));
  PassManager pm(moduleOp.getContext());
  pm.addPass(std::move(pass));
  ASSERT_TRUE(succeeded(pm.run(moduleOp)));
  expectMCRResult(moduleOp, *expected, pi8Before);
}

void expectMCRPassError(ModuleOp moduleOp, std::unique_ptr<Pass> pass,
                        StringRef options) {
  std::string diagnostics;
  bool onOffendingOp = false;
  ScopedDiagnosticHandler handler(
      moduleOp.getContext(), [&](Diagnostic& diagnostic) {
        diagnostics += diagnostic.str() + "\n";
        if (auto name = dyn_cast<NameLoc>(diagnostic.getLocation())) {
          onOffendingOp |=
              diagnostic.getSeverity() == DiagnosticSeverity::Error &&
              name.getName() == "offending";
        }
        return success();
      });
  ASSERT_TRUE(succeeded(pass->initializeOptions(
      options, [](const Twine&) { return failure(); })));
  PassManager pm(moduleOp.getContext());
  pm.addPass(std::move(pass));
  EXPECT_TRUE(failed(pm.run(moduleOp)));
  EXPECT_TRUE(onOffendingOp) << diagnostics;
}

void expectMCRAbsorptionFailure(
    ModuleOp moduleOp, unsigned numQubits,
    function_ref<std::unique_ptr<Pass>()> createPass, StringRef options) {
  OwningOpRef<ModuleOp> valid =
      buildMeasuredProgram(moduleOp.getContext(), makeTestLetters("XYZ"),
                           makeMCRIdentityAfterRotation());
  OwningOpRef<ModuleOp> both = moduleOp.clone();
  func::FuncOp other = getMain(*valid).clone();
  other.setName("other");
  both->push_back(other);
  expectMCRPassError(*both, createPass(), options);
  EXPECT_TRUE(succeeded(verify(*both)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*both)));

  // The other function has the result of a run on it alone, with a layer.
  func::FuncOp transformed = other.clone();
  transformed.setName("main");
  other.erase();
  OwningOpRef<ModuleOp> alone = ModuleOp::create(moduleOp.getLoc());
  alone->push_back(transformed);
  EXPECT_FALSE(transformed.getBody().front().getOps<LayerOp>().empty());
  expectFixedPointLayers(*alone);
  runMCRPass(*valid, createPass(), options);
  EXPECT_TRUE(areModulesStructurallyEquivalent(*alone, *valid));

  Block& body = getMain(*both).getBody().front();
  EXPECT_TRUE(body.getOps<LayerOp>().empty());
  EXPECT_TRUE(llvm::any_of(body.getOps<PPROp>(), [](PPROp rotation) {
    return rotation.isClifford();
  }));
  ::mqt::test::expectFullUnitaryEqual(moduleOp, *both, numQubits);
}

} // namespace mlir::pbc::test
