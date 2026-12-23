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
#include "PBCTestSupport.h"
#include "Support/IRVerification.h"
#include "Transforms/LayerEditing.h"
#include "Transforms/Passes.h"
#include "Transforms/RotationMotion.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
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

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

using namespace mlir;
using namespace mlir::pbc;
using namespace mlir::pbc::test;

static std::string printOp(Operation* op, bool generic = false) {
  std::string text;
  llvm::raw_string_ostream os(text);
  op->print(os, OpPrintingFlags().printGenericOpForm(generic));
  return text;
}

// Litinski's Fig. 6 (arXiv:1808.02892 v3, p. 6): six π/8 rotations on four
// qubits, with the letters I as in the figure. Rotations 1 and 4 have the sign
// −.
static constexpr const char* FIG6_WITH_IDENTITY_LETTERS = R"mlir(
  func.func @main(%q1: !qco.qubit, %q2: !qco.qubit, %q3: !qco.qubit,
                  %q4: !qco.qubit)
      -> (!qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit) {
    %a:4 = pbc.ppr IZII -pi_8 %q1, %q2, %q3, %q4
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    %b:4 = pbc.ppr XYZY pi_8 %a#0, %a#1, %a#2, %a#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    %c:4 = pbc.ppr XIYZ pi_8 %b#0, %b#1, %b#2, %b#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    %d:4 = pbc.ppr XZIX -pi_8 %c#0, %c#1, %c#2, %c#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    %e:4 = pbc.ppr XZYI pi_8 %d#0, %d#1, %d#2, %d#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    %f:4 = pbc.ppr YIYY pi_8 %e#0, %e#1, %e#2, %e#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    return %f#0, %f#1, %f#2, %f#3
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
  })mlir";

// Fig. 6 with the qubits of the letters I omitted.
static constexpr const char* FIG6_WITHOUT_IDENTITY_LETTERS = R"mlir(
  func.func @main(%q1: !qco.qubit, %q2: !qco.qubit, %q3: !qco.qubit,
                  %q4: !qco.qubit)
      -> (!qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit) {
    %a2 = pbc.ppr Z -pi_8 %q2 : !qco.qubit
    %b:4 = pbc.ppr XYZY pi_8 %q1, %a2, %q3, %q4
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
    %c1, %c3, %c4 = pbc.ppr XYZ pi_8 %b#0, %b#2, %b#3
        : !qco.qubit, !qco.qubit, !qco.qubit
    %d1, %d2, %d4 = pbc.ppr XZX -pi_8 %c1, %b#1, %c4
        : !qco.qubit, !qco.qubit, !qco.qubit
    %e1, %e2, %e3 = pbc.ppr XZY pi_8 %d1, %d2, %c3
        : !qco.qubit, !qco.qubit, !qco.qubit
    %f1, %f3, %f4 = pbc.ppr YYY pi_8 %e1, %e3, %d4
        : !qco.qubit, !qco.qubit, !qco.qubit
    return %f1, %e2, %f3, %f4
        : !qco.qubit, !qco.qubit, !qco.qubit, !qco.qubit
  })mlir";

namespace {

class LayerTest : public pbc::test::PBCHarnessTest {
protected:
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

  /// Parses @p source, expects it to fail, and returns the diagnostics.
  std::string parseError(StringRef source) {
    std::string diagnostics;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str() + "\n";
      return success();
    });
    EXPECT_FALSE(parseSourceString<ModuleOp>(source, &context));
    return diagnostics;
  }

  /// Runs @p check and expects it to fail with a diagnostic at
  /// `loc("offending")` and without a change of @p moduleOp.
  template <typename Check>
  void expectRejected(ModuleOp moduleOp, Check check) {
    OwningOpRef<ModuleOp> original = moduleOp.clone();
    std::string diagnostics;
    bool onOffendingOp = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str() + "\n";
      if (auto name = dyn_cast<NameLoc>(diagnostic.getLocation())) {
        onOffendingOp |= name.getName() == "offending";
      }
      return success();
    });
    EXPECT_TRUE(failed(check()));
    EXPECT_TRUE(onOffendingOp) << diagnostics;
    EXPECT_TRUE(areModulesStructurallyEquivalent(moduleOp, *original));
  }

  /// Reorders the rotations of `@main` by layer and groups each layer.
  ///
  /// \returns The layers.
  SmallVector<LayerOp> groupByLayer(ModuleOp moduleOp) {
    auto layering = computeRotationLayering(getMain(moduleOp));
    EXPECT_TRUE(succeeded(layering));
    if (failed(layering)) {
      return {};
    }
    SmallVector<PPROp> order;
    for (const auto& layer : layering->layers) {
      for (const unsigned i : layer) {
        order.push_back(layering->rotations[i]);
      }
    }
    IRRewriter rewriter(&context);
    EXPECT_TRUE(
        succeeded(reorderRotations(getMain(moduleOp), order, rewriter)));
    SmallVector<LayerOp> layers;
    for (const auto& layer : layering->layers) {
      auto grouped = groupLayer(
          llvm::map_to_vector(
              layer, [&](unsigned i) { return layering->rotations[i]; }),
          rewriter);
      EXPECT_TRUE(succeeded(grouped));
      if (succeeded(grouped)) {
        layers.push_back(*grouped);
      }
    }
    return layers;
  }
};

//===----------------------------------------------------------------------===//
// Analysis
//===----------------------------------------------------------------------===//

// The naive partition and the fixed point of Litinski's Fig. 6. The literal
// loop of the paper gives the same fixed point, which the random programs of
// test_pbc_layer_reduction.cpp check.
TEST_F(LayerTest, FindsLitinskiFig6Layers) {
  for (const char* source :
       {FIG6_WITH_IDENTITY_LETTERS, FIG6_WITHOUT_IDENTITY_LETTERS}) {
    auto moduleOp = parseValid(source);
    ASSERT_TRUE(moduleOp);
    auto layering = computeRotationLayering(getMain(*moduleOp));
    ASSERT_TRUE(succeeded(layering));
    EXPECT_EQ(layering->numWires, 4U);
    EXPECT_EQ(layering->naiveLayerOf,
              (SmallVector<unsigned>{0, 1, 1, 2, 2, 3}));
    EXPECT_EQ(layering->numNaiveLayers, 4U);
    EXPECT_EQ(layering->layerOf, (SmallVector<unsigned>{0, 1, 0, 1, 0, 1}));
    EXPECT_EQ(layering->layers,
              (SmallVector<SmallVector<unsigned>>{{0, 2, 4}, {1, 3, 5}}));
    EXPECT_TRUE(findMergeGroups(*layering).empty());
  }
}

// Reordering and grouping Fig. 6 into the order 1, 3, 5, then 2, 4, 6 keeps
// the unitary, and the summary reports the counts before and after.
TEST_F(LayerTest, GroupsLitinskiFig6) {
  auto moduleOp = parseValid(FIG6_WITH_IDENTITY_LETTERS);
  ASSERT_TRUE(moduleOp);
  auto original = parseValid(FIG6_WITH_IDENTITY_LETTERS);
  ASSERT_TRUE(original);

  auto before = summarizeLayers(getMain(*moduleOp));
  ASSERT_TRUE(succeeded(before));
  EXPECT_EQ(before->rotationsPerExponent, (std::map<uint64_t, size_t>{{3, 6}}));
  EXPECT_EQ(before->numNaiveLayers, 4U);
  EXPECT_EQ(before->numLayers, 2U);
  EXPECT_EQ(before->rotationsPerLayer, (SmallVector<size_t>{3, 3}));
  EXPECT_EQ(before->numLayerOps, 0U);

  SmallVector<LayerOp> layers = groupByLayer(*moduleOp);
  ASSERT_EQ(layers.size(), 2U);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  EXPECT_TRUE(succeeded(verifyLayers(*moduleOp)));
  EXPECT_TRUE(succeeded(verifyNormalForm(*moduleOp)));
  for (LayerOp layer : layers) {
    EXPECT_EQ(layer.getNumMembers(), 3U);
    EXPECT_EQ(layer.getNumMembersWithExponent(3), 3U);
    EXPECT_EQ(layer.getSupport(), (SmallVector<size_t>{0, 1, 2, 3}));
  }
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 4);

  auto after = summarizeLayers(getMain(*moduleOp));
  ASSERT_TRUE(succeeded(after));
  EXPECT_EQ(after->numNaiveLayers, 2U);
  EXPECT_EQ(after->numLayers, 2U);
  EXPECT_EQ(after->numLayerOps, 2U);
}

// pbc-group-layers groups Fig. 6 in two pbc.layer operations, 1, 3, 5 and
// 2, 4, 6, which is Litinski's result.
TEST_F(LayerTest, GroupLayersPassGroupsLitinskiFig6) {
  auto moduleOp = parseValid(FIG6_WITH_IDENTITY_LETTERS);
  auto original = parseValid(FIG6_WITH_IDENTITY_LETTERS);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(original);
  PassManager pm(&context);
  pm.addPass(createGroupLayers());
  ASSERT_TRUE(succeeded(pm.run(*moduleOp)));
  EXPECT_TRUE(succeeded(verifyLayers(*moduleOp)));

  // The pass works on a copy, so the rotations are new operations with the
  // same products. Their order shows the layers.
  SmallVector<LayerOp> layers =
      llvm::to_vector(getMain(*moduleOp).getBody().front().getOps<LayerOp>());
  ASSERT_EQ(layers.size(), 2U);
  SmallVector<std::string> expected = {
      "IZII", "XIYZ", "XZYI", "XYZY", "XZIX", "YIYY",
  };
  SmallVector<std::string> actual;
  for (LayerOp layer : layers) {
    for (PPROp member : layer.getMembers()) {
      std::string letters;
      for (Pauli pauli : member.getLetters()) {
        letters += stringifyPauli(pauli);
      }
      actual.push_back(letters);
    }
  }
  EXPECT_EQ(actual, expected);
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 4);
}

// Fig. 6 split into one layer per rotation: the explicit layering lists the
// six layers in block order, which is not the fixed point. regroupLayers
// restores the two fixed-point layers and keeps the unitary, and a second call
// changes nothing.
TEST_F(LayerTest, ExplicitLayeringReadsLayersAndRegroupRestoresFixedPoint) {
  auto moduleOp = parseValid(FIG6_WITH_IDENTITY_LETTERS);
  auto original = parseValid(FIG6_WITH_IDENTITY_LETTERS);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(original);
  IRRewriter rewriter(&context);
  for (LayerOp layer : groupByLayer(*moduleOp)) {
    ASSERT_TRUE(succeeded(splitLayer(layer, {0, 1, 2}, rewriter)));
  }
  func::FuncOp main = getMain(*moduleOp);
  EXPECT_TRUE(succeeded(verifyLayeredNormalForm(main)));

  auto explicitLayering = computeRotationLayering(main, LayeringKind::Explicit);
  ASSERT_TRUE(succeeded(explicitLayering));
  EXPECT_EQ(explicitLayering->layerOf,
            (SmallVector<unsigned>{0, 1, 2, 3, 4, 5}));
  EXPECT_EQ(explicitLayering->layers,
            (SmallVector<SmallVector<unsigned>>{{0}, {1}, {2}, {3}, {4}, {5}}));
  EXPECT_EQ(explicitLayering->layerOps,
            llvm::to_vector(main.getBody().front().getOps<LayerOp>()));
  EXPECT_TRUE(explicitLayering->naiveLayerOf.empty());
  EXPECT_TRUE(explicitLayering->rotationsOnWire.empty());
  EXPECT_EQ(explicitLayering->numNaiveLayers, 0U);
  // The rotations follow the layers in block order: 1, 3, 5, then 2, 4, 6.
  // The naive partition of this order is the fixed point.
  auto fixedPoint = computeRotationLayering(main);
  ASSERT_TRUE(succeeded(fixedPoint));
  EXPECT_EQ(fixedPoint->naiveLayerOf,
            (SmallVector<unsigned>{0, 0, 0, 1, 1, 1}));
  EXPECT_EQ(fixedPoint->numNaiveLayers, 2U);
  EXPECT_EQ(fixedPoint->rotations, explicitLayering->rotations);
  EXPECT_EQ(fixedPoint->layerOf, (SmallVector<unsigned>{0, 0, 0, 1, 1, 1}));
  EXPECT_TRUE(fixedPoint->layerOps.empty());

  auto changed = regroupLayers(main, rewriter);
  ASSERT_TRUE(succeeded(changed));
  EXPECT_TRUE(*changed);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(verifyLayeredNormalForm(*moduleOp)));
  auto regrouped = computeRotationLayering(main, LayeringKind::Explicit);
  ASSERT_TRUE(succeeded(regrouped));
  EXPECT_EQ(regrouped->layerOf, (SmallVector<unsigned>{0, 0, 0, 1, 1, 1}));
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 4);

  OwningOpRef<ModuleOp> before = moduleOp->clone();
  auto again = regroupLayers(main, rewriter);
  ASSERT_TRUE(succeeded(again));
  EXPECT_FALSE(*again);
  EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *before));
}

// Inlining keeps the layering, and writing the layers restores the IR. A
// layering that does not describe the function cannot be written: a layer has
// no members, or its members do not follow each other in the IR. The failure
// leaves no layer in the IR, also if it comes after other layers.
TEST_F(LayerTest, WriteLayersRestoresLayersAndRejectsStaleLayering) {
  auto moduleOp = parseValid(FIG6_WITH_IDENTITY_LETTERS);
  ASSERT_TRUE(moduleOp);
  ASSERT_EQ(groupByLayer(*moduleOp).size(), 2U);
  OwningOpRef<ModuleOp> grouped = moduleOp->clone();
  func::FuncOp main = getMain(*moduleOp);
  auto layering = computeRotationLayering(main, LayeringKind::Explicit);
  ASSERT_TRUE(succeeded(layering));

  IRRewriter rewriter(&context);
  inlineLayers(*layering, rewriter);
  EXPECT_TRUE(layering->layerOps.empty());
  EXPECT_TRUE(main.getBody().front().getOps<LayerOp>().empty());
  EXPECT_EQ(layering->rotations,
            llvm::to_vector(main.getBody().front().getOps<PPROp>()));
  OwningOpRef<ModuleOp> flat = moduleOp->clone();

  using Layers = SmallVector<SmallVector<unsigned>>;
  const Layers withEmptyLayer = {{0, 1, 2}, {}, {3, 4, 5}};
  const Layers notContiguous = {{0, 1}, {2, 4}, {3, 5}};
  for (const Layers& layers : {withEmptyLayer, notContiguous}) {
    RotationLayering stale = *layering;
    stale.layers = layers;
    std::string diagnostics;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str() + "\n";
      return success();
    });
    EXPECT_TRUE(failed(writeLayers(stale, rewriter)));
    EXPECT_FALSE(diagnostics.empty());
    EXPECT_TRUE(stale.layerOps.empty());
    EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *flat));
  }

  // Without its empty layers, the layering describes the function again.
  layering->layers.insert(layering->layers.begin() + 1,
                          SmallVector<unsigned>());
  layering->layerOf = {0, 0, 0, 2, 2, 2};
  dropEmptyLayers(*layering);
  ASSERT_TRUE(succeeded(writeLayers(*layering, rewriter)));
  expectExplicitLayering(main, *layering);
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *grouped));
}

// Layered normal form requires every rotation in a layer and no operation
// between two layers. The explicit layering also rejects a rotation outside a
// layer.
TEST_F(LayerTest, LayeredNormalFormRequiresConsecutiveLayers) {
  auto accepted = parseValid(R"mlir(
    func.func @main() -> (i1, i1) {
      %a = qco.alloc : !qco.qubit
      %b = qco.alloc : !qco.qubit
      %a1 = pbc.layer (%x = %a) {
        %x1 = pbc.ppr Z pi_8 %x : !qco.qubit
        pbc.yield %x1 : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      %a2, %b1 = pbc.layer (%x = %a1, %y = %b) {
        %x1, %y1 = pbc.ppr XX pi_8 %x, %y : !qco.qubit, !qco.qubit
        pbc.yield %x1, %y1 : !qco.qubit, !qco.qubit
      } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
      %a3, %m0 = pbc.ppm Z %a2 : !qco.qubit
      %b2, %m1 = pbc.ppm Z %b1 : !qco.qubit
      qco.sink %a3 : !qco.qubit
      qco.sink %b2 : !qco.qubit
      return %m0, %m1 : i1, i1
    })mlir");
  ASSERT_TRUE(accepted);
  EXPECT_TRUE(succeeded(verifyLayeredNormalForm(*accepted)));

  auto flatRotation = parseValid(R"mlir(
    func.func @main() -> i1 {
      %a = qco.alloc : !qco.qubit
      %a1 = pbc.layer (%x = %a) {
        %x1 = pbc.ppr Z pi_8 %x : !qco.qubit
        pbc.yield %x1 : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      %a2 = pbc.ppr X pi_8 %a1 : !qco.qubit loc("offending")
      %a3, %m = pbc.ppm Z %a2 : !qco.qubit
      qco.sink %a3 : !qco.qubit
      return %m : i1
    })mlir");
  ASSERT_TRUE(flatRotation);
  EXPECT_TRUE(succeeded(verifyNormalForm(*flatRotation)));
  expectRejected(*flatRotation,
                 [&] { return verifyLayeredNormalForm(*flatRotation); });
  expectRejected(*flatRotation, [&] {
    return failure(failed(computeRotationLayering(getMain(*flatRotation),
                                                  LayeringKind::Explicit)));
  });

  auto operationBetween = parseValid(R"mlir(
    func.func @main() -> (i1, i1) {
      %a = qco.alloc : !qco.qubit
      %a1 = pbc.layer (%x = %a) {
        %x1 = pbc.ppr Z pi_8 %x : !qco.qubit
        pbc.yield %x1 : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      %b = qco.alloc : !qco.qubit loc("offending")
      %a2, %b1 = pbc.layer (%x = %a1, %y = %b) {
        %x1, %y1 = pbc.ppr XX pi_8 %x, %y : !qco.qubit, !qco.qubit
        pbc.yield %x1, %y1 : !qco.qubit, !qco.qubit
      } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
      %a3, %m0 = pbc.ppm Z %a2 : !qco.qubit
      %b2, %m1 = pbc.ppm Z %b1 : !qco.qubit
      qco.sink %a3 : !qco.qubit
      qco.sink %b2 : !qco.qubit
      return %m0, %m1 : i1, i1
    })mlir");
  ASSERT_TRUE(operationBetween);
  EXPECT_TRUE(succeeded(verifyNormalForm(*operationBetween)));
  expectRejected(*operationBetween,
                 [&] { return verifyLayeredNormalForm(*operationBetween); });
}

// Equal letters on equal wires form one axis, ignoring I, the sign, and the
// angle. An anticommuting rotation between two rotations separates them.
TEST_F(LayerTest, FindsMergeGroupsWithinLayers) {
  auto moduleOp = parseValid(R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %a1, %b1 = pbc.ppr ZZ pi_8 %a, %b : !qco.qubit, !qco.qubit
      %a2, %b2 = pbc.ppr XX pi_8 %a1, %b1 : !qco.qubit, !qco.qubit
      %a3, %b3 = pbc.ppr ZZ -pi_16 %a2, %b2 : !qco.qubit, !qco.qubit
      %a4, %b4 = pbc.ppr ZI pi_8 %a3, %b3 : !qco.qubit, !qco.qubit
      %a5 = pbc.ppr Z pi_8 %a4 : !qco.qubit
      %b5 = pbc.ppr X pi_8 %b4 : !qco.qubit
      return %a5, %b5 : !qco.qubit, !qco.qubit
    })mlir");
  ASSERT_TRUE(moduleOp);
  auto layering = computeRotationLayering(getMain(*moduleOp));
  ASSERT_TRUE(succeeded(layering));
  // ZZ, XX, and ZZ commute. ZI and Z on a anticommute with XX, and X on b
  // with ZZ. Z on a has the axis of ZI.
  EXPECT_EQ(layering->layerOf, (SmallVector<unsigned>{0, 0, 0, 1, 1, 1}));
  EXPECT_EQ(findMergeGroups(*layering),
            (SmallVector<SmallVector<unsigned>>{{0, 2}, {3, 4}}));
}

TEST_F(LayerTest, RejectsRotationInOtherRegion) {
  auto moduleOp = parseValid(R"mlir(
    func.func @main(%c: !qco.qubit, %t: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %c1, %t1 = qco.ctrl(%c) targets(%a = %t) {
        %a1 = pbc.ppr Z pi_8 %a : !qco.qubit loc("offending")
        qco.yield %a1 : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      return %c1, %t1 : !qco.qubit, !qco.qubit
    })mlir");
  ASSERT_TRUE(moduleOp);
  expectRejected(*moduleOp, [&] {
    return failure(failed(computeRotationLayering(getMain(*moduleOp))));
  });
}

//===----------------------------------------------------------------------===//
// pbc.layer
//===----------------------------------------------------------------------===//

TEST_F(LayerTest, LayerFormsRoundTrip) {
  for (StringRef source : {
           StringRef(R"mlir(
    func.func @main(%a0: !qco.qubit, %b0: !qco.qubit, %c0: !qco.qubit)
        -> (!qco.qubit, !qco.qubit, !qco.qubit) {
      %a1, %b1, %c1 = pbc.layer (%a = %a0, %b = %b0, %c = %c0) {
        %a2, %b2 = pbc.ppr ZZ pi_8 %a, %b : !qco.qubit, !qco.qubit
        %c2 = pbc.ppr X -pi_8 %c : !qco.qubit
        pbc.yield %a2, %b2, %c2 : !qco.qubit, !qco.qubit, !qco.qubit
      } : {!qco.qubit, !qco.qubit, !qco.qubit}
          -> {!qco.qubit, !qco.qubit, !qco.qubit}
      return %a1, %b1, %c1 : !qco.qubit, !qco.qubit, !qco.qubit
    })mlir"),
           // An empty layer is the identity.
           StringRef(R"mlir(
    func.func @main() {
      pbc.layer () {
        pbc.yield
      }
      return
    })mlir"),
           // A qubit that no member uses passes through.
           StringRef(R"mlir(
    func.func @main(%a0: !qco.qubit) -> !qco.qubit {
      %a1 = pbc.layer (%a = %a0) {
        pbc.yield %a : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      return %a1 : !qco.qubit
    })mlir"),
       }) {
    auto moduleOp = parseValid(source);
    ASSERT_TRUE(moduleOp);
    const std::string custom = printOp(*moduleOp);
    auto reparsed = parseValid(custom);
    ASSERT_TRUE(reparsed);
    EXPECT_EQ(printOp(*reparsed), custom);
    auto fromGeneric = parseValid(printOp(*moduleOp, /*generic=*/true));
    ASSERT_TRUE(fromGeneric);
    EXPECT_EQ(printOp(*fromGeneric), custom);
  }
}

struct InvalidLayerCase {
  const char* name;
  const char* source;
  const char* diagnostic;
};

class LayerInvalidTest : public LayerTest,
                         public testing::WithParamInterface<InvalidLayerCase> {
};

TEST_P(LayerInvalidTest, FailsWithDiagnostic) {
  const std::string diagnostics = parseError(GetParam().source);
  EXPECT_NE(diagnostics.find(GetParam().diagnostic), std::string::npos)
      << diagnostics;
}

INSTANTIATE_TEST_SUITE_P(
    PBC, LayerInvalidTest,
    testing::Values(
        InvalidLayerCase{"Measurement", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %r = pbc.layer (%a = %q) {
              %a1, %m = pbc.ppm Z %a : !qco.qubit
              pbc.yield %a1 : !qco.qubit
            } : {!qco.qubit} -> {!qco.qubit}
            return %r : !qco.qubit
          })mlir",
                         "may contain only pbc.ppr rotations"},
        InvalidLayerCase{"CapturedQubit", R"mlir(
          func.func @main(%q: !qco.qubit, %p: !qco.qubit) -> !qco.qubit {
            %r = pbc.layer (%a = %q) {
              %a1, %p1 = pbc.ppr ZZ pi_8 %a, %p : !qco.qubit, !qco.qubit
              pbc.yield %a1 : !qco.qubit
            } : {!qco.qubit} -> {!qco.qubit}
            return %r : !qco.qubit
          })mlir",
                         "regions must not capture QCO linear values"},
        InvalidLayerCase{"SwappedYield", R"mlir(
          func.func @main(%q0: !qco.qubit, %q1: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %r:2 = pbc.layer (%a = %q0, %b = %q1) {
              %a1, %b1 = pbc.ppr ZZ pi_8 %a, %b : !qco.qubit, !qco.qubit
              pbc.yield %b1, %a1 : !qco.qubit, !qco.qubit
            } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
            return %r#0, %r#1 : !qco.qubit, !qco.qubit
          })mlir",
                         "requires operand 0 of pbc.yield to continue block "
                         "argument 0"},
        InvalidLayerCase{"TwoUses", R"mlir(
          func.func @main(%q0: !qco.qubit, %q1: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %r:2 = pbc.layer (%a = %q0, %b = %q1) {
              %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
              %a2 = pbc.ppr X pi_8 %a : !qco.qubit
              pbc.yield %a2, %b : !qco.qubit, !qco.qubit
            } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
            return %r#0, %r#1 : !qco.qubit, !qco.qubit
          })mlir",
                         "each qubit value to have one use"},
        InvalidLayerCase{"MismatchedTypes", R"mlir(
          func.func @main(%q: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
            %r:2 = pbc.layer (%a = %q) {
              pbc.yield %a : !qco.qubit
            } : {!qco.qubit} -> {!qco.qubit, !qco.qubit}
            return %r#0, %r#1 : !qco.qubit, !qco.qubit
          })mlir",
                         "requires one result for each operand"}),
    [](const testing::TestParamInfo<InvalidLayerCase>& info) {
      return std::string(info.param.name);
    });

// The verifier accepts both layers; a valid layering does not.
TEST_F(LayerTest, VerifyLayersRejectsInvalidMembers) {
  for (StringRef source : {
           // Z on a and X on b commute, and XZ anticommutes with Z on a.
           StringRef(R"mlir(
    func.func @main(%q0: !qco.qubit, %q1: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %r:2 = pbc.layer (%a = %q0, %b = %q1) {
        %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
        %b1 = pbc.ppr X pi_8 %b : !qco.qubit
        %a2, %b2 = pbc.ppr XZ pi_8 %a1, %b1 : !qco.qubit, !qco.qubit
            loc("offending")
        pbc.yield %a2, %b2 : !qco.qubit, !qco.qubit
      } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
      return %r#0, %r#1 : !qco.qubit, !qco.qubit
    })mlir"),
           // The Clifford member commutes with the other member.
           StringRef(R"mlir(
    func.func @main(%q: !qco.qubit) -> !qco.qubit {
      %r = pbc.layer (%a = %q) {
        %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
        %a2 = pbc.ppr Z pi_4 %a1 : !qco.qubit loc("offending")
        pbc.yield %a2 : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      return %r : !qco.qubit
    })mlir"),
       }) {
    auto moduleOp = parseValid(source);
    ASSERT_TRUE(moduleOp);
    expectRejected(*moduleOp, [&] { return verifyLayers(*moduleOp); });
  }
}

TEST_F(LayerTest, NormalFormTreatsLayerLikeRotation) {
  auto accepted = parseValid(R"mlir(
    func.func @main() -> (i1, i1) {
      %a = qco.alloc : !qco.qubit
      %b = qco.alloc : !qco.qubit
      %a1, %b1 = pbc.layer (%x = %a, %y = %b) {
        %x1 = pbc.ppr Z pi_8 %x : !qco.qubit
        %y1 = pbc.ppr X pi_8 %y : !qco.qubit
        pbc.yield %x1, %y1 : !qco.qubit, !qco.qubit
      } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
      %a2, %b2, %m0 = pbc.ppm XZ %a1, %b1 : !qco.qubit, !qco.qubit
      %a3, %b3, %m1 = pbc.ppm ZX %a2, %b2 : !qco.qubit, !qco.qubit
      qco.sink %a3 : !qco.qubit
      qco.sink %b3 : !qco.qubit
      return %m0, %m1 : i1, i1
    })mlir");
  ASSERT_TRUE(accepted);
  EXPECT_TRUE(succeeded(verifyNormalForm(*accepted)));

  // The layer results continue the layer operands, so the wires of the
  // measurements are tracked through the layer: XZ and ZZ anticommute.
  auto anticommuting = parseValid(R"mlir(
    func.func @main() -> (i1, i1) {
      %a = qco.alloc : !qco.qubit
      %b = qco.alloc : !qco.qubit
      %a1, %b1, %m0 = pbc.ppm XZ %a, %b : !qco.qubit, !qco.qubit
      %a2, %b2 = pbc.layer (%x = %a1, %y = %b1) {
        %x1 = pbc.ppr Z pi_8 %x : !qco.qubit
        pbc.yield %x1, %y : !qco.qubit, !qco.qubit
      } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
          loc("offending")
      %a3, %b3, %m1 = pbc.ppm ZZ %a2, %b2 : !qco.qubit, !qco.qubit
      qco.sink %a3 : !qco.qubit
      qco.sink %b3 : !qco.qubit
      return %m0, %m1 : i1, i1
    })mlir");
  ASSERT_TRUE(anticommuting);
  expectRejected(*anticommuting,
                 [&] { return verifyNormalForm(*anticommuting); });

  // A Clifford member fails like a flat Clifford rotation.
  auto clifford = parseValid(R"mlir(
    func.func @main() -> i1 {
      %a = qco.alloc : !qco.qubit
      %a1 = pbc.layer (%x = %a) {
        %x1 = pbc.ppr Z pi_8 %x : !qco.qubit
        %x2 = pbc.ppr X pi_4 %x1 : !qco.qubit loc("offending")
        pbc.yield %x2 : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      %a2, %m = pbc.ppm Z %a1 : !qco.qubit
      qco.sink %a2 : !qco.qubit
      return %m : i1
    })mlir");
  ASSERT_TRUE(clifford);
  expectRejected(*clifford, [&] { return verifyNormalForm(*clifford); });
}

// The QCO DD simulator applies a layer through its matrix, which must equal
// the product of its members, including global phase.
TEST_F(LayerTest, LayerUnitaryIsProductOfMembers) {
  auto flat = parseValid(R"mlir(
    func.func @main(%a0: !qco.qubit, %b0: !qco.qubit, %c0: !qco.qubit)
        -> (!qco.qubit, !qco.qubit, !qco.qubit) {
      %c1, %a1 = pbc.ppr YZ pi_8 %c0, %a0 : !qco.qubit, !qco.qubit
      %b1, %c2 = pbc.ppr XY -pi_16 %b0, %c1 : !qco.qubit, !qco.qubit
      %a2, %b2 = pbc.ppr IX pi_8 %a1, %b1 : !qco.qubit, !qco.qubit
      return %a2, %b2, %c2 : !qco.qubit, !qco.qubit, !qco.qubit
    })mlir");
  auto grouped = parseValid(R"mlir(
    func.func @main(%a0: !qco.qubit, %b0: !qco.qubit, %c0: !qco.qubit)
        -> (!qco.qubit, !qco.qubit, !qco.qubit) {
      %c3, %a3, %b3 = pbc.layer (%c = %c0, %a = %a0, %b = %b0) {
        %c1, %a1 = pbc.ppr YZ pi_8 %c, %a : !qco.qubit, !qco.qubit
        %b1, %c2 = pbc.ppr XY -pi_16 %b, %c1 : !qco.qubit, !qco.qubit
        %a2, %b2 = pbc.ppr IX pi_8 %a1, %b1 : !qco.qubit, !qco.qubit
        pbc.yield %c2, %a2, %b2 : !qco.qubit, !qco.qubit, !qco.qubit
      } : {!qco.qubit, !qco.qubit, !qco.qubit}
          -> {!qco.qubit, !qco.qubit, !qco.qubit}
      return %a3, %b3, %c3 : !qco.qubit, !qco.qubit, !qco.qubit
    })mlir");
  ASSERT_TRUE(flat);
  ASSERT_TRUE(grouped);
  EXPECT_TRUE(succeeded(verifyLayers(*grouped)));
  ::mqt::test::expectFullUnitaryEqual(*flat, *grouped, 3);

  LayerOp layer =
      *getMain(*grouped).getBody().front().getOps<LayerOp>().begin();
  EXPECT_EQ(layer.getNumMembers(), 3U);
  EXPECT_EQ(layer.getNumMembersWithExponent(3), 2U);
  EXPECT_EQ(layer.getNumMembersWithExponent(4), 1U);
  // Operand 0 is c, 1 is a, and 2 is b. IX acts only on b.
  EXPECT_EQ(layer.getSupport(), (SmallVector<size_t>{0, 1, 2}));
  EXPECT_EQ(
      llvm::map_to_vector(layer.getMembers(),
                          [](PPROp member) { return member.getPauliWeight(); }),
      (SmallVector<size_t>{2, 2, 1}));
}

//===----------------------------------------------------------------------===//
// Moving rotations and layers
//===----------------------------------------------------------------------===//

// Rotations that commute move past each other, also if they share a qubit or
// the order goes back to an earlier layer. The allocation moves before the
// rotations, and the sink of a qubit that ends early moves after them.
TEST_F(LayerTest, ReorderKeepsUnitaryAndMovesOtherOperations) {
  static constexpr const char* SOURCE = R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
      %b1 = pbc.ppr X pi_8 %b : !qco.qubit
      %a2, %b2 = pbc.ppr XZ pi_8 %a1, %b1 : !qco.qubit, !qco.qubit
      %c = qco.alloc : !qco.qubit
      %b3, %c1 = pbc.ppr ZY pi_16 %b2, %c : !qco.qubit, !qco.qubit
      qco.sink %c1 : !qco.qubit
      %a3 = pbc.ppr Y -pi_8 %a2 : !qco.qubit
      return %a3, %b3 : !qco.qubit, !qco.qubit
    })mlir";
  auto moduleOp = parseValid(SOURCE);
  auto original = parseValid(SOURCE);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(original);
  auto layering = computeRotationLayering(getMain(*moduleOp));
  ASSERT_TRUE(succeeded(layering));
  // ZY on b and c moves before Z on a, which shares no qubit with it, and
  // before XZ on a and b, which commutes with it. It stays after X on b, which
  // anticommutes with it. X on b also moves before Z on a.
  const SmallVector<unsigned> indices = {1, 3, 0, 2, 4};
  // The order goes from ZY in layer 1 back to Z on a in layer 0. Such an order
  // needs the comparison of the rotations in pairs.
  EXPECT_FALSE(llvm::is_sorted(llvm::map_to_vector(
      indices, [&](unsigned i) { return layering->layerOf[i]; })));
  SmallVector<PPROp> order = llvm::map_to_vector(
      indices, [&](unsigned i) { return layering->rotations[i]; });
  IRRewriter rewriter(&context);
  ASSERT_TRUE(succeeded(reorderRotations(getMain(*moduleOp), order, rewriter)));
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  // The DD functionality binds the allocation of c as a third qubit.
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 3);

  // The rotations are contiguous in the new order. The allocation goes
  // before them and the sink after them.
  Block& body = getMain(*moduleOp).getBody().front();
  SmallVector<Operation*> ops =
      llvm::map_to_vector(body, [](Operation& op) { return &op; });
  ASSERT_EQ(ops.size(), 8U);
  EXPECT_TRUE(isa<qco::AllocOp>(ops[0]));
  for (auto [i, rotation] : llvm::enumerate(order)) {
    EXPECT_EQ(ops[i + 1], rotation.getOperation());
  }
  EXPECT_TRUE(isa<qco::SinkOp>(ops[6]));
}

TEST_F(LayerTest, ReorderRejectsExchangeOfAnticommutingRotations) {
  auto moduleOp = parseValid(R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %a1, %b1 = pbc.ppr ZZ pi_8 %a, %b : !qco.qubit, !qco.qubit
      %b2 = pbc.ppr X pi_8 %b1 : !qco.qubit loc("offending")
      return %a1, %b2 : !qco.qubit, !qco.qubit
    })mlir");
  ASSERT_TRUE(moduleOp);
  auto layering = computeRotationLayering(getMain(*moduleOp));
  ASSERT_TRUE(succeeded(layering));
  SmallVector<PPROp> order = {layering->rotations[1], layering->rotations[0]};
  IRRewriter rewriter(&context);
  expectRejected(*moduleOp, [&] {
    return reorderRotations(getMain(*moduleOp), order, rewriter);
  });
}

// Inlining and splitting keep the unitary. The split layers follow in part
// order and keep the body order of their members.
TEST_F(LayerTest, InlineAndSplitKeepUnitary) {
  auto moduleOp = parseValid(FIG6_WITH_IDENTITY_LETTERS);
  auto original = parseValid(FIG6_WITH_IDENTITY_LETTERS);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(original);
  SmallVector<LayerOp> layers = groupByLayer(*moduleOp);
  ASSERT_EQ(layers.size(), 2U);

  IRRewriter rewriter(&context);
  SmallVector<PPROp> members = llvm::to_vector(layers[0].getMembers());
  auto parts = splitLayer(layers[0], {1, 0, 1}, rewriter);
  ASSERT_TRUE(succeeded(parts));
  ASSERT_EQ(parts->size(), 2U);
  EXPECT_EQ(llvm::to_vector((*parts)[0].getMembers()),
            (SmallVector<PPROp>{members[1]}));
  EXPECT_EQ(llvm::to_vector((*parts)[1].getMembers()),
            (SmallVector<PPROp>{members[0], members[2]}));
  EXPECT_EQ((*parts)[0]->getNextNode(), (*parts)[1].getOperation());
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  EXPECT_TRUE(succeeded(verifyLayers(*moduleOp)));
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 4);

  // The scheduled depth is three, the logical depth stays two.
  auto summary = summarizeLayers(getMain(*moduleOp));
  ASSERT_TRUE(succeeded(summary));
  EXPECT_EQ(summary->numLayerOps, 3U);
  EXPECT_EQ(summary->numLayers, 2U);

  for (LayerOp layer : llvm::to_vector(
           getMain(*moduleOp).getBody().front().getOps<LayerOp>())) {
    inlineLayer(layer, rewriter);
  }
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 4);
}

TEST_F(LayerTest, SplitRejectsWrongPartCount) {
  auto moduleOp = parseValid(R"mlir(
    func.func @main(%a0: !qco.qubit) -> !qco.qubit {
      %a1 = pbc.layer (%a = %a0) {
        %a2 = pbc.ppr Z pi_8 %a : !qco.qubit
        pbc.yield %a2 : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit} loc("offending")
      return %a1 : !qco.qubit
    })mlir");
  ASSERT_TRUE(moduleOp);
  LayerOp layer =
      *getMain(*moduleOp).getBody().front().getOps<LayerOp>().begin();
  IRRewriter rewriter(&context);
  expectRejected(*moduleOp, [&] {
    return failure(failed(splitLayer(layer, {0, 1}, rewriter)));
  });
}

TEST_F(LayerTest, GroupRejectsNonContiguousMembers) {
  auto moduleOp = parseValid(R"mlir(
    func.func @main(%a: !qco.qubit, %b: !qco.qubit)
        -> (!qco.qubit, !qco.qubit) {
      %a1 = pbc.ppr Z pi_8 %a : !qco.qubit
      %b1 = pbc.ppr X pi_8 %b : !qco.qubit
      %a2 = pbc.ppr Z pi_8 %a1 : !qco.qubit loc("offending")
      return %a2, %b1 : !qco.qubit, !qco.qubit
    })mlir");
  ASSERT_TRUE(moduleOp);
  auto layering = computeRotationLayering(getMain(*moduleOp));
  ASSERT_TRUE(succeeded(layering));
  SmallVector<PPROp> members = {layering->rotations[0], layering->rotations[2]};
  IRRewriter rewriter(&context);
  expectRejected(*moduleOp, [&] {
    return failure(failed(groupLayer(members, rewriter)));
  });
}

} // namespace
