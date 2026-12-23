/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Transforms/LayerEditing.h"

#include "mqt/Dialect/MQT/Utils/Modifiers.h"

#include "Analysis/Layering.h"
#include "Analysis/NormalForm.h"
#include "Analysis/PauliString.h"
#include "Analysis/Wires.h"
#include "IR/PBCOps.h"
#include "Transforms/CliffordAbsorption.h"
#include "Transforms/RotationMotion.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <cassert>
#include <cstddef>
#include <utility>

using namespace mlir;
using namespace mlir::pbc;

//===----------------------------------------------------------------------===//
// Layers
//===----------------------------------------------------------------------===//

/// Wraps @p members, which are contiguous non-Clifford rotations, in a layer.
static LayerOp createLayer(ArrayRef<PPROp> members, RewriterBase& rewriter) {
  // The value that enters each wire in order of first use, and the last
  // member result on each wire.
  SmallPtrSet<Operation*, 16> isMember;
  for (PPROp member : members) {
    isMember.insert(member);
  }
  SmallVector<Value> entries;
  SmallVector<Value> current;
  DenseMap<Value, size_t> wireOf;
  for (PPROp member : members) {
    for (auto [in, out] :
         llvm::zip_equal(member.getQubitsIn(), member.getQubitsOut())) {
      size_t wire = 0;
      if (Operation* producer = in.getDefiningOp();
          producer != nullptr && isMember.contains(producer)) {
        wire = wireOf.at(in);
      } else {
        wire = entries.size();
        entries.push_back(in);
        current.push_back(in);
      }
      current[wire] = out;
      wireOf[out] = wire;
    }
  }

  rewriter.setInsertionPoint(members.front());
  const Location loc = rewriter.getFusedLoc(llvm::map_to_vector(
      members, [](PPROp member) { return member.getLoc(); }));
  auto layer = LayerOp::create(rewriter, loc, entries);
  Block* body = layer.getBody();
  for (auto [last, result] : llvm::zip_equal(current, layer.getQubitsOut())) {
    rewriter.replaceAllUsesWith(last, result);
  }
  for (PPROp member : members) {
    rewriter.moveOpBefore(member, body, body->end());
  }
  for (auto [entry, argument] :
       llvm::zip_equal(entries, body->getArguments())) {
    rewriter.replaceUsesWithIf(entry, argument, [&](OpOperand& use) {
      return use.getOwner()->getBlock() == body;
    });
  }
  rewriter.setInsertionPointToEnd(body);
  YieldOp::create(rewriter, loc, current);
  return layer;
}

FailureOr<LayerOp> mlir::pbc::groupLayer(ArrayRef<PPROp> members,
                                         RewriterBase& rewriter) {
  assert(!members.empty() && "a layer needs members");
  for (size_t i = 0; i < members.size(); ++i) {
    PPROp member = members[i];
    if (member.isClifford()) {
      return member.emitOpError(
          "cannot be a member of a pbc.layer, which contains only rotations "
          "with an angle exponent of at least 3");
    }
    if (i > 0 && members[i - 1]->getNextNode() != member.getOperation()) {
      return member.emitOpError(
          "cannot be grouped into a pbc.layer with the previous member, "
          "because it does not directly follow it");
    }
  }
  return createLayer(members, rewriter);
}

SmallVector<PPROp> mlir::pbc::inlineLayer(LayerOp layer,
                                          RewriterBase& rewriter) {
  SmallVector<PPROp> members = llvm::to_vector(layer.getMembers());
  mqt::inlineModifierBody(layer, *layer.getBody(), layer.getQubitsIn(),
                          rewriter);
  return members;
}

FailureOr<bool> mlir::pbc::transformRotationsOnCopy(
    func::FuncOp func, function_ref<FailureOr<bool>(func::FuncOp)> transform) {
  if (func.isDeclaration()) {
    return false;
  }
  const bool hasRotations = func.walk([](Operation* op) {
                                  return isa<PPROp, LayerOp>(op)
                                             ? WalkResult::interrupt()
                                             : WalkResult::advance();
                                })
                                .wasInterrupted();
  if (!hasRotations) {
    return false;
  }
  OwningOpRef<func::FuncOp> copy = func.clone();
  const FailureOr<bool> keep = transform(*copy);
  if (failed(keep)) {
    return failure();
  }
  if (*keep) {
    func.getBody().takeBody(copy->getBody());
  }
  return *keep;
}

bool mlir::pbc::inlineLayers(Operation* root, RewriterBase& rewriter) {
  // A layer contains only rotations, so layers do not nest.
  SmallVector<LayerOp> layers;
  root->walk([&](LayerOp layer) { layers.push_back(layer); });
  for (LayerOp layer : layers) {
    inlineLayer(layer, rewriter);
  }
  return !layers.empty();
}

FailureOr<SmallVector<LayerOp>> mlir::pbc::splitLayer(LayerOp layer,
                                                      ArrayRef<unsigned> partOf,
                                                      RewriterBase& rewriter) {
  const size_t numMembers = layer.getNumMembers();
  if (partOf.size() != numMembers) {
    return layer.emitOpError("cannot be split: the split names a part for ")
           << partOf.size() << " members, but the layer has " << numMembers;
  }
  SmallVector<PPROp> members = inlineLayer(layer, rewriter);
  SmallVector<LayerOp> layers;
  if (members.empty()) {
    return layers;
  }

  SmallVector<SmallVector<PPROp>> parts(*llvm::max_element(partOf) + 1);
  for (auto [member, part] : llvm::zip_equal(members, partOf)) {
    parts[part].push_back(member);
  }
  SmallVector<PPROp> order;
  for (const auto& part : parts) {
    llvm::append_range(order, part);
  }
  permuteRotations(members, order, rewriter);

  for (const auto& part : parts) {
    if (part.empty()) {
      continue;
    }
    // Each part is contiguous and contains only members of a layer.
    layers.push_back(createLayer(part, rewriter));
  }
  return layers;
}

LayerOp mlir::pbc::rebuildLayer(LayerOp layer, const BitVector& removed,
                                ValueRange added, RewriterBase& rewriter) {
  SmallVector<Value> operands;
  for (auto [i, operand] : llvm::enumerate(layer.getQubitsIn())) {
    if (!removed.test(i)) {
      operands.push_back(operand);
    }
  }
  llvm::append_range(operands, added);
  Block* body = layer.getBody();
  Operation* yield = body->getTerminator();
  rewriter.modifyOpInPlace(yield, [&] { yield->eraseOperands(removed); });
  body->eraseArguments(removed);
  for (Value operand : added) {
    BlockArgument argument =
        body->addArgument(operand.getType(), operand.getLoc());
    rewriter.modifyOpInPlace(yield, [&] {
      yield->insertOperands(yield->getNumOperands(), argument);
    });
  }

  rewriter.setInsertionPoint(layer);
  auto rebuilt =
      LayerOp::create(rewriter, layer.getLoc(), TypeRange(operands), operands);
  rewriter.inlineRegionBefore(layer.getRegion(), rebuilt.getRegion(),
                              rebuilt.getRegion().end());
  SmallVector<Value> replacements;
  auto result = rebuilt.getQubitsOut().begin();
  for (auto [i, operand] : llvm::enumerate(layer.getQubitsIn())) {
    replacements.push_back(removed.test(i) ? operand : Value(*result++));
  }
  rewriter.replaceOp(layer, replacements);
  return rebuilt;
}

void mlir::pbc::pruneLayers(func::FuncOp func, RewriterBase& rewriter) {
  if (func.isDeclaration()) {
    return;
  }
  pruneLayers(llvm::to_vector(func.getBody().front().getOps<LayerOp>()),
              rewriter);
}

void mlir::pbc::pruneLayers(ArrayRef<LayerOp> layers, RewriterBase& rewriter) {
  for (LayerOp layer : layers) {
    if (layer.getNumMembers() == 0) {
      inlineLayer(layer, rewriter);
      continue;
    }
    // A wire on which no member acts passes its block argument directly to
    // pbc.yield.
    BitVector idle(layer.getNumQubits());
    for (auto [i, argument] :
         llvm::enumerate(layer.getBody()->getArguments())) {
      if (isa<YieldOp>(*argument.user_begin())) {
        idle.set(i);
      }
    }
    if (idle.any()) {
      rebuildLayer(layer, idle, /*added=*/{}, rewriter);
    }
  }
}

//===----------------------------------------------------------------------===//
// Regrouping
//===----------------------------------------------------------------------===//

/// Returns true if the `pbc.layer` operations of @p func hold @p layering, the
/// fixed point of its rotations.
///
/// This is the case if every rotation is a member of a layer, no operation
/// lies between two layers, no layer is empty, and the layer of each rotation
/// in block order is its fixed-point layer.
static bool holdsFixedPoint(func::FuncOp func,
                            const RotationLayering& layering) {
  BodyLayers body = scanBodyLayers(func);
  if (body.violation != nullptr) {
    return false;
  }
  size_t rotation = 0;
  for (auto [number, layer] : llvm::enumerate(body.layers)) {
    const size_t numMembers = layer.getNumMembers();
    if (numMembers == 0) {
      return false;
    }
    // The layering lists the members in body order at the position of their
    // layer.
    for (size_t i = 0; i < numMembers; ++i) {
      if (layering.layerOf[rotation++] != number) {
        return false;
      }
    }
  }
  return body.layers.size() == layering.layers.size();
}

FailureOr<bool> mlir::pbc::regroupLayers(func::FuncOp func,
                                         RewriterBase& rewriter) {
  auto layering = computeRotationLayering(func);
  if (failed(layering)) {
    return failure();
  }
  if (holdsFixedPoint(func, *layering)) {
    return false;
  }
  // Check everything that can fail before any change.
  for (PPROp rotation : layering->rotations) {
    if (rotation.isClifford()) {
      return rotation.emitOpError(
          "cannot be a member of a pbc.layer, which contains only rotations "
          "with an angle exponent of at least 3");
    }
  }
  if (failed(checkReorderable(func, /*layersAsRotations=*/true))) {
    return failure();
  }

  // Inlining moves the members, so the handles of the layering stay valid,
  // and the program order of the rotations stays the same.
  inlineLayers(func, rewriter);
  SmallVector<SmallVector<PPROp>> layers;
  SmallVector<PPROp> order;
  for (const auto& layer : layering->layers) {
    layers.push_back(llvm::map_to_vector(
        layer, [&](unsigned i) { return layering->rotations[i]; }));
    llvm::append_range(order, layers.back());
  }
  // The placement check above rejects every function whose inlined form the
  // reordering rejects, and the layer order keeps every anticommuting pair in
  // order.
  if (failed(reorderRotations(func, order, rewriter))) {
    return failure();
  }
  // Each layer is now contiguous and has only non-Clifford rotations.
  for (const auto& members : layers) {
    if (failed(groupLayer(members, rewriter))) {
      return failure();
    }
  }
  return true;
}

/// Returns true if a `pbc.layer` is directly in the body of @p func.
static bool hasLayerInBody(func::FuncOp func) {
  return !func.getBody().front().getOps<LayerOp>().empty();
}

FailureOr<bool> mlir::pbc::ensureLayeredNormalForm(func::FuncOp func,
                                                   RewriterBase& rewriter) {
  if (func.isDeclaration()) {
    return false;
  }
  if (hasLayerInBody(func)) {
    if (failed(verifyLayeredNormalForm(func))) {
      return failure();
    }
    return false;
  }
  if (failed(verifyNormalForm(func)) || failed(checkReorderable(func))) {
    return failure();
  }
  return regroupLayers(func, rewriter);
}

//===----------------------------------------------------------------------===//
// Layerings outside the IR
//===----------------------------------------------------------------------===//

void mlir::pbc::inlineLayers(RotationLayering& layering,
                             RewriterBase& rewriter) {
  for (LayerOp layer : layering.layerOps) {
    inlineLayer(layer, rewriter);
  }
  layering.layerOps.clear();
}

LogicalResult mlir::pbc::writeLayers(RotationLayering& layering,
                                     RewriterBase& rewriter) {
  if (!layering.layerOps.empty()) {
    return success();
  }
  // Returns failure after it inlined the layers that are already written.
  auto fail = [&] {
    inlineLayers(layering, rewriter);
    return failure();
  };
  for (auto [number, layer] : llvm::enumerate(layering.layers)) {
    if (layer.empty()) {
      emitError(layering.rotations.empty()
                    ? rewriter.getUnknownLoc()
                    : layering.rotations.front().getLoc())
          << "cannot write the layers of the rotations: layer " << number
          << " has no members";
      return fail();
    }
    const SmallVector<PPROp> members = llvm::map_to_vector(
        layer, [&](unsigned index) { return layering.rotations[index]; });
    auto layerOp = groupLayer(members, rewriter);
    if (failed(layerOp)) {
      return fail();
    }
    layering.layerOps.push_back(*layerOp);
  }
  return success();
}

void mlir::pbc::dropEmptyLayers(RotationLayering& layering) {
  assert(layering.layerOps.empty() && "the layering is inlined");
  auto isEmpty = [](const auto& layer) { return layer.empty(); };
  if (llvm::none_of(layering.layers, isEmpty)) {
    return;
  }
  llvm::erase_if(layering.layers, isEmpty);
  for (auto [number, layer] : llvm::enumerate(layering.layers)) {
    for (const unsigned index : layer) {
      layering.layerOf[index] = static_cast<unsigned>(number);
    }
  }
}

/// Brings the rotations of the fixed point @p layering into layer order,
/// keeping their order within a layer.
///
/// The result has the form of an inlined layering, without the naive partition
/// and the rotations on each wire. The IR does not change.
static void sortByLayer(RotationLayering& layering) {
  SmallVector<PPROp> rotations;
  SmallVector<PauliString> products;
  SmallVector<unsigned> layerOf;
  rotations.reserve(layering.rotations.size());
  products.reserve(layering.rotations.size());
  layerOf.reserve(layering.rotations.size());
  for (auto [number, layer] : llvm::enumerate(layering.layers)) {
    for (unsigned& index : layer) {
      rotations.push_back(layering.rotations[index]);
      // Copy the product. A product on many wires owns heap memory, which a
      // move would leave at its old address. The search for MCR windows reads
      // the products in layer order and would then read memory in random order,
      // which takes much longer for wide programs.
      products.push_back(layering.products[index]);
      layerOf.push_back(static_cast<unsigned>(number));
      index = static_cast<unsigned>(rotations.size() - 1);
    }
  }
  layering.rotations = std::move(rotations);
  layering.products = std::move(products);
  layering.layerOf = std::move(layerOf);
  layering.rotationsOnWire.clear();
  layering.naiveLayerOf.clear();
  layering.numNaiveLayers = 0;
}

bool mlir::pbc::regroupLayers(RotationLayering& layering,
                              RewriterBase& rewriter) {
  RotationLayering fixedPoint;
  fixedPoint.rotations = layering.rotations;
  fixedPoint.products = std::move(layering.products);
  fixedPoint.numWires = layering.numWires;
  computeFixedPointLayers(fixedPoint);
  // The layers are runs of consecutive indices, so they are equal if each
  // rotation has the same layer and no layer is empty.
  if (fixedPoint.layerOf == layering.layerOf &&
      fixedPoint.layers.size() == layering.layers.size()) {
    layering.products = std::move(fixedPoint.products);
    return false;
  }
  inlineLayers(layering, rewriter);
  sortByLayer(fixedPoint);
  permuteRotations(layering.rotations, fixedPoint.rotations, rewriter);
  layering = std::move(fixedPoint);
  return true;
}

FailureOr<RotationLayering>
mlir::pbc::reorderIntoFixedPointLayers(func::FuncOp func,
                                       RewriterBase& rewriter) {
  if (failed(verifyNormalForm(func)) || failed(checkReorderable(func))) {
    return failure();
  }
  auto layering = computeRotationLayering(func);
  if (failed(layering)) {
    return failure();
  }
  sortByLayer(*layering);
  if (failed(reorderRotations(func, layering->rotations, rewriter))) {
    return failure();
  }
  return layering;
}

/// Reads the products of the rotations of @p layering from the flat function
/// @p func.
static LogicalResult readProducts(func::FuncOp func,
                                  RotationLayering& layering) {
  WireNumbering wires;
  for (Operation& op : func.getBody().front()) {
    if (failed(wires.visit(&op))) {
      return failure();
    }
  }
  layering.numWires = wires.getNumWires();
  layering.products = llvm::map_to_vector(layering.rotations, [&](PPROp op) {
    const auto* wire = wires.getOperandWires(op).begin();
    return getPauliProduct(
        op, [&](Value) { return *wire++; }, layering.numWires);
  });
  return success();
}

LogicalResult
mlir::pbc::absorbPendingCliffords(func::FuncOp func, RotationLayering& layering,
                                  ArrayRef<PendingClifford> cliffords,
                                  RewriterBase& rewriter) {
  assert(layering.layerOps.empty() && "the layering is inlined");
  const SmallVector<PPROp> seeds = llvm::map_to_vector(
      cliffords, [](const PendingClifford& item) { return item.rotation; });
  if (failed(absorbCliffordRotations(seeds, rewriter))) {
    return failure();
  }
  // Absorption replaces a rotation that gains a qubit, but keeps the number and
  // the order of the rotations.
  layering.rotations = llvm::to_vector(func.getBody().front().getOps<PPROp>());
  assert(layering.rotations.size() == layering.layerOf.size() &&
         "the layering lists every rotation of the function");
  return cliffords.empty() ? success() : readProducts(func, layering);
}
