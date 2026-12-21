/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Transforms/RotationMotion.h"

#include "mqt/Dialect/MQT/Utils/Modifiers.h"

#include "Analysis/Layering.h"
#include "Analysis/NormalForm.h"
#include "IR/PBCOps.h"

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
#include "mlir/Interfaces/SideEffectInterfaces.h"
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
#include <limits>

using namespace mlir;
using namespace mlir::pbc;

//===----------------------------------------------------------------------===//
// Placement
//===----------------------------------------------------------------------===//

namespace {

/// The new places of the operations from the first to the last rotation.
struct Placement {
  /// The rotations directly in the body, in block order.
  SmallVector<PPROp> rotations;
  /// The other operations that go before the rotations, in block order.
  SmallVector<Operation*> before;
  /// The other operations that go after the rotations, in block order.
  SmallVector<Operation*> after;
};

} // namespace

/// Returns true if @p op, or an operation nested in it, uses a value of an
/// operation in @p block for which @p pred is true.
static bool usesValueOf(Operation* op, Block& block,
                        function_ref<bool(Operation*)> pred) {
  const auto result = op->walk([&](Operation* nested) {
    for (Value operand : nested->getOperands()) {
      Operation* producer = operand.getDefiningOp();
      if (producer == nullptr) {
        continue;
      }
      Operation* ancestor = block.findAncestorOpInBlock(*producer);
      if (ancestor != nullptr && ancestor != op && pred(ancestor)) {
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return result.wasInterrupted();
}

/// Computes the placement of `checkReorderable` and checks its condition.
///
/// With @p layersAsRotations, a `pbc.layer` counts as one rotation on its
/// qubits, and `Placement::rotations` lists only the rotations directly in the
/// body. The check then rejects every function whose inlined form it rejects.
/// Otherwise a layer fails the check.
static FailureOr<Placement> computePlacement(func::FuncOp func,
                                             bool layersAsRotations = false) {
  if (!func.getBody().hasOneBlock()) {
    return func.emitOpError("must have one block to reorder its rotations");
  }
  Block& body = func.getBody().front();
  Placement placement;
  // The first and the last rotation or layer.
  Operation* first = nullptr;
  Operation* last = nullptr;
  for (Operation& op : body) {
    if (auto layer = dyn_cast<LayerOp>(op)) {
      if (!layersAsRotations) {
        return layer.emitOpError(
            "prevents reordering the rotations of its function; inline the "
            "layers first");
      }
    } else if (auto rotation = dyn_cast<PPROp>(op)) {
      placement.rotations.push_back(rotation);
    } else {
      continue;
    }
    first = first == nullptr ? &op : first;
    last = &op;
  }
  if (first == nullptr) {
    return placement;
  }

  SmallPtrSet<Operation*, 16> after;
  bool effectsGoAfter = false;
  auto goesAfter = [&](Operation* op) {
    return isa<PPROp, LayerOp>(op) || after.contains(op);
  };
  for (Operation* op = first; op != last->getNextNode();
       op = op->getNextNode()) {
    if (isa<PPROp, LayerOp>(op)) {
      for (Value operand : op->getOperands()) {
        Operation* producer = operand.getDefiningOp();
        if (producer != nullptr && after.contains(producer)) {
          auto diagnostic = op->emitOpError(
              "cannot be reordered with the other rotations of its function: "
              "it uses a result of an operation that must stay after them");
          diagnostic.attachNote(producer->getLoc())
              << "this operation depends on a rotation, or has memory "
                 "effects and follows such an operation";
          return diagnostic;
        }
      }
      continue;
    }
    const bool hasEffects = !isMemoryEffectFree(op);
    if (usesValueOf(op, body, goesAfter) || (hasEffects && effectsGoAfter)) {
      after.insert(op);
      placement.after.push_back(op);
      effectsGoAfter |= hasEffects;
    } else {
      placement.before.push_back(op);
    }
  }
  return placement;
}

LogicalResult mlir::pbc::checkReorderable(func::FuncOp func) {
  return failure(failed(computePlacement(func)));
}

//===----------------------------------------------------------------------===//
// Rewiring
//===----------------------------------------------------------------------===//

/// Rewires @p rotations so that they execute in @p order.
///
/// @p rotations lists the rotations in an order that their dataflow allows,
/// such as block order, and @p order is a permutation of them. The rotations
/// on one qubit form a chain: an operand is either a result of a rotation in
/// the list or a value that enters the chain. Each result has one use.
static void rewireRotations(ArrayRef<PPROp> rotations, ArrayRef<PPROp> order,
                            RewriterBase& rewriter) {
  DenseMap<Operation*, size_t> indexOf;
  for (size_t i = 0; i < rotations.size(); ++i) {
    indexOf[rotations[i]] = i;
  }
  // The chain of each operand, the value that enters each chain, and the
  // rotation and operand position that end each chain.
  SmallVector<SmallVector<size_t>> chainOf(rotations.size());
  SmallVector<Value> entries;
  SmallVector<std::pair<size_t, size_t>> ends;
  for (size_t i = 0; i < rotations.size(); ++i) {
    PPROp rotation = rotations[i];
    for (auto [position, operand] : llvm::enumerate(rotation.getQubitsIn())) {
      size_t chain = 0;
      auto result = dyn_cast<OpResult>(operand);
      const auto producer =
          result ? indexOf.find(result.getOwner()) : indexOf.end();
      if (producer != indexOf.end()) {
        chain = chainOf[producer->second][result.getResultNumber()];
      } else {
        chain = entries.size();
        entries.push_back(operand);
        ends.emplace_back();
      }
      chainOf[i].push_back(chain);
      ends[chain] = {i, position};
    }
  }
  // The use that ends each chain is outside the rotations.
  SmallVector<OpOperand*> exits = llvm::map_to_vector(ends, [&](auto end) {
    PPROp rotation = rotations[end.first];
    Value last = rotation.getQubitsOut()[end.second];
    assert(last.hasOneUse() && "rotation results are linear");
    return &*last.use_begin();
  });

  SmallVector<Value> current = entries;
  for (PPROp rotation : order) {
    const auto& chains = chainOf[indexOf.at(rotation)];
    SmallVector<Value> operands = llvm::map_to_vector(
        chains, [&](size_t chain) { return current[chain]; });
    rewriter.modifyOpInPlace(rotation,
                             [&] { rotation->setOperands(operands); });
    for (auto [chain, result] :
         llvm::zip_equal(chains, rotation.getQubitsOut())) {
      current[chain] = result;
    }
  }
  for (auto [exit, value] : llvm::zip_equal(exits, current)) {
    rewriter.modifyOpInPlace(exit->getOwner(), [&] { exit->set(value); });
  }
}

/// Moves @p ops, in their order, directly before @p anchor.
template <typename Range>
static void moveBefore(const Range& ops, Operation* anchor,
                       RewriterBase& rewriter) {
  for (auto op : ops) {
    rewriter.moveOpBefore(op, anchor);
  }
}

LogicalResult mlir::pbc::reorderRotations(func::FuncOp func,
                                          ArrayRef<PPROp> order,
                                          RewriterBase& rewriter) {
  auto placement = computePlacement(func);
  if (failed(placement)) {
    return failure();
  }
  auto layering = computeRotationLayering(func);
  if (failed(layering)) {
    return failure();
  }
  // Without layers, the analysis lists the rotations of the placement.
  const size_t numRotations = layering->rotations.size();
  DenseMap<Operation*, unsigned> indexOf;
  for (auto [i, rotation] : llvm::enumerate(layering->rotations)) {
    indexOf[rotation] = i;
  }
  static constexpr unsigned UNPLACED = std::numeric_limits<unsigned>::max();
  SmallVector<unsigned> newPosition(numRotations, UNPLACED);
  bool isPermutation = order.size() == numRotations;
  for (auto [position, rotation] : llvm::enumerate(order)) {
    const auto it = indexOf.find(rotation);
    if (!isPermutation || it == indexOf.end() ||
        newPosition[it->second] != UNPLACED) {
      isPermutation = false;
      break;
    }
    newPosition[it->second] = position;
  }
  if (!isPermutation) {
    return func.emitOpError("cannot reorder its rotations: the order must "
                            "list each rotation directly in the body once");
  }

  // Only candidates that the order moves after rotation j need the
  // commutation test.
  SmallVector<unsigned> visitedBy(numRotations, UNPLACED);
  for (unsigned j = 0; j < numRotations; ++j) {
    for (const unsigned wire : layering->products[j].getSupport()) {
      for (const unsigned i : layering->rotationsOnWire[wire]) {
        if (i >= j) {
          break;
        }
        if (visitedBy[i] == j) {
          continue;
        }
        visitedBy[i] = j;
        if (newPosition[i] > newPosition[j] &&
            layering->products[i].anticommutes(layering->products[j])) {
          auto diagnostic = layering->rotations[j].emitOpError(
              "cannot move before an earlier rotation that anticommutes with "
              "it");
          diagnostic.attachNote(layering->rotations[i].getLoc())
              << "earlier rotation here";
          return diagnostic;
        }
      }
    }
  }

  if (placement->rotations.empty()) {
    return success();
  }
  Operation* anchor = placement->rotations.back()->getNextNode();
  rewireRotations(placement->rotations, order, rewriter);
  moveBefore(placement->before, anchor, rewriter);
  moveBefore(order, anchor, rewriter);
  moveBefore(placement->after, anchor, rewriter);
  return success();
}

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
  Operation* anchor = members.back()->getNextNode();
  rewireRotations(members, order, rewriter);
  moveBefore(order, anchor, rewriter);

  for (const auto& part : parts) {
    if (part.empty()) {
      continue;
    }
    // Each part is contiguous and contains only members of a layer.
    layers.push_back(createLayer(part, rewriter));
  }
  return layers;
}

LayerOp mlir::pbc::rebuildLayer(LayerOp layer, ValueRange operands,
                                const BitVector& removed,
                                RewriterBase& rewriter) {
  Block* body = layer.getBody();
  Operation* yield = body->getTerminator();
  rewriter.modifyOpInPlace(yield, [&] { yield->eraseOperands(removed); });
  body->eraseArguments(removed);
  for (Value operand : operands.drop_front(body->getNumArguments())) {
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
  for (LayerOp layer :
       llvm::to_vector(func.getBody().front().getOps<LayerOp>())) {
    if (layer.getNumMembers() == 0) {
      inlineLayer(layer, rewriter);
      continue;
    }
    // A wire on which no member acts passes its block argument directly to
    // pbc.yield.
    Block* body = layer.getBody();
    BitVector idle(layer.getNumQubits());
    SmallVector<Value> operands;
    for (auto [i, argument] : llvm::enumerate(body->getArguments())) {
      if (isa<YieldOp>(*argument.user_begin())) {
        idle.set(i);
      } else {
        operands.push_back(layer.getQubitsIn()[i]);
      }
    }
    if (idle.any()) {
      rebuildLayer(layer, operands, idle, rewriter);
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
  if (func.isDeclaration()) {
    return true;
  }
  size_t numLayers = 0;
  size_t rotation = 0;
  Operation* previous = nullptr;
  for (Operation& op : func.getBody().front()) {
    if (isa<PPROp>(op)) {
      return false;
    }
    auto layer = dyn_cast<LayerOp>(op);
    if (!layer) {
      continue;
    }
    if ((previous != nullptr && previous->getNextNode() != &op) ||
        layer.getNumMembers() == 0) {
      return false;
    }
    // The layering lists the members in body order at the position of their
    // layer.
    for (size_t i = 0; i < layer.getNumMembers(); ++i) {
      if (layering.layerOf[rotation++] != numLayers) {
        return false;
      }
    }
    previous = &op;
    ++numLayers;
  }
  return numLayers == layering.layers.size();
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
  if (failed(computePlacement(func, /*layersAsRotations=*/true))) {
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
