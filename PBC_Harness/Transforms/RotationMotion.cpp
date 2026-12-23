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

LogicalResult mlir::pbc::checkReorderable(func::FuncOp func,
                                          bool layersAsRotations) {
  return failure(failed(computePlacement(func, layersAsRotations)));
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

  // Of two rotations that anticommute, the earlier one has the smaller layer.
  // An order in which the layers never decrease therefore keeps every such pair
  // in order.
  const bool followsLayers = llvm::is_sorted(order, [&](PPROp a, PPROp b) {
    return layering->layerOf[indexOf.at(a)] < layering->layerOf[indexOf.at(b)];
  });
  if (!followsLayers) {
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

void mlir::pbc::permuteRotations(ArrayRef<PPROp> rotations,
                                 ArrayRef<PPROp> order,
                                 RewriterBase& rewriter) {
  if (rotations.empty()) {
    return;
  }
  Operation* anchor = rotations.back()->getNextNode();
  rewireRotations(rotations, order, rewriter);
  moveBefore(order, anchor, rewriter);
}
