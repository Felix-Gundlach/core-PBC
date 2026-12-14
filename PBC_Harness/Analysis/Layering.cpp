/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Analysis/Layering.h"

#include "Analysis/PauliString.h"
#include "Analysis/Wires.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::pbc;

/// Returns the Pauli product of @p rotation over the wires of @p wires.
static PauliString productOf(PPROp rotation, WireNumbering& wires) {
  PauliString product;
  for (auto [qubit, pauli] : llvm::zip_equal(
           rotation.getQubitsIn(),
           rotation.getPaulis().getAsValueRange<PauliAttr, Pauli>())) {
    product.multiply(wires.getWire(qubit), pauli);
  }
  return product;
}

/// Collects the rotations of @p func in program order with their products.
///
/// For the explicit layering, also fills `layerOf`, `layers`, and `layerOps`.
static LogicalResult collectRotations(func::FuncOp func, LayeringKind kind,
                                      RotationLayering& layering) {
  if (!func.getBody().hasOneBlock()) {
    return func.emitOpError(
        "must have one block for the layer analysis of its rotations");
  }
  const auto nested = func.walk([&](PPROp rotation) {
    Operation* parent = rotation->getParentOp();
    if (parent == func.getOperation() ||
        (isa<LayerOp>(parent) &&
         parent->getParentOp() == func.getOperation())) {
      return WalkResult::advance();
    }
    rotation.emitOpError(
        "is not supported by the layer analysis, which supports rotations "
        "only directly in a function body or in a pbc.layer there");
    return WalkResult::interrupt();
  });
  if (nested.wasInterrupted()) {
    return failure();
  }

  // The products read the wires of the operands, so each rotation is added
  // before its results are numbered.
  WireNumbering wires;
  auto add = [&](PPROp rotation) {
    layering.rotations.push_back(rotation);
    layering.products.push_back(productOf(rotation, wires));
    return wires.visit(rotation);
  };
  const bool explicitLayers = kind == LayeringKind::Explicit;
  for (Operation& op : func.getBody().front()) {
    if (auto rotation = dyn_cast<PPROp>(op)) {
      if (explicitLayers) {
        return rotation.emitOpError(
            "is not a member of a pbc.layer, but the explicit layering "
            "requires every rotation in a pbc.layer");
      }
      if (failed(add(rotation))) {
        return failure();
      }
      continue;
    }
    if (failed(wires.visit(&op))) {
      return failure();
    }
    auto layer = dyn_cast<LayerOp>(op);
    if (!layer) {
      continue;
    }
    if (explicitLayers) {
      layering.layerOps.push_back(layer);
      layering.layers.emplace_back();
    }
    for (PPROp member : layer.getMembers()) {
      if (explicitLayers) {
        const auto index = static_cast<unsigned>(layering.rotations.size());
        layering.layerOf.push_back(
            static_cast<unsigned>(layering.layerOps.size() - 1));
        layering.layers.back().push_back(index);
      }
      if (failed(add(member))) {
        return failure();
      }
    }
  }
  layering.numWires = wires.getNumWires();
  for (PauliString& product : layering.products) {
    product.resize(layering.numWires);
  }
  return success();
}

FailureOr<RotationLayering>
mlir::pbc::computeRotationLayering(func::FuncOp func, LayeringKind kind) {
  RotationLayering layering;
  if (func.isDeclaration()) {
    return layering;
  }
  if (failed(collectRotations(func, kind, layering))) {
    return failure();
  }

  // The explicit layering is complete; the scan computes the other fields.
  const bool fixedPoint = kind == LayeringKind::FixedPoint;
  const auto numRotations = static_cast<unsigned>(layering.rotations.size());
  layering.rotationsOnWire.resize(layering.numWires);
  if (fixedPoint) {
    layering.layerOf.resize(numRotations);
  }
  layering.naiveLayerOf.resize(numRotations);
  // The last rotation j whose candidates included rotation i.
  SmallVector<unsigned> visitedBy(numRotations,
                                  std::numeric_limits<unsigned>::max());
  unsigned naiveLayer = 0;
  for (unsigned j = 0; j < numRotations; ++j) {
    const PauliString& product = layering.products[j];
    const SmallVector<unsigned> support = product.getSupport();
    // The largest layer of an earlier anticommuting rotation, and whether a
    // rotation of the current naive layer anticommutes with rotation j.
    std::optional<unsigned> largestLayer;
    bool leavesNaiveLayer = false;
    // Rotations on disjoint wires commute. The candidates are the earlier
    // rotations with a letter other than I on a wire of rotation j.
    for (const unsigned wire : support) {
      for (const unsigned i : layering.rotationsOnWire[wire]) {
        if (visitedBy[i] == j) {
          continue;
        }
        visitedBy[i] = j;
        // The largest layer only grows, so a candidate that cannot raise it
        // now never can.
        const bool mayRaise =
            fixedPoint &&
            (!largestLayer || layering.layerOf[i] > *largestLayer);
        const bool mayLeave =
            !leavesNaiveLayer && layering.naiveLayerOf[i] == naiveLayer;
        if ((mayRaise || mayLeave) &&
            product.anticommutes(layering.products[i])) {
          if (mayRaise) {
            largestLayer = layering.layerOf[i];
          }
          leavesNaiveLayer |= mayLeave;
        }
      }
    }
    if (leavesNaiveLayer) {
      ++naiveLayer;
    }
    layering.naiveLayerOf[j] = naiveLayer;
    for (const unsigned wire : support) {
      layering.rotationsOnWire[wire].push_back(j);
    }
    if (!fixedPoint) {
      continue;
    }
    layering.layerOf[j] = largestLayer ? *largestLayer + 1 : 0;
    if (layering.layerOf[j] >= layering.layers.size()) {
      layering.layers.resize(layering.layerOf[j] + 1);
    }
    layering.layers[layering.layerOf[j]].push_back(j);
  }
  layering.numNaiveLayers = numRotations == 0 ? 0 : naiveLayer + 1;
  return layering;
}

SmallVector<SmallVector<unsigned>>
mlir::pbc::findMergeGroups(const RotationLayering& layering) {
  using Axis = std::pair<llvm::BitVector, llvm::BitVector>;
  SmallVector<SmallVector<unsigned>> groups;
  for (const auto& layer : layering.layers) {
    // The groups of this layer in order of their first rotation, with the
    // index of each group by axis.
    SmallVector<SmallVector<unsigned>> layerGroups;
    DenseMap<Axis, size_t> groupOf;
    for (const unsigned rotation : layer) {
      const PauliString& product = layering.products[rotation];
      auto [it, inserted] = groupOf.try_emplace(
          Axis{product.getX(), product.getZ()}, layerGroups.size());
      if (inserted) {
        layerGroups.emplace_back();
      }
      layerGroups[it->second].push_back(rotation);
    }
    for (auto& group : layerGroups) {
      if (group.size() >= 2) {
        groups.push_back(std::move(group));
      }
    }
  }
  return groups;
}

size_t LayerSummary::getNumRotations() const {
  size_t total = 0;
  for (const auto& [exponent, count] : rotationsPerExponent) {
    total += count;
  }
  return total;
}

void LayerSummary::print(raw_ostream& os) const {
  os << "rotations: " << getNumRotations();
  for (const auto& [exponent, count] : rotationsPerExponent) {
    os << ", " << count << " with pi_" << (uint64_t{1} << exponent);
  }
  os << "\nnaive layers: " << numNaiveLayers << "\nlayers: " << numLayers;
  if (!rotationsPerLayer.empty()) {
    os << ", with";
    for (const size_t count : rotationsPerLayer) {
      os << ' ' << count;
    }
    os << " rotations";
  }
  os << "\npbc.layer operations: " << numLayerOps << '\n';
}

FailureOr<LayerSummary> mlir::pbc::summarizeLayers(func::FuncOp func) {
  const auto layering = computeRotationLayering(func);
  if (failed(layering)) {
    return failure();
  }
  LayerSummary summary;
  for (PPROp rotation : layering->rotations) {
    ++summary.rotationsPerExponent[rotation.getAngleExponent()];
  }
  summary.numNaiveLayers = layering->numNaiveLayers;
  summary.numLayers = layering->layers.size();
  for (const auto& layer : layering->layers) {
    summary.rotationsPerLayer.push_back(layer.size());
  }
  if (!func.isDeclaration()) {
    summary.numLayerOps =
        llvm::range_size(func.getBody().front().getOps<LayerOp>());
  }
  return summary;
}

LogicalResult mlir::pbc::verifyLayers(Operation* root) {
  const auto result = root->walk([](LayerOp layer) {
    const DenseMap<Value, size_t> indices = layer.getQubitIndices();
    SmallVector<PPROp> members = llvm::to_vector(layer.getMembers());
    SmallVector<PauliString> products;
    for (PPROp member : members) {
      if (member.isClifford()) {
        member.emitOpError(
            "is a Pauli or Clifford rotation in a pbc.layer; the members of a "
            "layer must have an angle exponent of at least 3");
        return WalkResult::interrupt();
      }
      PauliString product;
      for (auto [qubit, pauli] : llvm::zip_equal(
               member.getQubitsIn(),
               member.getPaulis().getAsValueRange<PauliAttr, Pauli>())) {
        product.multiply(indices.at(qubit), pauli);
      }
      products.push_back(std::move(product));
    }
    for (size_t j = 0; j < members.size(); ++j) {
      for (size_t i = 0; i < j; ++i) {
        if (products[i].anticommutes(products[j])) {
          auto diagnostic = members[j].emitOpError(
              "does not commute with an earlier member of its pbc.layer; the "
              "members of a layer must commute in pairs");
          diagnostic.attachNote(members[i].getLoc()) << "earlier member here";
          return WalkResult::interrupt();
        }
      }
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}
