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

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::pbc;

Operation* mlir::pbc::getFunctionLevelOp(Operation* op) {
  Operation* parent = op->getParentOp();
  if (isa_and_present<LayerOp>(parent)) {
    op = parent;
    parent = parent->getParentOp();
  }
  return isa_and_present<func::FuncOp>(parent) ? op : nullptr;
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
  // Only an operation with a region can contain an unsupported rotation. The
  // rotations in a pbc.layer of the body are supported, and its verifier allows
  // no other operation there.
  for (Operation& op : func.getBody().front()) {
    if (op.getNumRegions() == 0 || isa<LayerOp>(op)) {
      continue;
    }
    const auto nested = op.walk([](PPROp rotation) {
      rotation.emitOpError(
          "is not supported by the layer analysis, which supports rotations "
          "only directly in a function body or in a pbc.layer there");
      return WalkResult::interrupt();
    });
    if (nested.wasInterrupted()) {
      return failure();
    }
  }

  WireNumbering wires;
  auto add = [&](PPROp rotation) {
    layering.rotations.push_back(rotation);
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
  // The number of wires is known only now, so the products are built last and
  // with their final size.
  layering.products.reserve(layering.rotations.size());
  for (PPROp rotation : layering.rotations) {
    const auto* wire = wires.getOperandWires(rotation).begin();
    layering.products.push_back(getPauliProduct(
        rotation, [&](Value) { return *wire++; }, layering.numWires));
  }
  return success();
}

namespace {

/// The layers of a rotation, given those of all earlier rotations.
struct LayerPlacement {
  /// The fixed-point layer.
  unsigned layer = 0;
  /// Whether the rotation anticommutes with a member of the current naive
  /// layer and therefore starts a new one.
  bool startsNaiveLayer = false;
};

} // namespace

/// Places rotation @p j by a search from the last layer down.
///
/// The current naive layer consists of the rotations from @p naiveBegin to
/// `j - 1`. The search tests it first, from its end. An anticommuting rotation
/// there gives a lower bound for the layer. The search then tests the later
/// layers from the last one down, and the first anticommuting member decides
/// the layer. It tests each earlier rotation at most once.
///
/// \returns The placement, or `std::nullopt` if it needs more than
///          @p maxComparisons commutation tests.
static std::optional<LayerPlacement>
searchLayers(const RotationLayering& layering, unsigned j, unsigned naiveBegin,
             size_t maxComparisons) {
  const PauliString& product = layering.products[j];
  LayerPlacement placement;
  size_t numComparisons = 0;
  // The rotations from commutingBegin to j - 1 commute with rotation j.
  unsigned commutingBegin = j;
  while (commutingBegin > naiveBegin) {
    if (++numComparisons > maxComparisons) {
      return std::nullopt;
    }
    if (product.anticommutes(layering.products[commutingBegin - 1])) {
      placement.startsNaiveLayer = true;
      placement.layer = layering.layerOf[commutingBegin - 1] + 1;
      break;
    }
    --commutingBegin;
  }
  // Only a member of layer placement.layer or a later layer can raise the
  // result.
  for (auto layer = static_cast<unsigned>(layering.layers.size());
       layer > placement.layer; --layer) {
    for (const unsigned i : layering.layers[layer - 1]) {
      // The members are in ascending order, so the rest commutes too.
      if (i >= commutingBegin) {
        break;
      }
      if (++numComparisons > maxComparisons) {
        return std::nullopt;
      }
      if (product.anticommutes(layering.products[i])) {
        placement.layer = layer;
        return placement;
      }
    }
  }
  return placement;
}

/// Places rotation @p j by a scan of the earlier rotations on its wires.
///
/// @p support holds the wires of the rotation. The current naive layer consists
/// of the rotations from @p naiveBegin to `j - 1`. `visitedBy[i]` is the last
/// rotation whose scan visited rotation `i`; the function updates it.
static LayerPlacement scanWires(const RotationLayering& layering, unsigned j,
                                unsigned naiveBegin, ArrayRef<unsigned> support,
                                MutableArrayRef<unsigned> visitedBy) {
  const PauliString& product = layering.products[j];
  LayerPlacement placement;
  // Rotations on disjoint wires commute.
  for (const unsigned wire : support) {
    for (const unsigned i : layering.rotationsOnWire[wire]) {
      if (visitedBy[i] == j) {
        continue;
      }
      visitedBy[i] = j;
      // The layer only grows, so a rotation that cannot raise it now never can.
      const bool mayRaise = layering.layerOf[i] >= placement.layer;
      const bool mayStart = !placement.startsNaiveLayer && i >= naiveBegin;
      if ((mayRaise || mayStart) &&
          product.anticommutes(layering.products[i])) {
        placement.layer = std::max(placement.layer, layering.layerOf[i] + 1);
        placement.startsNaiveLayer |= mayStart;
      }
    }
  }
  return placement;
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

  // The explicit layering is complete.
  if (kind == LayeringKind::FixedPoint) {
    computeFixedPointLayers(layering);
  }
  return layering;
}

void mlir::pbc::computeFixedPointLayers(RotationLayering& layering) {
  // Work on a local object, which moves copy no product into or out of. With
  // accesses through the reference, the loop executes about 5 % more
  // instructions, probably because the compiler reads the fields again in the
  // inner loops.
  RotationLayering fixedPoint;
  fixedPoint.rotations = std::move(layering.rotations);
  fixedPoint.products = std::move(layering.products);
  fixedPoint.numWires = layering.numWires;

  const auto numRotations = static_cast<unsigned>(fixedPoint.rotations.size());
  fixedPoint.rotationsOnWire.resize(fixedPoint.numWires);
  fixedPoint.layerOf.resize(numRotations);
  fixedPoint.naiveLayerOf.resize(numRotations);
  // The last rotation j whose scan of the wires visited rotation i.
  SmallVector<unsigned> visitedBy(numRotations,
                                  std::numeric_limits<unsigned>::max());
  // The number of the current naive layer and its first rotation.
  unsigned naiveLayer = 0;
  unsigned naiveBegin = 0;
  for (unsigned j = 0; j < numRotations; ++j) {
    const SmallVector<unsigned> support = fixedPoint.products[j].getSupport();
    size_t numEntries = 0;
    size_t mostOnOneWire = 0;
    for (const unsigned wire : support) {
      const size_t numOnWire = fixedPoint.rotationsOnWire[wire].size();
      numEntries += numOnWire;
      mostOnOneWire = std::max(mostOnOneWire, numOnWire);
    }
    // The search needs few tests if many products anticommute, but it also
    // tests rotations on other wires, which the scan skips. If the wires of
    // rotation j have fewer entries than there are earlier rotations, limit the
    // search to the number of rotations that the scan visits at least.
    // Otherwise, the limit j lets every search finish.
    const size_t maxComparisons = numEntries >= j ? j : mostOnOneWire;
    std::optional<LayerPlacement> placement =
        searchLayers(fixedPoint, j, naiveBegin, maxComparisons);
    if (!placement) {
      placement = scanWires(fixedPoint, j, naiveBegin, support, visitedBy);
    }
    if (placement->startsNaiveLayer) {
      ++naiveLayer;
      naiveBegin = j;
    }
    fixedPoint.naiveLayerOf[j] = naiveLayer;
    fixedPoint.layerOf[j] = placement->layer;
    if (placement->layer == fixedPoint.layers.size()) {
      fixedPoint.layers.emplace_back();
    }
    fixedPoint.layers[placement->layer].push_back(j);
    for (const unsigned wire : support) {
      fixedPoint.rotationsOnWire[wire].push_back(j);
    }
  }
  fixedPoint.numNaiveLayers = numRotations == 0 ? 0 : naiveLayer + 1;
  layering = std::move(fixedPoint);
}

/// Returns true if two rotations of @p layer have the same axis.
static bool hasEqualProducts(const RotationLayering& layering,
                             ArrayRef<unsigned> layer) {
  for (size_t j = 1; j < layer.size(); ++j) {
    for (size_t i = 0; i < j; ++i) {
      if (layering.products[layer[i]] == layering.products[layer[j]]) {
        return true;
      }
    }
  }
  return false;
}

SmallVector<SmallVector<unsigned>>
mlir::pbc::findMergeGroups(const RotationLayering& layering) {
  // Up to this size, a comparison of all pairs takes less time than hashing
  // the products.
  constexpr size_t maxComparedMembers = 8;
  SmallVector<SmallVector<unsigned>> groups;
  for (const auto& layer : layering.layers) {
    // Most layers are small and have no two rotations with one axis.
    if (layer.size() <= maxComparedMembers &&
        !hasEqualProducts(layering, layer)) {
      continue;
    }
    // The groups of this layer in order of their first rotation, with the
    // index of each group by axis.
    SmallVector<SmallVector<unsigned>> layerGroups;
    DenseMap<PauliString, size_t> groupOf;
    for (const unsigned rotation : layer) {
      auto [it, inserted] =
          groupOf.try_emplace(layering.products[rotation], layerGroups.size());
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
      products.push_back(getPauliProduct(member, [&](Value qubit) {
        return static_cast<unsigned>(indices.at(qubit));
      }));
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
