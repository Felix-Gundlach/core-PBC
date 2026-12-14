/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Transforms/MCRMerge.h"

#include "mqt/Dialect/QCO/IR/QCODialect.h" // IWYU pragma: keep

#include "Analysis/Layering.h"
#include "Analysis/NormalForm.h"
#include "Analysis/PauliString.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "Transforms/CliffordAbsorption.h"
#include "Transforms/MultiProductCommutation.h"
#include "Transforms/Passes.h"
#include "Transforms/ReduceLayers.h"
#include "Transforms/RotationMotion.h"

#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace mlir::pbc {

#define GEN_PASS_DEF_MERGEWITHMCR
#include "Transforms/Passes.h.inc"

//===----------------------------------------------------------------------===//
// Matching
//===----------------------------------------------------------------------===//

/// The angle exponent of a π/8 rotation.
static constexpr uint64_t MCR_PI_8_EXPONENT = 3;

/// Marks a scan item that is a rotation of the result of a rewrite.
static constexpr unsigned NO_MCR_ROTATION =
    std::numeric_limits<unsigned>::max();

/// Returns the angle exponent of rotation @p index of @p layering.
static uint64_t getMCRExponent(const RotationLayering& layering,
                               unsigned index) {
  PPROp rotation = layering.rotations[index];
  return rotation.getAngleExponent();
}

namespace {

/// One rotation of the order of a step, with the window replaced by the
/// result of the rewrite.
struct MCRScanItem {
  /// The Pauli product of the rotation.
  const PauliString* product;
  /// The angle exponent of the rotation.
  uint64_t exponent;
  /// The index into `RotationLayering::rotations`, or `NO_MCR_ROTATION` for a
  /// rotation of the result.
  unsigned rotation;
};

/// The order of all rotations that a step executes before the rewrite.
struct MCRStepOrder {
  /// Indices into `RotationLayering::rotations`.
  SmallVector<unsigned> rotations;
  /// The position of the first window rotation in `rotations`. The four
  /// window rotations follow there in parameter order.
  size_t windowStart = 0;
};

} // namespace

/// Returns the window positions of the π/8 rotations of the result of
/// @p rewrite, in the order of `MultiProductRewrite::rotations`.
///
/// In both rewrites, the split rotation is at window position 0, and the
/// Clifford rotation of a split comes first.
static std::array<unsigned, 4> getMCRResultOrder(MCRRewrite rewrite) {
  // StandardMCR: A, B, C, D become C, D, A, B.
  if (rewrite == MCRRewrite::Standard) {
    return {2, 3, 0, 1};
  }
  // EndpointMCR: C, A, B, D become D, A, B, C.
  return {3, 1, 2, 0};
}

/// Returns true if @p window has four distinct π/8 rotations in the layers
/// that @p rewrite requires.
static bool hasMCRWindowLayers(const RotationLayering& layering,
                               MCRRewrite rewrite,
                               std::array<unsigned, 4> window) {
  for (auto [position, index] : llvm::enumerate(window)) {
    if (index >= layering.rotations.size() ||
        getMCRExponent(layering, index) != MCR_PI_8_EXPONENT ||
        llvm::is_contained(ArrayRef(window).take_front(position), index)) {
      return false;
    }
  }
  auto layerAt = [&](unsigned position) {
    return layering.layerOf[window[position]];
  };
  if (rewrite == MCRRewrite::Standard) {
    // A and B in layer ℓ, C and D in layer ℓ+1.
    return layerAt(0) == layerAt(1) && layerAt(2) == layerAt(3) &&
           layerAt(2) == layerAt(0) + 1;
  }
  // C in layer ℓ−1, exactly A and B in layer ℓ, D in layer ℓ+1.
  return layerAt(1) == layerAt(2) && layerAt(0) + 1 == layerAt(1) &&
         layerAt(3) == layerAt(1) + 1 &&
         layering.layers[layerAt(1)].size() == 2;
}

/// Tests the relation for @p window and selects the case of @p rewrite.
///
/// \returns True if the rewrite splits a rotation, false if it exchanges the
///          rotations directly, or `std::nullopt` if the relation does not
///          hold.
static std::optional<bool> getMCRSplit(const RotationLayering& layering,
                                       MCRRewrite rewrite,
                                       std::array<unsigned, 4> window) {
  // The window in the order A, B, C, D.
  const std::array<unsigned, 4> roles =
      rewrite == MCRRewrite::Standard
          ? window
          : std::array<unsigned, 4>{window[1], window[2], window[0], window[3]};
  const std::optional<Sign> sign = getMultiProductSign(
      layering.products[roles[0]], layering.products[roles[1]],
      layering.products[roles[2]], layering.products[roles[3]]);
  if (!sign) {
    return std::nullopt;
  }
  // D = σ·ABC for the signed axes, with σ = s_D·s·s_A·s_B·s_C.
  bool negative = *sign == Sign::Minus;
  for (const unsigned index : roles) {
    PPROp rotation = layering.rotations[index];
    negative = negative != (rotation.getSign() == Sign::Minus);
  }
  // StandardMCR exchanges directly for D = −ABC, EndpointMCR for D = +ABC.
  return rewrite == MCRRewrite::Standard ? !negative : negative;
}

/// Returns the order of all rotations in which @p window is contiguous.
///
/// The layers follow in order, each in program order. The window starts after
/// the other rotations of the layer of its first rotation, and its rotations
/// leave their places in their layers. The window rotations of a later layer
/// therefore move only before the other rotations of that layer, which
/// commute with them.
static MCRStepOrder buildMCRStepOrder(const RotationLayering& layering,
                                      std::array<unsigned, 4> window) {
  MCRStepOrder order;
  order.rotations.reserve(layering.rotations.size());
  const unsigned windowLayer = layering.layerOf[window.front()];
  for (auto [number, layer] : llvm::enumerate(layering.layers)) {
    for (const unsigned index : layer) {
      if (!llvm::is_contained(window, index)) {
        order.rotations.push_back(index);
      }
    }
    if (number == windowLayer) {
      order.windowStart = order.rotations.size();
      llvm::append_range(order.rotations, window);
    }
  }
  return order;
}

/// Scans @p items from position @p from in one direction for a partner.
///
/// The scan stops at the first rotation that anticommutes with the rotation
/// at @p from. The first rotation with the same axis before that point is the
/// partner if it is a π/8 rotation of the layering.
///
/// \returns The index of the partner in `RotationLayering::rotations`, or
///          `std::nullopt` if there is none.
static std::optional<unsigned> findMCRPartner(ArrayRef<MCRScanItem> items,
                                              size_t from, bool forward) {
  const PauliString& axis = *items[from].product;
  for (size_t distance = 1;; ++distance) {
    if (forward ? from + distance >= items.size() : distance > from) {
      return std::nullopt;
    }
    const MCRScanItem& item =
        items[forward ? from + distance : from - distance];
    if (item.product->anticommutes(axis)) {
      return std::nullopt;
    }
    if (*item.product == axis) {
      if (item.rotation != NO_MCR_ROTATION &&
          item.exponent == MCR_PI_8_EXPONENT) {
        return item.rotation;
      }
      return std::nullopt;
    }
  }
}

std::optional<MCRMergeStep> matchMCRMergeStep(const RotationLayering& layering,
                                              MCRRewrite rewrite,
                                              std::array<unsigned, 4> window) {
  if (!hasMCRWindowLayers(layering, rewrite, window)) {
    return std::nullopt;
  }
  const std::optional<bool> splits = getMCRSplit(layering, rewrite, window);
  if (!splits) {
    return std::nullopt;
  }

  // The order of the step with the window replaced by the result of the
  // rewrite.
  const MCRStepOrder order = buildMCRStepOrder(layering, window);
  SmallVector<MCRScanItem> items;
  items.reserve(order.rotations.size() + 1);
  auto addRotation = [&](unsigned index) {
    items.push_back({
        .product = &layering.products[index],
        .exponent = getMCRExponent(layering, index),
        .rotation = index,
    });
  };
  auto addResult = [&](unsigned position, uint64_t exponent) {
    items.push_back({
        .product = &layering.products[window[position]],
        .exponent = exponent,
        .rotation = NO_MCR_ROTATION,
    });
  };
  for (const unsigned index :
       ArrayRef(order.rotations).take_front(order.windowStart)) {
    addRotation(index);
  }
  if (*splits) {
    addResult(0, /*exponent=*/2);
  }
  const size_t resultStart = items.size();
  const std::array<unsigned, 4> resultOrder = getMCRResultOrder(rewrite);
  for (const unsigned position : resultOrder) {
    addResult(position, MCR_PI_8_EXPONENT);
  }
  for (const unsigned index :
       ArrayRef(order.rotations).drop_front(order.windowStart + 4)) {
    addRotation(index);
  }

  // Scan in both directions from each π/8 rotation of the result. A scan
  // toward the other pair stops at a rotation of that pair, in the window. In
  // the split case of StandardMCR, the Clifford rotation of A also stops the
  // scans from C and D. So only scans away from the other pair can find
  // partners, and before the rewrite, these scans stopped in the window.
  MCRMergeStep step{
      .rewrite = rewrite,
      .window = window,
      .splits = *splits,
      .merges = {},
  };
  for (auto [offset, position] : llvm::enumerate(resultOrder)) {
    for (const bool forward : {false, true}) {
      if (const auto partner =
              findMCRPartner(items, resultStart + offset, forward)) {
        step.merges.emplace_back(position, *partner);
      }
    }
  }
  if (step.merges.empty()) {
    return std::nullopt;
  }
  return step;
}

//===----------------------------------------------------------------------===//
// Search
//===----------------------------------------------------------------------===//

/// An axis as the bit vectors of a `PauliString`.
using MCRAxis = std::pair<llvm::BitVector, llvm::BitVector>;

/// Returns the π/8 rotations of @p layer by axis, each list in program order.
static DenseMap<MCRAxis, SmallVector<unsigned, 1>>
indexMCRCandidates(const RotationLayering& layering, ArrayRef<unsigned> layer) {
  DenseMap<MCRAxis, SmallVector<unsigned, 1>> byAxis;
  for (const unsigned index : layer) {
    if (getMCRExponent(layering, index) == MCR_PI_8_EXPONENT) {
      const PauliString& product = layering.products[index];
      byAxis[MCRAxis{product.getX(), product.getZ()}].push_back(index);
    }
  }
  return byAxis;
}

/// Returns the first rotation in @p byAxis with the axis of `abc`, and after
/// @p after in program order if given.
static std::optional<unsigned>
findMCRFourthRotation(const DenseMap<MCRAxis, SmallVector<unsigned, 1>>& byAxis,
                      const PauliString& ab, const PauliString& c,
                      std::optional<unsigned> after) {
  PauliString abc = ab;
  abc.multiplyWithPhase(c);
  const auto it = byAxis.find(MCRAxis{abc.getX(), abc.getZ()});
  if (it == byAxis.end()) {
    return std::nullopt;
  }
  const auto* d = llvm::find_if(
      it->second, [&](unsigned index) { return !after || index > *after; });
  if (d == it->second.end()) {
    return std::nullopt;
  }
  return *d;
}

std::optional<MCRMergeStep> findMCRMergeStep(const RotationLayering& layering,
                                             const MCRMergeOptions& options) {
  const auto& layers = layering.layers;
  auto isPi8 = [&](unsigned index) {
    return getMCRExponent(layering, index) == MCR_PI_8_EXPONENT;
  };
  // C must anticommute with A and B.
  auto isCandidateC = [&](unsigned c, unsigned a, unsigned b) {
    const PauliString& product = layering.products[c];
    return isPi8(c) && product.anticommutes(layering.products[a]) &&
           product.anticommutes(layering.products[b]);
  };
  auto multiplyMCRPair = [&](unsigned a, unsigned b) {
    PauliString ab = layering.products[a];
    ab.multiplyWithPhase(layering.products[b]);
    return ab;
  };

  for (size_t level = 0; level + 1 < layers.size(); ++level) {
    if (options.standard) {
      const auto& first = layers[level];
      const auto& second = layers[level + 1];
      const auto byAxis = indexMCRCandidates(layering, second);
      for (size_t i = 0; i < first.size(); ++i) {
        for (size_t j = i + 1; j < first.size(); ++j) {
          const unsigned a = first[i];
          const unsigned b = first[j];
          if (!isPi8(a) || !isPi8(b)) {
            continue;
          }
          const PauliString ab = multiplyMCRPair(a, b);
          for (const unsigned c : second) {
            if (!isCandidateC(c, a, b)) {
              continue;
            }
            const auto d = findMCRFourthRotation(
                byAxis, ab, layering.products[c], /*after=*/c);
            if (!d) {
              continue;
            }
            if (auto step = matchMCRMergeStep(layering, MCRRewrite::Standard,
                                              {a, b, c, *d})) {
              return step;
            }
          }
        }
      }
    }

    if (options.endpoint && level + 2 < layers.size() &&
        layers[level + 1].size() == 2) {
      const unsigned a = layers[level + 1][0];
      const unsigned b = layers[level + 1][1];
      if (!isPi8(a) || !isPi8(b)) {
        continue;
      }
      const PauliString ab = multiplyMCRPair(a, b);
      const auto byAxis = indexMCRCandidates(layering, layers[level + 2]);
      for (const unsigned c : layers[level]) {
        if (!isCandidateC(c, a, b)) {
          continue;
        }
        const auto d = findMCRFourthRotation(byAxis, ab, layering.products[c],
                                             /*after=*/std::nullopt);
        if (!d) {
          continue;
        }
        if (auto step = matchMCRMergeStep(layering, MCRRewrite::Endpoint,
                                          {c, a, b, *d})) {
          return step;
        }
      }
    }
  }
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Step
//===----------------------------------------------------------------------===//

LogicalResult applyMCRMergeStep(func::FuncOp func,
                                const RotationLayering& layering,
                                const MCRMergeStep& step,
                                RewriterBase& rewriter) {
  // Make the window contiguous. The order keeps the layers in order, so it
  // keeps every anticommuting pair in order.
  const MCRStepOrder order = buildMCRStepOrder(layering, step.window);
  const SmallVector<PPROp> rotations =
      llvm::map_to_vector(order.rotations, [&](unsigned index) {
        return layering.rotations[index];
      });
  if (failed(reorderRotations(func, rotations, rewriter))) {
    return failure();
  }

  const std::array<PPROp, 4> window = {
      layering.rotations[step.window[0]],
      layering.rotations[step.window[1]],
      layering.rotations[step.window[2]],
      layering.rotations[step.window[3]],
  };
  const FailureOr<MultiProductRewrite> result =
      step.rewrite == MCRRewrite::Standard
          ? applyStandardMCR(window[0], window[1], window[2], window[3],
                             rewriter)
          : applyEndpointMCR(window[0], window[1], window[2], window[3],
                             rewriter);
  if (failed(result)) {
    return failure();
  }
  assert(bool(result->clifford) == step.splits &&
         "the rewrite selects the case of the match");
  std::array<PPROp, 4> newRotationAt;
  for (auto [position, rotation] :
       llvm::zip_equal(getMCRResultOrder(step.rewrite), result->rotations)) {
    newRotationAt[position] = rotation;
  }

  // Each merge replaces its own two rotations. The sum takes the place of a
  // rotation with the same axis, so every rotation between the members of
  // another pair still commutes with that pair's axis.
  SmallVector<PPROp> cliffords;
  if (result->clifford != nullptr) {
    cliffords.push_back(result->clifford);
  }
  for (const auto& [position, partnerIndex] : step.merges) {
    PPROp rotation = newRotationAt[position];
    PPROp partner = layering.rotations[partnerIndex];
    const std::array<PPROp, 2> members =
        partner->isBeforeInBlock(rotation)
            ? std::array<PPROp, 2>{partner, rotation}
            : std::array<PPROp, 2>{rotation, partner};
    const AngleSum sum = sumAngles(members);
    // Two π/8 rotations sum to ±π/4 or to nothing.
    assert(sum.nonClifford.empty() && !sum.negates &&
           "two pi_8 rotations merge into a Clifford rotation or cancel");
    if (PPROp clifford = mergeRotationGroup(members, sum, rewriter)) {
      cliffords.push_back(clifford);
    }
  }
  // The function absorbs the last Clifford rotation first. In the split case
  // of EndpointMCR, the sum of D and its partner can precede the Clifford
  // rotation of the split.
  return absorbCliffordRotations(cliffords, rewriter);
}

//===----------------------------------------------------------------------===//
// Strategy
//===----------------------------------------------------------------------===//

FailureOr<MCRMergeCounts> mergeWithMCR(func::FuncOp func,
                                       const MCRMergeOptions& options) {
  MCRMergeCounts counts;
  if (func.isDeclaration()) {
    return counts;
  }
  // Check the input before any change, because there is no copy to restore.
  if (failed(verifyNormalForm(func)) || failed(checkReorderable(func))) {
    return failure();
  }
  auto layering = computeRotationLayering(func);
  if (failed(layering)) {
    return failure();
  }
  counts.numRotationsBefore = layering->rotations.size();
  counts.numLayersBefore = layering->layers.size();

  IRRewriter rewriter(func.getContext());
  auto mergePlainly = [&] {
    LayerReductionCounts reduction;
    if (failed(reduceLayersInPlace(func, rewriter, reduction))) {
      return failure();
    }
    counts.numPlainMerges += reduction.numMerges;
    return success();
  };
  if (failed(mergePlainly())) {
    return failure();
  }
  // Each step removes at least two π/8 rotations, and plain merging adds
  // none, so the loop ends.
  while (true) {
    layering = computeRotationLayering(func);
    if (failed(layering)) {
      return failure();
    }
    const std::optional<MCRMergeStep> step =
        findMCRMergeStep(*layering, options);
    if (!step) {
      break;
    }
    if (failed(applyMCRMergeStep(func, *layering, *step, rewriter))) {
      return failure();
    }
    ++(step->rewrite == MCRRewrite::Standard ? counts.numStandardSteps
                                             : counts.numEndpointSteps);
    counts.numSplits += step->splits ? 1 : 0;
    counts.numStepMerges += step->merges.size();
    if (failed(mergePlainly())) {
      return failure();
    }
  }
  counts.numRotationsAfter = layering->rotations.size();
  counts.numLayersAfter = layering->layers.size();
  assert(succeeded(verifyNormalForm(func)) && "the result is in normal form");
  return counts;
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

namespace {

struct MergeWithMCR final : impl::MergeWithMCRBase<MergeWithMCR> {
  using MergeWithMCRBase::MergeWithMCRBase;

protected:
  void runOnOperation() override {
    MCRMergeOptions options;
    if (!rewrites.empty()) {
      options.standard = false;
      options.endpoint = false;
    }
    for (const std::string& rewrite : rewrites) {
      if (rewrite == "standard") {
        options.standard = true;
      } else if (rewrite == "endpoint") {
        options.endpoint = true;
      } else {
        getOperation().emitError("pbc-mcr-merge has no rewrite '")
            << rewrite
            << "'; the option rewrites accepts standard and endpoint";
        signalPassFailure();
        return;
      }
    }
    SmallVector<func::FuncOp> functions;
    getOperation().walk([&](func::FuncOp func) { functions.push_back(func); });
    bool succeededAll = true;
    for (func::FuncOp func : functions) {
      auto counts = mergeWithMCR(func, options);
      if (failed(counts)) {
        succeededAll = false;
        continue;
      }
      numRotationsBefore += counts->numRotationsBefore;
      numRotationsAfter += counts->numRotationsAfter;
      numLayersBefore += counts->numLayersBefore;
      numLayersAfter += counts->numLayersAfter;
      numStandardSteps += counts->numStandardSteps;
      numEndpointSteps += counts->numEndpointSteps;
      numSplits += counts->numSplits;
      numStepMerges += counts->numStepMerges;
      numPlainMerges += counts->numPlainMerges;
    }
    if (!succeededAll) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::pbc
