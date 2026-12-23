/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Transforms/MCRWindows.h"

#include "Analysis/Layering.h"
#include "Analysis/PauliString.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "Transforms/LayerEditing.h"
#include "Transforms/MultiProductCommutation.h"
#include "Transforms/ReduceLayers.h"
#include "Transforms/RotationMotion.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::pbc;

//===----------------------------------------------------------------------===//
// Matching
//===----------------------------------------------------------------------===//

/// Returns the angle exponent of rotation @p index of @p layering.
static uint64_t getMCRExponent(const RotationLayering& layering,
                               unsigned index) {
  PPROp rotation = layering.rotations[index];
  return rotation.getAngleExponent();
}

bool mlir::pbc::isMCRPi8(const RotationLayering& layering, unsigned index) {
  return getMCRExponent(layering, index) == MCR_PI_8_EXPONENT;
}

ArrayRef<unsigned>
mlir::pbc::getMCRWindowRotations(MCRRewrite rewrite,
                                 const std::array<unsigned, 4>& window) {
  return ArrayRef(window).take_front(rewrite == MCRRewrite::Padded ? 3 : 4);
}

bool mlir::pbc::padsMCRWindowBefore(const RotationLayering& layering,
                                    const std::array<unsigned, 4>& window) {
  return layering.layerOf[window[0]] != layering.layerOf[window[1]];
}

ArrayRef<unsigned> mlir::pbc::getMCRResultOrder(MCRRewrite rewrite,
                                                bool padsBefore) {
  // StandardMCR: A, B, C, D become C, D, A, B.
  static constexpr std::array<unsigned, 4> STANDARD = {2, 3, 0, 1};
  // EndpointMCR: C, A, B, D become D, A, B, C.
  static constexpr std::array<unsigned, 4> ENDPOINT = {3, 1, 2, 0};
  // Padded before: S, P, Q become Y, P, Q, X, S.
  static constexpr std::array<unsigned, 5> PADDED_BEFORE = {4, 1, 2, 3, 0};
  // Padded after: P, Q, S become S, X, P, Q, Y.
  static constexpr std::array<unsigned, 5> PADDED_AFTER = {2, 3, 0, 1, 4};
  switch (rewrite) {
  case MCRRewrite::Standard:
    return STANDARD;
  case MCRRewrite::Endpoint:
    return ENDPOINT;
  case MCRRewrite::Padded:
    return padsBefore ? ArrayRef<unsigned>(PADDED_BEFORE)
                      : ArrayRef<unsigned>(PADDED_AFTER);
  }
  llvm_unreachable("unknown MCR rewrite");
}

/// Returns true if @p window has distinct π/8 rotations in the layers that
/// @p rewrite requires.
static bool hasMCRWindowLayers(const RotationLayering& layering,
                               MCRRewrite rewrite,
                               const std::array<unsigned, 4>& window) {
  if (rewrite == MCRRewrite::Padded && window[3] != NO_MCR_ROTATION) {
    return false;
  }
  ArrayRef<unsigned> rotations = getMCRWindowRotations(rewrite, window);
  for (auto [position, index] : llvm::enumerate(rotations)) {
    if (index >= layering.rotations.size() || !isMCRPi8(layering, index) ||
        llvm::is_contained(rotations.take_front(position), index)) {
      return false;
    }
  }
  auto layerAt = [&](unsigned position) {
    return layering.layerOf[window[position]];
  };
  switch (rewrite) {
  case MCRRewrite::Standard:
    // A and B in layer ℓ, C and D in layer ℓ+1.
    return layerAt(0) == layerAt(1) && layerAt(2) == layerAt(3) &&
           layerAt(2) == layerAt(0) + 1;
  case MCRRewrite::Endpoint:
    // C in layer ℓ−1, exactly A and B in layer ℓ, D in layer ℓ+1.
    return layerAt(1) == layerAt(2) && layerAt(0) + 1 == layerAt(1) &&
           layerAt(3) == layerAt(1) + 1 &&
           layering.layers[layerAt(1)].size() == 2;
  case MCRRewrite::Padded:
    // S in layer ℓ and P, Q in layer ℓ+1, or P, Q in layer ℓ and S in layer
    // ℓ+1.
    return (layerAt(1) == layerAt(2) && layerAt(1) == layerAt(0) + 1) ||
           (layerAt(0) == layerAt(1) && layerAt(2) == layerAt(0) + 1);
  }
  llvm_unreachable("unknown MCR rewrite");
}

/// Tests the relation for @p window and selects the case of @p rewrite, which
/// is StandardMCR or EndpointMCR.
///
/// \returns True if the rewrite splits a rotation, false if it exchanges the
///          rotations directly, or `std::nullopt` if the relation does not
///          hold.
static std::optional<bool> getMCRSplit(const RotationLayering& layering,
                                       MCRRewrite rewrite,
                                       const std::array<unsigned, 4>& window) {
  assert(rewrite != MCRRewrite::Padded && "a padded step does not split");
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
  const std::array<PPROp, 4> rotations = {
      layering.rotations[roles[0]],
      layering.rotations[roles[1]],
      layering.rotations[roles[2]],
      layering.rotations[roles[3]],
  };
  const bool negative =
      getMultiProductRelationSign(*sign, rotations) == Sign::Minus;
  // StandardMCR exchanges directly for D = −ABC, EndpointMCR for D = +ABC.
  return rewrite == MCRRewrite::Standard ? !negative : negative;
}

/// Returns the axis of the pad and the compensation of the padded window
/// @p window, the product `SPQ` without its sign.
///
/// \returns The axis, or `std::nullopt` if `P` and `Q` have the same axis or
///          anticommute, or if `S` does not anticommute with both.
static std::optional<PauliString>
getMCRPadAxis(const RotationLayering& layering,
              const std::array<unsigned, 4>& window) {
  const bool padsBefore = padsMCRWindowBefore(layering, window);
  const unsigned s = padsBefore ? window[0] : window[2];
  const unsigned p = padsBefore ? window[1] : window[0];
  const unsigned q = padsBefore ? window[2] : window[1];
  std::optional<SignedPauliString> axis = getMultiProductAxis(
      layering.products[p], layering.products[q], layering.products[s]);
  if (!axis) {
    return std::nullopt;
  }
  return std::move(axis->product);
}

std::optional<PauliString>
mlir::pbc::matchMCRPaddedWindow(const RotationLayering& layering,
                                const std::array<unsigned, 4>& window) {
  if (!hasMCRWindowLayers(layering, MCRRewrite::Padded, window)) {
    return std::nullopt;
  }
  return getMCRPadAxis(layering, window);
}

std::optional<MCRWindow>
mlir::pbc::matchMCRExchange(const RotationLayering& layering,
                            MCRRewrite rewrite,
                            std::array<unsigned, 4> window) {
  if (rewrite == MCRRewrite::Padded ||
      !hasMCRWindowLayers(layering, rewrite, window)) {
    return std::nullopt;
  }
  const std::optional<bool> splits = getMCRSplit(layering, rewrite, window);
  if (!splits) {
    return std::nullopt;
  }
  return MCRWindow{
      .rewrite = rewrite,
      .window = window,
      .splits = *splits,
      .merges = {},
  };
}

//===----------------------------------------------------------------------===//
// Search
//===----------------------------------------------------------------------===//

/// Returns the π/8 rotations of @p layer by axis, each list in program order.
static DenseMap<PauliString, SmallVector<unsigned, 1>>
indexMCRCandidates(const RotationLayering& layering, ArrayRef<unsigned> layer) {
  DenseMap<PauliString, SmallVector<unsigned, 1>> byAxis;
  for (const unsigned index : layer) {
    if (isMCRPi8(layering, index)) {
      byAxis[layering.products[index]].push_back(index);
    }
  }
  return byAxis;
}

/// Returns the first rotation in @p byAxis with the axis of `abc`, and after
/// @p after in program order if given.
static std::optional<unsigned> findMCRFourthRotation(
    const DenseMap<PauliString, SmallVector<unsigned, 1>>& byAxis,
    const PauliString& ab, const PauliString& c,
    std::optional<unsigned> after) {
  PauliString abc = ab;
  abc.multiplyWithPhase(c);
  const auto it = byAxis.find(abc);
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

std::optional<MCRWindow>
mlir::pbc::findMCRWindowAtLevel(const RotationLayering& layering,
                                MCRRewrite rewrite, size_t level,
                                MCRWindowMatcher match) {
  assert(rewrite != MCRRewrite::Padded && "padded windows have no D");
  const auto& layers = layering.layers;
  // C must anticommute with A and B.
  auto isCandidateC = [&](unsigned c, unsigned a, unsigned b) {
    const PauliString& product = layering.products[c];
    return isMCRPi8(layering, c) &&
           product.anticommutes(layering.products[a]) &&
           product.anticommutes(layering.products[b]);
  };
  auto multiplyMCRPair = [&](unsigned a, unsigned b) {
    PauliString ab = layering.products[a];
    ab.multiplyWithPhase(layering.products[b]);
    return ab;
  };

  if (rewrite == MCRRewrite::Standard) {
    if (level + 1 >= layers.size()) {
      return std::nullopt;
    }
    const auto& first = layers[level];
    const auto& second = layers[level + 1];
    // The first candidate C builds the index of D, because many levels have
    // no candidate.
    std::optional<DenseMap<PauliString, SmallVector<unsigned, 1>>> byAxis;
    for (size_t i = 0; i < first.size(); ++i) {
      for (size_t j = i + 1; j < first.size(); ++j) {
        const unsigned a = first[i];
        const unsigned b = first[j];
        if (!isMCRPi8(layering, a) || !isMCRPi8(layering, b)) {
          continue;
        }
        const PauliString ab = multiplyMCRPair(a, b);
        for (const unsigned c : second) {
          if (!isCandidateC(c, a, b)) {
            continue;
          }
          if (!byAxis) {
            byAxis = indexMCRCandidates(layering, second);
          }
          const auto d =
              findMCRFourthRotation(*byAxis, ab, layering.products[c],
                                    /*after=*/c);
          if (!d) {
            continue;
          }
          if (auto step = match({a, b, c, *d})) {
            return step;
          }
        }
      }
    }
    return std::nullopt;
  }

  if (level + 2 >= layers.size() || layers[level + 1].size() != 2) {
    return std::nullopt;
  }
  const unsigned a = layers[level + 1][0];
  const unsigned b = layers[level + 1][1];
  if (!isMCRPi8(layering, a) || !isMCRPi8(layering, b)) {
    return std::nullopt;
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
    if (auto step = match({c, a, b, *d})) {
      return step;
    }
  }
  return std::nullopt;
}

std::optional<MCRWindow>
mlir::pbc::findMCRExchange(const RotationLayering& layering, MCRRewrite rewrite,
                           size_t level) {
  if (rewrite == MCRRewrite::Padded) {
    return std::nullopt;
  }
  return findMCRWindowAtLevel(
      layering, rewrite, level, [&](const std::array<unsigned, 4>& window) {
        return matchMCRExchange(layering, rewrite, window);
      });
}

//===----------------------------------------------------------------------===//
// Rewrite
//===----------------------------------------------------------------------===//

bool mlir::pbc::commutesWithAll(const PauliString& product,
                                ArrayRef<const PauliString*> others) {
  return llvm::none_of(others, [&](const PauliString* other) {
    return product.anticommutes(*other);
  });
}

SmallVector<unsigned>
mlir::pbc::getMCRRemainder(const RotationLayering& layering,
                           ArrayRef<unsigned> window, unsigned layer) {
  SmallVector<unsigned> remainder;
  for (const unsigned index : layering.layers[layer]) {
    if (!llvm::is_contained(window, index)) {
      remainder.push_back(index);
    }
  }
  return remainder;
}

/// Makes the rotations @p window of the inlined layering @p layering
/// contiguous.
///
/// Moves them, in parameter order, between the other members @p firstRest of
/// their first layer and the other members @p lastRest of their last layer. A
/// layer between these two is the middle layer of EndpointMCR, which is wholly
/// in the window. The rotations keep their handles, and @p layering keeps its
/// old order.
static void exposeMCRWindow(const RotationLayering& layering,
                            ArrayRef<unsigned> window,
                            ArrayRef<unsigned> firstRest,
                            ArrayRef<unsigned> lastRest,
                            RewriterBase& rewriter) {
  SmallVector<unsigned> order(firstRest);
  llvm::append_range(order, window);
  llvm::append_range(order, lastRest);
  if (llvm::is_sorted(order)) {
    return;
  }
  const unsigned begin =
      layering.layers[layering.layerOf[window.front()]].front();
  permuteRotations(
      ArrayRef(layering.rotations).slice(begin, order.size()),
      llvm::map_to_vector(
          order, [&](unsigned index) { return layering.rotations[index]; }),
      rewriter);
}

namespace {

/// The result of the rewrite of a window.
struct MCRWindowResult {
  /// The window positions of the non-Clifford rotations, in program order
  /// (`getMCRResultOrder`).
  ArrayRef<unsigned> order;
  /// The non-Clifford rotation at each window position.
  SmallVector<PPROp, 5> rotationAt;
  /// The Clifford rotation of a split, which comes first, or null.
  PPROp clifford;
  /// The axis of the pad and the compensation of a padded window.
  std::optional<PauliString> padAxis;
};

} // namespace

/// Applies the rewrite of @p step to its window, which is contiguous.
static FailureOr<MCRWindowResult>
rewriteMCRWindow(const RotationLayering& layering, const MCRWindow& step,
                 RewriterBase& rewriter) {
  const SmallVector<PPROp, 4> window = llvm::map_to_vector<4>(
      getMCRWindowRotations(step.rewrite, step.window),
      [&](unsigned index) { return layering.rotations[index]; });
  MCRWindowResult result;
  // The non-Clifford rotations of the result in program order.
  SmallVector<PPROp, 5> rotations;
  bool padsBefore = false;
  switch (step.rewrite) {
  case MCRRewrite::Standard:
  case MCRRewrite::Endpoint: {
    const FailureOr<MultiProductRewrite> rewritten =
        step.rewrite == MCRRewrite::Standard
            ? applyStandardMCR(window[0], window[1], window[2], window[3],
                               rewriter)
            : applyEndpointMCR(window[0], window[1], window[2], window[3],
                               rewriter);
    if (failed(rewritten)) {
      return failure();
    }
    rotations.append(rewritten->rotations.begin(), rewritten->rotations.end());
    result.clifford = rewritten->clifford;
    break;
  }
  case MCRRewrite::Padded: {
    result.padAxis = getMCRPadAxis(layering, step.window);
    assert(result.padAxis && "the step matches a padded window");
    padsBefore = padsMCRWindowBefore(layering, step.window);
    const FailureOr<PaddedMultiProductRewrite> rewritten =
        applyPaddedStandardMCR(window[0], window[1], window[2], rewriter);
    if (failed(rewritten)) {
      return failure();
    }
    rotations.append(rewritten->rotations.begin(), rewritten->rotations.end());
    break;
  }
  }
  assert(bool(result.clifford) == step.splits &&
         "the rewrite selects the case of the match");
  result.order = getMCRResultOrder(step.rewrite, padsBefore);
  result.rotationAt.resize(rotations.size());
  for (auto [position, rotation] : llvm::zip_equal(result.order, rotations)) {
    result.rotationAt[position] = rotation;
  }
  return result;
}

/// Replaces the elements of @p all from @p begin up to, but not including,
/// @p end with those of @p replacement.
///
/// The elements after the range move only if the range changes its size.
template <typename T>
static void replaceRange(SmallVectorImpl<T>& all, size_t begin, size_t end,
                         SmallVectorImpl<T>& replacement) {
  const size_t numCommon = std::min(end - begin, replacement.size());
  auto* rest = replacement.begin() + numCommon;
  std::move(replacement.begin(), rest, all.begin() + begin);
  if (rest != replacement.end()) {
    all.insert(all.begin() + end, std::make_move_iterator(rest),
               std::make_move_iterator(replacement.end()));
  } else if (begin + numCommon != end) {
    // Erasing an empty range would move each later element onto itself.
    all.erase(all.begin() + begin + numCommon, all.begin() + end);
  }
}

namespace {

/// Collects the layers that replace consecutive layers of an inlined layering.
class LayerReplacement {
public:
  /// Starts the replacement of the layers @p firstLayer to @p lastLayer of
  /// @p layering.
  LayerReplacement(const RotationLayering& layering, unsigned firstLayer,
                   unsigned lastLayer)
      : firstLayer_(firstLayer), lastLayer_(lastLayer),
        // The rotations are in layer order. A layer of the range can be empty.
        begin_(static_cast<unsigned>(
            llvm::lower_bound(layering.layerOf, firstLayer) -
            layering.layerOf.begin())),
        end_(static_cast<unsigned>(
            llvm::upper_bound(layering.layerOf, lastLayer) -
            layering.layerOf.begin())) {}

  /// Adds an empty layer after the previous ones.
  void startLayer() { layers_.emplace_back(); }

  /// Adds @p rotation at the end of the last layer.
  void addRotation(PPROp rotation, const PauliString& product) {
    layers_.back().push_back(getNextIndex());
    layerOf_.push_back(firstLayer_ + static_cast<unsigned>(layers_.size()) - 1);
    rotations_.push_back(rotation);
    products_.push_back(product);
  }

  /// Adds the Clifford rotation @p rotation after the rotations added so far.
  /// It is in no layer.
  void addClifford(PPROp rotation, const PauliString& product) {
    cliffords_.push_back(
        {.rotation = rotation, .product = product, .index = getNextIndex()});
  }

  /// Replaces the layers of @p layering, which has not changed since the
  /// constructor read it, and gives the later layers and rotations their new
  /// numbers.
  ///
  /// \returns The Clifford rotations, in program order.
  [[nodiscard]] SmallVector<PendingClifford>
  apply(RotationLayering& layering) && {
    // The differences wrap around if they are negative, and so do the sums.
    const unsigned addedLayers =
        static_cast<unsigned>(layers_.size()) - (lastLayer_ - firstLayer_ + 1);
    const unsigned addedRotations =
        static_cast<unsigned>(rotations_.size()) - (end_ - begin_);
    if (addedLayers != 0) {
      for (unsigned& layer :
           MutableArrayRef(layering.layerOf).drop_front(end_)) {
        layer += addedLayers;
      }
    }
    if (addedRotations != 0) {
      for (auto& layer :
           MutableArrayRef(layering.layers).drop_front(lastLayer_ + 1)) {
        for (unsigned& index : layer) {
          index += addedRotations;
        }
      }
    }
    replaceRange(layering.rotations, begin_, end_, rotations_);
    replaceRange(layering.products, begin_, end_, products_);
    replaceRange(layering.layerOf, begin_, end_, layerOf_);
    replaceRange(layering.layers, firstLayer_, lastLayer_ + 1, layers_);
    return std::move(cliffords_);
  }

private:
  /// Returns the index of the next rotation in the changed layering.
  [[nodiscard]] unsigned getNextIndex() const {
    return begin_ + static_cast<unsigned>(rotations_.size());
  }

  /// The replaced layers.
  unsigned firstLayer_;
  unsigned lastLayer_;
  /// The replaced rotations, up to but not including `end_`.
  unsigned begin_;
  unsigned end_;
  SmallVector<PPROp> rotations_;
  SmallVector<PauliString> products_;
  SmallVector<unsigned> layerOf_;
  SmallVector<SmallVector<unsigned>> layers_;
  SmallVector<PendingClifford> cliffords_;
};

} // namespace

LogicalResult mlir::pbc::applyMCRWindow(func::FuncOp func,
                                        RotationLayering& layering,
                                        const MCRWindow& step,
                                        const MCRPlacement& placement,
                                        RewriterBase& rewriter) {
  inlineLayers(layering, rewriter);
  ArrayRef<unsigned> window = getMCRWindowRotations(step.rewrite, step.window);
  const unsigned firstWindowLayer = layering.layerOf[window.front()];
  const unsigned lastWindowLayer = layering.layerOf[window.back()];
  const SmallVector<unsigned> firstRest =
      getMCRRemainder(layering, window, firstWindowLayer);
  const SmallVector<unsigned> lastRest =
      getMCRRemainder(layering, window, lastWindowLayer);
  exposeMCRWindow(layering, window, firstRest, lastRest, rewriter);
  const FailureOr<MCRWindowResult> result =
      rewriteMCRWindow(layering, step, rewriter);
  if (failed(result)) {
    return failure();
  }

  // Each merge replaces its own two rotations. The sum takes the place of a
  // rotation with the same axis, so every rotation between the members of
  // another pair still commutes with that pair's axis. The rotations of the
  // layers up to that of the first window rotation precede the window, and
  // the others follow it. This holds for the partners of the pad and the
  // compensation too, because every partner is a rotation of the layering.
  //
  // Both rotations of a pair leave the layering. For each partner, by its
  // index, and for each merged rotation of the result, by its window position,
  // the maps hold the Clifford rotation in its place, or null.
  llvm::SmallDenseMap<unsigned, PPROp, 4> cliffordAtPartner;
  llvm::SmallDenseMap<unsigned, PPROp, 4> cliffordAtPosition;
  unsigned firstLayer = firstWindowLayer;
  unsigned lastLayer = lastWindowLayer;
  for (const auto& [position, partner] : step.merges) {
    const unsigned partnerLayer = layering.layerOf[partner];
    const bool partnerIsFirst = partnerLayer <= firstWindowLayer;
    std::array<PPROp, 2> members = {layering.rotations[partner],
                                    result->rotationAt[position]};
    if (!partnerIsFirst) {
      std::swap(members[0], members[1]);
    }
    const AngleSum sum = sumAngles(members);
    // Two π/8 rotations sum to ±π/4 or to nothing.
    assert(sum.nonClifford.empty() && !sum.negates &&
           "two pi_8 rotations merge into a Clifford rotation or cancel");
    PPROp clifford = mergeRotationGroup(members, sum, rewriter);
    cliffordAtPartner[partner] = partnerIsFirst ? clifford : PPROp();
    cliffordAtPosition[position] = partnerIsFirst ? PPROp() : clifford;
    firstLayer = std::min(firstLayer, partnerLayer);
    lastLayer = std::max(lastLayer, partnerLayer);
  }

  // The previous and the next layer are outside the window layers if these have
  // no other members.
  if (placement.numJoinPrevious > 0 && firstRest.empty()) {
    assert(firstWindowLayer > 0 && "there is a previous layer");
    firstLayer = std::min(firstLayer, firstWindowLayer - 1);
  }
  if (placement.numJoinNext > 0 && lastRest.empty()) {
    assert(lastWindowLayer + 1 < layering.layers.size() &&
           "there is a next layer");
    lastLayer = std::max(lastLayer, lastWindowLayer + 1);
  }

  LayerReplacement replacement(layering, firstLayer, lastLayer);
  auto add = [&](PPROp rotation, const PauliString& product,
                 const auto& cliffordAt, unsigned key) {
    const auto merged = cliffordAt.find(key);
    if (merged == cliffordAt.end()) {
      replacement.addRotation(rotation, product);
    } else if (PPROp clifford = merged->second) {
      replacement.addClifford(clifford, product);
    }
  };
  auto addOld = [&](ArrayRef<unsigned> members) {
    for (const unsigned index : members) {
      add(layering.rotations[index], layering.products[index],
          cliffordAtPartner, index);
    }
  };
  // Adds the next `count` rotations of the result. The rewrite keeps the axes
  // of the window rotations, and the positions after them are the pad and the
  // compensation.
  ArrayRef<unsigned> remaining = result->order;
  auto addResult = [&](unsigned count) {
    for (const unsigned position : remaining.take_front(count)) {
      add(result->rotationAt[position],
          position < window.size() ? layering.products[window[position]]
                                   : *result->padAxis,
          cliffordAtPosition, position);
    }
    remaining = remaining.drop_front(count);
  };

  for (unsigned layer = firstLayer; layer < firstWindowLayer; ++layer) {
    replacement.startLayer();
    addOld(layering.layers[layer]);
  }
  if (!firstRest.empty()) {
    replacement.startLayer();
    addOld(firstRest);
  }
  if (step.splits) {
    assert(placement.numJoinPrevious == 0 &&
           "the Clifford rotation separates the result from the previous "
           "layer");
    // The split rotation is at window position 0.
    replacement.addClifford(result->clifford, layering.products[window[0]]);
  }
  // The previous layer is the last one so far.
  addResult(placement.numJoinPrevious);
  for (const unsigned size : placement.newLayers) {
    replacement.startLayer();
    addResult(size);
  }
  // The end of the result starts the next layer if it joins that layer.
  bool nextIsStarted = placement.numJoinNext > 0;
  if (nextIsStarted) {
    replacement.startLayer();
    addResult(placement.numJoinNext);
  }
  assert(remaining.empty() && "the placement covers the result");
  auto addNextLayer = [&](ArrayRef<unsigned> members) {
    if (!nextIsStarted) {
      replacement.startLayer();
    }
    nextIsStarted = false;
    addOld(members);
  };
  if (!lastRest.empty()) {
    addNextLayer(lastRest);
  }
  for (unsigned layer = lastWindowLayer + 1; layer <= lastLayer; ++layer) {
    addNextLayer(layering.layers[layer]);
  }

  const SmallVector<PendingClifford> cliffords =
      std::move(replacement).apply(layering);
  // Only merges can empty a layer.
  if (!step.merges.empty()) {
    dropEmptyLayers(layering);
  }
  // Without a Clifford rotation, all handles of the layering are valid.
  if (cliffords.empty()) {
    return success();
  }
  return absorbPendingCliffords(func, layering, cliffords, rewriter);
}
