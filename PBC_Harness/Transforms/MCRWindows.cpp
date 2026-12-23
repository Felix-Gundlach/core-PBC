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
#include "Transforms/CliffordAbsorption.h"
#include "Transforms/LayerEditing.h"
#include "Transforms/MultiProductCommutation.h"
#include "Transforms/ReduceLayers.h"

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

/// Makes the window of @p step contiguous.
///
/// Splits each layer of the window so that each window rotation gets its own
/// layer, in the parameter order of the rewrite: at the end of the layer of
/// the first window rotation, and at the start of the later layers. Then
/// inlines these one-member layers. The layers are consecutive, so the window
/// rotations are then contiguous. The rotations keep their handles.
static void exposeMCRWindow(const RotationLayering& layering,
                            const MCRWindow& step, RewriterBase& rewriter) {
  ArrayRef<unsigned> window = getMCRWindowRotations(step.rewrite, step.window);
  const unsigned firstLayer = layering.layerOf[window.front()];
  const unsigned lastLayer = layering.layerOf[window.back()];
  for (unsigned layer = firstLayer; layer <= lastLayer; ++layer) {
    // The window rotations of this layer, in parameter order.
    SmallVector<unsigned, 2> windowMembers;
    for (const unsigned index : window) {
      if (layering.layerOf[index] == layer) {
        windowMembers.push_back(index);
      }
    }
    // In the first layer, the other members form part 0. In the later
    // layers, they form the last part.
    const unsigned offset = layer == firstLayer ? 1 : 0;
    const auto rest =
        static_cast<unsigned>(layer == firstLayer ? 0 : windowMembers.size());
    SmallVector<unsigned> partOf;
    for (const unsigned index : layering.layers[layer]) {
      const auto* it = llvm::find(windowMembers, index);
      partOf.push_back(
          it == windowMembers.end()
              ? rest
              : offset + static_cast<unsigned>(it - windowMembers.begin()));
    }
    [[maybe_unused]] auto parts =
        splitLayer(layering.layerOps[layer], partOf, rewriter);
    assert(succeeded(parts) && "the split names a part for each member");
  }
  for (const unsigned index : window) {
    inlineLayer(cast<LayerOp>(layering.rotations[index]->getParentOp()),
                rewriter);
  }
}

bool mlir::pbc::commutesWithAll(const PauliString& product,
                                ArrayRef<const PauliString*> others) {
  return llvm::none_of(others, [&](const PauliString* other) {
    return product.anticommutes(*other);
  });
}

SmallVector<PPROp>
mlir::pbc::getMCRRunRotations(ArrayRef<MCRRunRotation> items) {
  return llvm::map_to_vector(
      items, [](const MCRRunRotation& item) { return item.rotation; });
}

void mlir::pbc::groupMCRLayer(ArrayRef<PPROp> members, RewriterBase& rewriter) {
  [[maybe_unused]] auto layer = groupLayer(members, rewriter);
  assert(succeeded(layer) && "the members are contiguous non-Clifford "
                             "rotations");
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

/// Updates @p layering after a rewrite that absorbed no Clifford rotation.
///
/// The rewrite replaced the layers @p firstLayer to @p lastLayer of @p layering
/// with @p newLayers and changed no other layer. The function reads only
/// @p newLayers from the IR. Each member is a rotation of @p run or a rotation
/// of the old layers, which keeps its handle and its product.
///
/// \param window The rotations of the window, which the rewrite erased.
/// \param run The result of the rewrite. The products can point into
///            @p layering. Rotations that a merge erased are not in
///            @p newLayers.
static void updateMCRLayers(RotationLayering& layering, unsigned firstLayer,
                            unsigned lastLayer, ArrayRef<LayerOp> newLayers,
                            ArrayRef<unsigned> window,
                            ArrayRef<MCRRunRotation> run) {
  // The rotations are in layer order, so the old ones have consecutive
  // indices. A layer of the range can be empty.
  const auto begin =
      static_cast<unsigned>(llvm::lower_bound(layering.layerOf, firstLayer) -
                            layering.layerOf.begin());
  const auto end =
      static_cast<unsigned>(llvm::upper_bound(layering.layerOf, lastLayer) -
                            layering.layerOf.begin());
  // The product of each rotation that a new layer can hold. A new rotation can
  // have the address of an erased window rotation, so the map leaves those out
  // and gets the new rotations last. The merges erase the partners only after
  // all new rotations exist, so no new rotation has the address of a partner.
  DenseMap<Operation*, const PauliString*> productOf;
  for (unsigned index = begin; index < end; ++index) {
    if (!llvm::is_contained(window, index)) {
      productOf[layering.rotations[index]] = &layering.products[index];
    }
  }
  for (const MCRRunRotation& item : run) {
    productOf[item.rotation] = item.product;
  }

  // The map points into the old products, so copy the products before the new
  // ones replace them.
  SmallVector<PPROp> rotations;
  SmallVector<PauliString> products;
  SmallVector<unsigned> layerOf;
  SmallVector<SmallVector<unsigned>> layers;
  for (auto [number, layerOp] : llvm::enumerate(newLayers)) {
    LayerOp layer = layerOp;
    layers.emplace_back();
    for (PPROp member : layer.getMembers()) {
      layers.back().push_back(begin + static_cast<unsigned>(rotations.size()));
      layerOf.push_back(firstLayer + static_cast<unsigned>(number));
      rotations.push_back(member);
      products.push_back(*productOf.at(member));
    }
  }

  // The later layers keep their members, but the layers and the rotations get
  // new numbers. A negative difference wraps around, and so does the sum.
  const unsigned addedLayers =
      static_cast<unsigned>(newLayers.size()) - (lastLayer - firstLayer + 1);
  const unsigned addedRotations =
      static_cast<unsigned>(rotations.size()) - (end - begin);
  if (addedLayers != 0) {
    for (unsigned& layer :
         MutableArrayRef<unsigned>(layering.layerOf).drop_front(end)) {
      layer += addedLayers;
    }
  }
  if (addedRotations != 0) {
    for (auto& layer : MutableArrayRef<SmallVector<unsigned>>(layering.layers)
                           .drop_front(lastLayer + 1)) {
      for (unsigned& index : layer) {
        index += addedRotations;
      }
    }
  }
  SmallVector<LayerOp> layerOps(newLayers);
  replaceRange(layering.rotations, begin, end, rotations);
  replaceRange(layering.products, begin, end, products);
  replaceRange(layering.layerOf, begin, end, layerOf);
  replaceRange(layering.layers, firstLayer, lastLayer + 1, layers);
  replaceRange(layering.layerOps, firstLayer, lastLayer + 1, layerOps);
}

LogicalResult mlir::pbc::applyMCRWindow(func::FuncOp func,
                                        RotationLayering& layering,
                                        const MCRWindow& step,
                                        RewriterBase& rewriter,
                                        MCRPlacement place) {
  assert(layering.layerOps.size() == layering.layers.size() &&
         "the layering is the explicit layering of the function");
  ArrayRef<unsigned> windowIndices =
      getMCRWindowRotations(step.rewrite, step.window);
  // The layers that change if no Clifford rotation is absorbed: those of the
  // window and of the partners. The placement of a step with merges can also
  // extend the layers next to the window.
  unsigned firstLayer = layering.layerOf[windowIndices.front()];
  unsigned lastLayer = layering.layerOf[windowIndices.back()];
  for (const auto& [position, partnerIndex] : step.merges) {
    firstLayer = std::min(firstLayer, layering.layerOf[partnerIndex]);
    lastLayer = std::max(lastLayer, layering.layerOf[partnerIndex]);
  }
  if (!step.merges.empty()) {
    firstLayer -= firstLayer > 0 ? 1 : 0;
    lastLayer += lastLayer + 1 < layering.layers.size() ? 1 : 0;
  }
  // The operations around these layers, which stay. The first one is null if
  // the body starts with a layer.
  Operation* before = layering.layerOps[firstLayer]->getPrevNode();
  Operation* after = layering.layerOps[lastLayer]->getNextNode();

  exposeMCRWindow(layering, step, rewriter);
  const SmallVector<PPROp, 4> window = llvm::map_to_vector(
      windowIndices, [&](unsigned index) { return layering.rotations[index]; });
  // The non-Clifford rotations of the result in their new order, and the
  // Clifford rotation of a split.
  SmallVector<PPROp, 5> resultRotations;
  PPROp clifford;
  // The axis of the pad and the compensation of a padded step.
  std::optional<PauliString> padAxis;
  bool padsBefore = false;
  switch (step.rewrite) {
  case MCRRewrite::Standard:
  case MCRRewrite::Endpoint: {
    const FailureOr<MultiProductRewrite> result =
        step.rewrite == MCRRewrite::Standard
            ? applyStandardMCR(window[0], window[1], window[2], window[3],
                               rewriter)
            : applyEndpointMCR(window[0], window[1], window[2], window[3],
                               rewriter);
    if (failed(result)) {
      return failure();
    }
    resultRotations.append(result->rotations.begin(), result->rotations.end());
    clifford = result->clifford;
    break;
  }
  case MCRRewrite::Padded: {
    padAxis = getMCRPadAxis(layering, step.window);
    assert(padAxis && "the step matches a padded window");
    padsBefore = padsMCRWindowBefore(layering, step.window);
    const FailureOr<PaddedMultiProductRewrite> result =
        applyPaddedStandardMCR(window[0], window[1], window[2], rewriter);
    if (failed(result)) {
      return failure();
    }
    resultRotations.append(result->rotations.begin(), result->rotations.end());
    break;
  }
  }
  assert(bool(clifford) == step.splits &&
         "the rewrite selects the case of the match");

  // The rewrite keeps the axes of the window rotations and changes only
  // signs. The split rotation is at window position 0. The pad and the
  // compensation have the axis `padAxis`.
  auto productAt = [&](unsigned position) {
    return position < windowIndices.size()
               ? &layering.products[windowIndices[position]]
               : &*padAxis;
  };
  SmallVector<MCRRunRotation, 5> run;
  if (clifford != nullptr) {
    run.push_back({clifford, productAt(0)});
  }
  SmallVector<PPROp, 5> newRotationAt(resultRotations.size());
  for (auto [position, rotation] : llvm::zip_equal(
           getMCRResultOrder(step.rewrite, padsBefore), resultRotations)) {
    newRotationAt[position] = rotation;
    run.push_back({rotation, productAt(position)});
  }
  place(run);

  // Each merge replaces its own two rotations. The sum takes the place of a
  // rotation with the same axis, so every rotation between the members of
  // another pair still commutes with that pair's axis. The rotations of the
  // layers up to that of the first window rotation precede the window, and
  // the others follow it. This holds for the partners of the pad and the
  // compensation too, because every partner is a rotation of the layering.
  const unsigned windowLayer = layering.layerOf[windowIndices.front()];
  SmallVector<PPROp> cliffords;
  if (clifford != nullptr) {
    cliffords.push_back(clifford);
  }
  for (const auto& [position, partnerIndex] : step.merges) {
    PPROp rotation = newRotationAt[position];
    PPROp partner = layering.rotations[partnerIndex];
    const std::array<PPROp, 2> members =
        layering.layerOf[partnerIndex] <= windowLayer
            ? std::array<PPROp, 2>{partner, rotation}
            : std::array<PPROp, 2>{rotation, partner};
    const AngleSum sum = sumAngles(members);
    // Two π/8 rotations sum to ±π/4 or to nothing.
    assert(sum.nonClifford.empty() && !sum.negates &&
           "two pi_8 rotations merge into a Clifford rotation or cancel");
    if (PPROp remainder = mergeRotationGroup(members, sum, rewriter)) {
      cliffords.push_back(remainder);
    }
  }
  if (cliffords.empty()) {
    auto collectChangedLayers = [&] {
      SmallVector<LayerOp> layers;
      for (Operation* op = before != nullptr ? before->getNextNode()
                                             : &func.getBody().front().front();
           op != after; op = op->getNextNode()) {
        layers.push_back(cast<LayerOp>(op));
      }
      return layers;
    };
    // Only merges can leave empty layers and idle wires.
    if (!step.merges.empty()) {
      pruneLayers(collectChangedLayers(), rewriter);
    }
    updateMCRLayers(layering, firstLayer, lastLayer, collectChangedLayers(),
                    windowIndices, run);
    return success();
  }

  // The function absorbs the last Clifford rotation first. In the split case
  // of EndpointMCR, the sum of D and its partner can precede the Clifford
  // rotation of the split.
  if (failed(absorbCliffordRotations(cliffords, rewriter))) {
    return failure();
  }
  // Absorption conjugates later rotations and can replace every later layer.
  pruneLayers(func, rewriter);
  auto updated = computeRotationLayering(func, LayeringKind::Explicit);
  if (failed(updated)) {
    return failure();
  }
  layering = std::move(*updated);
  return success();
}
