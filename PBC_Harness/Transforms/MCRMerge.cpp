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

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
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
  /// rotation of the result of the rewrite.
  unsigned rotation;
};

/// The order of all rotations that a step executes before the rewrite.
struct MCRStepOrder {
  /// Indices into `RotationLayering::rotations`.
  SmallVector<unsigned> rotations;
  /// The position of the first window rotation in `rotations`. The window
  /// rotations follow there in parameter order.
  size_t windowStart = 0;
};

} // namespace

/// Returns the rotations of @p window, without the unused position of a
/// padded step.
static ArrayRef<unsigned> getMCRWindow(MCRRewrite rewrite,
                                       const std::array<unsigned, 4>& window) {
  return ArrayRef(window).take_front(rewrite == MCRRewrite::Padded ? 3 : 4);
}

/// Returns true if the pad of the padded window @p window goes before the
/// window, that is, if `S` is in the layer before `P` and `Q`.
static bool padsMCRWindowBefore(const RotationLayering& layering,
                                const std::array<unsigned, 4>& window) {
  return layering.layerOf[window[0]] != layering.layerOf[window[1]];
}

/// Returns the window positions of the non-Clifford rotations of the result
/// of @p rewrite, in the order of `MultiProductRewrite::rotations` or
/// `PaddedMultiProductRewrite::rotations`.
///
/// In StandardMCR and EndpointMCR, the split rotation is at window position
/// 0, and the Clifford rotation of a split comes first. In a padded step,
/// position 3 is the pad `X` and position 4 the compensation `Y`.
///
/// \param padsBefore For a padded step, true if `S` is the first window
///                   rotation (`padsMCRWindowBefore`).
static ArrayRef<unsigned> getMCRResultOrder(MCRRewrite rewrite,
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
  ArrayRef<unsigned> rotations = getMCRWindow(rewrite, window);
  for (auto [position, index] : llvm::enumerate(rotations)) {
    if (index >= layering.rotations.size() ||
        getMCRExponent(layering, index) != MCR_PI_8_EXPONENT ||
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
  // D = σ·ABC for the signed axes, with σ = s_D·s·s_A·s_B·s_C.
  bool negative = *sign == Sign::Minus;
  for (const unsigned index : roles) {
    PPROp rotation = layering.rotations[index];
    negative = negative != (rotation.getSign() == Sign::Minus);
  }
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

/// Returns the order of all rotations in which @p window is contiguous.
///
/// The layers follow in order, each in program order. The window starts after
/// the other rotations of the layer of its first rotation, and its rotations
/// leave their places in their layers. The window rotations of a later layer
/// therefore move only before the other rotations of that layer, which
/// commute with them.
static MCRStepOrder buildMCRStepOrder(const RotationLayering& layering,
                                      ArrayRef<unsigned> window) {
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

std::optional<MCRMergeStep> matchMCRExchange(const RotationLayering& layering,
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
  return MCRMergeStep{
      .rewrite = rewrite,
      .window = window,
      .splits = *splits,
      .merges = {},
  };
}

std::optional<MCRMergeStep> matchMCRMergeStep(const RotationLayering& layering,
                                              MCRRewrite rewrite,
                                              std::array<unsigned, 4> window) {
  bool splits = false;
  bool padsBefore = false;
  // The axis of the pad and the compensation of a padded step.
  std::optional<PauliString> padAxis;
  if (rewrite == MCRRewrite::Padded) {
    if (!hasMCRWindowLayers(layering, rewrite, window)) {
      return std::nullopt;
    }
    padAxis = getMCRPadAxis(layering, window);
    if (!padAxis) {
      return std::nullopt;
    }
    padsBefore = padsMCRWindowBefore(layering, window);
  } else {
    const std::optional<MCRMergeStep> exchange =
        matchMCRExchange(layering, rewrite, window);
    if (!exchange) {
      return std::nullopt;
    }
    splits = exchange->splits;
  }

  // The order of the step with the window replaced by the result of the
  // rewrite.
  ArrayRef<unsigned> windowRotations = getMCRWindow(rewrite, window);
  const MCRStepOrder order = buildMCRStepOrder(layering, windowRotations);
  SmallVector<MCRScanItem> items;
  items.reserve(order.rotations.size() + 2);
  auto addRotation = [&](unsigned index) {
    items.push_back({
        .product = &layering.products[index],
        .exponent = getMCRExponent(layering, index),
        .rotation = index,
    });
  };
  // Positions beyond the window rotations are the pad and the compensation.
  auto addResult = [&](unsigned position, uint64_t exponent) {
    items.push_back({
        .product = position < windowRotations.size()
                       ? &layering.products[windowRotations[position]]
                       : &*padAxis,
        .exponent = exponent,
        .rotation = NO_MCR_ROTATION,
    });
  };
  for (const unsigned index :
       ArrayRef(order.rotations).take_front(order.windowStart)) {
    addRotation(index);
  }
  if (splits) {
    addResult(0, /*exponent=*/2);
  }
  const size_t resultStart = items.size();
  ArrayRef<unsigned> resultOrder = getMCRResultOrder(rewrite, padsBefore);
  for (const unsigned position : resultOrder) {
    addResult(position, MCR_PI_8_EXPONENT);
  }
  for (const unsigned index :
       ArrayRef(order.rotations)
           .drop_front(order.windowStart + windowRotations.size())) {
    addRotation(index);
  }

  // Scan in both directions from each non-Clifford rotation of the result. A
  // scan toward the other pair stops at a rotation of that pair, in the
  // window. In the split case of StandardMCR, the Clifford rotation of A
  // also stops the scans from C and D. So only scans away from the other pair
  // can find partners, and before the rewrite, these scans stopped in the
  // window. In a padded step, `X` and `Y` anticommute with `P` and `Q`, so
  // only the scans from `Y` away from the window, from `X` past `S`, and from
  // `S` away from `P` and `Q` can find partners.
  MCRMergeStep step{
      .rewrite = rewrite,
      .window = window,
      .splits = splits,
      .merges = {},
  };
  for (auto [offset, position] : llvm::enumerate(resultOrder)) {
    for (const bool forward : {false, true}) {
      if (const auto partner =
              findMCRPartner(items, resultStart + offset, forward)) {
        // Only `X` and `Y` share an axis, and their scans that can find a
        // partner go in opposite directions.
        assert(llvm::none_of(step.merges,
                             [&](const auto& merge) {
                               return merge.second == *partner;
                             }) &&
               "each partner merges with one rotation of the result");
        step.merges.emplace_back(position, *partner);
      }
    }
  }
  // The pad and the compensation add two π/8 rotations, so a padded step
  // needs two merges to remove two π/8 rotations.
  const size_t minMerges = rewrite == MCRRewrite::Padded ? 2 : 1;
  if (step.merges.size() < minMerges) {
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

/// Returns the first padded MCR merge step of @p layering in the search
/// order of `findMCRMergeStep`.
static std::optional<MCRMergeStep>
findPaddedMCRMergeStep(const RotationLayering& layering) {
  const auto& layers = layering.layers;
  auto isPi8 = [&](unsigned index) {
    return getMCRExponent(layering, index) == MCR_PI_8_EXPONENT;
  };
  // S must anticommute with P and Q.
  auto anticommutes = [&](unsigned s, unsigned other) {
    return layering.products[s].anticommutes(layering.products[other]);
  };
  for (size_t level = 0; level + 1 < layers.size(); ++level) {
    ArrayRef<unsigned> first = layers[level];
    ArrayRef<unsigned> second = layers[level + 1];
    // S in layer ℓ, P and Q in layer ℓ+1.
    for (const unsigned s : first) {
      if (!isPi8(s)) {
        continue;
      }
      for (size_t i = 0; i < second.size(); ++i) {
        const unsigned p = second[i];
        if (!isPi8(p) || !anticommutes(s, p)) {
          continue;
        }
        for (const unsigned q : second.drop_front(i + 1)) {
          if (!isPi8(q) || !anticommutes(s, q)) {
            continue;
          }
          if (auto step = matchMCRMergeStep(layering, MCRRewrite::Padded,
                                            {s, p, q, NO_MCR_ROTATION})) {
            return step;
          }
        }
      }
    }
    // P and Q in layer ℓ, S in layer ℓ+1.
    for (size_t i = 0; i < first.size(); ++i) {
      for (size_t j = i + 1; j < first.size(); ++j) {
        const unsigned p = first[i];
        const unsigned q = first[j];
        if (!isPi8(p) || !isPi8(q)) {
          continue;
        }
        for (const unsigned s : second) {
          if (!isPi8(s) || !anticommutes(s, p) || !anticommutes(s, q)) {
            continue;
          }
          if (auto step = matchMCRMergeStep(layering, MCRRewrite::Padded,
                                            {p, q, s, NO_MCR_ROTATION})) {
            return step;
          }
        }
      }
    }
  }
  return std::nullopt;
}

/// The function that `findMCRWindowAtLevel` calls for each window: it returns
/// the step of the window, or `std::nullopt` to continue the search.
using MCRWindowMatcher =
    function_ref<std::optional<MCRMergeStep>(const std::array<unsigned, 4>&)>;

/// Returns the first window of @p rewrite at @p level that @p match accepts,
/// in the search order of `findMCRMergeStep`.
///
/// The windows of StandardMCR have `A` and `B` in layer @p level and `C` and
/// `D` in the next layer. The windows of EndpointMCR have `C` in layer
/// @p level, the two members of the next layer as `A` and `B`, and `D` in the
/// layer after it. The function calls @p match only for windows of π/8
/// rotations in which `C` anticommutes with `A` and `B` and `D` has the axis
/// of `ABC`.
static std::optional<MCRMergeStep>
findMCRWindowAtLevel(const RotationLayering& layering, MCRRewrite rewrite,
                     size_t level, MCRWindowMatcher match) {
  assert(rewrite != MCRRewrite::Padded && "padded windows have no D");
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

  if (rewrite == MCRRewrite::Standard) {
    if (level + 1 >= layers.size()) {
      return std::nullopt;
    }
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
          const auto d = findMCRFourthRotation(byAxis, ab, layering.products[c],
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
  if (!isPi8(a) || !isPi8(b)) {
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

std::optional<MCRMergeStep> findMCRMergeStep(const RotationLayering& layering,
                                             const MCRMergeOptions& options) {
  for (size_t level = 0; level + 1 < layering.layers.size(); ++level) {
    for (const auto [enabled, rewrite] : {
             std::pair{options.standard, MCRRewrite::Standard},
             std::pair{options.endpoint, MCRRewrite::Endpoint},
         }) {
      if (!enabled) {
        continue;
      }
      if (auto step = findMCRWindowAtLevel(
              layering, rewrite, level,
              [&](const std::array<unsigned, 4>& window) {
                return matchMCRMergeStep(layering, rewrite, window);
              })) {
        return step;
      }
    }
  }
  if (options.padded) {
    return findPaddedMCRMergeStep(layering);
  }
  return std::nullopt;
}

std::optional<MCRMergeStep> findMCRExchange(const RotationLayering& layering,
                                            MCRRewrite rewrite, size_t level) {
  if (rewrite == MCRRewrite::Padded) {
    return std::nullopt;
  }
  return findMCRWindowAtLevel(
      layering, rewrite, level, [&](const std::array<unsigned, 4>& window) {
        return matchMCRExchange(layering, rewrite, window);
      });
}

//===----------------------------------------------------------------------===//
// Step
//===----------------------------------------------------------------------===//

/// Makes the window of @p step contiguous in the order of `buildMCRStepOrder`.
///
/// Splits each layer of the window so that each window rotation gets its own
/// layer, in the parameter order of the rewrite: at the end of the layer of
/// the first window rotation, and at the start of the later layers. Then
/// inlines these one-member layers. The layers are consecutive, so the window
/// rotations are then contiguous. The rotations keep their handles.
static void exposeMCRWindow(const RotationLayering& layering,
                            const MCRMergeStep& step, RewriterBase& rewriter) {
  ArrayRef<unsigned> window = getMCRWindow(step.rewrite, step.window);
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

namespace {

/// A rotation of the result of a rewrite, with its Pauli product.
struct MCRRunRotation {
  PPROp rotation;
  const PauliString* product;
};

} // namespace

/// Returns true if @p product commutes with each of @p others.
static bool commutesWithAllMCR(const PauliString& product,
                               ArrayRef<const PauliString*> others) {
  return llvm::none_of(others, [&](const PauliString* other) {
    return product.anticommutes(*other);
  });
}

/// Puts the rotations of @p run, the result of a rewrite, into layers.
///
/// @p run lies flat between two layers or at the end of the layers. The
/// longest prefix of non-Clifford rotations that commute with each other and
/// with each member of the layer before the run joins that layer at its end.
/// Of the rest, the longest such suffix for the layer after the run joins
/// that layer at its start. Each maximal run of the remaining non-Clifford
/// rotations that commute in pairs becomes a new layer, as in Litinski's
/// naive partition. The Clifford rotation of a split stays where it is. The
/// order of the rotations does not change, so the layering stays valid.
static void placeMCRRun(ArrayRef<MCRRunRotation> run,
                        const RotationLayering& layering,
                        RewriterBase& rewriter) {
  DenseMap<Operation*, unsigned> indexOf;
  for (auto [index, rotation] : llvm::enumerate(layering.rotations)) {
    indexOf[rotation] = static_cast<unsigned>(index);
  }
  // The products of the members of a layer, which the rewrite does not
  // change.
  auto productsOf = [&](LayerOp layer) {
    return llvm::map_to_vector(layer.getMembers(), [&](PPROp member) {
      return &layering.products[indexOf.at(member)];
    });
  };
  // Returns the length of the longest run at the start of `rotations` of
  // non-Clifford rotations that commute in pairs and with `group`.
  auto countJoining = [](const auto& rotations,
                         SmallVector<const PauliString*> group) {
    size_t count = 0;
    for (MCRRunRotation item : rotations) {
      if (item.rotation.isClifford() ||
          !commutesWithAllMCR(*item.product, group)) {
        break;
      }
      group.push_back(item.product);
      ++count;
    }
    return count;
  };

  // Decide the prefix and the suffix before any change.
  auto previous =
      dyn_cast_if_present<LayerOp>(run.front().rotation->getPrevNode());
  auto next = dyn_cast_if_present<LayerOp>(run.back().rotation->getNextNode());
  const size_t begin = previous ? countJoining(run, productsOf(previous)) : 0;
  const size_t end =
      run.size() - (next ? countJoining(llvm::reverse(run.drop_front(begin)),
                                        productsOf(next))
                         : 0);

  auto rotationsOf = [](ArrayRef<MCRRunRotation> items) {
    return llvm::map_to_vector(
        items, [](const MCRRunRotation& item) { return item.rotation; });
  };
  // The members of a layer are contiguous after inlining, and the layer is a
  // neighbour of the run.
  auto group = [&](ArrayRef<PPROp> members) {
    [[maybe_unused]] auto layer = groupLayer(members, rewriter);
    assert(succeeded(layer) && "the members are contiguous non-Clifford "
                               "rotations");
  };
  if (begin > 0) {
    SmallVector<PPROp> members = inlineLayer(previous, rewriter);
    llvm::append_range(members, rotationsOf(run.take_front(begin)));
    group(members);
  }
  if (end < run.size()) {
    SmallVector<PPROp> members = rotationsOf(run.drop_front(end));
    llvm::append_range(members, inlineLayer(next, rewriter));
    group(members);
  }
  SmallVector<PPROp> current;
  SmallVector<const PauliString*> currentProducts;
  auto flush = [&] {
    if (!current.empty()) {
      group(current);
    }
    current.clear();
    currentProducts.clear();
  };
  for (MCRRunRotation item : run.slice(begin, end - begin)) {
    if (item.rotation.isClifford()) {
      flush();
      continue;
    }
    if (!commutesWithAllMCR(*item.product, currentProducts)) {
      flush();
    }
    current.push_back(item.rotation);
    currentProducts.push_back(item.product);
  }
  flush();
}

/// Puts the rotations of the result of a rewrite into layers without changing
/// their order. The result lies flat where the window was.
using MCRPlacement = function_ref<void(ArrayRef<MCRRunRotation>)>;

/// Applies @p step to the layers of @p func as `applyMCRMergeStep` describes
/// it, with @p place in place of its placement.
static LogicalResult applyMCRWindow(func::FuncOp func,
                                    const RotationLayering& layering,
                                    const MCRMergeStep& step,
                                    RewriterBase& rewriter,
                                    MCRPlacement place) {
  assert(layering.layerOps.size() == layering.layers.size() &&
         "the layering is the explicit layering of the function");
  exposeMCRWindow(layering, step, rewriter);
  ArrayRef<unsigned> windowIndices = getMCRWindow(step.rewrite, step.window);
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
  // The function absorbs the last Clifford rotation first. In the split case
  // of EndpointMCR, the sum of D and its partner can precede the Clifford
  // rotation of the split.
  if (failed(absorbCliffordRotations(cliffords, rewriter))) {
    return failure();
  }
  pruneLayers(func, rewriter);
  return success();
}

LogicalResult applyMCRMergeStep(func::FuncOp func,
                                const RotationLayering& layering,
                                const MCRMergeStep& step,
                                RewriterBase& rewriter) {
  return applyMCRWindow(func, layering, step, rewriter,
                        [&](ArrayRef<MCRRunRotation> run) {
                          placeMCRRun(run, layering, rewriter);
                        });
}

/// Puts the rotations of @p run, the result of an exchange, into layers as a
/// sweep needs them.
///
/// The non-Clifford rotations of @p run form maximal runs of rotations that
/// commute in pairs: `C', D'` and `A', B'` for StandardMCR, and `D'`, `A', B'`,
/// and `C'` for EndpointMCR. Each run becomes a new layer, except the last
/// one, the trailing rotations: they join the remainder at its start if they
/// commute with each of its members. The remainder is the layer of the other
/// members of the last window layer, which directly follows @p run. The
/// Clifford rotation of a split stays where it is. No rotation joins the layer
/// before @p run, and the trailing rotations never join a layer that was not
/// in the window.
///
/// \param remainder The products of the members of the remainder. Empty if
///                  the last window layer has no other members.
/// \returns True if the remainder is not empty and the trailing rotations do
///          not join it.
static bool placeMCRExchangeRun(ArrayRef<MCRRunRotation> run,
                                ArrayRef<const PauliString*> remainder,
                                RewriterBase& rewriter) {
  SmallVector<SmallVector<MCRRunRotation, 2>, 3> runs;
  SmallVector<const PauliString*, 2> currentProducts;
  for (MCRRunRotation item : run) {
    if (item.rotation.isClifford()) {
      continue;
    }
    if (runs.empty() || !commutesWithAllMCR(*item.product, currentProducts)) {
      runs.emplace_back();
      currentProducts.clear();
    }
    runs.back().push_back(item);
    currentProducts.push_back(item.product);
  }
  assert(!runs.empty() && "an exchange has non-Clifford rotations");

  auto rotationsOf = [](ArrayRef<MCRRunRotation> items) {
    return llvm::map_to_vector(
        items, [](const MCRRunRotation& item) { return item.rotation; });
  };
  // The members of a layer are contiguous: the Clifford rotation of a split
  // comes first in the run, and the remainder directly follows it.
  auto group = [&](ArrayRef<PPROp> members) {
    [[maybe_unused]] auto layer = groupLayer(members, rewriter);
    assert(succeeded(layer) && "the members are contiguous non-Clifford "
                               "rotations");
  };
  const bool joins = !remainder.empty() &&
                     llvm::all_of(runs.back(), [&](const MCRRunRotation& item) {
                       return commutesWithAllMCR(*item.product, remainder);
                     });
  LayerOp remainderOp;
  if (joins) {
    remainderOp = cast<LayerOp>(runs.back().back().rotation->getNextNode());
  }
  for (ArrayRef<MCRRunRotation> leading : ArrayRef(runs).drop_back()) {
    group(rotationsOf(leading));
  }
  SmallVector<PPROp> trailing = rotationsOf(runs.back());
  if (joins) {
    llvm::append_range(trailing, inlineLayer(remainderOp, rewriter));
  }
  group(trailing);
  return !remainder.empty() && !joins;
}

FailureOr<MCRExchangePlacement>
applyMCRExchange(func::FuncOp func, const RotationLayering& layering,
                 const MCRMergeStep& step, RewriterBase& rewriter) {
  assert(step.rewrite != MCRRewrite::Padded && step.merges.empty() &&
         "an exchange is a StandardMCR or EndpointMCR window without merges");
  const bool standard = step.rewrite == MCRRewrite::Standard;
  // StandardMCR has A, B in its first layer and C, D in its last. EndpointMCR
  // has C in its first layer and D in its last.
  const unsigned firstLayer = layering.layerOf[step.window.front()];
  const unsigned lastLayer = layering.layerOf[step.window.back()];
  // The window rotations of the first layer, which become the trailing
  // rotations, and those of the last layer.
  const size_t numAtEnd = standard ? 2 : 1;
  // The other members of the first window layer stay a layer before the
  // window if there are any.
  const bool keepsFirstRest = layering.layers[firstLayer].size() > numAtEnd;
  SmallVector<const PauliString*> remainder;
  for (const unsigned index : layering.layers[lastLayer]) {
    if (!llvm::is_contained(step.window, index)) {
      remainder.push_back(&layering.products[index]);
    }
  }

  bool remainderSeparate = false;
  if (failed(applyMCRWindow(
          func, layering, step, rewriter, [&](ArrayRef<MCRRunRotation> run) {
            remainderSeparate = placeMCRExchangeRun(run, remainder, rewriter);
          }))) {
    return failure();
  }

  // Before the trailing layer come the rest of the first layer, if any, and
  // the layer C', D' of StandardMCR or the layers D' and A', B' of
  // EndpointMCR. Placement adds only layers with members, and absorption and
  // `pruneLayers` remove none of them.
  const MCRExchangePlacement placement{
      .trailingLayer =
          firstLayer + (keepsFirstRest ? 1U : 0U) + (standard ? 1U : 2U),
      .remainderSeparate = remainderSeparate,
  };
  assert([&] {
    auto after = computeRotationLayering(func, LayeringKind::Explicit);
    if (failed(after)) {
      return false;
    }
    const size_t numLayers = layering.layers.size() + (keepsFirstRest ? 1 : 0) +
                             (remainderSeparate ? 1 : 0);
    const size_t numTrailing =
        numAtEnd + (remainderSeparate ? 0 : remainder.size());
    return after->layers.size() == numLayers &&
           after->layers[placement.trailingLayer].size() == numTrailing &&
           after->layers[placement.trailingLayer - 1].size() == 2;
  }() && "the trailing layer follows from the layering before the exchange");
  return placement;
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
  // Check the input before any change, because there is no copy to restore,
  // and group a flat function.
  IRRewriter rewriter(func.getContext());
  auto grouped = ensureLayeredNormalForm(func, rewriter);
  if (failed(grouped)) {
    return failure();
  }
  counts.numRegroups = *grouped ? 1 : 0;
  // Grouping changes neither the rotations nor their fixed point.
  auto before = computeRotationLayering(func);
  if (failed(before)) {
    return failure();
  }
  counts.numRotationsBefore = before->rotations.size();
  counts.numLayersBefore = before->layers.size();

  // Padded steps come last, so they are not part of the first search.
  MCRMergeOptions unpadded = options;
  unpadded.padded = false;
  auto applyStep = [&](const RotationLayering& layering,
                       const MCRMergeStep& step) {
    if (failed(applyMCRMergeStep(func, layering, step, rewriter))) {
      return failure();
    }
    switch (step.rewrite) {
    case MCRRewrite::Standard:
      ++counts.numStandardSteps;
      break;
    case MCRRewrite::Endpoint:
      ++counts.numEndpointSteps;
      break;
    case MCRRewrite::Padded:
      ++counts.numPaddedSteps;
      break;
    }
    counts.numSplits += step.splits ? 1 : 0;
    counts.numStepMerges += step.merges.size();
    return success();
  };

  // Each merge removes a non-Clifford rotation, each step removes at least
  // two π/8 rotations, and a regroup that changes the IR follows a merge or a
  // step, except for the first one. So the loop ends.
  while (true) {
    LayerReductionCounts reduction;
    if (failed(mergeWithinLayers(func, rewriter, reduction))) {
      return failure();
    }
    counts.numPlainMerges += reduction.numMerges;
    auto layering = computeRotationLayering(func, LayeringKind::Explicit);
    if (failed(layering)) {
      return failure();
    }
    if (const std::optional<MCRMergeStep> step =
            findMCRMergeStep(*layering, unpadded)) {
      if (failed(applyStep(*layering, *step))) {
        return failure();
      }
      continue;
    }
    // No merge and no unpadded step applies to the layers of the IR. If they
    // are not the fixed point, search the fixed point.
    auto regrouped = regroupLayers(func, rewriter);
    if (failed(regrouped)) {
      return failure();
    }
    if (*regrouped) {
      ++counts.numRegroups;
      continue;
    }
    // The layers are the fixed point, and `layering` is still valid. Padded
    // steps are the last choice.
    if (options.padded) {
      const MCRMergeOptions paddedOnly = {
          .standard = false,
          .endpoint = false,
          .padded = true,
      };
      if (const std::optional<MCRMergeStep> step =
              findMCRMergeStep(*layering, paddedOnly)) {
        if (failed(applyStep(*layering, *step))) {
          return failure();
        }
        continue;
      }
    }
    counts.numRotationsAfter = layering->rotations.size();
    counts.numLayersAfter = layering->layers.size();
    break;
  }
  assert(succeeded(verifyLayeredNormalForm(func)) &&
         "the result is in layered normal form");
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
      } else if (rewrite == "padded") {
        options.padded = true;
      } else {
        getOperation().emitError("pbc-mcr-merge has no rewrite '")
            << rewrite
            << "'; the option rewrites accepts standard, endpoint, and padded";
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
      numPaddedSteps += counts->numPaddedSteps;
      numSplits += counts->numSplits;
      numStepMerges += counts->numStepMerges;
      numPlainMerges += counts->numPlainMerges;
      numRegroups += counts->numRegroups;
    }
    if (!succeededAll) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::pbc
