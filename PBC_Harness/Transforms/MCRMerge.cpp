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
#include "IR/PBCOps.h"
#include "Transforms/LayerEditing.h"
#include "Transforms/MCRWindows.h"
#include "Transforms/Passes.h"
#include "Transforms/ReduceLayers.h"

#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>

namespace mlir::pbc {
#define GEN_PASS_DEF_MERGEWITHMCR
#include "Transforms/Passes.h.inc"
} // namespace mlir::pbc

using namespace mlir;
using namespace mlir::pbc;

//===----------------------------------------------------------------------===//
// Matching
//===----------------------------------------------------------------------===//

/// Scans in one direction from rotation @p from of @p result for a partner.
///
/// The scan walks the order of the step, in which @p result replaces the
/// contiguous window. The layers follow in order, each in program order. The
/// rotations of @p window leave their places in their layers, and @p result
/// comes after the other rotations of the layer of the first window rotation.
/// The window rotations of a later layer therefore move only before the other
/// rotations of that layer, which commute with them. No window rotation is in
/// a layer before that of the first one.
///
/// The scan stops at the first rotation that anticommutes with the rotation at
/// @p from. The first rotation with the same axis before that point is the
/// partner if it is a π/8 rotation of the layering. A rotation of @p result
/// can stop the scan, but is never a partner.
///
/// \param window The window rotations, as indices into
///               `RotationLayering::rotations`.
/// \param result The axes of the result of the rewrite, in its order. They
///               include the Clifford rotation of a split.
/// \returns The index of the partner in `RotationLayering::rotations`, or
///          `std::nullopt` if there is none.
static std::optional<unsigned>
findMCRPartner(const RotationLayering& layering, ArrayRef<unsigned> window,
               ArrayRef<const PauliString*> result, size_t from, bool forward) {
  const PauliString& axis = *result[from];
  // The rest of the result comes first. A rotation with the same axis there
  // also ends the scan without a partner.
  if (llvm::any_of(forward ? result.drop_front(from + 1)
                           : result.take_front(from),
                   [&](const PauliString* product) {
                     return product->anticommutes(axis) || *product == axis;
                   })) {
    return std::nullopt;
  }
  // The layers on the scanned side of the result. A backward scan reads the
  // layers and their members in reverse.
  const size_t numLayersBefore = layering.layerOf[window.front()] + 1;
  ArrayRef<SmallVector<unsigned>> layers = layering.layers;
  layers = forward ? layers.drop_front(numLayersBefore)
                   : layers.take_front(numLayersBefore);
  for (size_t i = 0; i < layers.size(); ++i) {
    ArrayRef<unsigned> layer = layers[forward ? i : layers.size() - 1 - i];
    for (size_t j = 0; j < layer.size(); ++j) {
      const unsigned index = layer[forward ? j : layer.size() - 1 - j];
      if (llvm::is_contained(window, index)) {
        continue;
      }
      const PauliString& product = layering.products[index];
      if (product.anticommutes(axis)) {
        return std::nullopt;
      }
      if (product == axis) {
        return isMCRPi8(layering, index) ? std::optional(index) : std::nullopt;
      }
    }
  }
  return std::nullopt;
}

std::optional<MCRWindow>
mlir::pbc::matchMCRMergeStep(const RotationLayering& layering,
                             MCRRewrite rewrite,
                             std::array<unsigned, 4> window) {
  bool splits = false;
  bool padsBefore = false;
  // The axis of the pad and the compensation of a padded step.
  std::optional<PauliString> padAxis;
  if (rewrite == MCRRewrite::Padded) {
    padAxis = matchMCRPaddedWindow(layering, window);
    if (!padAxis) {
      return std::nullopt;
    }
    padsBefore = padsMCRWindowBefore(layering, window);
  } else {
    const std::optional<MCRWindow> exchange =
        matchMCRExchange(layering, rewrite, window);
    if (!exchange) {
      return std::nullopt;
    }
    splits = exchange->splits;
  }

  // The axes of the result of the rewrite, in its order. The Clifford rotation
  // of a split comes first.
  ArrayRef<unsigned> windowRotations = getMCRWindowRotations(rewrite, window);
  SmallVector<const PauliString*, 5> result;
  if (splits) {
    result.push_back(&layering.products[windowRotations.front()]);
  }
  const size_t resultStart = result.size();
  ArrayRef<unsigned> resultOrder = getMCRResultOrder(rewrite, padsBefore);
  for (const unsigned position : resultOrder) {
    // Positions beyond the window rotations are the pad and the compensation.
    result.push_back(position < windowRotations.size()
                         ? &layering.products[windowRotations[position]]
                         : &*padAxis);
  }

  // Scan in both directions from each non-Clifford rotation of the result. A
  // scan toward the other pair stops at a rotation of that pair, in the
  // window. In the split case of StandardMCR, the Clifford rotation of A
  // also stops the scans from C and D. So only scans away from the other pair
  // can find partners, and before the rewrite, these scans stopped in the
  // window. In a padded step, `X` and `Y` anticommute with `P` and `Q`, so
  // only the scans from `Y` away from the window, from `X` past `S`, and from
  // `S` away from `P` and `Q` can find partners.
  MCRWindow step{
      .rewrite = rewrite,
      .window = window,
      .splits = splits,
      .merges = {},
  };
  for (auto [offset, position] : llvm::enumerate(resultOrder)) {
    for (const bool forward : {false, true}) {
      if (const auto partner = findMCRPartner(layering, windowRotations, result,
                                              resultStart + offset, forward)) {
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

/// Returns the first padded MCR merge step of @p layering in the search
/// order of `findMCRMergeStep`.
static std::optional<MCRWindow>
findPaddedMCRMergeStep(const RotationLayering& layering) {
  const auto& layers = layering.layers;
  // S must anticommute with P and Q.
  auto anticommutes = [&](unsigned s, unsigned other) {
    return layering.products[s].anticommutes(layering.products[other]);
  };
  for (size_t level = 0; level + 1 < layers.size(); ++level) {
    ArrayRef<unsigned> first = layers[level];
    ArrayRef<unsigned> second = layers[level + 1];
    // S in layer ℓ, P and Q in layer ℓ+1.
    for (const unsigned s : first) {
      if (!isMCRPi8(layering, s)) {
        continue;
      }
      for (size_t i = 0; i < second.size(); ++i) {
        const unsigned p = second[i];
        if (!isMCRPi8(layering, p) || !anticommutes(s, p)) {
          continue;
        }
        for (const unsigned q : second.drop_front(i + 1)) {
          if (!isMCRPi8(layering, q) || !anticommutes(s, q)) {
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
        if (!isMCRPi8(layering, p) || !isMCRPi8(layering, q)) {
          continue;
        }
        for (const unsigned s : second) {
          if (!isMCRPi8(layering, s) || !anticommutes(s, p) ||
              !anticommutes(s, q)) {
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

std::optional<MCRWindow>
mlir::pbc::findMCRMergeStep(const RotationLayering& layering,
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

//===----------------------------------------------------------------------===//
// Step
//===----------------------------------------------------------------------===//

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
          !commutesWithAll(*item.product, group)) {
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

  // The members of a layer are contiguous after inlining, and the layer is a
  // neighbour of the run.
  if (begin > 0) {
    SmallVector<PPROp> members = inlineLayer(previous, rewriter);
    llvm::append_range(members, getMCRRunRotations(run.take_front(begin)));
    groupMCRLayer(members, rewriter);
  }
  if (end < run.size()) {
    SmallVector<PPROp> members = getMCRRunRotations(run.drop_front(end));
    llvm::append_range(members, inlineLayer(next, rewriter));
    groupMCRLayer(members, rewriter);
  }
  SmallVector<PPROp> current;
  SmallVector<const PauliString*> currentProducts;
  auto flush = [&] {
    if (!current.empty()) {
      groupMCRLayer(current, rewriter);
    }
    current.clear();
    currentProducts.clear();
  };
  for (MCRRunRotation item : run.slice(begin, end - begin)) {
    if (item.rotation.isClifford()) {
      flush();
      continue;
    }
    if (!commutesWithAll(*item.product, currentProducts)) {
      flush();
    }
    current.push_back(item.rotation);
    currentProducts.push_back(item.product);
  }
  flush();
}

LogicalResult mlir::pbc::applyMCRMergeStep(func::FuncOp func,
                                           RotationLayering& layering,
                                           const MCRWindow& step,
                                           RewriterBase& rewriter) {
  return applyMCRWindow(func, layering, step, rewriter,
                        [&](ArrayRef<MCRRunRotation> run) {
                          placeMCRRun(run, layering, rewriter);
                        });
}

//===----------------------------------------------------------------------===//
// Strategy
//===----------------------------------------------------------------------===//

FailureOr<MCRMergeCounts>
mlir::pbc::mergeWithMCR(func::FuncOp func, const MCRMergeOptions& options) {
  MCRMergeCounts counts;
  if (func.isDeclaration()) {
    return counts;
  }
  // Check the input before any change, because there is no copy to restore,
  // and group a flat function.
  IRRewriter rewriter(func.getContext());
  if (failed(beginLayerOptimization(func, rewriter, counts))) {
    return failure();
  }

  // Padded steps come last, so they are not part of the first search.
  MCRMergeOptions unpadded = options;
  unpadded.padded = false;
  // The explicit layering of the current function. The steps and the merges
  // keep it up to date. Any other change of the layers requires a new one.
  FailureOr<RotationLayering> layering =
      computeRotationLayering(func, LayeringKind::Explicit);
  if (failed(layering)) {
    return failure();
  }
  // Layered input can have empty layers and idle wires. The first step removes
  // them from the whole function. A later step leaves none outside the layers
  // that it prunes itself.
  bool pruned = false;
  auto applyStep = [&](const MCRWindow& step) -> LogicalResult {
    if (failed(applyMCRMergeStep(func, *layering, step, rewriter))) {
      return failure();
    }
    if (!pruned) {
      pruneLayers(func, rewriter);
      layering = computeRotationLayering(func, LayeringKind::Explicit);
      if (failed(layering)) {
        return failure();
      }
      pruned = true;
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
    if (failed(mergeWithinLayers(func, *layering, rewriter, reduction))) {
      return failure();
    }
    counts.numPlainMerges += reduction.numMerges;
    if (const std::optional<MCRWindow> step =
            findMCRMergeStep(*layering, unpadded)) {
      if (failed(applyStep(*step))) {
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
      layering = computeRotationLayering(func, LayeringKind::Explicit);
      if (failed(layering)) {
        return failure();
      }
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
      if (const std::optional<MCRWindow> step =
              findMCRMergeStep(*layering, paddedOnly)) {
        if (failed(applyStep(*step))) {
          return failure();
        }
        continue;
      }
    }
    break;
  }
  if (failed(endLayerOptimization(func, counts))) {
    return failure();
  }
  return counts;
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

namespace {

struct MergeWithMCR final : pbc::impl::MergeWithMCRBase<MergeWithMCR> {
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
    auto mergeFunction = [&](func::FuncOp func) -> LogicalResult {
      auto counts = mergeWithMCR(func, options);
      if (failed(counts)) {
        return failure();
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
      return success();
    };
    if (failed(transformEachFunction(getOperation(), mergeFunction))) {
      signalPassFailure();
    }
  }
};

} // namespace
