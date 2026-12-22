/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Transforms/MCRSweep.h"

#include "mqt/Dialect/QCO/IR/QCODialect.h" // IWYU pragma: keep

#include "Analysis/Layering.h"
#include "Analysis/NormalForm.h"
#include "Analysis/PauliString.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "Transforms/LayerEditing.h"
#include "Transforms/MCRWindows.h"
#include "Transforms/Passes.h"
#include "Transforms/ReduceLayers.h"

#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <utility>

namespace mlir::pbc {
#define GEN_PASS_DEF_SWEEPWITHMCR
#include "Transforms/Passes.h.inc"
} // namespace mlir::pbc

using namespace mlir;
using namespace mlir::pbc;

//===----------------------------------------------------------------------===//
// Exchange
//===----------------------------------------------------------------------===//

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
    if (runs.empty() || !commutesWithAll(*item.product, currentProducts)) {
      runs.emplace_back();
      currentProducts.clear();
    }
    runs.back().push_back(item);
    currentProducts.push_back(item.product);
  }
  assert(!runs.empty() && "an exchange has non-Clifford rotations");

  // The members of a layer are contiguous: the Clifford rotation of a split
  // comes first in the run, and the remainder directly follows it.
  const bool joins = !remainder.empty() &&
                     llvm::all_of(runs.back(), [&](const MCRRunRotation& item) {
                       return commutesWithAll(*item.product, remainder);
                     });
  LayerOp remainderOp;
  if (joins) {
    remainderOp = cast<LayerOp>(runs.back().back().rotation->getNextNode());
  }
  for (ArrayRef<MCRRunRotation> leading : ArrayRef(runs).drop_back()) {
    groupMCRLayer(getMCRRunRotations(leading), rewriter);
  }
  SmallVector<PPROp> trailing = getMCRRunRotations(runs.back());
  if (joins) {
    llvm::append_range(trailing, inlineLayer(remainderOp, rewriter));
  }
  groupMCRLayer(trailing, rewriter);
  return !remainder.empty() && !joins;
}

/// Updates @p layering after an exchange without a split.
///
/// The exchange replaced the layers @p firstLayer to @p lastLayer of
/// @p layering with @p numNewLayers layers that hold as many rotations. The
/// function reads these layers from the IR. The other rotations of the old
/// layers keep their handles and products.
///
/// \param firstOp The first new layer. The others directly follow it.
/// \param step The window of the exchange, whose rotations are erased.
/// \param run The result of the exchange, with products from @p layering.
static void updateExchangedLayers(RotationLayering& layering,
                                  unsigned firstLayer, unsigned lastLayer,
                                  LayerOp firstOp, unsigned numNewLayers,
                                  const MCRWindow& step,
                                  ArrayRef<MCRRunRotation> run) {
  // The handles of the window rotations are not valid, and a new rotation can
  // have the address of an erased one, so the map must not contain them.
  DenseMap<Operation*, const PauliString*> productOf;
  for (unsigned layer = firstLayer; layer <= lastLayer; ++layer) {
    for (const unsigned index : layering.layers[layer]) {
      if (!llvm::is_contained(step.window, index)) {
        productOf[layering.rotations[index]] = &layering.products[index];
      }
    }
  }
  for (const MCRRunRotation& item : run) {
    productOf[item.rotation] = item.product;
  }

  // The rotations of consecutive layers have consecutive indices. The map
  // points into the old products, so the new ones replace them at the end.
  const unsigned begin = layering.layers[firstLayer].front();
  const unsigned end = layering.layers[lastLayer].back() + 1;
  SmallVector<PauliString> products;
  SmallVector<SmallVector<unsigned>> layers;
  SmallVector<LayerOp> layerOps;
  unsigned index = begin;
  Operation* op = firstOp;
  for (unsigned layer = 0; layer < numNewLayers; ++layer) {
    auto layerOp = cast<LayerOp>(op);
    layerOps.push_back(layerOp);
    layers.emplace_back();
    for (PPROp member : layerOp.getMembers()) {
      products.push_back(*productOf.at(member));
      layering.rotations[index] = member;
      layering.layerOf[index] = firstLayer + layer;
      layers.back().push_back(index);
      ++index;
    }
    op = op->getNextNode();
  }
  assert(index == end && "an exchange keeps the number of rotations");
  llvm::move(products, layering.products.begin() + begin);

  // The layers after the window keep their members and move back.
  const unsigned numAdded = numNewLayers - (lastLayer - firstLayer + 1);
  for (unsigned& layer :
       MutableArrayRef<unsigned>(layering.layerOf).drop_front(end)) {
    layer += numAdded;
  }
  auto replace = [&](auto& all, auto& replacement) {
    auto* position =
        all.erase(all.begin() + firstLayer, all.begin() + lastLayer + 1);
    all.insert(position, std::make_move_iterator(replacement.begin()),
               std::make_move_iterator(replacement.end()));
  };
  replace(layering.layers, layers);
  replace(layering.layerOps, layerOps);
}

FailureOr<MCRExchangePlacement>
mlir::pbc::applyMCRExchange(func::FuncOp func, RotationLayering& layering,
                            const MCRWindow& step, RewriterBase& rewriter) {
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
  SmallVector<MCRRunRotation, 5> result;
  if (failed(applyMCRWindow(
          func, layering, step, rewriter, [&](ArrayRef<MCRRunRotation> run) {
            remainderSeparate = placeMCRExchangeRun(run, remainder, rewriter);
            result.assign(run.begin(), run.end());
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
  if (step.splits) {
    // The absorbed Clifford rotation conjugated later rotations.
    auto updated = computeRotationLayering(func, LayeringKind::Explicit);
    if (failed(updated)) {
      return failure();
    }
    layering = std::move(*updated);
    return placement;
  }

  // The last rotation of the result is in the trailing layer, and the new
  // layers are consecutive.
  Operation* firstOp = result.back().rotation->getParentOp();
  for (unsigned layer = firstLayer; layer < placement.trailingLayer; ++layer) {
    firstOp = firstOp->getPrevNode();
  }
  const unsigned numNewLayers =
      placement.trailingLayer - firstLayer + (remainderSeparate ? 2 : 1);
  updateExchangedLayers(layering, firstLayer, lastLayer, cast<LayerOp>(firstOp),
                        numNewLayers, step, result);
  return placement;
}

//===----------------------------------------------------------------------===//
// Sweep
//===----------------------------------------------------------------------===//

/// Returns true if a member of layer @p first of @p layering has the axis of
/// a member of the next layer.
static bool sharesMCRSweepAxis(const RotationLayering& layering,
                               unsigned first) {
  if (first + 1 >= layering.layers.size()) {
    return false;
  }
  return llvm::any_of(layering.layers[first], [&](unsigned a) {
    return llvm::any_of(layering.layers[first + 1], [&](unsigned b) {
      return layering.products[a] == layering.products[b];
    });
  });
}

LogicalResult mlir::pbc::runMCRSweep(func::FuncOp func, MCRRewrite rewrite,
                                     RewriterBase& rewriter,
                                     MCRSweepCounts& counts) {
  assert(rewrite != MCRRewrite::Padded && "a sweep does not pad");
  const bool standard = rewrite == MCRRewrite::Standard;
  // A StandardMCR window spans two layers and an EndpointMCR window three.
  const size_t width = standard ? 2 : 3;
  // An exchange without a split does not prune, so that the handles of the
  // other layers stay valid.
  pruneLayers(func, rewriter);
  auto layering = computeRotationLayering(func, LayeringKind::Explicit);
  if (failed(layering)) {
    return failure();
  }
  // The levels of the pairs that the merge guard skips. Each names a layer,
  // and moves with it when an exchange adds layers before it.
  SmallVector<unsigned, 2> skipped;
  unsigned level = 0;
  while (level + width <= layering->layers.size()) {
    llvm::erase_if(skipped, [&](unsigned skip) { return skip < level; });
    if (llvm::is_contained(skipped, level)) {
      ++counts.numSkippedPairs;
      ++level;
      continue;
    }
    const std::optional<MCRWindow> exchange =
        findMCRExchange(*layering, rewrite, level);
    if (!exchange) {
      ++level;
      continue;
    }
    const size_t numLayersBefore = layering->layers.size();
    const auto placement =
        applyMCRExchange(func, *layering, *exchange, rewriter);
    if (failed(placement)) {
      return failure();
    }
    ++(standard ? counts.numStandardExchanges : counts.numEndpointExchanges);
    counts.numSplits += exchange->splits ? 1 : 0;
    const unsigned trailing = placement->trailingLayer;

    // A skip of the right layer of the pair now names the trailing layer,
    // which holds its rotations. The layers after the window shift by the
    // layers that the exchange added.
    const auto added =
        static_cast<unsigned>(layering->layers.size() - numLayersBefore);
    for (unsigned& skip : skipped) {
      skip = skip == level + 1 ? trailing : skip + added;
    }

    // The authors' changed list is the trailing layer and the remainder.
    // If they are two layers, the list does not commute, and the authors
    // skip the window that starts with it.
    if (placement->remainderSeparate) {
      ++(standard ? counts.numSkippedPairs : counts.numSkippedTriples);
      level = trailing + 2;
      continue;
    }
    if (standard) {
      // The merge guard protects a merge that the exchange prepared.
      level = trailing;
      if (sharesMCRSweepAxis(*layering, trailing) &&
          !llvm::is_contained(skipped, trailing + 1)) {
        skipped.push_back(trailing + 1);
      }
    } else {
      // The next triple has the changed list in its middle.
      level = trailing - 1;
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Padding
//===----------------------------------------------------------------------===//

namespace {

/// The identity of one padding position, decided before any change.
struct MCRSweepPad {
  /// The layer after which the pads go.
  unsigned layer;
  /// The qubit values between the layer and the next one on which `M` has a
  /// letter other than I.
  SmallVector<Value> qubits;
  /// The letter of `M` on each of `qubits`.
  SmallVector<Pauli> letters;
  /// The members of the layer that anticommute with `M`.
  SmallVector<bool> anticommutes;
  /// The location of the pads, which is that of `a`.
  Location loc;
};

} // namespace

/// Decides the pads of the position at layer @p layer of @p layering, whose
/// next layer has exactly two members.
///
/// \returns The pads, or `std::nullopt` if `M` is the identity.
static std::optional<MCRSweepPad>
planMCRSweepPad(const RotationLayering& layering, unsigned layer) {
  const unsigned a = layering.layers[layer].front();
  const unsigned b = layering.layers[layer + 1][0];
  const unsigned c = layering.layers[layer + 1][1];
  PauliString axis = layering.products[a];
  axis.multiplyWithPhase(layering.products[b]);
  axis.multiplyWithPhase(layering.products[c]);
  if (axis.getWeight() == 0) {
    return std::nullopt;
  }

  // The letters of `abc` on the values between the two layers, in order of
  // first appearance. The layers are consecutive, so a value that leaves
  // layer ℓ and enters layer ℓ+1 is one value.
  // Result `i` of a layer continues operand `i`, so a member operand of layer
  // ℓ leaves it at the result of its index, and a member operand of layer ℓ+1
  // enters it at the operand of its index.
  LayerOp first = layering.layerOps[layer];
  LayerOp second = layering.layerOps[layer + 1];
  const DenseMap<Value, size_t> firstIndices = first.getQubitIndices();
  const DenseMap<Value, size_t> secondIndices = second.getQubitIndices();
  llvm::MapVector<Value, unsigned> slotOf;
  PauliString local;
  auto addRotation = [&](unsigned index, bool inFirst) {
    PPROp rotation = layering.rotations[index];
    for (auto [operand, letter] :
         llvm::zip_equal(rotation.getQubitsIn(), rotation.getLetters())) {
      if (letter == Pauli::I) {
        continue;
      }
      Value qubit = inFirst ? first.getQubitsOut()[firstIndices.at(operand)]
                            : second.getQubitsIn()[secondIndices.at(operand)];
      const auto slot = static_cast<unsigned>(slotOf.size());
      local.multiply(slotOf.try_emplace(qubit, slot).first->second, letter);
    }
  };
  addRotation(a, /*inFirst=*/true);
  addRotation(b, /*inFirst=*/false);
  addRotation(c, /*inFirst=*/false);

  MCRSweepPad pad{
      .layer = layer,
      .qubits = {},
      .letters = {},
      .anticommutes = {},
      .loc = layering.rotations[a]->getLoc(),
  };
  for (auto [qubit, slot] : slotOf) {
    const Pauli letter = local.getLetter(slot);
    if (letter != Pauli::I) {
      pad.qubits.push_back(qubit);
      pad.letters.push_back(letter);
    }
  }
  assert(!pad.qubits.empty() && "M acts on the qubits of a, b, and c");
  for (const unsigned member : layering.layers[layer]) {
    pad.anticommutes.push_back(layering.products[member].anticommutes(axis));
  }
  return pad;
}

/// Inserts the pads @p pad after their layer and puts them into a layer of
/// commuting rotations.
static void insertMCRSweepPad(const MCRSweepPad& pad, LayerOp layer,
                              RewriterBase& rewriter) {
  // X = M_{π/8} and then Y = M_{−π/8} on the values between the two layers.
  // The values have one use each, after the layer.
  rewriter.setInsertionPointAfter(layer);
  auto x = PPROp::create(rewriter, pad.loc, pad.qubits, pad.letters, Sign::Plus,
                         MCR_PI_8_EXPONENT);
  auto y = PPROp::create(rewriter, pad.loc, x.getQubitsOut(), pad.letters,
                         Sign::Minus, MCR_PI_8_EXPONENT);
  for (auto [qubit, result] : llvm::zip_equal(pad.qubits, y.getQubitsOut())) {
    rewriter.replaceAllUsesExcept(qubit, result, x);
  }

  // The members that anticommute with M go first, then the others with X
  // and Y. The members commute, so any split of the layer is valid.
  const SmallVector<unsigned> partOf =
      llvm::map_to_vector(pad.anticommutes, [](bool anticommutes) {
        return anticommutes ? 0U : 1U;
      });
  auto parts = splitLayer(layer, partOf, rewriter);
  assert(succeeded(parts) && "the split names a part for each member");
  SmallVector<PPROp> members;
  if (llvm::is_contained(pad.anticommutes, false)) {
    members = inlineLayer(parts->back(), rewriter);
  }
  members.push_back(x);
  members.push_back(y);
  [[maybe_unused]] auto padded = groupLayer(members, rewriter);
  assert(succeeded(padded) && "the members and the pads are contiguous");
}

FailureOr<size_t> mlir::pbc::padMCRSweepLayers(func::FuncOp func,
                                               RewriterBase& rewriter) {
  auto layering = computeRotationLayering(func, LayeringKind::Explicit);
  if (failed(layering)) {
    return failure();
  }
  SmallVector<MCRSweepPad> pads;
  for (unsigned layer = 0; layer + 1 < layering->layers.size(); ++layer) {
    if (layering->layers[layer + 1].size() != 2) {
      continue;
    }
    if (auto pad = planMCRSweepPad(*layering, layer)) {
      pads.push_back(std::move(*pad));
    }
  }
  // From the last position to the first: the pads of a position rewire the
  // values after its layer, which a later position can also use. Each
  // position replaces only its own layer.
  for (const MCRSweepPad& pad : llvm::reverse(pads)) {
    insertMCRSweepPad(pad, layering->layerOps[pad.layer], rewriter);
  }
  return pads.size();
}

//===----------------------------------------------------------------------===//
// Schedule
//===----------------------------------------------------------------------===//

/// Returns the number of rotations of @p func.
static size_t countMCRSweepRotations(func::FuncOp func) {
  size_t count = 0;
  func.walk([&](PPROp) { ++count; });
  return count;
}

/// Runs @p numSweeps sweeps that alternate between the two rewrites, starting
/// with @p first, and merges to the fixed point after each.
///
/// From the third sweep on, the sequence stops after two sweeps in a row
/// without an exchange. From the second sweep on, each sweep starts on the
/// result of `mergeToFixedPoint`, which a second call does not change, so the
/// IR is then the one before both sweeps, and every later sweep sees the IR
/// that a sweep of its kind saw before. The first sweep can start on layers
/// without a merge.
///
/// \param roundTarget If given, the sequence also stops after its first two
///                    sweeps if the function has at least this many
///                    rotations then. The padded schedule uses this.
static LogicalResult
runMCRSweepSequence(func::FuncOp func, MCRRewrite first, unsigned numSweeps,
                    std::optional<size_t> roundTarget, RewriterBase& rewriter,
                    MCRSweepCounts& counts, LayerReductionCounts& reduction) {
  const MCRRewrite second = first == MCRRewrite::Endpoint
                                ? MCRRewrite::Standard
                                : MCRRewrite::Endpoint;
  bool previousQuiet = false;
  for (unsigned sweep = 0; sweep < numSweeps; ++sweep) {
    const size_t exchangesBefore =
        counts.numStandardExchanges + counts.numEndpointExchanges;
    if (failed(runMCRSweep(func, sweep % 2 == 0 ? first : second, rewriter,
                           counts))) {
      return failure();
    }
    ++counts.numSweeps;
    if (failed(mergeToFixedPoint(func, rewriter, reduction))) {
      return failure();
    }
    if (sweep == 1 && roundTarget &&
        countMCRSweepRotations(func) >= *roundTarget) {
      break;
    }
    const bool quiet =
        counts.numStandardExchanges + counts.numEndpointExchanges ==
        exchangesBefore;
    if (sweep >= 2 && quiet && previousQuiet) {
      break;
    }
    previousQuiet = quiet;
  }
  return success();
}

/// Adds the counts of the sweeps, exchanges, skips, merges, regroupings, and
/// padding of @p from to @p to.
static void addMCRSweepCounts(MCRSweepCounts& to, const MCRSweepCounts& from) {
  to.numSweeps += from.numSweeps;
  to.numStandardExchanges += from.numStandardExchanges;
  to.numEndpointExchanges += from.numEndpointExchanges;
  to.numSplits += from.numSplits;
  to.numSkippedPairs += from.numSkippedPairs;
  to.numSkippedTriples += from.numSkippedTriples;
  to.numMerges += from.numMerges;
  to.numRegroups += from.numRegroups;
  to.numPads += from.numPads;
}

FailureOr<MCRSweepCounts>
mlir::pbc::sweepWithMCR(func::FuncOp func, const MCRSweepOptions& options) {
  MCRSweepCounts counts;
  if (func.isDeclaration()) {
    return counts;
  }
  // Check the input before any change, because there is no copy to restore,
  // and group a flat function.
  IRRewriter rewriter(func.getContext());
  if (failed(beginLayerOptimization(func, rewriter, counts))) {
    return failure();
  }
  // Each sweep starts on the T layers.
  auto regrouped = regroupLayers(func, rewriter);
  if (failed(regrouped)) {
    return failure();
  }
  counts.numRegroups += *regrouped ? 1 : 0;

  // The schedule: EndpointMCR, then `rounds` times StandardMCR and
  // EndpointMCR. It leaves the fixed-point layers.
  auto runSchedule = [&]() -> LogicalResult {
    LayerReductionCounts reduction;
    if (failed(runMCRSweepSequence(
            func, MCRRewrite::Endpoint, (2 * options.rounds) + 1,
            /*roundTarget=*/std::nullopt, rewriter, counts, reduction))) {
      return failure();
    }
    counts.numMerges += reduction.numMerges;
    counts.numRegroups += reduction.numRegroups;
    return success();
  };
  if (failed(runSchedule())) {
    return failure();
  }

  // Padding attempts, as the authors' `full_optimization`. Each pads a copy
  // and runs the padded schedule on it: StandardMCR on the padded layers,
  // without a merge that would cancel the pads, then EndpointMCR, and
  // `max(rounds, 1) − 1` more rounds. If the first round leaves at least as
  // many rotations as the padded program has, the authors' later rounds
  // repeat it exactly, so the padded schedule ends after it.
  for (unsigned attempt = 0; attempt < options.paddingAttempts; ++attempt) {
    const size_t numRotations = countMCRSweepRotations(func);
    if (numRotations <= 1) {
      break;
    }
    ++counts.numPaddingAttempts;
    size_t numTrialRotations = 0;
    auto kept = transformRotationsOnCopy(
        func, [&](func::FuncOp copy) -> FailureOr<bool> {
          IRRewriter copyRewriter(copy.getContext());
          MCRSweepCounts trial;
          auto pads = padMCRSweepLayers(copy, copyRewriter);
          if (failed(pads)) {
            return failure();
          }
          trial.numPads = *pads;
          LayerReductionCounts reduction;
          if (failed(runMCRSweepSequence(
                  copy, MCRRewrite::Standard, 2 * std::max(options.rounds, 1U),
                  /*roundTarget=*/countMCRSweepRotations(copy), copyRewriter,
                  trial, reduction))) {
            return failure();
          }
          trial.numMerges = reduction.numMerges;
          trial.numRegroups = reduction.numRegroups;
          numTrialRotations = countMCRSweepRotations(copy);
          // A trial with as many rotations as the function replaces it.
          if (numTrialRotations > numRotations) {
            return false;
          }
          addMCRSweepCounts(counts, trial);
          return true;
        });
    if (failed(kept)) {
      return failure();
    }
    if (!*kept) {
      break;
    }
    ++counts.numKeptPaddingAttempts;
    // As in the authors' code, the last kept trial is the result, without a
    // further run of the schedule.
    if (numTrialRotations <= 1 || attempt + 1 == options.paddingAttempts) {
      break;
    }
    if (failed(runSchedule())) {
      return failure();
    }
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

struct SweepWithMCR final : pbc::impl::SweepWithMCRBase<SweepWithMCR> {
  using SweepWithMCRBase::SweepWithMCRBase;

protected:
  void runOnOperation() override {
    const MCRSweepOptions options{
        .rounds = rounds,
        .paddingAttempts = paddingAttempts,
    };
    auto sweepFunction = [&](func::FuncOp func) -> LogicalResult {
      auto counts = sweepWithMCR(func, options);
      if (failed(counts)) {
        return failure();
      }
      numRotationsBefore += counts->numRotationsBefore;
      numRotationsAfter += counts->numRotationsAfter;
      numLayersBefore += counts->numLayersBefore;
      numLayersAfter += counts->numLayersAfter;
      numSweeps += counts->numSweeps;
      numStandardExchanges += counts->numStandardExchanges;
      numEndpointExchanges += counts->numEndpointExchanges;
      numSplits += counts->numSplits;
      numSkippedPairs += counts->numSkippedPairs;
      numSkippedTriples += counts->numSkippedTriples;
      numMerges += counts->numMerges;
      numRegroups += counts->numRegroups;
      numPaddingAttempts += counts->numPaddingAttempts;
      numKeptPaddingAttempts += counts->numKeptPaddingAttempts;
      numPads += counts->numPads;
      return success();
    };
    if (failed(transformEachFunction(getOperation(), sweepFunction))) {
      signalPassFailure();
    }
  }
};

} // namespace
