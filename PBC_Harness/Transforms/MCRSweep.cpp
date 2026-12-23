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

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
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

FailureOr<MCRExchangePlacement>
mlir::pbc::applyMCRExchange(func::FuncOp func, RotationLayering& layering,
                            const MCRWindow& step, RewriterBase& rewriter) {
  assert(step.rewrite != MCRRewrite::Padded && step.merges.empty() &&
         "an exchange is a StandardMCR or EndpointMCR window without merges");
  const bool standard = step.rewrite == MCRRewrite::Standard;
  // StandardMCR has A, B in its first layer and C, D in its last. EndpointMCR
  // has C in its first layer and D in its last. The rotations of the first
  // layer become the trailing rotations.
  const unsigned firstLayer = layering.layerOf[step.window.front()];
  const unsigned lastLayer = layering.layerOf[step.window.back()];
  const unsigned numTrailing = standard ? 2 : 1;
  // The other members of the first window layer stay a layer before the
  // window if there are any.
  const bool keepsFirstRest = layering.layers[firstLayer].size() > numTrailing;

  // The trailing rotations join the remainder if they commute with each of its
  // members. The rewrite keeps their axes.
  const SmallVector<const PauliString*> remainder = llvm::map_to_vector(
      getMCRRemainder(layering, step.window, lastLayer), [&](unsigned index) {
        return static_cast<const PauliString*>(&layering.products[index]);
      });
  const bool joins =
      !remainder.empty() &&
      llvm::all_of(
          ArrayRef(step.window).take_front(numTrailing), [&](unsigned index) {
            return commutesWithAll(layering.products[index], remainder);
          });
  // C', D' for StandardMCR, or D' and then A', B' for EndpointMCR, form new
  // layers, and so do the trailing rotations if they do not join the remainder.
  MCRPlacement placement;
  placement.newLayers.push_back(standard ? 2 : 1);
  if (!standard) {
    placement.newLayers.push_back(2);
  }
  const auto numLeadingLayers =
      static_cast<unsigned>(placement.newLayers.size());
  if (joins) {
    placement.numJoinNext = numTrailing;
  } else {
    placement.newLayers.push_back(numTrailing);
  }
  const bool remainderSeparate = !remainder.empty() && !joins;
  if (failed(applyMCRWindow(func, layering, step, placement, rewriter))) {
    return failure();
  }

  // Before the trailing layer come the rest of the first layer, if any, and the
  // leading new layers. Absorption keeps the layers.
  return MCRExchangePlacement{
      .trailingLayer =
          firstLayer + (keepsFirstRest ? 1U : 0U) + numLeadingLayers,
      .remainderSeparate = remainderSeparate,
  };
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

LogicalResult mlir::pbc::runMCRSweep(func::FuncOp func,
                                     RotationLayering& layering,
                                     MCRRewrite rewrite, RewriterBase& rewriter,
                                     MCRSweepCounts& counts) {
  assert(rewrite != MCRRewrite::Padded && "a sweep does not pad");
  const bool standard = rewrite == MCRRewrite::Standard;
  // A StandardMCR window spans two layers and an EndpointMCR window three.
  const size_t width = standard ? 2 : 3;
  // An exchange does not remove empty layers, which would separate the layers
  // of a window.
  inlineLayers(layering, rewriter);
  dropEmptyLayers(layering);
  // The levels of the pairs that the merge guard skips. Each names a layer,
  // and moves with it when an exchange adds layers before it.
  SmallVector<unsigned, 2> skipped;
  unsigned level = 0;
  while (level + width <= layering.layers.size()) {
    llvm::erase_if(skipped, [&](unsigned skip) { return skip < level; });
    if (llvm::is_contained(skipped, level)) {
      ++counts.numSkippedPairs;
      ++level;
      continue;
    }
    const std::optional<MCRWindow> exchange =
        findMCRExchange(layering, rewrite, level);
    if (!exchange) {
      ++level;
      continue;
    }
    const size_t numLayersBefore = layering.layers.size();
    const auto placement =
        applyMCRExchange(func, layering, *exchange, rewriter);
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
        static_cast<unsigned>(layering.layers.size() - numLayersBefore);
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
      if (sharesMCRSweepAxis(layering, trailing) &&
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
  /// `M`, the axis of the pads.
  PauliString axis;
  /// The qubit values between the layer and the next one on which `M` has a
  /// letter other than I.
  SmallVector<Value> qubits;
  /// The letter of `M` on each of `qubits`.
  SmallVector<Pauli> letters;
  /// The members of the layer, as indices into the layering: those that
  /// anticommute with `M`, and then the others.
  SmallVector<unsigned> members;
  /// The number of members that anticommute with `M`.
  size_t numAnticommuting;
};

} // namespace

/// Decides the pads of the position at layer @p layer of the inlined layering
/// @p layering. The layer has members, and the next layer has exactly two.
///
/// \returns The pads, or `std::nullopt` if `M` is the identity.
static std::optional<MCRSweepPad>
planMCRSweepPad(const RotationLayering& layering, unsigned layer) {
  ArrayRef<unsigned> members = layering.layers[layer];
  const unsigned a = members.front();
  const unsigned b = layering.layers[layer + 1][0];
  const unsigned c = layering.layers[layer + 1][1];
  PauliString axis = layering.products[a];
  axis.multiplyWithPhase(layering.products[b]);
  axis.multiplyWithPhase(layering.products[c]);
  if (axis.getWeight() == 0) {
    return std::nullopt;
  }

  // The letters of `abc` on the values between the two layers, in order of
  // first appearance. No operation lies between the layers, so a value that
  // leaves layer ℓ and enters layer ℓ+1 is one value.
  llvm::MapVector<Value, unsigned> slotOf;
  PauliString local;
  auto addRotation = [&](unsigned index, function_ref<Value(Value)> toGap) {
    PPROp rotation = layering.rotations[index];
    for (auto [operand, letter] :
         llvm::zip_equal(rotation.getQubitsIn(), rotation.getLetters())) {
      if (letter == Pauli::I) {
        continue;
      }
      const auto slot = static_cast<unsigned>(slotOf.size());
      local.multiply(slotOf.try_emplace(toGap(operand), slot).first->second,
                     letter);
    }
  };
  // An operand of layer ℓ leaves the layer after its last member on the qubit.
  // Result `i` of a rotation continues operand `i`.
  SmallPtrSet<Operation*, 16> inLayer;
  for (const unsigned member : members) {
    inLayer.insert(layering.rotations[member]);
  }
  addRotation(a, [&](Value qubit) {
    while (true) {
      OpOperand& use = *qubit.use_begin();
      if (!inLayer.contains(use.getOwner())) {
        return qubit;
      }
      qubit = use.getOwner()->getResult(use.getOperandNumber());
    }
  });
  // `b` is the first member of layer ℓ+1, so its operands enter the layer. An
  // operand of `c` enters it directly or through `b`.
  PPROp first = layering.rotations[b];
  addRotation(b, [](Value qubit) { return qubit; });
  addRotation(c, [&](Value qubit) {
    return qubit.getDefiningOp() == first ? first.getInputForOutput(qubit)
                                          : qubit;
  });

  MCRSweepPad pad{
      .layer = layer,
      .axis = std::move(axis),
      .qubits = {},
      .letters = {},
      .members = llvm::to_vector(members),
      .numAnticommuting = 0,
  };
  for (auto [qubit, slot] : slotOf) {
    const Pauli letter = local.getLetter(slot);
    if (letter != Pauli::I) {
      pad.qubits.push_back(qubit);
      pad.letters.push_back(letter);
    }
  }
  assert(!pad.qubits.empty() && "M acts on the qubits of a, b, and c");
  auto* firstCommuting = std::stable_partition(
      pad.members.begin(), pad.members.end(), [&](unsigned index) {
        return layering.products[index].anticommutes(pad.axis);
      });
  pad.numAnticommuting =
      static_cast<size_t>(firstCommuting - pad.members.begin());
  return pad;
}

/// Inserts the rotations of @p pad after the last member of its layer and
/// brings the members into the order of @p pad.
///
/// \returns `X` and `Y`.
static std::array<PPROp, 2> insertMCRSweepPad(const MCRSweepPad& pad,
                                              const RotationLayering& layering,
                                              RewriterBase& rewriter) {
  auto getRotations = [&](ArrayRef<unsigned> indices) {
    return llvm::map_to_vector(
        indices, [&](unsigned index) { return layering.rotations[index]; });
  };
  const SmallVector<PPROp> members = getRotations(layering.layers[pad.layer]);
  // X = M_{π/8} and then Y = M_{−π/8} on the values between the two layers.
  // The values have one use each, after the layer.
  const Location loc = PPROp(members.front()).getLoc();
  rewriter.setInsertionPointAfter(members.back());
  auto x = PPROp::create(rewriter, loc, pad.qubits, pad.letters, Sign::Plus,
                         MCR_PI_8_EXPONENT);
  auto y = PPROp::create(rewriter, loc, x.getQubitsOut(), pad.letters,
                         Sign::Minus, MCR_PI_8_EXPONENT);
  for (auto [qubit, result] : llvm::zip_equal(pad.qubits, y.getQubitsOut())) {
    rewriter.replaceAllUsesExcept(qubit, result, x);
  }
  permuteRotations(members, getRotations(pad.members), rewriter);
  return {x, y};
}

size_t mlir::pbc::padMCRSweepLayers(RotationLayering& layering,
                                    RewriterBase& rewriter) {
  inlineLayers(layering, rewriter);
  SmallVector<MCRSweepPad, 0> pads;
  for (unsigned layer = 0; layer + 1 < layering.layers.size(); ++layer) {
    if (layering.layers[layer].empty() ||
        layering.layers[layer + 1].size() != 2) {
      continue;
    }
    if (auto pad = planMCRSweepPad(layering, layer)) {
      pads.push_back(std::move(*pad));
    }
  }
  // From the last position to the first: the pads of a position rewire the
  // values after its layer, which a later position can also use.
  SmallVector<std::array<PPROp, 2>> inserted(pads.size());
  for (size_t i = pads.size(); i-- > 0;) {
    inserted[i] = insertMCRSweepPad(pads[i], layering, rewriter);
  }

  RotationLayering padded;
  padded.numWires = layering.numWires;
  auto addRotation = [&](PPROp rotation, const PauliString& product) {
    padded.layers.back().push_back(
        static_cast<unsigned>(padded.rotations.size()));
    padded.layerOf.push_back(static_cast<unsigned>(padded.layers.size() - 1));
    padded.rotations.push_back(rotation);
    padded.products.push_back(product);
  };
  auto addMembers = [&](ArrayRef<unsigned> members) {
    for (const unsigned index : members) {
      addRotation(layering.rotations[index], layering.products[index]);
    }
  };
  size_t next = 0;
  for (auto [number, layer] : llvm::enumerate(layering.layers)) {
    padded.layers.emplace_back();
    if (next == pads.size() || pads[next].layer != number) {
      addMembers(layer);
      continue;
    }
    // The members that anticommute with M are a layer, if there are any. The
    // others form a layer with X and Y.
    const MCRSweepPad& pad = pads[next];
    ArrayRef<unsigned> members = pad.members;
    if (pad.numAnticommuting > 0) {
      addMembers(members.take_front(pad.numAnticommuting));
      padded.layers.emplace_back();
    }
    addMembers(members.drop_front(pad.numAnticommuting));
    for (PPROp rotation : inserted[next]) {
      addRotation(rotation, pad.axis);
    }
    ++next;
  }
  layering = std::move(padded);
  return pads.size();
}

//===----------------------------------------------------------------------===//
// Schedule
//===----------------------------------------------------------------------===//

/// Runs @p numSweeps sweeps that alternate between the two rewrites, starting
/// with @p first, and merges to the fixed point after each. Updates
/// @p layering.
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
runMCRSweepSequence(func::FuncOp func, RotationLayering& layering,
                    MCRRewrite first, unsigned numSweeps,
                    std::optional<size_t> roundTarget, RewriterBase& rewriter,
                    MCRSweepCounts& counts, LayerReductionCounts& reduction) {
  const MCRRewrite second = first == MCRRewrite::Endpoint
                                ? MCRRewrite::Standard
                                : MCRRewrite::Endpoint;
  bool previousQuiet = false;
  for (unsigned sweep = 0; sweep < numSweeps; ++sweep) {
    const size_t exchangesBefore =
        counts.numStandardExchanges + counts.numEndpointExchanges;
    if (failed(runMCRSweep(func, layering, sweep % 2 == 0 ? first : second,
                           rewriter, counts))) {
      return failure();
    }
    ++counts.numSweeps;
    if (failed(mergeToFixedPoint(func, layering, rewriter, reduction))) {
      return failure();
    }
    if (sweep == 1 && roundTarget &&
        layering.rotations.size() >= *roundTarget) {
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
  // Check the input before any change, because there is no copy to restore.
  IRRewriter rewriter(func.getContext());
  auto input = beginLayerOptimization(func, rewriter, counts);
  if (failed(input)) {
    return failure();
  }
  RotationLayering layering = std::move(*input);
  // Each sweep starts on the T layers.
  counts.numRegroups += regroupLayers(layering, rewriter) ? 1 : 0;

  // The schedule: EndpointMCR, then `rounds` times StandardMCR and
  // EndpointMCR. It leaves the fixed-point layers.
  auto runSchedule = [&]() -> LogicalResult {
    LayerReductionCounts reduction;
    if (failed(runMCRSweepSequence(
            func, layering, MCRRewrite::Endpoint, (2 * options.rounds) + 1,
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
    const size_t numRotations = layering.rotations.size();
    if (numRotations <= 1) {
      break;
    }
    ++counts.numPaddingAttempts;
    size_t numTrialRotations = 0;
    auto kept = transformRotationsOnCopy(
        func, [&](func::FuncOp copy) -> FailureOr<bool> {
          IRRewriter copyRewriter(copy.getContext());
          MCRSweepCounts trial;
          // The schedule inlined the layers, so the copy has the rotations of
          // the function in the same order in its body.
          RotationLayering padded = layering;
          padded.rotations =
              llvm::to_vector(copy.getBody().front().getOps<PPROp>());
          trial.numPads = padMCRSweepLayers(padded, copyRewriter);
          LayerReductionCounts reduction;
          if (failed(
                  runMCRSweepSequence(copy, padded, MCRRewrite::Standard,
                                      2 * std::max(options.rounds, 1U),
                                      /*roundTarget=*/padded.rotations.size(),
                                      copyRewriter, trial, reduction))) {
            return failure();
          }
          trial.numMerges = reduction.numMerges;
          trial.numRegroups = reduction.numRegroups;
          numTrialRotations = padded.rotations.size();
          // A trial with as many rotations as the function replaces it.
          if (numTrialRotations > numRotations) {
            return false;
          }
          addMCRSweepCounts(counts, trial);
          layering = std::move(padded);
          return true;
        });
    if (failed(kept)) {
      // The attempt did not change the function or its layering, which holds
      // the fixed point that the schedule left.
      [[maybe_unused]] const LogicalResult written =
          writeLayers(layering, rewriter);
      assert(succeeded(written) && "the layering describes the function");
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

  if (failed(endLayerOptimization(func, layering, rewriter, counts))) {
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
