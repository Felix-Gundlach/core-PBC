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
#include "Transforms/MCRMerge.h"
#include "Transforms/Passes.h"
#include "Transforms/ReduceLayers.h"
#include "Transforms/RotationMotion.h"

#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace mlir::pbc {

#define GEN_PASS_DEF_SWEEPWITHMCR
#include "Transforms/Passes.h.inc"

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

LogicalResult runMCRSweep(func::FuncOp func, MCRRewrite rewrite,
                          RewriterBase& rewriter, MCRSweepCounts& counts) {
  assert(rewrite != MCRRewrite::Padded && "a sweep does not pad");
  const bool standard = rewrite == MCRRewrite::Standard;
  // A StandardMCR window spans two layers and an EndpointMCR window three.
  const size_t width = standard ? 2 : 3;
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
    const std::optional<MCRMergeStep> exchange =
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
    layering = computeRotationLayering(func, LayeringKind::Explicit);
    if (failed(layering)) {
      return failure();
    }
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

/// The angle exponent of a pad, a π/8 rotation.
static constexpr uint64_t MCR_SWEEP_PAD_EXPONENT = 3;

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

/// Returns the value that enters @p layer for operand @p operand of its
/// member @p member.
static Value traceMCRSweepQubitIn(LayerOp layer, PPROp member,
                                  unsigned operand) {
  Value qubit = member.getQubitsIn()[operand];
  // Earlier members of the layer continue the wire positionally.
  while (auto previous = qubit.getDefiningOp<PPROp>()) {
    qubit = previous.getQubitsIn()[cast<OpResult>(qubit).getResultNumber()];
  }
  return layer.getQubitsIn()[cast<BlockArgument>(qubit).getArgNumber()];
}

/// Returns the value that leaves @p layer for result @p result of its member
/// @p member.
static Value traceMCRSweepQubitOut(LayerOp layer, PPROp member,
                                   unsigned result) {
  Value qubit = member.getQubitsOut()[result];
  // Each qubit value has one use: a later member, or `pbc.yield`.
  while (true) {
    OpOperand& use = *qubit.getUses().begin();
    if (auto next = dyn_cast<PPROp>(use.getOwner())) {
      qubit = next.getQubitsOut()[use.getOperandNumber()];
      continue;
    }
    assert(isa<YieldOp>(use.getOwner()) && "a layer body ends at pbc.yield");
    return layer.getQubitsOut()[use.getOperandNumber()];
  }
}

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
  LayerOp first = layering.layerOps[layer];
  LayerOp second = layering.layerOps[layer + 1];
  llvm::MapVector<Value, unsigned> slotOf;
  PauliString local;
  auto addRotation = [&](unsigned index, bool inFirst) {
    PPROp rotation = layering.rotations[index];
    for (auto [operand, letter] : llvm::enumerate(
             rotation.getPaulis().getAsValueRange<PauliAttr, Pauli>())) {
      if (letter == Pauli::I) {
        continue;
      }
      const auto position = static_cast<unsigned>(operand);
      Value qubit = inFirst ? traceMCRSweepQubitOut(first, rotation, position)
                            : traceMCRSweepQubitIn(second, rotation, position);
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
                         MCR_SWEEP_PAD_EXPONENT);
  auto y = PPROp::create(rewriter, pad.loc, x.getQubitsOut(), pad.letters,
                         Sign::Minus, MCR_SWEEP_PAD_EXPONENT);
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

FailureOr<size_t> padMCRSweepLayers(func::FuncOp func, RewriterBase& rewriter) {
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

FailureOr<MCRSweepCounts> sweepWithMCR(func::FuncOp func,
                                       const MCRSweepOptions& options) {
  MCRSweepCounts counts;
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

  auto after = computeRotationLayering(func, LayeringKind::Explicit);
  if (failed(after)) {
    return failure();
  }
  counts.numRotationsAfter = after->rotations.size();
  counts.numLayersAfter = after->layers.size();
  assert(succeeded(verifyLayeredNormalForm(func)) &&
         "the result is in layered normal form");
  return counts;
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

namespace {

struct SweepWithMCR final : impl::SweepWithMCRBase<SweepWithMCR> {
  using SweepWithMCRBase::SweepWithMCRBase;

protected:
  void runOnOperation() override {
    const MCRSweepOptions options{
        .rounds = rounds,
        .paddingAttempts = paddingAttempts,
    };
    SmallVector<func::FuncOp> functions;
    getOperation().walk([&](func::FuncOp func) { functions.push_back(func); });
    bool succeededAll = true;
    for (func::FuncOp func : functions) {
      auto counts = sweepWithMCR(func, options);
      if (failed(counts)) {
        succeededAll = false;
        continue;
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
    }
    if (!succeededAll) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::pbc
