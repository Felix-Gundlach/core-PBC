/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Transforms/ReduceLayers.h"

#include "mqt/Dialect/QCO/IR/QCODialect.h" // IWYU pragma: keep
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "Analysis/Layering.h"
#include "Analysis/NormalForm.h"
#include "Analysis/PauliString.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "Transforms/CliffordAbsorption.h"
#include "Transforms/LayerEditing.h"
#include "Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <utility>

namespace mlir::pbc {
#define GEN_PASS_DEF_REDUCELAYERS
#include "Transforms/Passes.h.inc"
} // namespace mlir::pbc

using namespace mlir;
using namespace mlir::pbc;

//===----------------------------------------------------------------------===//
// Merge arithmetic
//===----------------------------------------------------------------------===//

// The sum is `n·π/2^K` with the largest exponent `K`, at least 2, and
// `n = Σ s_i·2^(K − k_i)` modulo `2^(K+1)`. For `k = K, …, 3`, an odd `n`
// gives the rotation `d·π/2^k` with `d = 2 − (n mod 4)`, which is the
// non-adjacent form of `n`, cut off at `k = 3`. The rest is `m·π/4` with
// `0 ≤ m ≤ 8`.
AngleSum mlir::pbc::sumAngles(ArrayRef<PPROp> members) {
  uint64_t largest = 2;
  for (PPROp member : members) {
    largest = std::max(largest, member.getAngleExponent());
  }
  // n stays below 2^(K+1), and n + 1 fits in K + 2 bits.
  const auto width = static_cast<unsigned>(largest + 2);
  llvm::APInt n(width, 0);
  for (PPROp member : members) {
    const llvm::APInt term = llvm::APInt::getOneBitSet(
        width, static_cast<unsigned>(largest - member.getAngleExponent()));
    if (member.getSign() == Sign::Minus) {
      n -= term;
    } else {
      n += term;
    }
  }
  n &= llvm::APInt::getLowBitsSet(width, static_cast<unsigned>(largest + 1));

  AngleSum sum;
  for (uint64_t exponent = largest; exponent >= 3; --exponent) {
    if (n[0]) {
      // n mod 4 is 1 for d = +1 and 3 for d = −1.
      const bool plus = !n[1];
      sum.nonClifford.push_back(
          {.sign = plus ? Sign::Plus : Sign::Minus, .exponent = exponent});
      if (plus) {
        --n;
      } else {
        ++n;
      }
    }
    n.lshrInPlace(1);
  }

  // m·π/4 = r·π/4 + t·π with r in {−1, 0, 1, 2}, and P_{tπ} = (−I)^t.
  const uint64_t m = n.getZExtValue();
  const uint64_t residue = m % 4;
  const uint64_t times = residue == 3 ? (m + 1) / 4 : m / 4;
  sum.negates = times % 2 == 1;
  switch (residue) {
  case 1:
    sum.clifford = Angle{.sign = Sign::Plus, .exponent = 2};
    break;
  case 2:
    sum.clifford = Angle{.sign = Sign::Plus, .exponent = 1};
    break;
  case 3:
    sum.clifford = Angle{.sign = Sign::Minus, .exponent = 2};
    break;
  default:
    break;
  }
  return sum;
}

//===----------------------------------------------------------------------===//
// Steps
//===----------------------------------------------------------------------===//

/// Returns true if every qubit of @p rotation with a letter other than I
/// reaches its end through measurements and non-Clifford rotations.
static bool canAbsorbOnQubits(PPROp rotation) {
  return llvm::all_of(
      llvm::zip_equal(rotation.getQubitsOut(), rotation.getLetters()),
      [](auto pair) {
        auto [qubit, pauli] = pair;
        return pauli == Pauli::I || reachesQubitEnd(qubit);
      });
}

PPROp mlir::pbc::mergeRotationGroup(ArrayRef<PPROp> members,
                                    const AngleSum& sum,
                                    RewriterBase& rewriter) {
  assert(members.size() >= 2 && "a merge needs two rotations");
  assert(llvm::all_of(members,
                      [](PPROp member) {
                        return getFunctionLevelOp(member) != nullptr;
                      }) &&
         "each member is in a function body or in a layer body there");
  PPROp first = members.front();
  const Location loc = rewriter.getFusedLoc(llvm::map_to_vector(
      members, [](PPROp member) { return member.getLoc(); }));
  SmallVector<Pauli> letters = llvm::to_vector(first.getLetters());
  SmallVector<Value> qubits(first.getQubitsIn());
  const OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(first);
  auto emit = [&](Angle angle) {
    auto rotation = PPROp::create(rewriter, loc, qubits, letters, angle.sign,
                                  angle.exponent);
    qubits.assign(rotation.getQubitsOut().begin(),
                  rotation.getQubitsOut().end());
    return rotation;
  };
  for (Angle angle : sum.nonClifford) {
    emit(angle);
  }
  PPROp clifford;
  if (sum.clifford) {
    clifford = emit(*sum.clifford);
  }
  rewriter.replaceOp(first, qubits);
  // Every rotation between the members commutes with their axis. Each member
  // is replaced in its own block.
  for (PPROp member : members.drop_front()) {
    rewriter.replaceOp(member, member.getQubitsIn());
  }
  return clifford;
}

namespace {

/// What takes the place of one rotation of a layering in a round of merges.
struct MergedRotation {
  /// The number of non-Clifford rotations with the axis of the rotation: 1 if
  /// it does not merge, the number of those of the sum for the first member of
  /// a group, and 0 for every other member.
  unsigned numNonClifford = 1;
  /// The Clifford rotation of a sum, which follows them, or null.
  PPROp clifford;
};

} // namespace

/// Updates the layers and products of the inlined layering @p layering after a
/// round of merges, and removes the empty layers.
///
/// `rotations` keeps its old handles, as `absorbPendingCliffords` accepts it.
///
/// \param merged One entry for each rotation of @p layering.
/// \returns The Clifford rotations of the sums, in program order.
static SmallVector<PendingClifford>
updateMergedLayers(RotationLayering& layering,
                   ArrayRef<MergedRotation> merged) {
  SmallVector<PendingClifford> cliffords;
  SmallVector<PauliString> products;
  SmallVector<unsigned> layerOf;
  for (auto [number, layer] : llvm::enumerate(layering.layers)) {
    SmallVector<unsigned> updated;
    for (const unsigned index : layer) {
      for (unsigned i = 0; i < merged[index].numNonClifford; ++i) {
        updated.push_back(static_cast<unsigned>(products.size()));
        layerOf.push_back(static_cast<unsigned>(number));
        products.push_back(layering.products[index]);
      }
      if (PPROp clifford = merged[index].clifford) {
        cliffords.push_back({
            .rotation = clifford,
            .product = layering.products[index],
            .index = products.size(),
        });
      }
    }
    layer = std::move(updated);
  }
  layering.products = std::move(products);
  layering.layerOf = std::move(layerOf);
  dropEmptyLayers(layering);
  return cliffords;
}

LogicalResult mlir::pbc::mergeWithinLayers(func::FuncOp func,
                                           RotationLayering& layering,
                                           RewriterBase& rewriter,
                                           LayerReductionCounts& counts) {
  auto getRotations = [&](ArrayRef<unsigned> group) {
    return llvm::map_to_vector(
        group, [&](unsigned index) { return layering.rotations[index]; });
  };
  bool negates = false;
  while (true) {
    // Decide every merge before any change: a merge does not change where
    // the qubits of another group end.
    SmallVector<std::pair<SmallVector<unsigned>, AngleSum>> merges;
    size_t skipped = 0;
    for (auto& group : findMergeGroups(layering)) {
      SmallVector<PPROp> members = getRotations(group);
      AngleSum sum = sumAngles(members);
      if (sum.nonClifford.size() >= members.size()) {
        continue;
      }
      if (sum.clifford && !canAbsorbOnQubits(members.front())) {
        ++skipped;
        continue;
      }
      merges.emplace_back(std::move(group), std::move(sum));
    }
    counts.numSkippedMerges = skipped;
    if (merges.empty()) {
      break;
    }

    inlineLayers(layering, rewriter);
    SmallVector<MergedRotation> merged(layering.rotations.size());
    for (const auto& [group, sum] : merges) {
      negates = negates != sum.negates;
      for (const unsigned index : group) {
        merged[index].numNonClifford = 0;
      }
      MergedRotation& first = merged[group.front()];
      first.numNonClifford = static_cast<unsigned>(sum.nonClifford.size());
      first.clifford = mergeRotationGroup(getRotations(group), sum, rewriter);
    }
    counts.numMerges += merges.size();
    const SmallVector<PendingClifford> cliffords =
        updateMergedLayers(layering, merged);
    if (failed(absorbPendingCliffords(func, layering, cliffords, rewriter))) {
      return failure();
    }
  }

  if (negates) {
    // A global phase commutes with every operation. At the start of the
    // body, it lies before every layer and between no Clifford rotation and
    // its next operation. It changes no rotation and no layer.
    rewriter.setInsertionPointToStart(&func.getBody().front());
    qco::GPhaseOp::create(rewriter, func.getLoc(), std::numbers::pi);
  }
  return success();
}

LogicalResult mlir::pbc::mergeToFixedPoint(func::FuncOp func,
                                           RotationLayering& layering,
                                           RewriterBase& rewriter,
                                           LayerReductionCounts& counts) {
  // Merge within the current layers, and regroup only when no merge applies.
  // Each merge removes a non-Clifford rotation, and a regroup that changes the
  // layers follows a merge, except for the first one, so the loop ends. It
  // stops at the fixed point, where no merge applies.
  while (true) {
    if (failed(mergeWithinLayers(func, layering, rewriter, counts))) {
      return failure();
    }
    if (!regroupLayers(layering, rewriter)) {
      return success();
    }
    ++counts.numRegroups;
  }
}

/// Runs the steps of `pbc-reduce-layers` on @p func, which may change even if
/// a step fails.
static LogicalResult reduce(func::FuncOp func, LayerReductionCounts& counts) {
  IRRewriter rewriter(func.getContext());
  auto layering = beginLayerOptimization(func, rewriter, counts);
  if (failed(layering) ||
      failed(mergeToFixedPoint(func, *layering, rewriter, counts))) {
    return failure();
  }
  return endLayerOptimization(func, *layering, rewriter, counts);
}

FailureOr<LayerReductionCounts> mlir::pbc::reduceLayers(func::FuncOp func) {
  LayerReductionCounts counts;
  if (failed(transformRotationsOnCopy(
          func, [&](func::FuncOp copy) -> FailureOr<bool> {
            if (failed(reduce(copy, counts))) {
              return failure();
            }
            return true;
          }))) {
    return failure();
  }
  return counts;
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

namespace {

struct ReduceLayers final : pbc::impl::ReduceLayersBase<ReduceLayers> {
  using ReduceLayersBase::ReduceLayersBase;

protected:
  void runOnOperation() override {
    auto reduceFunction = [&](func::FuncOp func) -> LogicalResult {
      auto counts = reduceLayers(func);
      if (failed(counts)) {
        return failure();
      }
      numRotationsBefore += counts->numRotationsBefore;
      numRotationsAfter += counts->numRotationsAfter;
      numLayersBefore += counts->numLayersBefore;
      numLayersAfter += counts->numLayersAfter;
      numMerges += counts->numMerges;
      numSkippedMerges += counts->numSkippedMerges;
      numRegroups += counts->numRegroups;
      return success();
    };
    if (failed(transformEachFunction(getOperation(), reduceFunction))) {
      signalPassFailure();
    }
  }
};

} // namespace
