/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Transforms/MultiProductCommutation.h"

#include "Analysis/PauliString.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

using namespace mlir;
using namespace mlir::pbc;

// The rotations of a window, by their names in the paper. A role and its
// partner in the same pair differ only in the lowest bit.
static constexpr unsigned MCR_ROLE_A = 0;
static constexpr unsigned MCR_ROLE_B = 1;
static constexpr unsigned MCR_ROLE_C = 2;
static constexpr unsigned MCR_ROLE_D = 3;
static constexpr std::array<StringRef, 4> MCR_ROLE_NAMES = {"A", "B", "C", "D"};

namespace {

/// The window and the sign rule of one MCR rewrite.
struct MCRRule {
  /// The name of the rewrite in diagnostics.
  StringRef name;
  /// The roles in program order. `D` is last.
  std::array<unsigned, 4> programOrder;
  /// The roles in the order after the rewrite.
  std::array<unsigned, 4> newOrder;
  /// The sign `σ` of `D = σ·ABC` for which the rewrite exchanges the
  /// rotations directly. For the other sign, it splits the first rotation in
  /// program order.
  Sign directSign;
};

/// The rotations of a window on local wires.
///
/// An operand that is not a result of an earlier window rotation starts a
/// wire, and a result continues the wire of its operand.
struct WindowWires {
  /// The value that enters each wire.
  SmallVector<Value> entries;
  /// The wire of each operand of each rotation, by role.
  std::array<SmallVector<unsigned>, 4> wiresOf;
  /// The Pauli product of each rotation, by role. Each product has one bit
  /// for each wire.
  std::array<PauliString, 4> products;
};

} // namespace

static constexpr MCRRule STANDARD_MCR = {
    .name = "StandardMCR",
    .programOrder = {MCR_ROLE_A, MCR_ROLE_B, MCR_ROLE_C, MCR_ROLE_D},
    .newOrder = {MCR_ROLE_C, MCR_ROLE_D, MCR_ROLE_A, MCR_ROLE_B},
    .directSign = Sign::Minus,
};

static constexpr MCRRule ENDPOINT_MCR = {
    .name = "EndpointMCR",
    .programOrder = {MCR_ROLE_C, MCR_ROLE_A, MCR_ROLE_B, MCR_ROLE_D},
    .newOrder = {MCR_ROLE_D, MCR_ROLE_A, MCR_ROLE_B, MCR_ROLE_C},
    .directSign = Sign::Plus,
};

/// Starts an error on the rotation with role @p role in a window of @p rule.
static InFlightDiagnostic emitWindowError(PPROp rotation, const MCRRule& rule,
                                          unsigned role) {
  return rotation.emitOpError("cannot be rewritten by ")
         << rule.name << " as rotation " << MCR_ROLE_NAMES[role] << ": ";
}

/// Checks that the rotations form a window and have supported angles.
static LogicalResult checkWindowRotations(std::array<PPROp, 4> byRole,
                                          const MCRRule& rule) {
  for (auto [position, role] : llvm::enumerate(rule.programOrder)) {
    PPROp rotation = byRole[role];
    if (position > 0 &&
        byRole[rule.programOrder[position - 1]]->getNextNode() !=
            rotation.getOperation()) {
      return emitWindowError(rotation, rule, role)
             << "it does not directly follow the previous rotation of the "
                "window";
    }
    if (rotation.isClifford()) {
      return emitWindowError(rotation, rule, role)
             << "it is a Pauli or Clifford rotation, but the rotations of a "
                "window must have an angle exponent of at least 3";
    }
    // Check each pair at its second rotation in program order.
    const unsigned partner = role ^ 1U;
    if (llvm::is_contained(
            ArrayRef<unsigned>(rule.programOrder).take_front(position),
            partner) &&
        rotation.getAngleExponent() != byRole[partner].getAngleExponent()) {
      return emitWindowError(rotation, rule, role)
             << "its angle exponent differs from that of rotation "
             << MCR_ROLE_NAMES[partner]
             << ", but the rotations of a pair must have the same angle "
                "exponent";
    }
  }
  return success();
}

/// Numbers the wires of the window and computes the Pauli products.
static WindowWires numberWindowWires(std::array<PPROp, 4> byRole,
                                     const MCRRule& rule) {
  WindowWires wires;
  DenseMap<Value, unsigned> wireOf;
  for (const unsigned role : rule.programOrder) {
    PPROp rotation = byRole[role];
    for (auto [operand, letter] : llvm::zip_equal(
             rotation.getQubitsIn(),
             rotation.getPaulis().getAsValueRange<PauliAttr, Pauli>())) {
      const auto [it, inserted] =
          wireOf.try_emplace(operand, wires.entries.size());
      if (inserted) {
        wires.entries.push_back(operand);
      }
      wires.wiresOf[role].push_back(it->second);
      wires.products[role].multiply(it->second, letter);
    }
    for (auto [wire, result] :
         llvm::zip_equal(wires.wiresOf[role], rotation.getQubitsOut())) {
      wireOf[result] = wire;
    }
  }
  for (PauliString& product : wires.products) {
    product.resize(wires.entries.size());
  }
  return wires;
}

/// Emits an error on the first rotation in program order that breaks the
/// relation, which `getMultiProductSign` rejected.
static LogicalResult diagnoseRelation(std::array<PPROp, 4> byRole,
                                      ArrayRef<PauliString> products,
                                      const MCRRule& rule) {
  // The first three rotations in program order are A, B, and C. Check each
  // against the earlier ones.
  for (size_t position = 1; position < 3; ++position) {
    const unsigned role = rule.programOrder[position];
    for (const unsigned other :
         ArrayRef<unsigned>(rule.programOrder).take_front(position)) {
      const PauliString& product = products[role];
      const PauliString& otherProduct = products[other];
      if ((role ^ 1U) != other) {
        if (!product.anticommutes(otherProduct)) {
          return emitWindowError(byRole[role], rule, role)
                 << "it commutes with rotation " << MCR_ROLE_NAMES[other]
                 << ", but each rotation of one pair must anticommute with "
                    "each rotation of the other";
        }
        continue;
      }
      if (product == otherProduct) {
        return emitWindowError(byRole[role], rule, role)
               << "it has the axis of rotation " << MCR_ROLE_NAMES[other]
               << ", but the rotations of a pair must have different axes";
      }
      if (product.anticommutes(otherProduct)) {
        return emitWindowError(byRole[role], rule, role)
               << "it anticommutes with rotation " << MCR_ROLE_NAMES[other]
               << ", but the rotations of a pair must commute";
      }
    }
  }
  return emitWindowError(byRole[MCR_ROLE_D], rule, MCR_ROLE_D)
         << "its axis is not the axis of the product ABC";
}

/// Returns the sign `σ` of `D = σ·ABC` for the signed axes.
///
/// \returns Failure, with an error on the first rotation in program order
///          that breaks the relation, if the relation does not hold.
static FailureOr<Sign> getRelationSign(std::array<PPROp, 4> byRole,
                                       ArrayRef<PauliString> products,
                                       const MCRRule& rule) {
  const std::optional<Sign> sign =
      getMultiProductSign(products[MCR_ROLE_A], products[MCR_ROLE_B],
                          products[MCR_ROLE_C], products[MCR_ROLE_D]);
  if (!sign) {
    return diagnoseRelation(byRole, products, rule);
  }
  // σ = s_D·s·s_A·s_B·s_C.
  bool negative = *sign == Sign::Minus;
  for (PPROp rotation : byRole) {
    negative = negative != (rotation.getSign() == Sign::Minus);
  }
  return negative ? Sign::Minus : Sign::Plus;
}

/// Applies @p rule to the rotations @p byRole, which are in role order.
static FailureOr<MultiProductRewrite>
applyMultiProductRewrite(std::array<PPROp, 4> byRole, const MCRRule& rule,
                         RewriterBase& rewriter) {
  assert(rule.programOrder.back() == MCR_ROLE_D && "D is last");
  assert(llvm::all_of(byRole, [](PPROp rotation) { return bool(rotation); }) &&
         "the window needs four rotations");
  if (failed(checkWindowRotations(byRole, rule))) {
    return failure();
  }
  const WindowWires wires = numberWindowWires(byRole, rule);
  const FailureOr<Sign> sign = getRelationSign(byRole, wires.products, rule);
  if (failed(sign)) {
    return failure();
  }
  const unsigned splitRole = rule.programOrder.front();
  const bool splits = *sign != rule.directSign;
  if (splits && byRole[splitRole].getAngleExponent() != 3) {
    return emitWindowError(byRole[splitRole], rule, splitRole)
           << "the sign of the relation requires a split into a Clifford "
              "rotation and a pi_8 rotation, which needs an angle exponent of "
              "3";
  }

  // The new rotations go before the window and take the values that enter
  // it. `current` holds the last value on each wire.
  const OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(byRole[rule.programOrder.front()]);
  SmallVector<Value> current = wires.entries;
  auto create = [&](unsigned role, Sign rotationSign, uint64_t exponent) {
    PPROp original = byRole[role];
    SmallVector<Value> operands = llvm::map_to_vector(
        wires.wiresOf[role], [&](unsigned wire) { return current[wire]; });
    SmallVector<Pauli> letters = llvm::to_vector(
        original.getPaulis().getAsValueRange<PauliAttr, Pauli>());
    auto rotation = PPROp::create(rewriter, original.getLoc(), operands,
                                  letters, rotationSign, exponent);
    for (auto [wire, result] :
         llvm::zip_equal(wires.wiresOf[role], rotation.getQubitsOut())) {
      current[wire] = result;
    }
    return rotation;
  };

  MultiProductRewrite result;
  if (splits) {
    // P_{π/8} = P_{π/4}·P_{−π/8}. The two factors commute.
    result.clifford =
        create(splitRole, byRole[splitRole].getSign(), /*exponent=*/2);
  }
  for (auto [position, role] : llvm::enumerate(rule.newOrder)) {
    PPROp original = byRole[role];
    Sign rotationSign = original.getSign();
    if (splits && role == splitRole) {
      rotationSign = rotationSign == Sign::Plus ? Sign::Minus : Sign::Plus;
    }
    result.rotations[position] =
        create(role, rotationSign, original.getAngleExponent());
  }

  // From the last rotation backward, the window rotations that use a result
  // are erased before it is replaced. A result that still has uses leaves
  // the window, so it is the last value on its wire.
  for (const unsigned role : llvm::reverse(rule.programOrder)) {
    SmallVector<Value> replacements = llvm::map_to_vector(
        wires.wiresOf[role], [&](unsigned wire) { return current[wire]; });
    rewriter.replaceOp(byRole[role], replacements);
  }
  return result;
}

FailureOr<MultiProductRewrite>
mlir::pbc::applyStandardMCR(PPROp a, PPROp b, PPROp c, PPROp d,
                            RewriterBase& rewriter) {
  return applyMultiProductRewrite({a, b, c, d}, STANDARD_MCR, rewriter);
}

FailureOr<MultiProductRewrite>
mlir::pbc::applyEndpointMCR(PPROp c, PPROp a, PPROp b, PPROp d,
                            RewriterBase& rewriter) {
  return applyMultiProductRewrite({a, b, c, d}, ENDPOINT_MCR, rewriter);
}
