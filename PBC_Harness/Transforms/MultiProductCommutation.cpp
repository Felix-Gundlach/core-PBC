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
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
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
  /// The value that leaves each wire, the last value on it in the window.
  SmallVector<Value> exits;
  /// The wire of each operand of each rotation, by position in program order.
  SmallVector<SmallVector<unsigned>, 4> wiresOf;
  /// The Pauli product of each rotation, by position in program order. Each
  /// product has one bit for each wire.
  SmallVector<PauliString, 4> products;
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

/// The name of `applyPaddedStandardMCR` in diagnostics.
static constexpr StringRef PADDED_MCR_NAME = "padded StandardMCR";

/// Starts an error on @p rotation in a window of the rewrite @p rewrite.
///
/// @p role names the rotation in the window, or is empty if the role is not
/// known yet.
static InFlightDiagnostic emitWindowError(PPROp rotation, StringRef rewrite,
                                          StringRef role) {
  InFlightDiagnostic diagnostic =
      rotation.emitOpError("cannot be rewritten by ");
  diagnostic << rewrite;
  if (!role.empty()) {
    diagnostic << " as rotation " << role;
  }
  diagnostic << ": ";
  return diagnostic;
}

/// Checks that @p second has the angle exponent of @p first, the other
/// rotation of its pair.
static LogicalResult checkMCRPairExponents(PPROp first, PPROp second,
                                           StringRef rewrite,
                                           StringRef firstRole,
                                           StringRef secondRole) {
  if (second.getAngleExponent() == first.getAngleExponent()) {
    return success();
  }
  return emitWindowError(second, rewrite, secondRole)
         << "its angle exponent differs from that of rotation " << firstRole
         << ", but the rotations of a pair must have the same angle exponent";
}

/// Checks that @p rotations, in program order, form a window and have
/// supported angles.
///
/// Each rotation must directly follow the previous one in block order and
/// have an angle exponent of at least 3. @p roles names the rotation at each
/// position, or is empty if the roles are not known yet. @p partners holds
/// for each position the position of the other rotation of its pair. At the
/// second rotation of a pair, the exponents must match. If @p partners is
/// empty, the function does not check pairs.
static LogicalResult checkWindowRotations(ArrayRef<PPROp> rotations,
                                          StringRef rewrite,
                                          ArrayRef<StringRef> roles,
                                          ArrayRef<size_t> partners) {
  auto roleAt = [&](size_t position) {
    return roles.empty() ? StringRef() : roles[position];
  };
  for (size_t position = 0; position < rotations.size(); ++position) {
    PPROp rotation = rotations[position];
    if (position > 0 &&
        rotations[position - 1]->getNextNode() != rotation.getOperation()) {
      return emitWindowError(rotation, rewrite, roleAt(position))
             << "it does not directly follow the previous rotation of the "
                "window";
    }
    if (rotation.isClifford()) {
      return emitWindowError(rotation, rewrite, roleAt(position))
             << "it is a Pauli or Clifford rotation, but the rotations of a "
                "window must have an angle exponent of at least 3";
    }
    if (!partners.empty() && partners[position] < position &&
        failed(checkMCRPairExponents(rotations[partners[position]], rotation,
                                     rewrite, roleAt(partners[position]),
                                     roleAt(position)))) {
      return failure();
    }
  }
  return success();
}

/// Numbers the wires of the window @p rotations, which are in program order,
/// and computes the Pauli products.
static WindowWires numberWindowWires(ArrayRef<PPROp> rotations) {
  WindowWires wires;
  DenseMap<Value, unsigned> wireOf;
  for (PPROp rotation : rotations) {
    SmallVector<unsigned>& wiresOfRotation = wires.wiresOf.emplace_back();
    PauliString& product = wires.products.emplace_back();
    for (auto [operand, letter] : llvm::zip_equal(
             rotation.getQubitsIn(),
             rotation.getPaulis().getAsValueRange<PauliAttr, Pauli>())) {
      const auto [it, inserted] =
          wireOf.try_emplace(operand, wires.entries.size());
      if (inserted) {
        wires.entries.push_back(operand);
        wires.exits.push_back(operand);
      }
      wiresOfRotation.push_back(it->second);
      product.multiply(it->second, letter);
    }
    for (auto [wire, result] :
         llvm::zip_equal(wiresOfRotation, rotation.getQubitsOut())) {
      wireOf[result] = wire;
      wires.exits[wire] = result;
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
  auto emitError = [&](unsigned role) {
    return emitWindowError(byRole[role], rule.name, MCR_ROLE_NAMES[role]);
  };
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
          return emitError(role)
                 << "it commutes with rotation " << MCR_ROLE_NAMES[other]
                 << ", but each rotation of one pair must anticommute with "
                    "each rotation of the other";
        }
        continue;
      }
      if (product == otherProduct) {
        return emitError(role)
               << "it has the axis of rotation " << MCR_ROLE_NAMES[other]
               << ", but the rotations of a pair must have different axes";
      }
      if (product.anticommutes(otherProduct)) {
        return emitError(role)
               << "it anticommutes with rotation " << MCR_ROLE_NAMES[other]
               << ", but the rotations of a pair must commute";
      }
    }
  }
  return emitError(MCR_ROLE_D) << "its axis is not the axis of the product ABC";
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

/// Returns the opposite sign.
static Sign negateMCRSign(Sign sign) {
  return sign == Sign::Plus ? Sign::Minus : Sign::Plus;
}

/// Applies @p rule to the rotations @p byRole, which are in role order.
static FailureOr<MultiProductRewrite>
applyMultiProductRewrite(std::array<PPROp, 4> byRole, const MCRRule& rule,
                         RewriterBase& rewriter) {
  assert(rule.programOrder.back() == MCR_ROLE_D && "D is last");
  assert(llvm::all_of(byRole, [](PPROp rotation) { return bool(rotation); }) &&
         "the window needs four rotations");
  // The window in program order.
  std::array<PPROp, 4> rotations;
  std::array<StringRef, 4> roles;
  std::array<size_t, 4> partners{};
  for (auto [position, role] : llvm::enumerate(rule.programOrder)) {
    rotations[position] = byRole[role];
    roles[position] = MCR_ROLE_NAMES[role];
    partners[position] = static_cast<size_t>(
        llvm::find(rule.programOrder, role ^ 1U) - rule.programOrder.begin());
  }
  if (failed(checkWindowRotations(rotations, rule.name, roles, partners))) {
    return failure();
  }
  const WindowWires wires = numberWindowWires(rotations);
  // The wires and the products by role.
  std::array<ArrayRef<unsigned>, 4> wiresOf;
  std::array<PauliString, 4> products;
  for (auto [position, role] : llvm::enumerate(rule.programOrder)) {
    wiresOf[role] = wires.wiresOf[position];
    products[role] = wires.products[position];
  }
  const FailureOr<Sign> sign = getRelationSign(byRole, products, rule);
  if (failed(sign)) {
    return failure();
  }
  const unsigned splitRole = rule.programOrder.front();
  const bool splits = *sign != rule.directSign;
  if (splits && byRole[splitRole].getAngleExponent() != 3) {
    return emitWindowError(byRole[splitRole], rule.name,
                           MCR_ROLE_NAMES[splitRole])
           << "the sign of the relation requires a split into a Clifford "
              "rotation and a pi_8 rotation, which needs an angle exponent of "
              "3";
  }

  // The new rotations go before the window and take the values that enter
  // it. `current` holds the last value on each wire.
  const OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(rotations.front());
  SmallVector<Value> current = wires.entries;
  auto create = [&](unsigned role, Sign rotationSign, uint64_t exponent) {
    PPROp original = byRole[role];
    SmallVector<Value> operands = llvm::map_to_vector(
        wiresOf[role], [&](unsigned wire) { return current[wire]; });
    SmallVector<Pauli> letters = llvm::to_vector(
        original.getPaulis().getAsValueRange<PauliAttr, Pauli>());
    auto rotation = PPROp::create(rewriter, original.getLoc(), operands,
                                  letters, rotationSign, exponent);
    for (auto [wire, result] :
         llvm::zip_equal(wiresOf[role], rotation.getQubitsOut())) {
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
      rotationSign = negateMCRSign(rotationSign);
    }
    result.rotations[position] =
        create(role, rotationSign, original.getAngleExponent());
  }

  // From the last rotation backward, the window rotations that use a result
  // are erased before it is replaced. A result that still has uses leaves
  // the window, so it is the last value on its wire.
  for (const unsigned role : llvm::reverse(rule.programOrder)) {
    SmallVector<Value> replacements = llvm::map_to_vector(
        wiresOf[role], [&](unsigned wire) { return current[wire]; });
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

FailureOr<PaddedMultiProductRewrite>
mlir::pbc::applyPaddedStandardMCR(PPROp first, PPROp second, PPROp third,
                                  RewriterBase& rewriter) {
  std::array<PPROp, 3> window = {first, second, third};
  // The roles are not known before the products are.
  if (failed(checkWindowRotations(window, PADDED_MCR_NAME, {}, {}))) {
    return failure();
  }
  const WindowWires wires = numberWindowWires(window);
  ArrayRef<PauliString> products = wires.products;
  // S anticommutes with P and Q, which commute, so S is the first rotation
  // or the last one, never both.
  bool padsBefore = false;
  if (products[0].anticommutes(products[1]) &&
      products[0].anticommutes(products[2])) {
    padsBefore = true;
  } else if (!products[2].anticommutes(products[0]) ||
             !products[2].anticommutes(products[1])) {
    return emitWindowError(first, PADDED_MCR_NAME, "")
           << "neither it nor the last rotation of the window anticommutes "
              "with both other rotations";
  }
  // The positions of S, P, and Q in the window.
  const size_t s = padsBefore ? 0 : 2;
  const size_t p = padsBefore ? 1 : 0;
  const size_t q = padsBefore ? 2 : 1;
  if (failed(checkMCRPairExponents(window[p], window[q], PADDED_MCR_NAME, "P",
                                   "Q"))) {
    return failure();
  }
  // M = SPQ = PQS, because S anticommutes with P and Q.
  const std::optional<SignedPauliString> axis =
      getMultiProductAxis(products[p], products[q], products[s]);
  if (!axis) {
    // S anticommutes with P and Q, so the pair breaks a condition.
    if (products[p] == products[q]) {
      return emitWindowError(window[q], PADDED_MCR_NAME, "Q")
             << "it has the axis of rotation P, but the rotations of a pair "
                "must have different axes";
    }
    return emitWindowError(window[q], PADDED_MCR_NAME, "Q")
           << "it anticommutes with rotation P, but the rotations of a pair "
              "must commute";
  }

  // In both cases, StandardMCR exchanges directly if X = −PQS for the
  // signed axes. With PQS = s_P·s_Q·s_S·sign·M, the sign of X is
  // −s_P·s_Q·s_S·sign.
  Sign padSign = negateMCRSign(axis->sign);
  for (const size_t position : {s, p, q}) {
    if (window[position].getSign() == Sign::Minus) {
      padSign = negateMCRSign(padSign);
    }
  }
  const SmallVector<unsigned> padWires = axis->product.getSupport();
  const SmallVector<Pauli> letters = llvm::map_to_vector(
      padWires, [&](unsigned wire) { return axis->product.getLetter(wire); });
  auto createPad = [&](ValueRange operands, Sign sign) {
    return PPROp::create(rewriter, window[s].getLoc(), operands, letters, sign,
                         window[s].getAngleExponent());
  };

  // Insert Y and X before the window on the values that enter it, or X and
  // Y after the window on the values that leave it. In linear IR, each of
  // these values has one use apart from the new rotation, which moves to
  // the results of the pair.
  const OpBuilder::InsertionGuard guard(rewriter);
  PaddedMultiProductRewrite result;
  if (padsBefore) {
    SmallVector<Value> entries = llvm::map_to_vector(
        padWires, [&](unsigned wire) { return wires.entries[wire]; });
    rewriter.setInsertionPoint(first);
    PPROp compensation = createPad(entries, negateMCRSign(padSign));
    PPROp pad = createPad(compensation.getQubitsOut(), padSign);
    for (auto [entry, padResult] :
         llvm::zip_equal(entries, pad.getQubitsOut())) {
      rewriter.replaceAllUsesExcept(entry, padResult, compensation);
    }
    // StandardMCR on X, S, P, Q gives P, Q, X, S.
    const FailureOr<MultiProductRewrite> exchange = applyMultiProductRewrite(
        {pad, window[s], window[p], window[q]}, STANDARD_MCR, rewriter);
    assert(succeeded(exchange) && !exchange->clifford &&
           "the pad completes a direct StandardMCR window");
    if (failed(exchange)) {
      return failure();
    }
    result.rotations = {
        compensation,           exchange->rotations[0], exchange->rotations[1],
        exchange->rotations[2], exchange->rotations[3],
    };
    return result;
  }
  SmallVector<Value> exits = llvm::map_to_vector(
      padWires, [&](unsigned wire) { return wires.exits[wire]; });
  rewriter.setInsertionPointAfter(third);
  PPROp pad = createPad(exits, padSign);
  PPROp compensation = createPad(pad.getQubitsOut(), negateMCRSign(padSign));
  for (auto [exit, compensationResult] :
       llvm::zip_equal(exits, compensation.getQubitsOut())) {
    rewriter.replaceAllUsesExcept(exit, compensationResult, pad);
  }
  // StandardMCR on P, Q, S, X gives S, X, P, Q.
  const FailureOr<MultiProductRewrite> exchange = applyMultiProductRewrite(
      {window[p], window[q], window[s], pad}, STANDARD_MCR, rewriter);
  assert(succeeded(exchange) && !exchange->clifford &&
         "the pad completes a direct StandardMCR window");
  if (failed(exchange)) {
    return failure();
  }
  result.rotations = {
      exchange->rotations[0], exchange->rotations[1], exchange->rotations[2],
      exchange->rotations[3], compensation,
  };
  return result;
}
