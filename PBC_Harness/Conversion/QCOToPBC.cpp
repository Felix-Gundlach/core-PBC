/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Conversion/QCOToPBC.h"

#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <utility>

namespace mlir::pbc {

#define GEN_PASS_DEF_QCOTOPBC
#include "Conversion/QCOToPBC.h.inc"

namespace {

/// A Pauli product rotation `P_{s·π/2^k}` in the rewrite of a gate.
///
/// Letter `i` of `paulis` acts on the gate qubit `qubits[i]`, counted in
/// operand order. Entries of `qubits` after the last letter are unused.
struct Rotation {
  StringRef paulis;
  std::array<size_t, 2> qubits;
  Sign sign;
  uint64_t angleExponent;
};

/// The exact rewrite `e^{iθ} · R_n ⋯ R_1` of a gate, with `R_1` applied first.
struct GateRewrite {
  double phase;
  ArrayRef<Rotation> rotations;
};

} // namespace

// Litinski writes these products without their global phases. A π/2 rotation
// is a Pauli operator up to phase, `P_{π/2} = −i·P` (Sec. 2). The phases in
// getGateRewrite() make each rewrite exact.
static constexpr std::array X_ROTATIONS = {Rotation{"X", {0}, Sign::Plus, 1}};
static constexpr std::array Y_ROTATIONS = {Rotation{"Y", {0}, Sign::Plus, 1}};
static constexpr std::array Z_ROTATIONS = {Rotation{"Z", {0}, Sign::Plus, 1}};
// Fig. 5: H = Z_{π/4} · X_{π/4} · Z_{π/4}, S = Z_{π/4}, T = Z_{π/8}.
static constexpr std::array H_ROTATIONS = {
    Rotation{"Z", {0}, Sign::Plus, 2},
    Rotation{"X", {0}, Sign::Plus, 2},
    Rotation{"Z", {0}, Sign::Plus, 2},
};
static constexpr std::array S_ROTATIONS = {Rotation{"Z", {0}, Sign::Plus, 2}};
static constexpr std::array T_ROTATIONS = {Rotation{"Z", {0}, Sign::Plus, 3}};
// Fig. 5c: CNOT = (Z⊗X)_{π/4} · (1⊗X)_{−π/4} · (Z⊗1)_{−π/4}. Qubit 0 is the
// control and qubit 1 the target, so the last two rotations act on the target
// alone and on the control alone. The three rotations commute.
static constexpr std::array CNOT_ROTATIONS = {
    Rotation{"ZX", {0, 1}, Sign::Plus, 2},
    Rotation{"X", {1}, Sign::Minus, 2},
    Rotation{"Z", {0}, Sign::Minus, 2},
};

/// Returns true if @p op is a CNOT.
///
/// A CNOT has one control, one target, and `qco.x` as the only unitary
/// operation in its body.
static bool isCNOT(qco::CtrlOp op) {
  if (op.getNumControls() != 1 || op.getNumTargets() != 1) {
    return false;
  }
  auto gate = mqt::getSoleBodyUnitary<qco::UnitaryOpInterface>(*op.getBody());
  return gate && isa<qco::XOp>(gate.getOperation());
}

/// Returns the rewrite of the gate @p op.
///
/// \returns The rewrite, or `std::nullopt` if the pass does not support @p op.
static std::optional<GateRewrite> getGateRewrite(Operation* op) {
  using std::numbers::pi;
  return TypeSwitch<Operation*, std::optional<GateRewrite>>(op)
      // X = e^{iπ/2} · X_{π/2}, and likewise for Y and Z.
      .Case([](qco::XOp) { return GateRewrite{pi / 2, X_ROTATIONS}; })
      .Case([](qco::YOp) { return GateRewrite{pi / 2, Y_ROTATIONS}; })
      .Case([](qco::ZOp) { return GateRewrite{pi / 2, Z_ROTATIONS}; })
      // Z_{π/4} = e^{−iπ/4} · S and S · X_{π/4} · S = H.
      .Case([](qco::HOp) { return GateRewrite{pi / 2, H_ROTATIONS}; })
      .Case([](qco::SOp) { return GateRewrite{pi / 4, S_ROTATIONS}; })
      .Case([](qco::TOp) { return GateRewrite{pi / 8, T_ROTATIONS}; })
      // Litinski's product is e^{iπ/4} · CNOT.
      .Case([](qco::CtrlOp op) -> std::optional<GateRewrite> {
        if (!isCNOT(op)) {
          return std::nullopt;
        }
        return GateRewrite{-pi / 4, CNOT_ROTATIONS};
      })
      .Default(std::nullopt);
}

/// Returns true if the pass must replace @p op.
///
/// These are `qco.measure` and every QCO unitary operation except
/// `qco.gphase`.
static bool mustConvert(Operation* op) {
  if (!isa_and_present<qco::QCODialect>(op->getDialect())) {
    return false;
  }
  return isa<qco::MeasureOp>(op) ||
         (isa<qco::UnitaryOpInterface>(op) && !isa<qco::GPhaseOp>(op));
}

/// Returns true if a pattern of the pass replaces @p op.
static bool canConvert(Operation* op) {
  return isa<qco::MeasureOp, qco::BarrierOp>(op) ||
         getGateRewrite(op).has_value();
}

/// Reports every operation that the pass must replace but cannot.
///
/// The walk does not enter the regions of an operation that the pass replaces
/// or rejects as a whole, such as the body of a CNOT.
static LogicalResult checkSupported(Operation* root) {
  bool supported = true;
  root->walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (!mustConvert(op)) {
      return WalkResult::advance();
    }
    if (!canConvert(op)) {
      supported = false;
      auto diagnostic = op->emitOpError("cannot be converted to PBC: ");
      if (isa<qco::CtrlOp>(op)) {
        diagnostic << "the only supported controlled gate is CNOT, a qco.ctrl "
                      "with one control, one target, and a body whose only "
                      "gate is qco.x";
      } else {
        diagnostic << "the supported gates are X, Y, Z, H, S, T, and CNOT";
      }
    }
    return WalkResult::skip();
  });
  return success(supported);
}

namespace {

/// Replaces a supported gate with its global phase and rotations.
struct GateToRotations final
    : OpInterfaceConversionPattern<qco::UnitaryOpInterface> {
  using Base::Base;

  LogicalResult
  matchAndRewrite(qco::UnitaryOpInterface op, ArrayRef<Value> operands,
                  ConversionPatternRewriter& rewriter) const override {
    const auto gateRewrite = getGateRewrite(op);
    if (!gateRewrite) {
      return rewriter.notifyMatchFailure(op, "not a supported gate");
    }

    auto loc = op->getLoc();
    qco::GPhaseOp::create(rewriter, loc, gateRewrite->phase);
    // The current value of each gate qubit. The supported gates have no
    // parameters, and their results continue their operands in order.
    SmallVector<Value> qubits(operands);
    for (const auto& rotation : gateRewrite->rotations) {
      auto positions =
          ArrayRef(rotation.qubits).take_front(rotation.paulis.size());
      SmallVector<Value> rotationQubits;
      SmallVector<Pauli> letters;
      for (auto [i, position] : llvm::enumerate(positions)) {
        const auto letter = symbolizePauli(rotation.paulis.substr(i, 1));
        assert(letter && "a rotation has only the letters X, Y, and Z");
        rotationQubits.push_back(qubits[position]);
        letters.push_back(*letter);
      }
      auto ppr = PPROp::create(rewriter, loc, rotationQubits, letters,
                               rotation.sign, rotation.angleExponent);
      for (auto [position, qubit] :
           llvm::zip_equal(positions, ppr.getQubitsOut())) {
        qubits[position] = qubit;
      }
    }
    rewriter.replaceOp(op, qubits);
    return success();
  }
};

/// Replaces `qco.measure` with `pbc.ppm Z`.
///
/// Both operations return the qubit and then the outcome. Outcome 0 means
/// `|0⟩`, the +1 eigenstate of `Z`.
struct MeasureToPPM final : OpConversionPattern<qco::MeasureOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::MeasureOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<PPMOp>(op, adaptor.getQubitIn(),
                                       ArrayRef{Pauli::Z}, Sign::Plus);
    return success();
  }
};

/// Removes `qco.barrier`, which does not change the state of its qubits.
struct EraseBarrier final : OpConversionPattern<qco::BarrierOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::BarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOp(op, adaptor.getQubitsIn());
    return success();
  }
};

struct QCOToPBC final : impl::QCOToPBCBase<QCOToPBC> {
  using QCOToPBCBase::QCOToPBCBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    // Fail before any change, with a diagnostic for each unsupported
    // operation.
    if (failed(checkSupported(moduleOp))) {
      signalPassFailure();
      return;
    }

    auto* context = &getContext();
    // Everything that the pass does not have to replace is legal, including
    // the new `pbc.ppr`, `pbc.ppm`, and `qco.gphase` operations.
    ConversionTarget target(*context);
    target.markUnknownOpDynamicallyLegal(
        [](Operation* op) { return !mustConvert(op); });
    RewritePatternSet patterns(context);
    patterns.add<GateToRotations, MeasureToPPM, EraseBarrier>(context);
    if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::pbc
