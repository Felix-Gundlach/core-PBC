/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Conversion/PBCToQCO.h"

#include "mqt/Dialect/QCO/IR/QCODialect.h" // IWYU pragma: keep
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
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

#include <cstddef>
#include <utility>

namespace mlir::pbc {

#define GEN_PASS_DEF_PBCTOQCO
#include "Conversion/PBCToQCO.h.inc"

/// Returns the operand indices whose letter is not I, in operand order.
static SmallVector<size_t> getSupport(ArrayRef<Pauli> letters) {
  SmallVector<size_t> support;
  for (auto [i, letter] : llvm::enumerate(letters)) {
    if (letter != Pauli::I) {
      support.push_back(i);
    }
  }
  return support;
}

/// Emits a CNOT from @p control onto @p target and updates both values.
static void emitCNOT(OpBuilder& builder, Location loc, Value& control,
                     Value& target) {
  auto cnot =
      qco::CtrlOp::create(builder, loc, control, target, [&](Value bodyTarget) {
        return qco::XOp::create(builder, loc, bodyTarget).getQubitOut();
      });
  control = cnot.getOutputControl(0);
  target = cnot.getOutputTarget(0);
}

namespace {

/// The current values of the operands of a Pauli product, and the gates that
/// map the product to `Z` on one operand.
///
/// For the product `P` with the support `S`, `toZ()` applies a Clifford `V`
/// with `V P V† = Z_t`, where `t` is the last operand in `S`, and `fromZ()`
/// applies `V†`. `V` is a basis change on each operand in `S` followed by a
/// CNOT from each other operand in `S` onto `t`.
class ProductBasis {
public:
  ProductBasis(OpBuilder& builder, Location loc, ValueRange qubits,
               ArrayRef<Pauli> letters)
      : builder_(builder), loc_(loc), qubits_(qubits), letters_(letters),
        support_(getSupport(letters)) {}

  /// Returns true if every letter is I.
  [[nodiscard]] bool isIdentity() const { return support_.empty(); }

  /// Returns the current value of the operand `t`.
  ///
  /// Requires a product with a letter other than I.
  [[nodiscard]] Value& target() { return qubits_[support_.back()]; }

  /// Returns the current values of all operands, in operand order.
  [[nodiscard]] ArrayRef<Value> qubits() const { return qubits_; }

  /// Applies `V`: the basis changes in operand order, then the CNOTs.
  void toZ() {
    for (const size_t i : support_) {
      Value& qubit = qubits_[i];
      // H X H = Z, and H S† Y S H = H X H = Z.
      if (letters_[i] == Pauli::Y) {
        qubit = qco::SdgOp::create(builder_, loc_, qubit).getQubitOut();
      }
      if (letters_[i] != Pauli::Z) {
        qubit = qco::HOp::create(builder_, loc_, qubit).getQubitOut();
      }
    }
    // Conjugation by CNOT(c, t) maps Z_c Z_t to Z_t.
    for (const size_t i : ArrayRef(support_).drop_back()) {
      emitCNOT(builder_, loc_, qubits_[i], target());
    }
  }

  /// Applies `V†`: the CNOTs in reverse order, then the inverse basis changes
  /// in reverse operand order.
  void fromZ() {
    for (const size_t i : llvm::reverse(ArrayRef(support_).drop_back())) {
      emitCNOT(builder_, loc_, qubits_[i], target());
    }
    for (const size_t i : llvm::reverse(support_)) {
      Value& qubit = qubits_[i];
      if (letters_[i] != Pauli::Z) {
        qubit = qco::HOp::create(builder_, loc_, qubit).getQubitOut();
      }
      if (letters_[i] == Pauli::Y) {
        qubit = qco::SOp::create(builder_, loc_, qubit).getQubitOut();
      }
    }
  }

private:
  OpBuilder& builder_;
  Location loc_;
  SmallVector<Value> qubits_;
  SmallVector<Pauli> letters_;
  SmallVector<size_t> support_;
};

} // namespace

/// Emits `(Z)_φ` on @p qubit for the rotation @p op and updates @p qubit.
///
/// `(Z)_φ = e^{−iφ} · p(2φ)` with `p(θ) = diag(1, e^{iθ})`. For `k ≤ 3`,
/// `p(2φ)` is Z, S or S†, or T or T†, and a `qco.gphase(−φ)` adds the phase.
/// For `k ≥ 4`, `qco.rz(2φ) = diag(e^{−iφ}, e^{iφ})` is exact.
static void emitZRotation(OpBuilder& builder, Location loc, PPROp op,
                          Value& qubit) {
  const double angle = op.getAngle();
  const bool plus = op.getSign() == Sign::Plus;
  switch (op.getAngleExponent()) {
  case 1:
    qubit = qco::ZOp::create(builder, loc, qubit).getQubitOut();
    break;
  case 2:
    qubit = plus ? qco::SOp::create(builder, loc, qubit).getQubitOut()
                 : qco::SdgOp::create(builder, loc, qubit).getQubitOut();
    break;
  case 3:
    qubit = plus ? qco::TOp::create(builder, loc, qubit).getQubitOut()
                 : qco::TdgOp::create(builder, loc, qubit).getQubitOut();
    break;
  default:
    qubit = qco::RZOp::create(builder, loc, qubit, 2.0 * angle).getQubitOut();
    return;
  }
  qco::GPhaseOp::create(builder, loc, -angle);
}

namespace {

/// Replaces `pbc.ppr` with `V† · (Z_t)_φ · V`.
struct PPRToGates final : OpConversionPattern<PPROp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(PPROp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto loc = op.getLoc();
    ProductBasis basis(rewriter, loc, adaptor.getQubitsIn(),
                       llvm::to_vector(op.getLetters()));
    if (basis.isIdentity()) {
      // A rotation whose letters are all I is the global phase e^{−iφ}.
      qco::GPhaseOp::create(rewriter, loc, -op.getAngle());
    } else {
      basis.toZ();
      emitZRotation(rewriter, loc, op, basis.target());
      basis.fromZ();
    }
    rewriter.replaceOp(op, basis.qubits());
    return success();
  }
};

/// Replaces `pbc.ppm` with `V† · M_Z(t) · V`.
///
/// Both operations return the qubits and then the outcome. Outcome 0 of
/// `qco.measure` means `|0⟩`, the eigenvalue +1 of `Z_t`, and `V` maps the
/// eigenspace +1 of `P` to that of `Z_t`.
struct PPMToMeasurement final : OpConversionPattern<PPMOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(PPMOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto loc = op.getLoc();
    const bool minus = op.getSign() == Sign::Minus;
    ProductBasis basis(rewriter, loc, adaptor.getQubitsIn(),
                       llvm::to_vector(op.getLetters()));
    Value outcome;
    if (basis.isIdentity()) {
      // The outcome of measuring ±I is fixed: 1 for −I, 0 for +I.
      outcome =
          arith::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(minus));
    } else {
      basis.toZ();
      Value& target = basis.target();
      // X Z X = −Z, so the X gates measure −Z_t instead of Z_t.
      if (minus) {
        target = qco::XOp::create(rewriter, loc, target).getQubitOut();
      }
      auto measure = qco::MeasureOp::create(rewriter, loc, target);
      target = measure.getQubitOut();
      outcome = measure.getResult();
      if (minus) {
        target = qco::XOp::create(rewriter, loc, target).getQubitOut();
      }
      basis.fromZ();
    }
    SmallVector<Value> results(basis.qubits());
    results.push_back(outcome);
    rewriter.replaceOp(op, results);
    return success();
  }
};

struct PBCToQCO final : impl::PBCToQCOBase<PBCToQCO> {
  using PBCToQCOBase::PBCToQCOBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    // Fail before any change, with a diagnostic for each layer.
    bool hasLayers = false;
    moduleOp.walk([&](LayerOp layer) {
      hasLayers = true;
      layer.emitOpError("cannot be lowered to QCO: run pbc-inline-layers "
                        "first to replace the layer with its rotations");
    });
    if (hasLayers) {
      signalPassFailure();
      return;
    }

    auto* context = &getContext();
    ConversionTarget target(*context);
    target.addIllegalOp<PPROp, PPMOp>();
    target.markUnknownOpDynamicallyLegal([](Operation*) { return true; });
    RewritePatternSet patterns(context);
    patterns.add<PPRToGates, PPMToMeasurement>(context);
    if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::pbc
