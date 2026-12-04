/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "OutcomeSimulator.h"

#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <bit>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::pbc;
using mlir::pbc::test::Distribution;

namespace {

using Amplitude = std::complex<double>;

/// The most qubits that the oracle simulates.
constexpr size_t MAX_QUBITS = 5;

/// Branches with a smaller probability do not change the distribution.
constexpr double NEGLIGIBLE_PROBABILITY = 1e-24;

} // namespace

/// Returns `i^n`.
static Amplitude powerOfI(size_t n) {
  switch (n % 4) {
  case 0:
    return {1.0, 0.0};
  case 1:
    return {0.0, 1.0};
  case 2:
    return {-1.0, 0.0};
  default:
    return {0.0, -1.0};
  }
}

static double probabilityOf(ArrayRef<Amplitude> state) {
  double sum = 0.0;
  for (const Amplitude& amplitude : state) {
    sum += std::norm(amplitude);
  }
  return sum;
}

namespace {

/// The state-vector simulation of `simulateOutcomes`. Qubit `q` is bit `q` of
/// a basis state.
class OutcomeSimulator {
public:
  /// Returns the distribution of the results of @p func.
  ///
  /// Reports a test failure and returns std::nullopt if @p func is not
  /// supported or has more than MAX_QUBITS qubits.
  std::optional<Distribution> run(func::FuncOp func) {
    Block& body = func.getBody().front();
    if (body.getNumArguments() != 0 || failed(assignQubits(body))) {
      return std::nullopt;
    }

    struct Branch {
      Operation* next;
      SmallVector<Amplitude> state;
      DenseMap<Value, bool> outcomes;
    };
    Branch initial;
    initial.next = &body.front();
    initial.state.resize(size_t{1} << numQubits_);
    initial.state[0] = 1.0;
    SmallVector<Branch> pending;
    pending.push_back(std::move(initial));

    Distribution distribution;
    while (!pending.empty()) {
      Branch branch = pending.pop_back_val();
      // Continues the current branch with @p state and queues @p other.
      auto split = [&](Operation* op, SmallVector<Amplitude> state,
                       SmallVector<Amplitude> other,
                       std::optional<Value> outcome) {
        if (probabilityOf(other) > NEGLIGIBLE_PROBABILITY) {
          Branch queued{
              .next = op->getNextNode(),
              .state = std::move(other),
              .outcomes = branch.outcomes,
          };
          if (outcome) {
            queued.outcomes[*outcome] = true;
          }
          pending.push_back(std::move(queued));
        }
        branch.state = std::move(state);
        if (outcome) {
          branch.outcomes[*outcome] = false;
        }
      };

      for (Operation* op = branch.next; op != nullptr; op = op->getNextNode()) {
        if (auto rotation = dyn_cast<PPROp>(op)) {
          applyRotation(branch.state, rotation);
        } else if (auto layer = dyn_cast<LayerOp>(op)) {
          for (PPROp member : layer.getMembers()) {
            applyRotation(branch.state, member);
          }
        } else if (auto measurement = dyn_cast<PPMOp>(op)) {
          // Outcome 0 projects onto the eigenvalue +1 of s·P.
          const double sign = measurement.getSign() == Sign::Minus ? -1.0 : 1.0;
          SmallVector<Amplitude> product = applyProduct(
              branch.state, measurement.getQubitsIn(), measurement.getPaulis());
          SmallVector<Amplitude> zero(branch.state.size());
          SmallVector<Amplitude> one(branch.state.size());
          for (size_t x = 0; x < branch.state.size(); ++x) {
            zero[x] = (branch.state[x] + sign * product[x]) / 2.0;
            one[x] = (branch.state[x] - sign * product[x]) / 2.0;
          }
          split(op, std::move(zero), std::move(one), measurement.getResult());
        } else if (auto reset = dyn_cast<qco::ResetOp>(op)) {
          const uint64_t bit = uint64_t{1} << qubitOf_.at(reset.getQubitIn());
          SmallVector<Amplitude> wasZero(branch.state.size());
          SmallVector<Amplitude> wasOne(branch.state.size());
          for (uint64_t x = 0; x < branch.state.size(); ++x) {
            if ((x & bit) == 0) {
              wasZero[x] = branch.state[x];
            } else {
              wasOne[x & ~bit] = branch.state[x];
            }
          }
          split(op, std::move(wasZero), std::move(wasOne), std::nullopt);
        } else if (auto measure = dyn_cast<qco::MeasureOp>(op)) {
          // Outcome 0 projects onto |0⟩.
          const uint64_t bit = uint64_t{1} << qubitOf_.at(measure.getQubitIn());
          SmallVector<Amplitude> zero(branch.state.size());
          SmallVector<Amplitude> one(branch.state.size());
          for (uint64_t x = 0; x < branch.state.size(); ++x) {
            ((x & bit) == 0 ? zero : one)[x] = branch.state[x];
          }
          split(op, std::move(zero), std::move(one), measure.getResult());
        } else if (auto ctrl = dyn_cast<qco::CtrlOp>(op)) {
          applyGate(branch.state, ctrl.getBodyUnitary(0),
                    ctrl.getInputTarget(0), ctrl.getInputControl(0));
        } else if (auto gate = dyn_cast<qco::UnitaryOpInterface>(op);
                   gate && !isa<qco::GPhaseOp>(op)) {
          applyGate(branch.state, gate, gate.getInputQubit(0), Value());
        } else if (auto constant = dyn_cast<arith::ConstantOp>(op);
                   constant && constant.getType().isInteger(1)) {
          // A constant outcome, as from a lowered measurement of ±I.
          branch.outcomes[constant.getResult()] =
              cast<IntegerAttr>(constant.getValue()).getValue().isOne();
        } else if (auto ret = dyn_cast<func::ReturnOp>(op)) {
          uint64_t key = 0;
          for (auto [i, value] : llvm::enumerate(ret.getOperands())) {
            if (branch.outcomes.at(value)) {
              key |= uint64_t{1} << i;
            }
          }
          distribution[key] += probabilityOf(branch.state);
        }
        // The other supported operations do not change the state or the
        // outcomes. A global phase does not change probabilities.
      }
    }
    return distribution;
  }

private:
  /// Maps each qubit value to its qubit index and checks the operations.
  LogicalResult assignQubits(Block& body) {
    auto constantIndex = [](Value index) {
      const auto value = getConstantIntValue(index);
      EXPECT_TRUE(value) << "the oracle needs constant register indices";
      return static_cast<size_t>(value.value_or(0));
    };
    for (Operation& op : body) {
      const bool supported =
          TypeSwitch<Operation*, bool>(&op)
              .Case([&](qco::AllocOp alloc) {
                qubitOf_[alloc.getResult()] = numQubits_++;
                return true;
              })
              .Case([&](qtensor::AllocOp alloc) {
                SmallVector<size_t> slots;
                const size_t size = constantIndex(alloc.getSize());
                for (size_t i = 0; i < size; ++i) {
                  slots.push_back(numQubits_++);
                }
                registerOf_[alloc.getResult()] = std::move(slots);
                return true;
              })
              .Case([&](qtensor::ExtractOp extract) {
                // A copy, because the insertion below can move the entries.
                SmallVector<size_t> slots = registerOf_.at(extract.getTensor());
                qubitOf_[extract.getResult()] =
                    slots[constantIndex(extract.getIndex())];
                registerOf_[extract.getOutTensor()] = std::move(slots);
                return true;
              })
              .Case([&](qtensor::InsertOp insert) {
                SmallVector<size_t> slots = registerOf_.at(insert.getDest());
                slots[constantIndex(insert.getIndex())] =
                    qubitOf_.at(insert.getScalar());
                registerOf_[insert.getResult()] = std::move(slots);
                return true;
              })
              .Case([&](LayerOp layer) {
                for (auto [in, argument] :
                     llvm::zip_equal(layer.getQubitsIn(),
                                     layer.getBody()->getArguments())) {
                  qubitOf_[argument] = qubitOf_.at(in);
                }
                for (PPROp member : layer.getMembers()) {
                  tieQubits(member);
                }
                tieQubits(layer);
                return true;
              })
              .Case<PPROp, PPMOp, qco::ResetOp, qco::MeasureOp>(
                  [&](Operation* wireOp) {
                    tieQubits(cast<qco::WireOpInterface>(wireOp));
                    return true;
                  })
              .Case([](func::ReturnOp ret) {
                return llvm::all_of(ret.getOperands(), [](Value value) {
                  return isa_and_present<PPMOp, qco::MeasureOp,
                                         arith::ConstantOp>(
                      value.getDefiningOp());
                });
              })
              .Case<qco::SinkOp, qco::GPhaseOp, qtensor::DeallocOp,
                    arith::ConstantOp>([](Operation*) { return true; })
              .Case([&](qco::CtrlOp ctrl) {
                // Only one control on a single-qubit gate with a matrix.
                if (ctrl.getNumControls() != 1 || ctrl.getNumTargets() != 1 ||
                    ctrl.getNumBodyUnitaries() != 1 ||
                    !ctrl.getBodyUnitary(0)
                         .getUnitaryMatrix<qco::Matrix2x2>()) {
                  return false;
                }
                tieGateQubits(
                    cast<qco::UnitaryOpInterface>(ctrl.getOperation()));
                return true;
              })
              .Case([&](qco::UnitaryOpInterface gate) {
                // Single-qubit gates whose matrix is known.
                if (gate.getNumQubits() != 1 ||
                    !gate.getUnitaryMatrix<qco::Matrix2x2>()) {
                  return false;
                }
                tieGateQubits(gate);
                return true;
              })
              .Default([](Operation*) { return false; });
      if (!supported) {
        ADD_FAILURE() << "the oracle does not support "
                      << op.getName().getStringRef().str();
        return failure();
      }
    }
    if (numQubits_ > MAX_QUBITS) {
      ADD_FAILURE() << "the oracle simulates at most " << MAX_QUBITS
                    << " qubits";
      return failure();
    }
    return success();
  }

  /// Maps the results of @p wires to the qubits of its operands.
  void tieQubits(qco::WireOpInterface wires) {
    for (auto [in, out] :
         llvm::zip_equal(wires.getInputQubits(), wires.getOutputQubits())) {
      qubitOf_[out] = qubitOf_.at(in);
    }
  }

  /// Maps the results of the unitary operation @p gate to the qubits of its
  /// operands.
  void tieGateQubits(qco::UnitaryOpInterface gate) {
    for (size_t i = 0; i < gate.getNumQubits(); ++i) {
      qubitOf_[gate.getOutputQubit(i)] = qubitOf_.at(gate.getInputQubit(i));
    }
  }

  /// Applies the 2×2 matrix of @p gate to @p target in @p state, controlled
  /// by @p control if it is not null.
  void applyGate(SmallVector<Amplitude>& state, qco::UnitaryOpInterface gate,
                 Value target, Value control) const {
    const auto matrix = gate.getUnitaryMatrix<qco::Matrix2x2>();
    assert(matrix && "assignQubits() accepts only gates with a matrix");
    const uint64_t bit = uint64_t{1} << qubitOf_.at(target);
    const uint64_t controlMask =
        control ? uint64_t{1} << qubitOf_.at(control) : 0;
    for (uint64_t x = 0; x < state.size(); ++x) {
      if ((x & bit) != 0 || (x & controlMask) != controlMask) {
        continue;
      }
      const Amplitude zero = state[x];
      const Amplitude one = state[x | bit];
      state[x] = (*matrix)(0, 0) * zero + (*matrix)(0, 1) * one;
      state[x | bit] = (*matrix)(1, 0) * zero + (*matrix)(1, 1) * one;
    }
  }

  /// Applies `exp(−iφP) = cos φ·I − i·sin φ·P` to @p state.
  void applyRotation(SmallVector<Amplitude>& state, PPROp rotation) const {
    const double angle =
        (rotation.getSign() == Sign::Minus ? -1.0 : 1.0) *
        std::ldexp(std::numbers::pi,
                   -static_cast<int>(rotation.getAngleExponent()));
    SmallVector<Amplitude> product =
        applyProduct(state, rotation.getQubitsIn(), rotation.getPaulis());
    for (auto [amplitude, rotated] : llvm::zip_equal(state, product)) {
      amplitude = std::cos(angle) * amplitude -
                  Amplitude{0.0, std::sin(angle)} * rotated;
    }
  }

  /// Returns `P|ψ⟩` for the product @p paulis on @p qubits.
  [[nodiscard]] SmallVector<Amplitude> applyProduct(ArrayRef<Amplitude> state,
                                                    ValueRange qubits,
                                                    ArrayAttr paulis) const {
    uint64_t flip = 0;
    uint64_t phase = 0;
    size_t numY = 0;
    for (auto [qubit, pauli] : llvm::zip_equal(
             qubits, paulis.getAsValueRange<pbc::PauliAttr, Pauli>())) {
      const uint64_t bit = uint64_t{1} << qubitOf_.at(qubit);
      switch (pauli) {
      case Pauli::I:
        break;
      case Pauli::X:
        flip |= bit;
        break;
      case Pauli::Y:
        flip |= bit;
        phase |= bit;
        ++numY;
        break;
      case Pauli::Z:
        phase |= bit;
        break;
      }
    }
    const Amplitude factor = powerOfI(numY);
    SmallVector<Amplitude> result(state.size());
    for (uint64_t x = 0; x < state.size(); ++x) {
      const double parity = std::popcount(x & phase) % 2 == 0 ? 1.0 : -1.0;
      result[x ^ flip] = factor * parity * state[x];
    }
    return result;
  }

  DenseMap<Value, size_t> qubitOf_;
  DenseMap<Value, SmallVector<size_t>> registerOf_;
  size_t numQubits_ = 0;
};

} // namespace

std::optional<Distribution>
mlir::pbc::test::simulateOutcomes(ModuleOp moduleOp) {
  auto main = moduleOp.lookupSymbol<func::FuncOp>("main");
  if (!main) {
    ADD_FAILURE() << "the module has no @main";
    return std::nullopt;
  }
  return OutcomeSimulator().run(main);
}

void mlir::pbc::test::expectSameDistribution(const Distribution& expected,
                                             const Distribution& actual) {
  auto lookup = [](const Distribution& distribution, uint64_t key) {
    const auto it = distribution.find(key);
    return it == distribution.end() ? 0.0 : it->second;
  };
  for (const auto& [key, probability] : expected) {
    EXPECT_NEAR(lookup(actual, key), probability, 1e-12) << "outcome " << key;
  }
  for (const auto& [key, probability] : actual) {
    EXPECT_NEAR(probability, lookup(expected, key), 1e-12) << "outcome " << key;
  }
}
