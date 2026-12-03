/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "Analysis/NormalForm.h"
#include "Conversion/QCOToPBC.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"
#include "Support/IRVerification.h"
#include "Transforms/Passes.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <utility>

using namespace mlir;
using pbc::Pauli;
using pbc::PPMOp;
using pbc::PPROp;
using pbc::Sign;

//===----------------------------------------------------------------------===//
// Measurement-statistics oracle
//===----------------------------------------------------------------------===//

namespace {

using Amplitude = std::complex<double>;

/// Probability of each combination of the `i1` results of `@main`.
///
/// Bit `i` of a key is result `i`.
using Distribution = std::map<uint64_t, double>;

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

/// Simulates the measurement outcomes of a PBC program on a state vector.
///
/// Each `pbc.ppm` splits a branch into one branch for each outcome, and each
/// `qco.reset` into the branches of the Kraus operators `|0⟩⟨0|` and
/// `|0⟩⟨1|`, which record no outcome. Qubit `q` is bit `q` of a basis state.
/// The oracle applies a Pauli product directly as
/// `P|x⟩ = i^{#Y}·(−1)^{|x ∧ z|}·|x ⊕ f⟩`, where `f` marks the letters X and
/// Y and `z` the letters Y and Z. It is independent of
/// `PPROp::getUnitaryMatrix` and of the Pauli algebra of the pass.
///
/// Supported operations: `qco.alloc`, `qco.sink`, `qco.reset`, `qtensor`
/// alloc, extract, insert, and dealloc at constant indices, `arith.constant`,
/// `qco.gphase`, `pbc.ppr`, `pbc.ppm`, and `func.return` of measurement
/// outcomes, in a function without arguments.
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
          const double angle =
              (rotation.getSign() == Sign::Minus ? -1.0 : 1.0) *
              std::ldexp(std::numbers::pi,
                         -static_cast<int>(rotation.getAngleExponent()));
          // exp(−iφP) = cos φ·I − i·sin φ·P
          SmallVector<Amplitude> product = applyProduct(
              branch.state, rotation.getQubitsIn(), rotation.getPaulis());
          for (auto [amplitude, rotated] :
               llvm::zip_equal(branch.state, product)) {
            amplitude = std::cos(angle) * amplitude -
                        Amplitude{0.0, std::sin(angle)} * rotated;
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
              .Case<PPROp, PPMOp, qco::ResetOp>([&](Operation* wireOp) {
                auto wires = cast<qco::WireOpInterface>(wireOp);
                for (auto [in, out] : llvm::zip_equal(
                         wires.getInputQubits(), wires.getOutputQubits())) {
                  qubitOf_[out] = qubitOf_.at(in);
                }
                return true;
              })
              .Case([](func::ReturnOp ret) {
                return llvm::all_of(ret.getOperands(), [](Value value) {
                  return isa_and_present<PPMOp>(value.getDefiningOp());
                });
              })
              .Case<qco::SinkOp, qco::GPhaseOp, qtensor::DeallocOp,
                    arith::ConstantOp>([](Operation*) { return true; })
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

static std::optional<Distribution> simulate(ModuleOp moduleOp) {
  auto main = moduleOp.lookupSymbol<func::FuncOp>("main");
  if (!main) {
    ADD_FAILURE() << "the module has no @main";
    return std::nullopt;
  }
  return OutcomeSimulator().run(main);
}

static void expectSameDistribution(const Distribution& expected,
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

//===----------------------------------------------------------------------===//
// Fixture
//===----------------------------------------------------------------------===//

namespace {

struct OperationCounts {
  size_t cliffordRotations = 0;
  size_t nonCliffordRotations = 0;
  size_t measurements = 0;
};

} // namespace

static OperationCounts countOperations(ModuleOp moduleOp) {
  OperationCounts counts;
  moduleOp.walk([&](Operation* op) {
    if (auto rotation = dyn_cast<PPROp>(op)) {
      ++(rotation.isClifford() ? counts.cliffordRotations
                               : counts.nonCliffordRotations);
    } else if (isa<PPMOp>(op)) {
      ++counts.measurements;
    }
  });
  return counts;
}

static LogicalResult runAbsorption(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(pbc::createAbsorbCliffordRotations());
  return pm.run(moduleOp);
}

namespace {

class CliffordAbsorptionTest : public testing::Test {
protected:
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<arith::ArithDialect, func::FuncDialect, pbc::PBCDialect,
                    qco::QCODialect, qtensor::QTensorDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  /// Parses and verifies @p source and checks QCO linearity.
  OwningOpRef<ModuleOp> parseValid(StringRef source) {
    auto moduleOp = parseSourceString<ModuleOp>(source, &context);
    EXPECT_TRUE(moduleOp);
    if (moduleOp) {
      EXPECT_TRUE(succeeded(verify(*moduleOp)));
      EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    }
    return moduleOp;
  }

  /// Absorbs the Clifford rotations of @p moduleOp and checks the result.
  ///
  /// The result must verify, contain no Pauli or Clifford rotation, keep
  /// every other rotation and every measurement, and have the outcome
  /// distribution of the input.
  ///
  /// \returns The distribution of the result.
  static std::optional<Distribution> expectAbsorbed(ModuleOp moduleOp) {
    auto expected = simulate(moduleOp);
    const auto before = countOperations(moduleOp);
    EXPECT_TRUE(succeeded(runAbsorption(moduleOp)));
    EXPECT_TRUE(succeeded(verify(moduleOp)));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(moduleOp)));
    const auto after = countOperations(moduleOp);
    EXPECT_EQ(after.cliffordRotations, 0U);
    EXPECT_EQ(after.nonCliffordRotations, before.nonCliffordRotations);
    EXPECT_EQ(after.measurements, before.measurements);
    auto actual = simulate(moduleOp);
    EXPECT_TRUE(expected && actual);
    if (expected && actual) {
      expectSameDistribution(*expected, *actual);
    }
    return actual;
  }

  MLIRContext context;
};

//===----------------------------------------------------------------------===//
// Programs from QCO
//===----------------------------------------------------------------------===//

// The harness pipeline from a Bell pair with T and H on the target to PBC
// normal form.
TEST_F(CliffordAbsorptionTest, ConvertedBellCircuitReachesNormalForm) {
  auto moduleOp = parseValid(R"mlir(
    func.func @main() -> (i1, i1) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
      %r1, %q0 = qtensor.extract %r[%c0] : tensor<2x!qco.qubit>
      %r2, %q1 = qtensor.extract %r1[%c1] : tensor<2x!qco.qubit>
      %q0a = qco.h %q0 : !qco.qubit
      %q0b, %q1a = qco.ctrl(%q0a) targets(%t = %q1) {
        %x = qco.x %t : !qco.qubit
        qco.yield %x : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      %q1b = qco.t %q1a : !qco.qubit
      %q1c = qco.h %q1b : !qco.qubit
      %q0c, %m0 = qco.measure %q0b : !qco.qubit
      %q1d, %m1 = qco.measure %q1c : !qco.qubit
      %r3 = qtensor.insert %q0c into %r2[%c0] : tensor<2x!qco.qubit>
      %r4 = qtensor.insert %q1d into %r3[%c1] : tensor<2x!qco.qubit>
      qtensor.dealloc %r4 : tensor<2x!qco.qubit>
      return %m0, %m1 : i1, i1
    })mlir");
  ASSERT_TRUE(moduleOp);
  PassManager pm(&context);
  pm.addPass(pbc::createQCOToPBC());
  pm.addPass(mlir::mqt::createNormalizeGlobalPhases());
  ASSERT_TRUE(succeeded(pm.run(*moduleOp)));

  auto distribution = expectAbsorbed(*moduleOp);
  EXPECT_TRUE(succeeded(pbc::verifyNormalForm(*moduleOp)));
  ASSERT_TRUE(distribution);
  for (const auto& [key, probability] : *distribution) {
    EXPECT_LT(probability, 1.0 - 1e-6) << "outcome " << key;
  }
}

//===----------------------------------------------------------------------===//
// PBC programs
//===----------------------------------------------------------------------===//

struct AbsorptionCase {
  const char* name;
  const char* source;
};

class CliffordAbsorptionAcceptedTest
    : public CliffordAbsorptionTest,
      public testing::WithParamInterface<AbsorptionCase> {};

TEST_P(CliffordAbsorptionAcceptedTest, KeepsOutcomeDistribution) {
  auto moduleOp = parseValid(GetParam().source);
  ASSERT_TRUE(moduleOp);
  expectAbsorbed(*moduleOp);
}

// The π/8 rotations at the start make the outcome probabilities depend on the
// signs that the pass computes.
INSTANTIATE_TEST_SUITE_P(
    PBC, CliffordAbsorptionAcceptedTest,
    testing::Values(
        // XX passes M_Z(a), which becomes M_YX(a, b), and Z(b), which becomes
        // (YX)(b, a). The sink of a moves after the rotation. M_X(b) does not
        // change, and the rotation ends with both qubits.
        AbsorptionCase{"QubitEndsWhileOtherContinues", R"mlir(
          func.func @main() -> (i1, i1) {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a0 = pbc.ppr Y pi_8 %a : !qco.qubit
            %a1, %b1 = pbc.ppr XX pi_4 %a0, %b : !qco.qubit, !qco.qubit
            %a2, %m0 = pbc.ppm Z %a1 : !qco.qubit
            qco.sink %a2 : !qco.qubit
            %b2 = pbc.ppr Z pi_8 %b1 : !qco.qubit
            %b3, %m1 = pbc.ppm X %b2 : !qco.qubit
            qco.sink %b3 : !qco.qubit
            return %m0, %m1 : i1, i1
          })mlir"},
        // Pauli rotations before and after a ZZ rotation. The Y measurement
        // detects a wrong sign.
        AbsorptionCase{"PauliRotationsAroundRotation", R"mlir(
          func.func @main() -> (i1, i1) {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a1 = pbc.ppr X pi_2 %a : !qco.qubit
            %b1 = pbc.ppr X pi_4 %b : !qco.qubit
            %a2 = pbc.ppr Z -pi_2 %a1 : !qco.qubit
            %a3, %b2 = pbc.ppr ZZ pi_8 %a2, %b1 : !qco.qubit, !qco.qubit
            %b3 = pbc.ppr X -pi_2 %b2 : !qco.qubit
            %b4, %m0 = pbc.ppm Y %b3 : !qco.qubit
            %a4 = pbc.ppr Y pi_2 %a3 : !qco.qubit
            %a5, %m1 = pbc.ppm Z %a4 : !qco.qubit
            qco.sink %a5 : !qco.qubit
            qco.sink %b4 : !qco.qubit
            return %m0, %m1 : i1, i1
          })mlir"},
        // The reset of a moves after the XZ rotation while it passes the
        // operations on b, and then ends the qubit a. The result is not in
        // normal form.
        AbsorptionCase{"ResetQubitIsReused", R"mlir(
          func.func @main() -> (i1, i1, i1) {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a0 = pbc.ppr Y pi_8 %a : !qco.qubit
            %a1, %b1 = pbc.ppr XZ pi_4 %a0, %b : !qco.qubit, !qco.qubit
            %a2, %m0 = pbc.ppm Z %a1 : !qco.qubit
            %a3 = qco.reset %a2 : !qco.qubit
            %b2 = pbc.ppr Y pi_8 %b1 : !qco.qubit
            %b3, %m1 = pbc.ppm X %b2 : !qco.qubit
            qco.sink %b3 : !qco.qubit
            %a4 = pbc.ppr X pi_4 %a3 : !qco.qubit
            %a5 = pbc.ppr Z -pi_8 %a4 : !qco.qubit
            %a6, %m2 = pbc.ppm X %a5 : !qco.qubit
            qco.sink %a6 : !qco.qubit
            return %m0, %m1, %m2 : i1, i1, i1
          })mlir"},
        // Each rotation of the chain waits until the rotation after it has
        // moved away.
        AbsorptionCase{"ChainedRotations", R"mlir(
          func.func @main() -> (i1, i1) {
            %a = qco.alloc : !qco.qubit
            %a1 = pbc.ppr X pi_8 %a : !qco.qubit
            %a2 = pbc.ppr Z pi_4 %a1 : !qco.qubit
            %a3 = pbc.ppr X pi_4 %a2 : !qco.qubit
            %a4 = pbc.ppr Z pi_4 %a3 : !qco.qubit
            %a5 = pbc.ppr Y pi_2 %a4 : !qco.qubit
            %a6 = pbc.ppr Z pi_8 %a5 : !qco.qubit
            %a7, %m0 = pbc.ppm X %a6 : !qco.qubit
            %a8 = pbc.ppr X -pi_4 %a7 : !qco.qubit
            %a9 = pbc.ppr Y pi_8 %a8 : !qco.qubit
            %a10, %m1 = pbc.ppm Z %a9 : !qco.qubit
            qco.sink %a10 : !qco.qubit
            return %m0, %m1 : i1, i1
          })mlir"},
        // XX turns XZ into I⊗Y, which keeps the qubit a with the letter I.
        // The measurement ZI has the letter I on the rotation qubit b.
        AbsorptionCase{"IdentityLetters", R"mlir(
          func.func @main() -> (i1, i1) {
            %a = qco.alloc : !qco.qubit
            %b = qco.alloc : !qco.qubit
            %a0 = pbc.ppr Y pi_8 %a : !qco.qubit
            %b0 = pbc.ppr Y -pi_8 %b : !qco.qubit
            %a1, %b1 = pbc.ppr XX pi_4 %a0, %b0 : !qco.qubit, !qco.qubit
            %a2, %b2 = pbc.ppr XZ pi_8 %a1, %b1 : !qco.qubit, !qco.qubit
            %a3, %b3, %m0 = pbc.ppm ZI %a2, %b2 : !qco.qubit, !qco.qubit
            %b4, %m1 = pbc.ppm Y %b3 : !qco.qubit
            qco.sink %a3 : !qco.qubit
            qco.sink %b4 : !qco.qubit
            return %m0, %m1 : i1, i1
          })mlir"},
        // The rotation acts as the identity on slot 1, which the program
        // inserts, extracts again, and measures. Only the X on slot 0 moves.
        AbsorptionCase{"IdentityLetterOnReextractedSlot", R"mlir(
          func.func @main() -> (i1, i1) {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %c2 = arith.constant 2 : index
            %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
            %r1, %q0 = qtensor.extract %r[%c0] : tensor<2x!qco.qubit>
            %r2, %q1 = qtensor.extract %r1[%c1] : tensor<2x!qco.qubit>
            %q0a = pbc.ppr Y pi_8 %q0 : !qco.qubit
            %q1a = pbc.ppr X pi_8 %q1 : !qco.qubit
            %q0b, %q1b = pbc.ppr XI pi_4 %q0a, %q1a : !qco.qubit, !qco.qubit
            %r3 = qtensor.insert %q1b into %r2[%c1] : tensor<2x!qco.qubit>
            %q0c, %m0 = pbc.ppm Z %q0b : !qco.qubit
            %r4, %q1c = qtensor.extract %r3[%c1] : tensor<2x!qco.qubit>
            %q1d, %m1 = pbc.ppm Y %q1c : !qco.qubit
            %r5 = qtensor.insert %q0c into %r4[%c0] : tensor<2x!qco.qubit>
            %r6 = qtensor.insert %q1d into %r5[%c1] : tensor<2x!qco.qubit>
            qtensor.dealloc %r6 : tensor<2x!qco.qubit>
            return %m0, %m1 : i1, i1
          })mlir"}),
    [](const testing::TestParamInfo<AbsorptionCase>& info) {
      return std::string(info.param.name);
    });

//===----------------------------------------------------------------------===//
// Random programs
//===----------------------------------------------------------------------===//

} // namespace

/// Returns a random program on three qubits.
///
/// The program applies ten random operations, each a measurement with
/// probability 1/4 and otherwise a rotation with `k ∈ {1, 2, 3}`, then
/// measures a random product on all three qubits. Each operation acts on a
/// random nonempty subset of the qubits in random order, with random letters
/// from I, X, Y, and Z and a random sign. `@main` returns every outcome.
static OwningOpRef<ModuleOp> buildRandomProgram(MLIRContext* context,
                                                std::mt19937& rng) {
  static constexpr size_t NUM_QUBITS = 3;
  static constexpr size_t NUM_OPERATIONS = 10;
  static constexpr std::array LETTERS = {
      Pauli::I,
      Pauli::X,
      Pauli::Y,
      Pauli::Z,
  };
  // `std::uniform_int_distribution` differs between standard libraries.
  auto random = [&](size_t n) { return static_cast<size_t>(rng() % n); };

  OpBuilder builder(context);
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> moduleOp = ModuleOp::create(loc);
  builder.setInsertionPointToEnd(moduleOp->getBody());
  auto main = func::FuncOp::create(builder, loc, "main",
                                   builder.getFunctionType({}, {}));
  builder.setInsertionPointToStart(main.addEntryBlock());

  SmallVector<Value> qubits;
  for (size_t i = 0; i < NUM_QUBITS; ++i) {
    qubits.push_back(qco::AllocOp::create(builder, loc).getResult());
  }
  SmallVector<Value> outcomes;
  for (size_t step = 0; step <= NUM_OPERATIONS; ++step) {
    const bool last = step == NUM_OPERATIONS;
    // A Fisher–Yates shuffle orders the qubits.
    std::array<size_t, NUM_QUBITS> order = {0, 1, 2};
    for (size_t i = NUM_QUBITS - 1; i > 0; --i) {
      std::swap(order.at(i), order.at(random(i + 1)));
    }
    const size_t size = last ? NUM_QUBITS : 1 + random(NUM_QUBITS);
    SmallVector<Value> operands;
    SmallVector<Pauli> letters;
    for (size_t i = 0; i < size; ++i) {
      operands.push_back(qubits[order.at(i)]);
      letters.push_back(LETTERS.at(random(LETTERS.size())));
    }
    const Sign sign = random(2) == 0 ? Sign::Plus : Sign::Minus;
    SmallVector<Value> results;
    if (last || random(4) == 0) {
      auto measurement = PPMOp::create(builder, loc, operands, letters, sign);
      outcomes.push_back(measurement.getResult());
      llvm::append_range(results, measurement.getQubitsOut());
    } else {
      auto rotation =
          PPROp::create(builder, loc, operands, letters, sign, 1 + random(3));
      llvm::append_range(results, rotation.getQubitsOut());
    }
    for (size_t i = 0; i < size; ++i) {
      qubits[order.at(i)] = results[i];
    }
  }
  for (Value qubit : qubits) {
    qco::SinkOp::create(builder, loc, qubit);
  }
  func::ReturnOp::create(builder, loc, outcomes);
  main.setFunctionType(
      builder.getFunctionType({}, ValueRange(outcomes).getTypes()));
  return moduleOp;
}

namespace {

// Random products, operand orders, signs, and exponents check the sign and
// phase bookkeeping of every rule.
TEST_F(CliffordAbsorptionTest, RandomProgramsKeepOutcomeDistribution) {
  for (uint32_t seed = 0; seed < 40; ++seed) {
    SCOPED_TRACE(testing::Message() << "seed " << seed);
    std::mt19937 rng(seed);
    auto moduleOp = buildRandomProgram(&context, rng);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    expectAbsorbed(*moduleOp);
  }
}

//===----------------------------------------------------------------------===//
// Unsupported input
//===----------------------------------------------------------------------===//

struct RejectionCase {
  const char* name;
  const char* source;
  /// True if the pass must fail before it changes the IR.
  bool keepsIR;
};

class CliffordAbsorptionRejectedTest
    : public CliffordAbsorptionTest,
      public testing::WithParamInterface<RejectionCase> {};

/// Each source marks the rotation that remains with `loc("offending")`.
TEST_P(CliffordAbsorptionRejectedTest, ReportsOffendingRotation) {
  auto moduleOp = parseValid(GetParam().source);
  ASSERT_TRUE(moduleOp);
  auto original = parseValid(GetParam().source);
  ASSERT_TRUE(original);

  std::string diagnostics;
  bool onOffendingOp = false;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
    diagnostics += diagnostic.str() + "\n";
    if (auto name = dyn_cast<NameLoc>(diagnostic.getLocation())) {
      onOffendingOp |= name.getName() == "offending";
    }
    return success();
  });
  EXPECT_TRUE(failed(runAbsorption(*moduleOp)));
  EXPECT_TRUE(onOffendingOp) << diagnostics;
  if (GetParam().keepsIR) {
    EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *original));
  }
}

INSTANTIATE_TEST_SUITE_P(
    PBC, CliffordAbsorptionRejectedTest,
    testing::Values(
        RejectionCase{"QCOGate", R"mlir(
          func.func @main() -> i1 {
            %q = qco.alloc : !qco.qubit
            %q1 = pbc.ppr Z pi_4 %q : !qco.qubit loc("offending")
            %q2 = qco.h %q1 : !qco.qubit
            %q3, %m = pbc.ppm Z %q2 : !qco.qubit
            qco.sink %q3 : !qco.qubit
            return %m : i1
          })mlir",
                      false},
        RejectionCase{"FunctionResult", R"mlir(
          func.func @main(%q: !qco.qubit) -> !qco.qubit {
            %q1 = pbc.ppr X pi_4 %q : !qco.qubit loc("offending")
            return %q1 : !qco.qubit
          })mlir",
                      false},
        // The slot is extracted again and measured, so the insert does not
        // end the qubit.
        RejectionCase{"ReextractedSlot", R"mlir(
          func.func @main() -> i1 {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %r = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
            %r1, %q = qtensor.extract %r[%c0] : tensor<1x!qco.qubit>
            %q1 = pbc.ppr X pi_4 %q : !qco.qubit loc("offending")
            %r2 = qtensor.insert %q1 into %r1[%c0] : tensor<1x!qco.qubit>
            %r3, %p = qtensor.extract %r2[%c0] : tensor<1x!qco.qubit>
            %p1, %m = pbc.ppm Z %p : !qco.qubit
            %r4 = qtensor.insert %p1 into %r3[%c0] : tensor<1x!qco.qubit>
            qtensor.dealloc %r4 : tensor<1x!qco.qubit>
            return %m : i1
          })mlir",
                      false},
        // The measurement uses a slot that is extracted after the insert of
        // the rotation qubit %q0, so the insert cannot move after the
        // measurement.
        RejectionCase{"RegisterAccessFeedsNextOperation", R"mlir(
          func.func @main() -> i1 {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %c2 = arith.constant 2 : index
            %a = qco.alloc : !qco.qubit
            %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
            %r1, %q0 = qtensor.extract %r[%c0] : tensor<2x!qco.qubit>
            %a1, %q0a = pbc.ppr XX pi_4 %a, %q0 : !qco.qubit, !qco.qubit
                loc("offending")
            %r2 = qtensor.insert %q0a into %r1[%c0] : tensor<2x!qco.qubit>
            %r3, %q1 = qtensor.extract %r2[%c1] : tensor<2x!qco.qubit>
            %a2, %q1a, %m = pbc.ppm ZZ %a1, %q1 : !qco.qubit, !qco.qubit
            %r4 = qtensor.insert %q1a into %r3[%c1] : tensor<2x!qco.qubit>
            qtensor.dealloc %r4 : tensor<2x!qco.qubit>
            qco.sink %a2 : !qco.qubit
            return %m : i1
          })mlir",
                      false},
        // qco-to-pbc converts a classically controlled X to this branch. The
        // rotation on %c could be absorbed, but the pass fails first.
        RejectionCase{"ClassicallyControlledGate", R"mlir(
          func.func @main(%a: !qco.qubit, %b: !qco.qubit)
              -> (!qco.qubit, !qco.qubit) {
            %c = qco.alloc : !qco.qubit
            %c1 = pbc.ppr Z pi_4 %c : !qco.qubit
            qco.sink %c1 : !qco.qubit
            %a1, %m = pbc.ppm Z %a : !qco.qubit
            %b1 = qco.if %m args(%u = %b) -> !qco.qubit {
              %phase = arith.constant 1.5707963267948966 : f64
              qco.gphase(%phase)
              %u1 = pbc.ppr X pi_2 %u : !qco.qubit loc("offending")
              qco.yield %u1 : !qco.qubit
            } else args(%u = %b) {
              qco.yield %u : !qco.qubit
            }
            return %a1, %b1 : !qco.qubit, !qco.qubit
          })mlir",
                      true}),
    [](const testing::TestParamInfo<RejectionCase>& info) {
      return std::string(info.param.name);
    });

} // namespace
