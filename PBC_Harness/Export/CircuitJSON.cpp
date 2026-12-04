/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Export/CircuitJSON.h"

#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "Analysis/Wires.h"
#include "IR/PBCDialect.h"
#include "IR/PBCOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

using namespace mlir;
using namespace mlir::pbc;

static constexpr StringLiteral FORMAT_NAME = "pbc-harness-circuit";
static constexpr int64_t FORMAT_VERSION = 1;
static constexpr StringLiteral REGISTER_NAME_ATTR = "mqt.register_name";

/// Returns the name in the `mqt.register_name` attribute of @p op, or null.
static StringAttr getRegisterName(Operation* op) {
  return op->getAttrOfType<StringAttr>(REGISTER_NAME_ATTR);
}

namespace {

struct Register {
  std::string name;
  int64_t size;
};

/// The registers of one kind, qubit or classical, in order of allocation.
///
/// The MQT dialect verifier makes the names in `mqt.register_name` unique in
/// the entry block. A register without a name gets the first name `<prefix><i>`
/// for `i = 0, 1, ...` that no register of its kind uses, so all names are
/// unique, as Qiskit requires.
class RegisterList {
public:
  explicit RegisterList(StringRef unnamedPrefix)
      : unnamedPrefix_(unnamedPrefix) {}

  /// Marks @p name as used, so that no register without a name gets it.
  void reserve(StringRef name) { names_.insert(name); }

  /// Adds the register that @p op allocates with @p size bits.
  void add(Operation* op, Value root, int64_t size) {
    std::string name;
    if (auto attr = getRegisterName(op)) {
      name = attr.getValue().str();
    } else {
      do {
        name = (unnamedPrefix_ + Twine(nextUnnamed_++)).str();
      } while (!names_.insert(name).second);
    }
    indices_[root] = registers_.size();
    registers_.push_back({.name = std::move(name), .size = size});
  }

  /// Returns the register that @p root allocates, or null for another value.
  [[nodiscard]] const Register* lookup(Value root) const {
    auto it = indices_.find(root);
    return it == indices_.end() ? nullptr : &registers_[it->second];
  }

  /// Writes the registers as an array member @p key of the current object.
  void write(llvm::json::OStream& json, StringRef key) const {
    json.attributeArray(key, [&] {
      for (const Register& reg : registers_) {
        json.rawValue([&](llvm::raw_ostream& os) {
          os << llvm::json::Value(
              llvm::json::Object{{"name", reg.name}, {"size", reg.size}});
        });
      }
    });
  }

private:
  StringRef unnamedPrefix_;
  unsigned nextUnnamed_ = 0;
  SmallVector<Register> registers_;
  DenseMap<Value, size_t> indices_;
  llvm::StringSet<> names_;
};

/// Collects the circuit of the entry function and writes it as JSON.
class CircuitExport {
public:
  /// Collects the circuit of @p func.
  ///
  /// \returns Failure, with one diagnostic, at the first unsupported
  ///          operation.
  LogicalResult collect(func::FuncOp func);

  /// Writes the collected circuit to @p os.
  void write(StringRef stage, llvm::raw_ostream& os) const;

private:
  LogicalResult addRegister(Operation* op);
  LogicalResult visit(Operation* op);
  FailureOr<llvm::json::Value> exportQubits(Operation* op, ValueRange qubits);
  FailureOr<llvm::json::Value> exportRotation(PPROp rotation);
  FailureOr<llvm::json::Value> exportMeasurement(PPMOp measurement);
  FailureOr<llvm::json::Value> exportLayer(LayerOp layer);

  WireNumbering wires_;
  RegisterList qubitRegisters_{"q"};
  RegisterList clbitRegisters_{"c"};
  double globalPhase_ = 0.0;
  SmallVector<llvm::json::Value> operations_;
};

} // namespace

/// Returns the letters of a Pauli product, in the order of the operands.
static std::string getPauliString(ArrayAttr paulis) {
  std::string letters;
  for (auto pauli : paulis.getAsValueRange<PauliAttr, Pauli>()) {
    letters += stringifyPauli(pauli);
  }
  return letters;
}

static int64_t getSignValue(Sign sign) { return sign == Sign::Minus ? -1 : 1; }

LogicalResult CircuitExport::collect(func::FuncOp func) {
  if (func.isExternal() || !func.getBody().hasOneBlock()) {
    return func.emitOpError(
        "requires an entry function with a body of one block");
  }
  if (func.getNumArguments() != 0) {
    return func.emitOpError("requires an entry function without arguments");
  }
  Block& body = func.getBody().front();
  // Collect the registers first, so that the order of the registers is the
  // order of allocation and a measurement can name a classical register that
  // the program allocates after it. Reserve the given names before, so that a
  // generated name cannot take the name of a later register.
  for (Operation& op : body) {
    if (auto name = getRegisterName(&op)) {
      (isa<cbit::AllocOp>(op) ? clbitRegisters_ : qubitRegisters_)
          .reserve(name.getValue());
    }
  }
  for (Operation& op : body) {
    if (failed(addRegister(&op))) {
      return failure();
    }
  }
  for (Operation& op : body) {
    if (failed(visit(&op))) {
      return failure();
    }
  }
  return success();
}

LogicalResult CircuitExport::addRegister(Operation* op) {
  return TypeSwitch<Operation*, LogicalResult>(op)
      .Case([&](qtensor::AllocOp alloc) -> LogicalResult {
        RankedTensorType type = alloc.getType();
        if (!type.hasStaticShape()) {
          return alloc.emitOpError("requires a static register size");
        }
        qubitRegisters_.add(alloc, alloc.getResult(), type.getDimSize(0));
        return success();
      })
      .Case([&](qco::AllocOp alloc) {
        qubitRegisters_.add(alloc, alloc.getResult(), 1);
        return success();
      })
      .Case([&](cbit::AllocOp alloc) {
        clbitRegisters_.add(alloc, alloc.getResult(),
                            alloc.getResult().getType().getWidth());
        return success();
      })
      .Default([](Operation*) { return success(); });
}

LogicalResult CircuitExport::visit(Operation* op) {
  // An insert at a dynamic index can move a qubit to another slot, and
  // WireNumbering keeps the slot assignment for it. Reject it before the wire
  // analysis sees it.
  if (auto insert = dyn_cast<qtensor::InsertOp>(op);
      insert && !getConstantIntValue(insert.getIndex())) {
    return insert.emitOpError("requires a constant index");
  }
  // Fails, with a diagnostic, for a qtensor.extract at a dynamic index.
  if (failed(wires_.visit(op))) {
    return failure();
  }

  auto addOperation =
      [&](FailureOr<llvm::json::Value> operation) -> LogicalResult {
    if (failed(operation)) {
      return failure();
    }
    operations_.push_back(std::move(*operation));
    return success();
  };

  return TypeSwitch<Operation*, LogicalResult>(op)
      .Case([&](PPROp rotation) {
        return addOperation(exportRotation(rotation));
      })
      .Case([&](PPMOp measurement) {
        return addOperation(exportMeasurement(measurement));
      })
      .Case([&](LayerOp layer) { return addOperation(exportLayer(layer)); })
      .Case([&](qco::GPhaseOp gphase) -> LogicalResult {
        FloatAttr angle;
        if (!matchPattern(gphase.getTheta(), m_Constant(&angle))) {
          return gphase.emitOpError("requires a constant angle");
        }
        globalPhase_ += angle.getValueAsDouble();
        return success();
      })
      .Case([&](cbit::StoreOp store) -> LogicalResult {
        // exportMeasurement checks the store of each pbc.ppm outcome.
        if (!store.getValue().getDefiningOp<PPMOp>()) {
          return store.emitOpError(
              "stores a value that is not the outcome of a pbc.ppm");
        }
        return success();
      })
      // These operations only allocate or route values. The registers are
      // already collected, and the wire analysis has seen the qubits.
      .Case<qtensor::AllocOp, qtensor::ExtractOp, qtensor::InsertOp,
            qtensor::DeallocOp, qco::AllocOp, qco::SinkOp, cbit::AllocOp,
            arith::ConstantOp, func::ReturnOp>(
          [](Operation*) { return success(); })
      .Default([](Operation* other) {
        return other->emitOpError("is not supported by the circuit export");
      });
}

FailureOr<llvm::json::Value> CircuitExport::exportQubits(Operation* op,
                                                         ValueRange qubits) {
  llvm::json::Array result;
  for (Value qubit : qubits) {
    const WireOrigin& origin = wires_.getOrigin(wires_.getWire(qubit));
    const Register* reg = qubitRegisters_.lookup(origin.root);
    if (reg == nullptr) {
      return op->emitOpError(
          "acts on a qubit that no qtensor.alloc or qco.alloc of the entry "
          "function allocates");
    }
    const int64_t index = origin.slot.value_or(0);
    if (index < 0 || index >= reg->size) {
      return op->emitOpError()
             << "acts on slot " << index << " of the register '" << reg->name
             << "' of size " << reg->size;
    }
    result.push_back(llvm::json::Array{reg->name, index});
  }
  return llvm::json::Value(std::move(result));
}

FailureOr<llvm::json::Value> CircuitExport::exportRotation(PPROp rotation) {
  auto qubits = exportQubits(rotation, rotation.getQubitsIn());
  if (failed(qubits)) {
    return failure();
  }
  return llvm::json::Value(llvm::json::Object{
      {"kind", "ppr"},
      {"paulis", getPauliString(rotation.getPaulis())},
      {"qubits", std::move(*qubits)},
      {"sign", getSignValue(rotation.getSign())},
      {"angle_exponent", static_cast<int64_t>(rotation.getAngleExponent())},
  });
}

FailureOr<llvm::json::Value>
CircuitExport::exportMeasurement(PPMOp measurement) {
  if (llvm::all_of(measurement.getPaulis().getAsValueRange<PauliAttr, Pauli>(),
                   [](Pauli pauli) { return pauli == Pauli::I; })) {
    return measurement.emitOpError(
        "measures a product of only I letters, which a Qiskit "
        "PauliProductMeasurement cannot represent");
  }
  Value outcome = measurement.getResult();
  auto store = outcome.hasOneUse()
                   ? dyn_cast<cbit::StoreOp>(*outcome.getUsers().begin())
                   : nullptr;
  if (!store || store.getValue() != outcome) {
    return measurement.emitOpError(
        "requires an outcome with exactly one use, a cbit.store");
  }
  const Register* reg = clbitRegisters_.lookup(store.getReg());
  if (reg == nullptr) {
    return store.emitOpError(
        "writes to a register that no cbit.alloc of the entry function "
        "allocates");
  }
  const auto index = getConstantIntValue(store.getIndex());
  if (!index) {
    return store.emitOpError("requires a constant index");
  }
  if (*index < 0 || *index >= reg->size) {
    return store.emitOpError()
           << "writes to bit " << *index << " of the register '" << reg->name
           << "' of size " << reg->size;
  }

  auto qubits = exportQubits(measurement, measurement.getQubitsIn());
  if (failed(qubits)) {
    return failure();
  }
  return llvm::json::Value(llvm::json::Object{
      {"kind", "ppm"},
      {"paulis", getPauliString(measurement.getPaulis())},
      {"qubits", std::move(*qubits)},
      {"sign", getSignValue(measurement.getSign())},
      {"clbit", llvm::json::Array{reg->name, *index}},
  });
}

FailureOr<llvm::json::Value> CircuitExport::exportLayer(LayerOp layer) {
  // The verifier allows only pbc.ppr and pbc.yield in the body.
  llvm::json::Array members;
  for (PPROp member : layer.getMembers()) {
    if (failed(wires_.visit(member))) {
      return failure();
    }
    auto rotation = exportRotation(member);
    if (failed(rotation)) {
      return failure();
    }
    members.push_back(std::move(*rotation));
  }
  return llvm::json::Value(llvm::json::Object{
      {"kind", "layer"},
      {"operations", std::move(members)},
  });
}

void CircuitExport::write(StringRef stage, llvm::raw_ostream& os) const {
  // Write the fixed members first and each rotation and measurement on one
  // line, so that a person can read the file. A layer gets one line for each
  // member.
  auto writeCompact = [](llvm::json::OStream& json,
                         const llvm::json::Value& value) {
    json.rawValue([&](llvm::raw_ostream& out) { out << value; });
  };
  llvm::json::OStream json(os, /*IndentSize=*/2);
  json.object([&] {
    json.attribute("format", FORMAT_NAME);
    json.attribute("version", FORMAT_VERSION);
    json.attribute("stage", stage);
    qubitRegisters_.write(json, "qubit_registers");
    clbitRegisters_.write(json, "clbit_registers");
    json.attribute("global_phase", globalPhase_);
    json.attributeArray("operations", [&] {
      for (const llvm::json::Value& operation : operations_) {
        const llvm::json::Object& object = *operation.getAsObject();
        if (object.getString("kind") != "layer") {
          writeCompact(json, operation);
          continue;
        }
        json.object([&] {
          json.attribute("kind", "layer");
          json.attributeArray("operations", [&] {
            for (const llvm::json::Value& member :
                 *object.getArray("operations")) {
              writeCompact(json, member);
            }
          });
        });
      }
    });
  });
  os << "\n";
}

LogicalResult mlir::pbc::exportCircuitJSON(ModuleOp moduleOp, StringRef stage,
                                           llvm::raw_ostream& os) {
  func::FuncOp entry = mqt::getEntryPoint(moduleOp);
  if (!entry) {
    return moduleOp.emitError(
        "has no function with the attribute 'mqt.entry_point'");
  }
  CircuitExport circuit;
  if (failed(circuit.collect(entry))) {
    return failure();
  }
  circuit.write(stage, os);
  return success();
}
