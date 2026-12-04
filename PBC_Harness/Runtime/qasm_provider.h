/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>

namespace mlir::pbc::harness {

/// The built-in OpenQASM programs of `pbc-simple-setup`.
enum class Program : uint8_t {
  /// A Bell pair on two qubits.
  Bell,
  /// A Clifford+T program on three qubits, for the layer stages.
  CliffordT,
};

/// Translates a built-in program to the QC dialect.
///
/// \param program The program to translate.
/// \param context The context that owns the module.
/// \returns The QC module.
OwningOpRef<ModuleOp> translateProgram(Program program, MLIRContext* context);

/// Translates an OpenQASM file to the QC dialect.
///
/// A relative path is relative to `PBC_HARNESS_INPUT_DIR`. The build sets that
/// macro to `PBC_Harness/inputs`. Diagnostics refer to the file name.
///
/// \param file The path of the OpenQASM file.
/// \param context The context that owns the module.
/// \returns The QC module, or a null module if the file cannot be read or
///          translated.
OwningOpRef<ModuleOp> translateFile(StringRef file, MLIRContext* context);

} // namespace mlir::pbc::harness
