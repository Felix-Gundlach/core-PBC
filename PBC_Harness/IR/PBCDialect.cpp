/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "IR/PBCDialect.h"

#include "mqt/Dialect/QCO/IR/QCODialect.h" // IWYU pragma: keep

#include "IR/PBCOps.h"

#include "mlir/IR/Builders.h"              // IWYU pragma: keep
#include "mlir/IR/DialectImplementation.h" // IWYU pragma: keep

#include "llvm/ADT/TypeSwitch.h" // IWYU pragma: keep

using namespace mlir;
using namespace mlir::pbc;

#include "IR/PBCDialect.cpp.inc"
#include "IR/PBCEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "IR/PBCAttributes.cpp.inc"

void PBCDialect::initialize() {
  // NOLINTNEXTLINE(clang-analyzer-core.StackAddressEscape)
  addAttributes<
#define GET_ATTRDEF_LIST
#include "IR/PBCAttributes.cpp.inc"

      >();

  addOperations<
#define GET_OP_LIST
#include "IR/PBCOps.cpp.inc"

      >();
}
