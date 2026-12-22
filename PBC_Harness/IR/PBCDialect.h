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

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpImplementation.h"

#include "llvm/ADT/DenseMapInfo.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <optional>

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

#include "IR/PBCDialect.h.inc" // IWYU pragma: export

//===----------------------------------------------------------------------===//
// Enumerations and attributes
//===----------------------------------------------------------------------===//

#include "IR/PBCEnums.h.inc" // IWYU pragma: export

#define GET_ATTRDEF_CLASSES
#include "IR/PBCAttributes.h.inc" // IWYU pragma: export

namespace mlir::pbc {

/// Returns the opposite sign.
[[nodiscard]] inline Sign negate(Sign sign) {
  return sign == Sign::Plus ? Sign::Minus : Sign::Plus;
}

/// Returns the product of two signs.
[[nodiscard]] inline Sign multiply(Sign a, Sign b) {
  return a == b ? Sign::Plus : Sign::Minus;
}

} // namespace mlir::pbc
