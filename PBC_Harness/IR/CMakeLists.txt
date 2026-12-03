# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set(LLVM_TARGET_DEFINITIONS PBCDialect.td)
mlir_tablegen(PBCDialect.h.inc -gen-dialect-decls -dialect=pbc)
mlir_tablegen(PBCDialect.cpp.inc -gen-dialect-defs -dialect=pbc)
mlir_tablegen(PBCEnums.h.inc -gen-enum-decls)
mlir_tablegen(PBCEnums.cpp.inc -gen-enum-defs)
mlir_tablegen(PBCAttributes.h.inc -gen-attrdef-decls -attrdefs-dialect=pbc)
mlir_tablegen(PBCAttributes.cpp.inc -gen-attrdef-defs -attrdefs-dialect=pbc)

set(LLVM_TARGET_DEFINITIONS PBCOps.td)
mlir_tablegen(PBCOps.h.inc -gen-op-decls)
mlir_tablegen(PBCOps.cpp.inc -gen-op-defs)

add_public_tablegen_target(PBCHarnessDialectIncGen)

add_library(PBCHarnessDialect STATIC PBCDialect.cpp PBCOps.cpp)
add_dependencies(PBCHarnessDialect PBCHarnessDialectIncGen)
target_link_libraries(
  PBCHarnessDialect
  PUBLIC MLIRIR MLIRSideEffectInterfaces MLIRQCODialect MLIRQCOMatrix
  PRIVATE MLIRMQTUtils)
mqt_mlir_target_use_project_options(PBCHarnessDialect)
