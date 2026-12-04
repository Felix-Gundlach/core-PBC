# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set(LLVM_TARGET_DEFINITIONS QCOToPBC.td)
mlir_tablegen(QCOToPBC.h.inc -gen-pass-decls -name QCOToPBC)
add_public_tablegen_target(PBCHarnessQCOToPBCIncGen)

add_library(PBCHarnessQCOToPBC STATIC QCOToPBC.cpp)
add_dependencies(PBCHarnessQCOToPBC PBCHarnessQCOToPBCIncGen)
target_link_libraries(
  PBCHarnessQCOToPBC
  PUBLIC MLIRPass
  PRIVATE PBCHarnessDialect MLIRArithDialect MLIRQCODialect MLIRTransformUtils)
mqt_mlir_target_use_project_options(PBCHarnessQCOToPBC)

set(LLVM_TARGET_DEFINITIONS PBCToQCO.td)
mlir_tablegen(PBCToQCO.h.inc -gen-pass-decls -name PBCToQCO)
add_public_tablegen_target(PBCHarnessPBCToQCOIncGen)

add_library(PBCHarnessPBCToQCO STATIC PBCToQCO.cpp)
add_dependencies(PBCHarnessPBCToQCO PBCHarnessPBCToQCOIncGen)
target_link_libraries(
  PBCHarnessPBCToQCO
  PUBLIC MLIRPass
  PRIVATE PBCHarnessDialect MLIRArithDialect MLIRQCODialect MLIRTransformUtils)
mqt_mlir_target_use_project_options(PBCHarnessPBCToQCO)
