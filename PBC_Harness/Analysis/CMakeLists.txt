# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_library(PBCHarnessAnalysis STATIC Layering.cpp NormalForm.cpp PauliString.cpp Wires.cpp)
target_link_libraries(
  PBCHarnessAnalysis
  PUBLIC PBCHarnessDialect MLIRFuncDialect MLIRQCOUtils MLIRQTensorDialect)
mqt_mlir_target_use_project_options(PBCHarnessAnalysis)
