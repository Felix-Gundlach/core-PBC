# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# Local harness for the PBC experiments. Enable with -DMQT_BUILD_PBC_HARNESS=ON.

# Sources include paths such as "IR/..." relative to this directory and its build directory.
# TableGen reads include paths only from directory properties.
include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

add_subdirectory(IR)
add_subdirectory(Analysis)
add_subdirectory(Conversion)
add_subdirectory(Export)
add_subdirectory(Transforms)
if(BUILD_MQT_CORE_TESTS)
  add_subdirectory(test)
endif()

# The stages, inputs, and exports of the harness, shared by pbc-simple-setup and the Python module,
# and the rotation pipeline of the Python module.
add_library(
  PBCHarnessRuntime
  STATIC
    Runtime/pipeline.cpp Runtime/qasm_provider.cpp Runtime/rotation_pipeline.cpp
    Runtime/stage_export.cpp Runtime/write_outputs.cpp)
target_link_libraries(
  PBCHarnessRuntime
  PUBLIC MLIRPass
  PRIVATE
    PBCHarnessAnalysis
    PBCHarnessDialect
    PBCHarnessExport
    PBCHarnessPBCToQCO
    PBCHarnessQCOToPBC
    PBCHarnessTransforms
    MLIRMQTTransforms
    MLIRQCOpenQASMTranslation
    MLIRQCOToQC
    MLIRQCToQCO
    MLIRQCDialect
    MLIRQCODialect
    MLIRQTensorDialect
    MLIRMQTDialect
    MLIRCBitDialect
    MLIRArithDialect
    MLIRFuncDialect
    MLIRMathDialect
    MLIRMemRefDialect
    MLIRSCFDialect
    MLIRTransforms)
mqt_mlir_target_use_project_options(PBCHarnessRuntime)

# The harness reads relative --input paths from the inputs directory and writes its output files
# to the outputs directory, whatever its working directory is.
target_compile_definitions(
  PBCHarnessRuntime
  PRIVATE
    PBC_HARNESS_INPUT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/inputs"
    PBC_HARNESS_OUTPUT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/outputs")

add_executable(pbc-simple-setup simple_setup.cpp)
target_link_libraries(pbc-simple-setup PRIVATE PBCHarnessRuntime)
mqt_mlir_target_use_project_options(pbc-simple-setup)

option(MQT_BUILD_PBC_HARNESS_PYTHON "Build the Python module of the PBC harness" OFF)
if(MQT_BUILD_PBC_HARNESS_PYTHON)
  add_subdirectory(Python)
endif()
