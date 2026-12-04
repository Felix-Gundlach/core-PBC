/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Runtime/qasm_provider.h"

#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SMLoc.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <system_error>
#include <utility>

namespace mlir::pbc::harness {

namespace {

const char* const BELL_STATE_QASM = R"(OPENQASM 3.0;
include "stdgates.inc";

qubit[2] q;
bit[2] c;

h q[0];
cx q[0], q[1];

c = measure q;
)";

// A Clifford+T program for the layer stages. After Clifford absorption, the
// two T gates on q[0] are X rotations in one layer, which pbc-reduce-layers
// merges into a π/4 rotation that the measurements absorb. The T-H-T sequences
// on q[1] and q[2] need two layers each. They are independent, but Litinski's
// naive partition of the program order takes three layers for them, and
// pbc-group-layers packs them into two.
const char* const CLIFFORD_T_QASM = R"(OPENQASM 3.0;
include "stdgates.inc";

qubit[3] q;
bit[3] c;

h q[0];
t q[0];
cx q[0], q[1];
t q[0];
t q[1];
h q[1];
t q[1];
t q[2];
h q[2];
t q[2];

c = measure q;
)";

// Returns the path of the input file. A relative path is relative to
// PBC_HARNESS_INPUT_DIR.
llvm::SmallString<128> inputPath(StringRef file) {
  if (llvm::sys::path::is_absolute(file)) {
    return llvm::SmallString<128>(file);
  }
  llvm::SmallString<128> path(PBC_HARNESS_INPUT_DIR);
  llvm::sys::path::append(path, file);
  return path;
}

} // namespace

OwningOpRef<ModuleOp> translateProgram(Program program, MLIRContext* context) {
  switch (program) {
  case Program::Bell:
    return qc::translateOpenQASMToQC(BELL_STATE_QASM, context);
  case Program::CliffordT:
    return qc::translateOpenQASMToQC(CLIFFORD_T_QASM, context);
  }
  llvm_unreachable("unknown program");
}

OwningOpRef<ModuleOp> translateFile(StringRef file, MLIRContext* context) {
  auto path = inputPath(file);
  auto buffer = llvm::MemoryBuffer::getFile(path, /*IsText=*/true);
  if (std::error_code ec = buffer.getError()) {
    llvm::errs() << "Cannot read " << path << ": " << ec.message() << "\n";
    return nullptr;
  }
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(std::move(*buffer), llvm::SMLoc());
  return qc::translateOpenQASMToQC(sourceMgr, context);
}

} // namespace mlir::pbc::harness
