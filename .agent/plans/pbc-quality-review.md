# PBC harness quality review

Status: proposed. Nothing is implemented. The decisions that need the user are
listed under [Open decisions](#open-decisions). This plan describes the code at
the time of the review. [pbc-inlined-passes.md](pbc-inlined-passes.md) has since
removed `pruneLayers`, `ensureLayeredNormalForm`, `placeMCRRun`,
`placeMCRExchangeRun`, and `countMCRSweepRotations`, so the parts of phase 2
(items 8 and 9) and phase 3 (items 1, 3, and 4) about them no longer apply.

## Goal and scope

This plan collects quality improvements to `PBC_Harness/`: places where
documentation and code disagree, duplicated code that a shared helper can
replace, and structure that has grown with each pass. Except where an item says
otherwise, no item changes the behavior of a pass, the harness, or the exports.
Phases 2 to 4 are refactorings, and their oracle is unchanged output (see
[Validation](#validation)).

Out of scope:

- new passes, harness stages, or rewrites, including a `pbc-mcr-sweep` stage
  (open in [pbc-mcr-sweep.md](pbc-mcr-sweep.md));
- changes to `mlir/`;
- the uses of `transformRotationsOnCopy`, which stay as they are: the copy-based
  failure behavior of `pbc-reduce-layers` and `pbc-group-layers`, and the
  padding attempts of `pbc-mcr-sweep`, which keep or discard a trial copy.

## Findings and proposed changes

The items are in phase order. Each phase can land on its own. Within a phase,
the items are independent unless an item names another one.

### Phase 1: documentation and code that disagree

1. **`--simplify` scope.** The help text in `simple_setup.cpp` says "Run
   canonicalize and CSE on the QC IR", and the stage table in `LOCAL_BUILD.md`
   lists them only for `qc`. `addStagePasses` (`Runtime/pipeline.cpp`) adds them
   after every stage, as `pipeline.h` and the Python docstring say. Fix the help
   text and the table; the code is right.
2. **Pass statistics in the harness.** `LOCAL_BUILD.md` says that the `layers`,
   `reduced`, and `mcr` stages print "the statistics of their pass". The three
   `pm.enableStatistics()` calls in `addStagePasses` are commented out, so the
   stages print only `pbc::summarizeLayers`. Either add a `--statistics` flag
   that enables them (statistics count only with `LLVM_ENABLE_STATS`, so the
   flag must say so), or remove the commented-out calls and the sentence. See
   [Open decisions](#open-decisions).
3. **`pbc-mcr-sweep` missing from consumer lists.** These descriptions name
   `pbc-reduce-layers` and `pbc-mcr-merge` as the passes that work on layers,
   but not `pbc-mcr-sweep`:
   - `IR/PBCOps.td`, description of `LayerOp`;
   - `Analysis/NormalForm.h`, `verifyLayeredNormalForm`;
   - `Analysis/Layering.h`, `computeRotationLayering`;
   - `Transforms/Passes.td`, descriptions of `GroupLayers` and `InlineLayers`;
   - `Transforms/ReduceLayers.h`, `mergeWithinLayers` ("`pbc-reduce-layers` and
     `pbc-mcr-merge` call `regroupLayers`").

   Lists like these go out of date with each new pass. Replace them with "the
   layer optimizations" and keep the one list of these passes in the "Layers"
   section of `LOCAL_BUILD.md`. Keep a pass name only where a sentence depends
   on that pass.
4. **Plan status.**
   [pbc-layer-aware-absorption.md](pbc-layer-aware-absorption.md) says
   "proposed; not implemented", but the feature is implemented (`enterLayer` and
   `exitLayer` in `AbsorbCliffordRotations.cpp`).
   [pbc-verification-script.md](pbc-verification-script.md) records a date and
   "uncommitted at handoff", which `.agent/PLANS.md` says to remove. Compact the
   first into a decision record and remove the handoff note from the second. The
   first edit was deferred on purpose before; see
   [Open decisions](#open-decisions).
5. **Paper section of the padding.** The code and the other plans cite padding
   as "Section III.3" of arXiv:2509.20052 (v3, as
   [pbc-mcr-padding.md](pbc-mcr-padding.md) records).
   [pbc-mcr-sweep.md](pbc-mcr-sweep.md) cites "Section III.C" twice. Check the
   numbering against v3 and use one form.
6. **Informal comments in `simple_setup.cpp`.** "`// me code :)`",
   "`// been told errors go to the context, so I shouldn't need to do stuff here`",
   and the banner blocks (`/* Command Line Options */`) do not meet the comment
   policy in `AGENTS.md`. Remove them, or replace the second one with the fact
   it relies on: the translation reports its diagnostics through the context.
7. **Tracked machine configuration.** `PBC_Harness/.clangd` is tracked and holds
   absolute paths of one machine (`/home/...`, `/opt/llvm-23.1.0`). `AGENTS.md`
   asks to keep machine setup local. Untrack it and add it to `.gitignore`. Keep
   a short note in `LOCAL_BUILD.md` on why clangd needs it: the unity build
   gives `compile_commands.json` no per-file entries.
8. **Small text slips.** In `Passes.td`, a line of the `GroupLayers` description
   is far too long ("…exchange two operations with memory effects. It works on a
   copy of each"), and the `AbsorbCliffordRotations` description breaks a
   sentence oddly ("A rotation\n also stays"). The first sentence of "Running
   the harness" in `LOCAL_BUILD.md` is ungrammatical and names only a VS Code
   task, which is gitignored; give the CMake option and preset instead.

### Phase 2: shared helpers for repeated idioms

Each item replaces copies with one helper next to the type that it concerns. The
names below are proposals.

1. **Letters of a product.** `getPaulis().getAsValueRange<PauliAttr, Pauli>()`
   occurs 18 times in 9 production files, and `lettersOf` (absorption),
   `getPauliString` (JSON export), and `getSupport(ArrayAttr)` (`pbc-to-qco`)
   wrap it. Add `getLetters()` to `PPROp` and `PPMOp` through a shared TableGen
   `defvar`.
2. **Sign algebra.** `negateMCRSign`, `multiply(Sign, Sign)`, and three loops
   that XOR signs by hand (`getRelationSign` and the pad sign in
   `MultiProductCommutation.cpp`, `getMCRSplit` in `MCRMerge.cpp`) do the same
   arithmetic. Add `negate(Sign)` and a sign product to `IR/PBCDialect.h`. The
   relation sign `σ = s_D·s·s_A·s_B·s_C` is computed in both
   `MultiProductCommutation.cpp` and `MCRMerge.cpp`; compute it in one function
   that both call.
3. **Axis keys.** `Layering.cpp` (`Axis`) and `MCRMerge.cpp` (`MCRAxis`) key
   maps by `std::pair<llvm::BitVector, llvm::BitVector>`. Give `PauliString` a
   `DenseMapInfo` and key both maps by `PauliString`.
4. **Product of an operation over wires.** `productOf` (`Layering.cpp`), the
   loop in `verifyLayers`, the loop in `numberWindowWires`, and `addRotation` in
   `planMCRSweepPad` (`MCRSweep.cpp`) build a `PauliString` from the letters and
   a wire map. Add one function that takes the rotation and a
   `function_ref<unsigned(Value)>`.
5. **"Directly in a function body or in a layer there."**
   `isInFunctionOrLayerBody` (absorption), the assertion in
   `mergeRotationGroup`, the walk in `collectRotations`, and
   `getFunctionLevelOp` test the same placement. Use one helper in `Analysis/`.
6. **Accessor boilerplate in `PBCOps.td`.** `PPROp` and `LayerOp` repeat the
   uncontrolled-operation methods (`getNumControls`, `getInputControl`, ...),
   and `LayerOp` implements `getOutputForInput` again in `PBCOps.cpp`. Put both
   groups in shared `defvar`s. Result `i` continues operand `i` for every PBC
   operation, so `getInputForOutput` can use the result number, as `LayerOp`
   already does, and need not search.
7. **Layered-form scan.** `holdsFixedPoint` (`RotationMotion.cpp`) and
   `verifyConsecutiveLayers` (`NormalForm.cpp`) both scan the body for flat
   rotations and gaps between layers. Factor the scan out, and let each caller
   keep its own result and diagnostic.
8. **`rebuildLayer` callers.** `exitLayer` and `pruneLayers` build the list of
   kept operands from `removed` before they call `rebuildLayer`. Let
   `rebuildLayer` take `removed` and the added operands instead.
9. **MCR placement helpers.** `placeMCRRun` and `placeMCRExchangeRun` define the
   same `rotationsOf` and `group` lambdas; `findMCRWindowAtLevel` and
   `findPaddedMCRMergeStep` define the same `isPi8` lambda, next to
   `getMCRExponent` and `MCR_PI_8_EXPONENT`; `MCRSweep.cpp` adds
   `MCR_SWEEP_PAD_EXPONENT` with the same value. Make each one static function
   or constant.
10. **Layer values of a member.** `traceMCRSweepQubitIn` and
    `traceMCRSweepQubitOut` (`MCRSweep.cpp`) walk through the members to find
    the layer operand or result of a member value. `LayerOp::getQubitIndices`
    already maps every body value to its operand index, and result `i` continues
    operand `i`. Use it, or add `LayerOp` accessors on top of it.

Most `MCR` name prefixes (`negateMCRSign`, `commutesWithAllMCR`) exist only
because the unity build puts all files of a target into one translation unit.
Items 2 and 9 remove most of the clashes. Rename the remaining helpers only
where a shared name is now free.

### Phase 3: structure of the layer passes and the runtime

1. **One frame for the layer optimizations.** `reduce` (`ReduceLayers.cpp`),
   `mergeWithMCR`, and `sweepWithMCR` repeat the same input steps (declaration
   check, `ensureLayeredNormalForm`, `numRegroups`, counts before) and the same
   output steps (counts after, `verifyLayeredNormalForm` assertion). Their count
   structs repeat five fields. Add a `LayerOptimizationCounts` base with those
   fields, from which `LayerReductionCounts`, `MCRMergeCounts`, and
   `MCRSweepCounts` derive. The tests read the fields by name, so they do not
   change. Add a function that does the input steps and one that does the output
   steps. `sweepWithMCR` also regroups once more after the input steps, and its
   `addMCRSweepCounts` adds the counts of a kept padding trial by hand; both
   stay in the sweep. `countMCRSweepRotations` can use the shared output step or
   `computeRotationLayering`.
2. **One pass driver.** The `runOnOperation` bodies of `ReduceLayers`,
   `MergeWithMCR`, `SweepWithMCR`, and `GroupLayers` collect the functions, run
   one function at a time, add the counts to the statistics, and signal failure
   at the end. Use one helper for the loop; each pass keeps its statistics. In
   `Passes.td`, share the common statistics with a `defvar` list and
   `!listconcat`.
3. **Split `MCRMerge.cpp` (1203 lines).** The file holds three things: windows
   (match, search, exposure, and rewrite with a placement callback), which both
   strategies use; the merge strategy; and the placement for sweep exchanges.
   Proposed files:
   - `Transforms/MCRWindows.{h,cpp}`: `MCRRewrite`, the window type,
     `matchMCRExchange`, `findMCRExchange`, `findMCRWindowAtLevel`,
     `exposeMCRWindow`, `applyMCRWindow`;
   - `Transforms/MCRMerge.{h,cpp}`: the merge-step match (partner scan),
     `placeMCRRun`, `mergeWithMCR`, and the pass;
   - `Transforms/MCRSweep.{h,cpp}`: `placeMCRExchangeRun`, `applyMCRExchange`,
     `runMCRSweep`, the padding attempts, the schedule, and the pass.
     `MCRSweep.cpp` has 546 lines now and would grow by about 150; if that is
     too much, move the padding attempts (`planMCRSweepPad`,
     `insertMCRSweepPad`, `padMCRSweepLayers`) into a file of their own.

   `MCRMergeStep` also describes exchanges, with an empty `merges` list. Rename
   it, for example to `MCRWindow`, and keep `merges` as the field that only
   merge steps fill.
4. **File names.** `Transforms/CliffordAbsorption.h` pairs with
   `AbsorbCliffordRotations.cpp`; every other header pairs with a source of the
   same name. Rename one of them. `RotationMotion.{h,cpp}` now holds mostly
   layer editing (`groupLayer`, `inlineLayer`, `splitLayer`, `rebuildLayer`,
   `pruneLayers`, `regroupLayers`, `ensureLayeredNormalForm`) next to
   `checkReorderable` and `reorderRotations`. Move the layer editing into
   `Transforms/LayerEditing.{h,cpp}`. `transformRotationsOnCopy`, which now
   returns `FailureOr<bool>` so that a trial can be discarded, is neither motion
   nor layer editing; move it with the layer editing and keep its documentation
   of both uses.
5. **Namespace style.** `ReduceLayers.cpp`, `AbsorbCliffordRotations.cpp`,
   `MCRMerge.cpp`, `MCRSweep.cpp`, and the passes wrap the file in
   `namespace mlir::pbc {`, as the passes in `mlir/lib` do.
   `RotationMotion.cpp`, `MultiProductCommutation.cpp`, and `Analysis/*.cpp` use
   `using namespace` and qualified definitions. Choose one style for
   `Transforms/`. Qualified definitions make a signature mismatch with the
   header a compile error.
6. **Stage table as the one source.** The stage names and descriptions appear in
   `STAGES` (`Runtime/stages.h`), in the `cl::values` of `simple_setup.cpp`, and
   in the docstring of `Python/module.cpp`. `afterStage` lists the `layers`,
   `reduced`, and `mcr` stages by name. Add a description and a "layered" flag
   to `StageInfo`, register the `--stage` values from `STAGES` in a loop
   (`cl::parser::addLiteralOption`), and test the flag in `afterStage`. The
   Python docstring can stay literal, because `module.cpp` must not include MLIR
   headers.
7. **Output files.** `writeOutputs` opens a file and reports errors in three
   places, and `writeTextFile` does it a fourth time. Use one helper that opens
   the file and passes the stream to a callback.

### Phase 4: tests

1. **Shared test support.** Eight fixtures register dialects and load them in
   `SetUp`. Helpers appear in several versions: `mainOf`, `getMain`,
   `getMCRMain`; `expectFixedPointLayers` and `expectMCRFixedPointLayers`;
   `groupCommutingRuns`, `groupMCRLayers`, `splitIntoRotationLayers`, and
   `splitMCRLayersIntoRotations`; three random program generators. Move them
   into `test/PBCTestSupport.{h,cpp}`. The test-side letter algebra
   (`multiplyMCRLetters`, `anticommuteMCR`) is an oracle that does not depend on
   `PauliString`; keep it independent, but keep only one copy.
2. **Split `test_pbc_mcr.cpp` (2627 lines)** into rewrite, merge, and sweep
   files, to match phase 3, item 3. `MCRSweepTest` derives from `MCRMergeTest`
   to reuse its builders and oracle; with the shared test support of item 1, it
   can derive from the shared fixture instead.

No test or assertion is removed. Where two helpers differ, keep the stricter
check.

### Optional

- `AbsorbCliffordRotations.cpp` has its own letter algebra (`nextInCycle`,
  `multiply(Pauli, Pauli)`, `anticommute`) next to the symplectic `PauliString`.
  `moveRotationPast` could work on a `PauliString` over operand positions. The
  absorption is the core rewrite of every later stage, and the per-letter code
  is short and correct, so this item is worth doing only together with other
  changes to that function.
- `Verification/circuit_creation.py` runs and checks the stages; its name
  suggests that it creates circuits. Renaming it changes the documented command
  and the VS Code launch configuration.

## Open decisions

- Phase 1, item 2: add `--statistics` to `pbc-simple-setup`, or remove the
  commented-out calls. Recommended: add the flag, because the statistics count
  steps, splits, and skips that `summarizeLayers` does not report.
- Phase 1, item 4: an earlier session left the plan file of the layer-aware
  absorption unchanged on purpose. Compacting it is recommended, because the
  feature is implemented.
- Phase 3, item 3: the name of the shared window type, and whether exchanges get
  their own type instead of a window with an empty `merges` list. Recommended:
  one type, renamed.
- Phase 3, item 4: which name `CliffordAbsorption`/`AbsorbCliffordRotations`
  keeps. Recommended: `CliffordAbsorption.cpp`, because the header holds the
  library and the other passes live in the file of their library.

## Work remaining

- [ ] Phase 1: documentation and code agree; no behavior changes except, if
      decided, the `--statistics` flag.
- [ ] Phase 2: each idiom has one helper; the harness outputs stay identical.
- [ ] Phase 3: one frame and one driver for the layer passes; `MCRMerge.cpp`
      split; the harness outputs stay identical.
- [ ] Phase 4: shared test support; all tests and assertions kept.

## Validation

Run from the repository root. Phases 2 to 4 must not change any output, so the
oracle is a comparison with outputs from before the phase. `pbc-simple-setup`
deletes the contents of `PBC_Harness/outputs` first, so copy that directory away
before the reference run and restore it afterwards.

```bash
cmake --build --preset release --target pbc-harness-unittests pbc-simple-setup
ctest --preset release -L pbc-harness
.venv/bin/python -m pytest PBC_Harness/test
build/release/PBC_Harness/pbc-simple-setup --program=clifford-t --stage=mcr --emit=file,json,qasm
```

Run the last command, and the same command with
`--input=<name>-synthesized.qasm` for each synthesized file in
`PBC_Harness/inputs`, once before and once after a phase. Then compare the
output directories with `diff -r`. `pbc-mcr-sweep` is not a stage, so its oracle
is `MCRSweepTest`, which asserts exact rotation counts, with and without
`padding-attempts`.

The release preset builds with `-UNDEBUG`, so the assertions in the layer passes
(layered normal form after each pass, placement counts after each exchange) run
in the tests. `uvx nox -s cpp-lint` does not build the harness, and the unity
build gives `build/release/compile_commands.json` no entry for each harness
file. For clang-tidy, derive a compile database from the `unity_*_cxx.cxx`
entries and pass `--config-file=mlir/.clang-tidy`; the root configuration asks
for `const Value`, which `AGENTS.md` forbids. Add these steps to
`LOCAL_BUILD.md` together with phase 1, item 7.
