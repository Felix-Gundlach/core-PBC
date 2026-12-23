# MCR identity padding (padded StandardMCR steps)

Status: complete (phase 1: padded steps that pay off at once). Validated
locally; no hosted CI builds the harness. Builds on
[pbc-mcr-rewrites.md](pbc-mcr-rewrites.md) and
[pbc-mcr-merge.md](pbc-mcr-merge.md). Speculative padding and the default of
`rewrites` are open; see
[Limitations and follow-ups](#limitations-and-follow-ups).

## Outcome and scope

A StandardMCR window needs four π/8 rotations: a commuting pair `A, B`, and a
pair `C, D` whose rotations anticommute with `A` and `B`, with `D = ±ABC`. Often
the program has only three of them. Sec. III.3 of the paper then pads the
program with the identity `(ABC)_{π/8}·(ABC)_{−π/8}`. One rotation of the
identity, the _pad_ `X`, completes the window. Its sign makes the window the
direct case, so the exchange needs no split. The other rotation, the
_compensation_ `Y`, stays outside the window, next to it.

The harness has:

1. the library rewrite `applyPaddedStandardMCR`, which takes three contiguous
   rotations, inserts the identity, and exchanges the pairs directly. The result
   is five rotations with the same unitary, including global phase;
2. a third kind of MCR merge step, `MCRRewrite::Padded`, which
   `matchMCRMergeStep` accepts only if the step enables at least two merges. The
   identity adds two π/8 rotations, so the step then removes at least two, as
   every other step does;
3. the value `padded` for the `rewrites` option of `pbc-mcr-merge`. It is off by
   default, as in the paper ("may optionally insert"). The strategy tries padded
   steps only when no other step applies to the fixed-point layers.

| Path                                                     | Contents                                                                                     |
| -------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `PBC_Harness/Analysis/PauliString.{h,cpp}`               | `SignedPauliString`, `getMultiProductAxis` (also used by `getMultiProductSign`)              |
| `PBC_Harness/Transforms/MultiProductCommutation.{h,cpp}` | `PaddedMultiProductRewrite`, `applyPaddedStandardMCR`                                        |
| `PBC_Harness/Transforms/MCRMerge.{h,cpp}`                | `MCRRewrite::Padded`, `NO_MCR_ROTATION`, `MCRMergeOptions::padded`, `numPaddedSteps`, search |
| `PBC_Harness/Transforms/Passes.td`                       | `padded` in the `rewrites` option, the strategy text, and the statistic `num-padded-steps`   |
| `PBC_Harness/test/test_pbc_mcr_{rewrites,merge}.cpp`     | Rewrite tests (`MCRRewriteTest`) and step and pass tests (`MCRMergeTest`)                    |

The API comments in `MultiProductCommutation.h` and `MCRMerge.h` and the pass
description are the reference for the supported windows, the results, and the
failures.

Out of scope: speculative padding (follow-up 1), padding for EndpointMCR windows
(EndpointMCR already is padding, see
[Background](#endpointmcr-is-a-padded-standardmcr)), rotations with `k ≠ 3` in
steps, and a new `pbc-simple-setup` stage or flag. The `mcr-merge` stage keeps
the default options, so its output does not change.

## Background

[pbc-mcr-rewrites.md](pbc-mcr-rewrites.md#background) defines the notation
(`P_φ = exp(−iφP)`; the paper's `R_P(π/4)` is `P_{π/8}`; signed axes).

### What the paper and the authors' code do

Sec. III.3 (arXiv v3): when three π/8 rotations `A`, `B`, `C` satisfy conditions
1 and 2 of Definition 2, "the adjacent pair `R_{ABC}(π/4)` and `R_{ABC}(−π/4)`
is introduced while preserving circuit equivalence. This local expansion can
create additional opportunities for StandardMCR rewrites." Algorithm 2 does not
show the step. The paper gives no rule for where to pad and no cost.

The authors' code (`attempt_mcr_retry` in `mcr/mcr_optimize.py` at `4ab1e75`; no
license, so read only, nothing copied) pads after the main loop stalls:

- For each layer `j` whose next layer has exactly two rotations `B, C`, it takes
  the first rotation `A` of layer `j` and appends `(ABC)_{π/8}` and
  `(ABC)_{−π/8}` to layer `j`. It does not check the conditions.
- It pads every such layer at once, reruns the whole optimization, and keeps the
  result if the T count did not grow. It repeats this up to three times
  (`full_optimization`, `max_iter=3`).

So the code pads with the single rotation before the pair. Its next StandardMCR
sweep can pick either rotation of the identity as a partner of `A`: one gives
the direct case and the other the split case.

The same insertion also appears in the proof of EndpointMCR (Fig. 9, "the
sign-flipped rotation `R_D(−π/4)`") and in the unoptimization benchmark
(Appendix C.2, `R_{Q_l}(∓π/4)` with `Q_l = −P_i·A·B`). Both use it to supply the
fourth rotation of a direct exchange.

### The padded window

Let `S` be one rotation and `P`, `Q` a pair such that `P` and `Q` commute, have
different axes, and `S` anticommutes with both. Then `M = SPQ` is Hermitian, its
axis differs from the three axes, and `M` commutes with `S` (because `S`
anticommutes with `P` and `Q`) and anticommutes with `P` and `Q`. Also
`SPQ = PQS`. Let `X` be the π/8 rotation with signed axis `σ·M` and `Y = −X`, so
that `Y·X = I`.

| Side   | Window before                 | StandardMCR call              | Result          |
| ------ | ----------------------------- | ----------------------------- | --------------- |
| before | `S` in layer ℓ, `P, Q` in ℓ+1 | `(A, B, C, D) = (X, S, P, Q)` | `Y, P, Q, X, S` |
| after  | `P, Q` in layer ℓ, `S` in ℓ+1 | `(A, B, C, D) = (P, Q, S, X)` | `S, X, P, Q, Y` |

Before the exchange, the "before" side reads `Y, X, S, P, Q` and the "after"
side `P, Q, S, X, Y`. On both sides, StandardMCR exchanges directly exactly when
`X = −PQS` for the signed axes, so one sign rule serves both:
`σ = −s_P·s_Q·s_S·sign`, where `pqs = sign·M` for the unsigned products. The
authors' code covers only the "before" side. The "after" side is its mirror
under program reversal. The fixed-point layering is not symmetric under
reversal, so both sides find different windows.

### When a padded step pays off at once

The identity adds two π/8 rotations, and each merge of two π/8 rotations removes
two. A step therefore lowers the T count only with at least two merges. For the
"before" side, only these scans can find a partner: `Y` backward (`Y`
anticommutes with `P` and `Q`, so it also stops their backward scans), `X`
forward, and `S` forward. The "after" side is the mirror: `Y` forward, `X`
backward, and `S` backward.

### EndpointMCR is a padded StandardMCR

On the window `C | A, B | D` of EndpointMCR, the "before" side with `S = C`
gives `Y, A, B, X, C`, and `X` has the axis of `D`. `X` then merges with the
real `D`: they cancel in the direct case of EndpointMCR (`Y` takes the place of
`D`), and they give a Clifford rotation in the split case. The T count is the
same as with EndpointMCR. This is the proof of the direct endpoint case in
[pbc-mcr-rewrites.md](pbc-mcr-rewrites.md#the-two-rewrites).

So padded steps generalize EndpointMCR: the middle layer can have more than two
rotations, and the partner of `X` can be in any later layer that a scan reaches.
This resolves the follow-up "Larger middle layers for EndpointMCR" of
[pbc-mcr-merge.md](pbc-mcr-merge.md#limitations-and-follow-ups).

A brute-force search over 3-qubit Pauli products found a program that the pass
without padding cannot reduce at all, but that a padded step can. Execution
order, all `+π/8`, the letter of qubit 0 first (the order of the test helper
`makeTestRotation`):

```text
YYY, IXX, IIX, XII, IIY, IXY, YII, IXX
fixed-point layers: {YYY, IXX} {IIX, XII} {IIY, IXY, YII} {IXX}
```

No StandardMCR window enables a merge, and the middle layers have more than two
rotations, so EndpointMCR does not apply either. The two `IXX` rotations cannot
merge because `IIY` and `IXY` anticommute with `IXX`. The "before" side with
`S = IIX`, `P, Q = IIY, IXY` pads with `±IXX`. `Y` merges backward with the
first `IXX` (past `XII`), and `X` merges forward with the last `IXX` (past `IIX`
and `YII`): 8 → 6. The reverse program has the fixed-point layers
`{IXX, YII} {IXY, IIY, XII} {IIX, IXX} {YYY}` and an "after" window with
`S = IIX`, which also gives 8 → 6.

## Decisions

1. **Padding is part of the step, not an IR insertion before the search.** An
   inserted identity `Y, X` has one axis, so `mergeWithinLayers`, which runs
   first in every loop iteration, would cancel it again. The identity exists
   only inside one step: insert, exchange, merge, absorb. The step keeps the
   invariant of decision 1 of [pbc-mcr-merge.md](pbc-mcr-merge.md#decisions):
   each step removes at least two π/8 rotations, so the loop still ends without
   an iteration count and without a copy.

2. **Always the direct case.** The pad sign is chosen so that the rewrite never
   splits. The split case would add a Clifford rotation without changing the T
   count. The split of [pbc-mcr-rewrites.md](pbc-mcr-rewrites.md#decisions)
   therefore stays private.

3. **Library rewrite `applyPaddedStandardMCR(first, second, third, rewriter)`.**
   The three rotations are contiguous, in program order. The function derives
   the side from the products: `first` anticommutes with the two others
   ("before"), or `third` does ("after"). Both cannot hold for a valid window,
   because the pair commutes. Supported rotations: `k ≥ 3`, and the pair shares
   an exponent. The pad and the compensation get the exponent of `S`, because
   the direct exchange holds for any angle shared within each pair.

   The function checks every condition before any change and fails without a
   change, with an error on the first offending rotation, in the style of
   decision 6 of [pbc-mcr-rewrites.md](pbc-mcr-rewrites.md#decisions). It
   checks, in this order: for each rotation, that it directly follows the
   previous one and that `k ≥ 3`; that one side applies; that the pair exponents
   match; that the pair has different axes and commutes. Before the side is
   known, no role name exists, so the error that no side applies goes on the
   first rotation and names no role. The pair errors go on `Q`. The MCR merge
   step tests the same conditions before it calls the rewrite, so in
   `pbc-mcr-merge` such an error points to a defect.

   Then it creates `Y` and `X` with `PPROp::create` and calls the shared
   `applyMultiProductRewrite` on the four-rotation window, which cannot fail at
   that point (asserted). The pad operands come from the local wire numbering of
   the window: on the "before" side, the values that enter the window on the
   wires where `M` has a letter; on the "after" side, the values that leave it.
   `numberWindowWires` and `checkWindowRotations` take a window of three or four
   rotations in program order instead of a duplicate for three. The pad and the
   compensation get the location of `S`.

   It returns `PaddedMultiProductRewrite` with the five rotations in their new
   order: `Y` first ("before") or last ("after"). A separate struct keeps
   `MultiProductRewrite` unchanged for the two other rewrites.

4. **`getMultiProductAxis` constructs the fourth rotation.**
   `getMultiProductAxis(a, b, c)` in `PauliString` returns the unsigned product
   `abc` and its sign, or nothing if the relation cannot hold (Theorem 2 as a
   construction). `getMultiProductSign` compares its result with `d`. The
   rewrite, `matchMCRMergeStep`, and `applyMCRMergeStep` use it for the pad
   axis.

5. **Step representation.** For `MCRRewrite::Padded`, `MCRWindow::window` holds
   the three rotations in program order and `NO_MCR_ROTATION` in position 3, and
   `splits` is false. `merges` uses window positions 0 to 2 for the three
   rotations, 3 for `X`, and 4 for `Y`. The step derives the side from the
   layers: the pad goes before the window if the first two window rotations are
   in different layers. Changing `window` to a `SmallVector` would touch every
   caller for one variant. `NO_MCR_ROTATION` is public, because callers of
   `matchMCRMergeStep` pass it.

6. **Matching.** `matchMCRMergeStep(layering, MCRRewrite::Padded, window)`
   checks the layers of the table above, `k = 3` for the three rotations, the
   sentinel, and the conditions on `P, Q, S` (`getMultiProductAxis`). It scans
   the order of decision 4 of [pbc-mcr-merge.md](pbc-mcr-merge.md#decisions),
   with the window replaced by the five-rotation result, in both directions from
   each result rotation, including `Y`. `Y` and `X` belong to the result, so
   neither is a partner, and `Y` stops the scans of `P` and `Q` that cross it.
   It accepts the window only with at least two merges. Only `X` and `Y` share
   an axis, and their scans that can find a partner go in opposite directions,
   so no partner is found twice (asserted).

7. **Search.** `findMCRMergeStep` tries padded windows only when
   `options.padded` is set, after the StandardMCR and EndpointMCR windows of
   every level found nothing. For each level ℓ, it tries the "before" windows
   (`S` over layer ℓ in order, pairs of layer ℓ+1 in lexicographic order of
   positions), then the "after" windows (pairs of layer ℓ, `S` over layer ℓ+1).
   Candidates must be π/8 rotations, and `S` must anticommute with `P` and `Q`.
   The first accepted window wins. The cost is
   `O(Σ_ℓ (m_ℓ·m_{ℓ+1}² + m_ℓ²·m_{ℓ+1})·W/64)` for the condition tests, plus at
   most `O(n·W/64)` for each candidate's scans.

8. **Application.** _[pbc-inlined-passes.md](pbc-inlined-passes.md) replaced the
   helpers named here: the step reorders inlined rotations and decides the
   placement before the rewrite. The placement rules are unchanged._
   `applyMCRMergeStep` handles `Padded` with the existing steps.
   `exposeMCRWindow` makes the three rotations contiguous (it loops over the
   window's layers). The step calls `applyPaddedStandardMCR` and puts the
   five-rotation run into layers with `placeMCRRun`, merges with
   `mergeRotationGroup`, absorbs, and prunes as before. A padded step can add up
   to three layers instead of two: `Y | P, Q | X, S` are three runs of commuting
   rotations.

   The member order of a merge pair stays based on the partner's layer: the
   partner comes first if its layer is at most the layer of the first window
   rotation. The proposal was to base it on the scan direction, because `X` and
   `Y` have no layer of their own. That is not needed: every partner is a
   rotation of the layering, and the step order puts the window right after the
   layer of its first rotation, so the partner's layer decides its side for both
   sides of padding.

9. **Strategy.** In `mergeWithMCR`, padded steps come last:

   ```text
   loop:
     mergeWithinLayers
     step = findMCRMergeStep(layering, options without padded)
     if step: apply; continue
     if regroupLayers changed the layers: continue
     if options.padded:
       step = padded search on the (fixed-point) layering
       if step: apply; continue
     stop
   ```

   `regroupLayers` changed nothing, so the layering is still valid for the
   padded search. Without `padded`, the pass output does not change. With it,
   every program that the pass reduces without it first goes through the same
   steps, so the comparison isolates the effect of padding, and the π/8 count
   with `padded` is never higher than without it. This matches "between
   optimization iterations" in the paper and the authors' code.

10. **Pass interface.** `rewrites` accepts `padded`; other values fail with a
    diagnostic that names the three accepted values. The default stays
    `standard,endpoint`. `rewrites=padded` alone is valid and shows how much of
    EndpointMCR the padded steps reproduce. New count and statistic:
    `numPaddedSteps` (`num-padded-steps`). `numStepMerges` includes the merges
    of padded steps.

## Validation

Oracles as in the existing records: the exact unitary
(`mqt::test::expectFullUnitaryEqual`) for the rewrite and the outcome
distribution (`test/OutcomeSimulator`) for steps and the pass. Every result must
pass `verify` and `qco::verifyLinearity`, and every step and pass result
`verifyLayeredNormalForm`.

Commands, from the repository root:

```bash
cmake --build --preset release --target pbc-harness-unittests
ctest --preset release -L pbc-harness
build/release/PBC_Harness/test/pbc-harness-unittests --gtest_filter='*MCR*'
```

Rewrite tests (`MCRRewriteTest`):

1. **Fig. 6 axes on both sides** (`RewritesPaddedFig6Windows`). `S = XY`,
   `P, Q = XX, YY`, where `PQS = −YX`, so `X` is `YX pi_8` and `Y` is
   `YX -pi_8`. The unitary is kept, the result has the documented order, and the
   pad and the compensation have the location of `S`.
2. **Random windows** (`RewritesRandomPaddedWindows`). Seeds 0 to 39, both
   sides, with the generator of the existing random test (three qubits, extra
   wires with letter I, operands in random order, up to two rotations before and
   after the window). The pair shares an exponent in {3, 4}, and `S` has its
   own. Every result keeps the unitary, has five contiguous rotations and no
   Clifford rotation, and the pad and the compensation have one axis, opposite
   signs, and the exponent of `S`.
3. **Rejections without change** (`RejectsInvalidPaddedWindows`): no side
   applies, an anticommuting pair, equal pair axes, a non-contiguous window, a
   Clifford rotation, and different pair exponents on each side. The error is at
   `loc("offending")`, and the module is unchanged.

Step and pass tests (`MCRMergeTest`):

1. **The 3-qubit program and its reverse**
   (`PaddedStepLowersProgramWithoutOtherStep`). Without `padded`, the search
   finds nothing and the pass keeps 8 π/8 rotations. `matchMCRMergeStep` accepts
   the "before" window of the program and the "after" window of the reverse,
   with the expected partners. With `standard,endpoint,padded` and with `padded`
   alone, the pass takes a padded step, ends with at most 6, and keeps the
   distribution.
2. **The compensation stops scans** (`PaddedCompensationStopsScan`). On both
   sides, a rotation with the axis of `P` or `Q` lies beyond `Y`, and only `Y`
   blocks the scan: `XX, XY, XX, YY, YX, XY` and its reverse.
   `matchMCRMergeStep` must report exactly the two correct partners, and the
   padded strategy keeps the distribution.
3. **One merge is not enough** (`KeepsProgramWithOnePaddedMerge`). The 3-qubit
   program without the first `IXX`: `matchMCRMergeStep` returns nothing for the
   window, and the module equals the output without `padded`.
4. **EndpointMCR counts** (`PaddedStepsReachEndpointCounts`). `rewrites=padded`
   reaches the π/8 counts of `rewrites=endpoint` on Fig. 6 (0) and on the MCR
   identity after a rotation (1).
5. **Random programs and single steps**
   (`RandomProgramsKeepOutcomeDistribution`, `StepsKeepLayeredNormalForm`). The
   existing programs also run with `padded` alone and with all three rewrites.
   The distribution is kept, the T count never grows, every step removes at
   least two π/8 rotations, the merge count covers two merges per padded step,
   and with padding the count is never above the count without it. Padded steps
   occur across the seeds.

Mutation checks:

1. Choose the split sign for `X`: in builds with assertions, the assertion after
   the inner exchange fires. Without the assertion, the rewrite tests fail on
   the order of the result and on the Clifford rotation of the split. The
   unitary check alone does not catch this mutation, because the split case is
   exact too.
2. Accept padded windows with one merge: `KeepsProgramWithOnePaddedMerge` fails.
   The pass then loops forever on that program, so the test asserts on the match
   before it runs the pass.
3. Leave `Y` out of the scan order: `PaddedStepLowersProgramWithoutOtherStep`
   fails (the merge of `Y` is lost), and `PaddedCompensationStopsScan` reports
   the blocked rotation as a partner on both sides; on the "before" side the
   distribution changes as well.

Latest local result (16 December 2026, `release` preset with Clang 23 and LLVM
23.1, assertions enabled): all harness tests pass, and each mutation makes the
listed tests fail. clang-tidy with `mlir/.clang-tidy` reports nothing in the
changed sources and headers, and `uvx pre-commit run --files` passes on the
changed files (see the harness lint notes in
[pbc-dialect.md](pbc-dialect.md#validation)).

Observation on the test programs, not a benchmark: the 30 random programs of the
tests hold 522 π/8 rotations. StandardMCR alone leaves 222, and EndpointMCR
alone, padded steps alone, and StandardMCR with EndpointMCR each leave 214.
Adding padded steps to StandardMCR and EndpointMCR changes no program. These
programs consist of inserted MCR identities, which the unpadded rewrites already
resolve; the benchmark comparison is the deferred Table 1 comparison of
[pbc-mcr-merge.md](pbc-mcr-merge.md#limitations-and-follow-ups).

## Limitations and follow-ups

1. **Speculative padding (phase 2, open decision).** Steps that pay off at once
   cannot reproduce everything the authors' code does. That code also keeps
   padding that gains nothing directly but enables later steps (`≤` rule, up to
   three rounds). Supporting this requires a trial: copy the function
   (`transformRotationsOnCopy`), apply one padded exchange without the merge
   requirement, run `mergeWithMCR`, and keep the copy only if the T count drops
   strictly. The strict drop guarantees termination. The cost is one full run
   per candidate. This copy guards an optimization trial, not an absorption (see
   decision 6 of [pbc-mcr-merge.md](pbc-mcr-merge.md#decisions)), so it needs an
   explicit decision. The comparison with the paper
   ([pbc-mcr-benchmark.md](pbc-mcr-benchmark.md#results)) shows where the
   current pass is far from it: on the data of Table 1, `pbc-mcr-merge` leaves
   2.36 to 6.10 π/8 rotations on average for `n = 2, 3, 4`, and 7 to 25 of the
   100 programs of each `n` end above the optimum, where the authors' padded
   schedule misses it on at most one. From `n = 6` on, the pass reaches the
   optimum on every program. Padded steps that pay off at once lower only four
   of the 1 600 programs. Speculative padding would thus target the small
   programs; the decision stays open. `pbc-mcr-sweep` has the authors' padding
   as its option `padding-attempts`
   ([pbc-mcr-sweep.md](pbc-mcr-sweep.md#decisions), decision 10), whose schedule
   it fits.
2. **Default of `rewrites`.** It stays `standard,endpoint`, so the `mcr-merge`
   stage of `pbc-simple-setup` keeps its output. Switching the default to
   include `padded` is a one-line change once the comparison exists.
3. **Other angles.** Steps use only π/8 rotations. The rewrite supports `k ≥ 3`;
   steps with other exponents need the merge checks described in
   [pbc-mcr-merge.md](pbc-mcr-merge.md#limitations-and-follow-ups).

## References

- Y. Mori, H. Hakoshima, and K. Fujii, "Nontrivial multi-product commutation
  relation toward reducing T-count in sequential Pauli-based computation", PRX
  Quantum 7, 020345 (2026),
  [arXiv:2509.20052](https://arxiv.org/abs/2509.20052). Sec. III.3 (padding),
  Algorithm 1, Fig. 9, Appendix C.2; numbers refer to arXiv v3 (1 June 2026).
- Authors' implementation:
  [github.com/yforest-osaka/mcr](https://github.com/yforest-osaka/mcr), commit
  `4ab1e75`, `mcr/mcr_optimize.py` (`attempt_mcr_retry`, `full_optimization`),
  read on 15 December 2026. No license file.
