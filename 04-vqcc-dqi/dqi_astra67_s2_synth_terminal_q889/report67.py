# SPDX-License-Identifier: Apache-2.0
"""Create the concise human report from checked receipts."""
from pathlib import Path
import json
W=Path(__file__).parent
r=json.loads((W/'RESULTS.json').read_text())
a,b,m=r['control'],r['candidate'],r['model']
doc=f"""# DQI #67 at Q = 889

**The terminal patch saves an estimated {m['expected_saving_T']:.6f} mean T per shot and 172 static T after allowing for the old compiler savings. S2 is unchanged.** This is below the 800-T gate for a binary build and official qualification. No submission circuit was written, no official salt was run, and nothing was uploaded.

The projected mean on the archived #55-Clean anchor is {m['estimated_full_mean_T']:,.6f} T. At the archived zero-error repetition factor that is **{m['projected_zero_error_B']:.9f}B**, still {m['additional_T_to_target']:,.3f} T per shot above the 304.332B threshold. This projection has no new official score attached.

## Measured in native Kickmix

Both full circuits consumed the same 1,024 random error patterns and classical masks. The two runs used the same initial simulator seed. Changed measurements advance the random stream differently. Each program ran as a sequence of in-memory chunks with persistent state. The complete raw arithmetic ran before the file-based compiler passes. All 840 syndrome bits, 49 scratch wires, 49,140 classical input bits and target MBUC phases passed on both runs.

| Scope | #55 static T | #67 static T | #55 mean T | #67 mean T | Peak Q |
|---|---:|---:|---:|---:|---:|
| S2 both ways | 63,822 | 63,822 | {a['raw_S2_mean_T']:,.10f} | {b['raw_S2_mean_T']:,.10f} | 889 |
| Terminal both ways | 13,842 | 13,645 | {a['raw_terminal_mean_T']:,.10f} | {b['raw_terminal_mean_T']:,.10f} | 889 |
| Full raw circuit | 326,536 | 326,339 | {a['raw_mean_T']:,.10f} | {b['raw_mean_T']:,.10f} | 889 |

Exact full charges were {a['raw_charged_sum']:,} and {b['raw_charged_sum']:,} for 1,024 shots. Raw mean saving was {r['observed_unlowered_mean_saving_T']:.10f}. See [control](control/full-stream.json) and [candidate](final67/full-stream.json). The diagnostic simulator reserves an isolated classical bit range for del-AND. The observed explicit allocation high water is {json.loads((W/'final67/full-stream.json').read_text())['persistent_high_water']:,}. The serialized classical bit count remains unmeasured.

## Compiler reconciliation

The local terminal-return optimizer reproduced 22 retained products and three merged gates on #55. On #67 both counts are zero and both rank-merge passes find no saving. This consumes 25 of the 197 raw static T saved. Using the unchanged 42-T terminal jet, 273-T converter jet and four extraction cache reductions gives the following accounting.

| Quantity | #55 | #67 |
|---|---:|---:|
| Terminal forward after jet | 6,347 | 6,335 |
| Terminal return after local passes | 7,428 | 7,268 |
| Terminal total static | 13,775 | 13,603 |
| Terminal exact fair-mask mean | {m['terminal_control_mean_T']:,.9f} | {m['terminal_candidate_mean_T']:,.9f} |
| Full static with inherited savings | 326,192 | 326,020 |
| Raw observed mean less these fixed reductions | {a['fixed_trace_normalized_mean_T']:,.10f} | {b['fixed_trace_normalized_mean_T']:,.10f} |

The last row holds the sampled guard charges fixed and gives a saving of {r['normalized_fixed_trace_saving_T']:.7f} T. It is an arithmetic adjustment. The saving fell below the build threshold, so a newly lowered binary remains unmeasured. The anchored projection uses the analytical terminal delta to avoid charging sample variation in the untouched stages. The original 13,690-T description rounded the charged mean. The static baseline is 13,775.

## Changes and tests

- The existing 59-T quotient was already wired into #55 at seven sites. Replacing the three terminal calls leaves the other four intact. F8 and F10 share ten qubits of retained information. Two inverse coordinates retire before the final two accumulators are materialized. Each scaled group pays 24 T for its masked products.
- The terminal uses three controlled updates for the reverse escrow, shares the two destinations of each class correction, and keeps the head-18 zero flag through the return ripple. A 20-helper zero test handles the seven tight slots. It passed all 16,777,216 input words.
- F8 and F4 each passed 65,536 isolated shots covering 4,096 denominator values. The intentional mask error flipped exactly 4,095 of 4,096 phases. Both controlled escrow branches passed all 84 basis directions. See [component results](patched/receipts/terminal67.json).
- On 51,200 matched key round trips, both circuits restored 51,185 inputs with clean scratch and zero HMR phase. These include all 50,000 random cases at weights 31–35 and all 20 structured high-weight cases. All 889 wires matched at the forward boundary by SHA-256. **Both fail the same 15 extra boundary cases at weights 1 through 15.** Scratch was zero throughout. The control had {a['key_errors']['phase']} phase mismatches and the patch had {b['key_errors']['phase']}, all on those failed-value cases. No universal correctness claim is made. See [control](control/simulation.json) and [candidate](final67/simulation.json).
- The S2 return uses 24,948 point-product T and 33 × 338 closing T. Its forward extra cost is 33 × 84 T. The return premium is 8,382 static T or 8,379.9375 under independent mask bits. Every slot starts at 865, reaches 889, and returns to 865. The joint two-step formula passed 65,536 word trials. Its direct schedule needs 900 T before cleanup and at least 925 qubits for the tested temporary layout. The corresponding two native closings cost 676 T. The new basis therefore stays out of the shipped code.
- A separate 131,712-case search excluded an 11-term shared-scalar bilinear GF(8) pair for the terminal chain. Its scope is limited to that tensor model. [Derivations and integration notes](METHOD67.md) include all formulas and limits.

## Handoff

Apply [s2_terminal_patch.diff](s2_terminal_patch.diff) at the root of #55-Clean source.zip. The new arithmetic and test sources are in [terminal67.py](overlay/terminal67.py) and [test_terminal67.py](overlay/test_terminal67.py). Use [standalone_accounting.diff](standalone_accounting.diff) only for the isolated #55 plus #67 source manifest, census and regressions. Both diffs passed git apply with whitespace checking on a fresh extraction. The manifest verified 540 files. The original #55 binary digest lock remains unchanged. A combined build must reconcile aggregate counters and its own output digest. No sibling implementation was modified or tested in combination.

[Slot ledger](final67/slots.csv) · [Baseline source lines](control/lines.csv) · [New source lines](final67/lines.csv) · [Allocation events](final67/allocations.csv) · [Gate call paths](final67/paths.csv) · [Results JSON](RESULTS.json) · [Replay](replay67.sh)

All runs used CPU only, one worker per run and the pinned local sources. The WSL Python diagnostics ran with a 480,000 KiB virtual memory limit. No KMB or KMX files are included.
"""
(W/'RESULTS.md').write_text(doc.replace('syndromes bits','syndrome bits'),encoding='utf-8',newline='\n')
