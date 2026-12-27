# DQI phase lift at 889 qubits

The unmodified Google verifier measured **312.785130B** on the default draw, down from 313.777579B for Hybrid. That saves **1,054.139 executed Toffoli-like gates per shot** at the same width and zero failures. The resource ratio to the archived Google sample is 78.1350×. The supplied 304.51B and 295B targets remain unmet. No submission was made.

The three official draws averaged **312.785143B** with 0 value and 0 phase errors in 307,200 shots. The six-draw engine estimate was **313.024566B** with 1 value and 0 phase errors in 614,400 shots. The first three draws are shared. Counting them twice would overstate the evidence.

[dqi.kmb](dqi.kmb) has 58,315,157 instructions and 332,861 static Toffoli-like gates. Its SHA-256 is `cdc30ab7e47925db90437e71b0705589b3328ee0709efa940d22f1f35c693b3f`. [Source](source.zip) · [Rebuild](REBUILD.md) · [Method](METHOD.md) · [Evidence](evidence.zip) · [Verifier identity](receipts/candidate/verifier-run-0-1-2.json).

## Cost by salt

| Draw | Verification | Value | Phase | Executed T | Cost |
|---|---|---:|---:|---:|---:|
| Default | [Engine](receipts/candidate/engine-0.json) and [Google](receipts/candidate/official-0.json) | 0 | 0 | 332,227.706 | 312.785130B |
| lift-proof-A | [Engine](receipts/candidate/engine-1.json) and [Google](receipts/candidate/official-1.json) | 0 | 0 | 332,227.778 | 312.785197B |
| lift-proof-B | [Engine](receipts/candidate/engine-2.json) and [Google](receipts/candidate/official-2.json) | 0 | 0 | 332,227.677 | 312.785103B |
| lift-holdout-C | [Engine](receipts/candidate/engine-3.json) | 0 | 0 | 332,227.713 | 312.785136B |
| lift-holdout-D | [Engine](receipts/candidate/engine-4.json) | 0 | 0 | 332,227.659 | 312.785086B |
| lift-holdout-E | [Engine](receipts/candidate/engine-5.json) | 1 | 0 | 332,227.816 | 314.221745B |

## Exceptional inputs

On a [shared 102,400-shot replay](receipts/candidate/paired.json), the previous failure at shot 11,900 passed. Shot 52,373 failed instead. The total is still one. In the independent sweep shot 14,521 of lift-holdout-E failed. The raw failure rate was 1.628 per million. The pooled one-sided 95% upper limit is 7.721 per million under independent sampling. This is separate from the competition's per-draw penalty at δ = 2⁻¹²⁸. The private salt is unknown.

The original 11,900 case and paired 52,373 case acquired a repeated quadratic in the padded locator. Both failed the last quadratic conversion step. The holdout at 14,521 has all 32 true roots and a square-free locator, but its third converter step divides by a zero residue. [Locator reconstruction](receipts/locator_causes.json) identifies the affected factors. The repeat panel found failures only at shift 184 for the holdout and shift 1 for the paired case.

The first six fixtures failed on the original decoder. The last two were discovered after relabeling. The repeat panel covers all 256 cyclic shifts of each fixture and uses new simulator seeds. Its stopping rule depends on coverage. It adds no official draws. [Panel counts](receipts/orbits.json) · [Original pivot analysis](receipts/heads.json) · [New holdout](receipts/holdout_trace.json) · [New paired failure](receipts/paired_trace.json).

| Fixture | Weight | Repeats | Distinct rotations with a failure | Value errors | Phase errors |
|---|---:|---:|---:|---:|---:|
| Original 11,900 | 26 | 1,792 | 0 | 0 | 0 |
| Legacy 1 | 30 | 1,792 | 0 | 0 | 0 |
| Legacy 2 | 28 | 1,280 | 0 | 0 | 0 |
| Legacy 3 | 35 | 1,792 | 0 | 0 | 0 |
| Legacy 4 | 31 | 1,536 | 0 | 0 | 0 |
| Legacy 5 | 34 | 2,560 | 0 | 0 | 0 |
| Holdout 14,521 | 32 | 1,536 | 1 | 9 | 0 |
| Paired 52,373 | 30 | 1,536 | 1 | 2 | 0 |

## Resource accounting

The phase lift replaced 40 pairs of products and saved 560 gates before postprocessing. [Source counters](fusion/fusion_counts.json) and the [gate ledger](dqi.resources.json) record the other stages. The exact bounded scan retained 47 products, merged four and retained six more. A final adjacent measurement removed one more gate. See the [planning receipt](fusion/local/result.json) and [last edit](fusion/local/admission.json).

The [17-width sweep](widths.csv) minimizes estimated cost at **889**. The empirical mean repetition factor is 1.192172303871. The estimate uses the mean of the six products Q² T_j R_j. Extra widths are conditional schedules, without fresh simulations or a claim of global optimality. At Q = 889, starting with the default draw's T and holding zero failures, the strict targets need at least 8,790 and 18,891 fewer gates per shot, respectively.

The code preserves the original arithmetic approximation on rare singular cases. The cyclic relabeling spreads the risk for a fixed input. Uniform random rotation preserves the official sampling distribution, so this run does not establish a lower population error rate.

## Reproduction

The [independent extraction](receipts/rebuild.json) regenerated identical circuit hashes at all five checkpoints. The [archive audit](receipts/source-audit.json) includes nested source packs. The [release comparison](receipts/release_delta.json) separates post-build diagnostic edits from the tested compiler files.
