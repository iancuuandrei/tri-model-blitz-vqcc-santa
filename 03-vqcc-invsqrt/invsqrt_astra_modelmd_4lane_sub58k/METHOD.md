# Local certification

All three serial salts passed on the same 36-qubit circuit. The mean official score was **63,258.481462926** across 601,622,784 shots. The worst salt scored 63,258.493579854. This misses the first target of 62,965.17 by 293.3115 points on the mean. It remains above 60,000, 58,597.44 and 58,000.

| Salt | Shots | Mean Toffolis | Official score | Peak RSS KiB |
|---|---:|---:|---:|---:|
| fourlane-generated-v1-36-20261226-A | 200,540,928 | 1521.000164839 | 63,258.493579854 | 522,776 |
| fourlane-generated-v1-36-20261226-B | 200,540,928 | 1520.999521170 | 63,258.470407766 | 522,384 |
| fourlane-generated-v1-36-20261226-C | 200,540,928 | 1520.999798764 | 63,258.480401157 | 522,852 |

The unmodified Google verifier was invoked with --max-workers 2 and affinity restricted to two CPUs. Each run used 64 shots per input. The first salt began after the independent checks and clean rebuild. These extra receipts document the best available candidate despite the missed score threshold. Raw verifier outputs, timings, commands and digests are under out/official. This is a local verification result. No Kaggle upload was made.

The full-domain vqk screen scored 63,258.668699638, improving on the supplied #26 receipt by 1,071.757319245. The independent branch proof checked 1,274 measurements and 234 assignments over 96 repair intervals with zero residual signs. The activating-sample comparison covered every legal input in four batches. A separate integer oracle found no rotation-mask, phase or restoration mismatch. Regeneration after archive extraction reproduced the KMB, text, unsimplified parent and directional ledger byte for byte.

## What limited the score

The local cyclic router already leaves low sign copies. Suppressing them changes 598,060 local words. Holding our angles fixed then produces eight violations. Re-solving all 33 angles on that hypothetical basis gives a positive integer margin of 69,363,100, worth about 0.44 Toffoli equivalents before accounting for any extra routing. Simply setting k to eight on the three k = 10 inputs fails all three with our arithmetic. The 19ac description explicitly exempts those rows from its word identity. Neither test represents a verified alternate circuit.

The full-domain checks covered all 447,326 reachable encoded quotients and 113 carry addresses. The first two MAIN rows were additionally checked on every one of 1,024 high-bit combinations. Of 1,614 static product gates, 1,439 are unconditional, 153 have probability one half and 22 have probability one quarter. This gives a mean of 1,521 independently of the stage ledger. At the observed phase charge, passing 62,965.17 requires another 8.148 expected Toffolis. A score below 58,000 requires a further 146.069 expected Toffolis from this build.

## SHA-256

| File | Digest |
|---|---|
| source.zip | `d2a721c65f7963c5f0661aa7afe73a1e7a5d5b2fd6827bf19f1f48d2dbecc97a` |
| out/invsqrt.kmb | `7512e3a00f6389b539ffc6880bc86c02e4065d3bd34dd3df1f5d3b8bf7fc3133` |
| out/invsqrt.kmx | `30795b9c11c9dedce52fcbd1d4464038d338395553f2308adf87886c59899b36` |
| Google verifier | `ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a` |
| Official Kickmix | `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e` |

# Four-lane inverse square root

## Measured result

The offline compiler emits 36 qubits, 33 arbitrary rotations on q18, q19, q24 and q26, four direct T gates and 1,521 expected Toffoli-like gates. The integer minimum margin is 64,929,728 units of a 64-bit turn at x = 2,792. The maximum error ratio is 0.99920114249 at x = 183. Rotation synthesis costs 235.18021238 Toffoli equivalents. The analytical cost is 63,258.48764564. The vqk screen measured 63,258.66869964 with no failures across 3,133,452 legal inputs. It improved #26 by 1,071.75731924 points on the same screen. The first target still requires more than 8.147 expected Toffolis at this phase cost.

## Directional ledger

Each cell gives forward / reverse expected Toffoli-like gates. The endpoint includes both halves of phase routing in its forward component. Both local circuits were regenerated from Python. The stage cuts for these circuits account for every affine and quadratic deletion at its original location. The public columns are transcriptions of the supplied mathematical and forensic descriptions. They are estimates under their respective boundaries. No competitor stream was read.

| Stage | #26 | This build | 19ac | V30 |
|---|---:|---:|---:|---:|
| NORM | 51 / 43.5 | 51 / 43.25 | 46 / 37.49 | 46 / 37.78125 |
| ROOT | 35 / 35 | 35 / 35 | 35 / 35 | 35 / 35 |
| CENTRE | 9 / 9 | 9 / 9 | 9 / 9 | 9 / 9 |
| DIV1 and residue | 150 / 183 | 150 / 182.5 | 150 / 182.5 | 150 / 182.5 |
| DIV2 and residue | 122 / 133.5 | 122 / 133 | 122 / 121 | 121 / 120 |
| HO | 60 / 83.75 | 60 / 81.75 | 57 / 86.63 | 56 / 64 |
| MAIN | 194 / 249.25 | 188 / 240.5 | 188 / 219.65 | 185 / 212.375 |
| END and scale | 173 / 18.5 | 165 / 16 | 133 / 0 | 126 / 0 |
| Both directions | 1,549.5 | 1,521 | approximately 1,433.28 | 1,388.65625 |

The comparator scores provided with the task were around 60,127 for 19ac and 58,597.44 for V30. The 19ac text reports NORM, ROOT and CENTRE jointly as 90 / 83.49. The separation above assumes the stipulated 35 / 35 and 9 / 9 for ROOT and CENTRE. Its published stage components are rounded and do not add exactly to its reported total. V30 boundaries are inferred in FORENSICS.md.

## Arithmetic and implementation

The input, seven-bit root and centring logic follow #26. The forward normalizer extracts the leading odd bit and applies zero-supported butterflies. On reversal, the switches can use P1 xor P9 and P2 xor P10, where Pj means k at least j. This allows omission of the independent P10 product. The P2 xor P10 measurement is paid in two parts. The longer P3 branch supplies P2 if active, retiring the short correction on that branch. The classically controlled cost is calculated in stream order.

The first two continued-root additions share one physical sign between opposite-polarity source digits. The sign alias releases a scratch line. The first framed DIV2 row has a known high target value before the add. Its inverse measures the returned high bit first and pays its phase with the final majority. This provides seven clean carry wires in that row. The subsequent DIV2 rows still use smaller banks. The integrated arithmetic preserves all 18 rows.

HO sums signed square pairs through diagonal 13 and the rounded cube of the four-digit midpoint. The bias is minus three in the low word. Parity is the low digit of P shifted right by seven. The signed lift keeps the three-product representation of the negative increment. Its inverse recovers the remaining carry by evaluating two quadratic forms over four shared products. The second form is selected by U bit seven. The formulas live in residue.py. Exhaustive simulation covers the reachable set. They are not promised to work on arbitrary unreachable inputs.

The prefix starts directly at U minus three d times 2^17 modulo 2^24. In the complemented frame R17 equals U17, R18 equals 1 xor v0 xor R17 xor U18, and U19 xor R19 equals v1 xor majority(v0, R17, R18). R20 follows from R19, U19 and v1. The next three digits use a majority with the previous digit and two divisor digits. The temporary old sign can be measured and paid by the first majority. Reversal needs only one product for the old sign. This replaces 9 / 6.25 by 5 / 1. A two-product expansion followed by a rank-two quadratic generates w23 from the five high divisor bits and w22. The reverse row-13 sign uses two temporaries holding a hidden product and an XOR of two products. One conditional half-cost replay pays the last sign. MAIN's prefix is 39 / 44.75, full rows are 112 / 152 and its tail is 37 / 43.75. The ordinary t = 12 through 0 reverse still costs 10.25 per row.

The four-lane router already had cyclic low copies in #26. The 19ac model explicitly excludes x = 1 through 15 from its word identity. Equating the flags alone cannot replace its special arithmetic there. This build retains exact normalization and the four-class quotient encoding for those rows. The pre- and post-projections each use a quadratic of rank 16 on 22 linear forms, equivalent to eight products. The projection axes in scale.py are search witnesses. Gaussian elimination on the computed 255 rows regenerates all polynomial coefficients. For the last three terminal columns, consecutive equality indicators differ by affine functions of the two low scale bits. Carrying these indicators forward saves two products. Returning the scale bits to saturation uses two ORs, and their phases are paid when the binary exponent is recovered. The complete END ledger is 10 for digits, 15 for class, 118 for routing, 2 for resaturation and 18 for digit recovery. The scale encoder adds 18.

## Testing and limits

The archive contains no circuits or JSON tables. The rational solver derives all angles from 34 binding input indices. Its continuous dual certificate is specific to the fixed, uncomplemented phase basis. The exhaustive integer check verifies the rounded result, phase masks, restored x and clean scratch on every legal x. The optimizer inferred ten affine reductions. Each was checked on every x. The quadratic reducer found no additional product savings on this stream. No assumed second round of discounts appears in the cost.

The independent branch checker uses qhdl BitSim to compare both outcomes of each overlapping correction, tracking sign coefficients for every internal measurement. The early part of the split P2 repair has both branches checked before its remaining coefficient is propagated. This is a proof for the emitted grammar. The separate qhdl_alloutcome test checks activating samples and two random plans in each disjoint row batch. It is an empirical comparison to the unsimplified parent. External receipts are separate from the source build.

Moving both low scale bits directly into the DIV2 dividend failed all six tested code permutations in the full-domain fixed-bias LP. The improved correction at bias minus three still has a negative 32-rotation bound of about minus 9.38 million units in that basis. Simplifying one DIV1 mux or a single DIV2 tail rule did not deliver a net saving in the evaluated families. These results do not prove global optimality. No Kaggle upload was made.
