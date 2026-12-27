# What happens when the inverse-square-root divisor grows

**The best new circuit scored 66,605.275371 at m=8 and 38 qubits.** Its 33 rotations cost 249.768239 Toffoli equivalents. All 14 newly measured builds passed every legal x with zero failures. Each vqk receipt used n_p=10, relative tolerance 2⁻²⁴, one shot per input and two threads. The best new score is 3,640.11 above the 62,965.17 certification gate. No official three-salt run was triggered and nothing was uploaded.

[Winner KMB](cr8n/invsqrt.kmb) · [KMX](cr8n/invsqrt.kmx) · [Source](source.zip) · [Rebuild](rebuild.json) · [All measured scores](results.json) · [Width ledger](widths.csv) · [Reproduction](BUILD.md)

## Best measured score by divisor in these source families

| m | Method | Build | Field | Scale | Q | Mean Toffolis | Crot | vqk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | CR | prior | 24 | 3 | 34 | 2,385.998463 | 238.9205 | 89,255.745915 |
| 6 | CR | prior | 24 | 3 | 35 | 1,887.008422 | 236.5764 | 74,334.219782 |
| 7 | CR | prior | 24 | 3 | 36 | 1,567.002122 | 236.4546 | 64,960.440633 |
| 8 | CR | [cr8n](cr8n/vqk.json) | 24 | 4 | 38 | 1,502.002166 | 249.7682 | 66,605.275371 |
| 9 | CR | [cr9](cr9/vqk.json) | 24 | 3 | 38 | 1,609.496341 | 236.9109 | 70,201.476443 |
| 10 | CR | [cr10n](cr10n/vqk.json) | 24 | 4 | 40 | 1,564.622076 | 250.4482 | 72,642.811648 |

The first three rows reproduce the earlier local vqk JSON receipts. Their source paths and hashes are preserved in results.json. The 62,965.17 gate and 58,597.44 target came from the task. Neither is a measurement of a circuit in this sweep. Direct-division builds did not win at any new divisor.

## Why the score turned upward

The m=8 continued-root square emits no cubic gates. Relative to the m=7 control it saves 66.75 expected Toffolis in the correction. ROOT and CENTRE together cost 20 more and MAIN costs 46.25 more. Those increases absorb all but half a Toffoli of the correction saving. The cheaper scale handling and extra affine rewrites bring the full count down by 65. The two additional wires and higher rotation price still increase the score by 1,644.83.

The winning high-order stage uses a 9-bit low field, a single carry, and the original high slice's parity in the output low bit. Its correction spans 0 through 511. Keeping the four scale bits removes classification and reversal. The Q37 variant moves class coding to the two lowest bits after the correction. Its net score is 67,349.65. All affected x lie in 1 through 63. For example, the Q37 continued-root encoding changes the worst margin in that small set to at least 26,376,089,393 units, leaving the global minimum of 7,276,405 untouched.

At m=8 direct division saves 56.5 Toffolis in the first divider against the natural-scale continued root. DIV2 costs 21.5 more and the high-order correction costs 104.5 more. At m=10 the continued-root correction reaches 44 Toffolis while its MAIN already costs 591.125.

| Build | NORM | ROOT | CENTRE | DIV1 | DIV2 | FOLD_K | HO | MAIN | END | Affine saved | T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prior7 | 95.5 | 70 | 18 | 338 | 257.5 | 24 | 158.75 | 443.25 | 176 | 14 | 1567 |
| cr8n | 95.5 | 88 | 20 | 330 | 261 | 0 | 92 | 489.5 | 148 | 22 | 1502.0 |
| dd8n | 95.5 | 88 | 20 | 273.5 | 282.5 | 0 | 196.5 | 489.5 | 148 | 18 | 1575.5 |
| cr9n | 95.5 | 108 | 22 | 303.5 | 260 | 0 | 74.5 | 541.75 | 148 | 23 | 1530.25 |
| dd9n | 95.5 | 108 | 22 | 275.5 | 284.5 | 0 | 110 | 547 | 148 | 16 | 1574.5 |
| cr9 | 95.5 | 108 | 22 | 308 | 290.5 | 26 | 60.5 | 547 | 177 | 25 | 1609.5 |
| cr9p | 95.5 | 108 | 22 | 308 | 265 | 26 | 91 | 541.75 | 177 | 24 | 1610.25 |
| dd9 | 95.5 | 108 | 22 | 279 | 290.5 | 28 | 110 | 547 | 177 | 17 | 1640.0 |
| cr10n | 95.5 | 130 | 22 | 279.5 | 280.5 | 0 | 44 | 591.125 | 148 | 26 | 1564.625 |
| dd10n | 95.5 | 130 | 22 | 275.5 | 280.5 | 0 | 72 | 596.25 | 148 | 24 | 1595.75 |
| cr8u | 95.5 | 88 | 20 | 335 | 267 | 26 | 94.5 | 489.5 | 177 | 23 | 1569.5 |
| dd8u | 95.5 | 88 | 20 | 277 | 289.5 | 26 | 201.5 | 489.5 | 177 | 19 | 1645.0 |
| cr10u | 95.5 | 130 | 22 | 283.5 | 285.5 | 26 | 44.5 | 591.125 | 178 | 27 | 1629.125 |
| dd10u | 95.5 | 130 | 22 | 279.5 | 285.5 | 26 | 72 | 596.25 | 177 | 25 | 1658.75 |
| cr6q35 | 95.5 | 54 | 16 | 399.25 | 253 | 27 | 433.25 | 530 | 226 | 38 | 1996.0 |
| cr6q34 | 95.5 | 54 | 16 | 423.75 | 267.75 | 27 | 4484 | 575.75 | 702 | 321 | 6324.75 |
| test23 | 95.5 | 88 | 20 | 335 | 267 | 0 | 94.5 | 687.25 | 512 | 27 | 2072.25 |

CR continues the root and DD divides the centered residual by d. Both directions and residue replays are included. Columns up to END precede the whole-circuit substitutions. T is the expected Toffoli count after those substitutions. The score formula is Q × (T + Crot + direct T gates / 4). The four-residue router uses four direct T gates, adding 1 equivalent. The m=6 reflection control uses one direct T gate, adding 0.25.

| Target | Allowed T at Q38 | Decrease from 1502 |
| --- | ---: | ---: |
| 62,965.17 | 1,406.210 | 95.790 |
| 58,597.44 | 1,291.270 | 210.730 |
| 57,500.00 | 1,262.390 | 239.610 |
| 54,500.00 | 1,183.442 | 318.558 |

## Normalization and approximation

Normalize with n=x·4ᵏ in [2²⁰,2²²), q=floor(sqrt(n)/2^(10−m)), d=2q+1, a=2^(9−m)d, δ=n−a², ε=δ/a². At m=10 the residual is represented as 4n−d². The center forms n−q(q+1)−1 and appends two ones. The interval bound 1/(2^(m+1)+1) applies to the root offset. CR uses u=(a−sqrt(n))/a, DD uses u=−ε/2. Their quadratic, cubic and quartic coefficients are respectively (1,1,1) and (3/2,5/2,35/8). The last three columns are term magnitudes in tolerance units. [Exact rational extrema, raw powers and witnesses](analysis/residuals.json) cover every input.

| m | Method | Max abs(ε) | Max abs(u) | u² term | u³ term | u⁴ term |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | CR | 1369/350892 | 1/513 | 63.7507305 | 0.12427043 | 0.000242242553 |
| 8 | DD | 1369/350892 | 1369/701784 | 95.7659511 | 0.31135788 | 0.00106291343 |
| 9 | CR | 2/1025 | 1/1025 | 15.9687957 | 0.0155793129 | 1.51993297e-05 |
| 9 | DD | 2/1025 | 1/1025 | 23.9531936 | 0.0389482822 | 6.64970672e-05 |
| 10 | CR | 4097/4198401 | 1/2049 | 3.99609661 | 0.00195026677 | 9.51813943e-07 |
| 10 | DD | 4097/4198401 | 4097/8396802 | 5.99121987 | 0.00487209849 | 4.16012288e-06 |

Omitting a cubic gate consumes a nonzero fraction of tolerance. The end-to-end phase test determines whether this is acceptable. The tested four-bit magnitude squares at m=9 and the zero- and two-level corrections at m=10 all gave negative rational LP upper bounds, even allowing a free intercept. [Low-resolution screens](analysis/small_ho.json) give the cuts, sample values and witnesses. Other quantizers can behave differently.

### Why the direct shortcut still needs divisor information

A numerator computed only from δ/d followed by division by d cannot approximate the entire domain. For m=9, x=1,051,650 and x=3,131,130 are in the same scale class. They have d=1025 and d=1769 respectively and both give δ/d=1. The required normalized numerators are sqrt(1025/1026) and sqrt(1769/1770). Their gap is about 3,438 tolerance units. Any square of the shared scalar is still identical. The direct path needs u=−δ/(2a²), which has another divisor factor. physics.py checks the disjoint relative-error intervals by exact squaring at all m. This excludes the specified divisor-blind shortcut only. Fusing the dependence on d into another stage would be a different construction.

## Width and rotation tests

All 24 combinations of two methods, three values of m and four field widths gave **zero conflicts** on the full divisor plus current top-bit key for consecutive sign differences and exit. Some absolute-sign keys conflict. The individual counts are in each audit. With three scale bits and two clean MAIN carries the measured compiler peak is m+W+5. The following entries are qubits and expected Toffolis before affine rewriting. The LP basis stays fixed across field widths for each row.

| Build | W21 · Q/T | W22 · Q/T | W23 · Q/T | W24 · Q/T |
| --- | ---: | ---: | ---: | ---: |
| cr8u | 34 / 18904 | 35 / 4993.75 | 36 / 2174.75 | 37 / 1592.5 |
| dd8u | 34 / 31342 | 35 / 10590.75 | 36 / 2248.75 | 37 / 1664 |
| cr9 | 35 / 16585 | 36 / 5017.5 | 37 / 2207.75 | 38 / 1634.5 |
| dd9 | 35 / 16616.75 | 36 / 5044 | 37 / 2232.75 | 38 / 1657 |
| cr10u | 36 / 16583.625 | 37 / 5033 | 38 / 2232.5 | 39 / 1656.125 |
| dd10u | 36 / 16616.75 | 37 / 5062.25 | 38 / 2259.25 | 39 / 1683.75 |

The 21–23-bit ledger uses generated Boolean polynomials and a controlled-increment fallback where a carry schedule cannot fit. All 18 narrower schedules were emitted and checked against the recurrence on 384 inputs each. Their costs apply to these specific implementations. Better Boolean synthesis could reduce them. The separate [all-input comparison at W23](test23/vqk.json) reached 85,951.89 for the natural-scale m=8 circuit. The m=6 W23 Q34 fallback is especially costly because only two scratch wires remain in its correction. It uses 4,300 Toffolis in HO_LOW alone. The extra wire at Q35 restores the compact schedule. These results explain why a conflict-free table by itself gives no score guarantee.

| Basis | 33 margin | 33 upper floor | 33 Crot | 32 upper floor |
| --- | ---: | ---: | ---: | ---: |
| [cr8n](analysis/cr8n_audit.json) | 7276405 | 7276406 | 249.768239 | -84829248 |
| [dd8n](analysis/dd8n_audit.json) | 7686109 | 7686110 | 249.403131 | -36081306 |
| [cr9n](analysis/cr9n_audit.json) | 7298812 | 7298814 | 249.747745 | -66003249 |
| [dd9n](analysis/dd9n_audit.json) | 8812942 | 8812943 | 248.491280 | -64447322 |
| [cr10n](analysis/cr10n_audit.json) | 6570689 | 6570690 | 250.448216 | -34110925 |
| [dd10n](analysis/dd10n_audit.json) | 26843611 | 26843612 | 241.067480 | -42566599 |
| [cr8u](analysis/cr8u_audit.json) | 7276405 | 7276406 | 249.768239 | -84829248 |
| [dd8u](analysis/dd8u_audit.json) | 7686109 | 7686110 | 249.403131 | -36081306 |
| [cr9](analysis/cr9_audit.json) | 50081025 | 50081026 | 236.910934 | -59029507 |
| [dd9](analysis/dd9_audit.json) | 46148200 | 46148202 | 237.456047 | -38546236 |
| [cr10u](analysis/cr10u_audit.json) | 6570689 | 6570690 | 250.448216 | -34110925 |
| [dd10u](analysis/dd10u_audit.json) | 26843611 | 26843612 | 241.067480 | -42566599 |

All margins use integer units of 2⁻⁶⁴ turn. The active-row rational witnesses bound the tested linear charts. The 33-signal prices use actual feasible rounded angles. The rounded 33-signal solutions are within two units of their integer upper bounds. In the 32-signal test the lowest rotation was removed and a free intercept was allowed. Each negative upper bound excludes this deletion in the tested chart. No 32-signal price is assigned.

## All fresh receipts

| m | Method | Build | Field | Scale | Q | Mean Toffolis | Crot | vqk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | CR | [cr8n](cr8n/vqk.json) | 24 | 4 | 38 | 1,502.002166 | 249.7682 | 66,605.275371 |
| 8 | CR | [cr8u](cr8u/vqk.json) | 24 | 3 | 37 | 1,569.492542 | 249.7682 | 67,349.648894 |
| 8 | DD | [dd8n](dd8n/vqk.json) | 24 | 4 | 38 | 1,575.501568 | 249.4031 | 69,384.378573 |
| 8 | DD | [dd8u](dd8u/vqk.json) | 24 | 3 | 37 | 1,645.002789 | 249.4031 | 70,130.019051 |
| 9 | CR | [cr9](cr9/vqk.json) | 24 | 3 | 38 | 1,609.496341 | 236.9109 | 70,201.476443 |
| 9 | CR | [cr9p](cr9p/vqk.json) | 24 | 3 | 38 | 1,610.255359 | 245.9459 | 70,573.647280 |
| 9 | DD | [dd9](dd9/vqk.json) | 24 | 3 | 38 | 1,640.005734 | 237.4560 | 71,381.547657 |
| 10 | CR | [cr10n](cr10n/vqk.json) | 24 | 4 | 40 | 1,564.622076 | 250.4482 | 72,642.811648 |
| 10 | CR | [cr10u](cr10u/vqk.json) | 24 | 3 | 39 | 1,629.120077 | 250.4482 | 73,342.163392 |
| 10 | DD | [dd10n](dd10n/vqk.json) | 24 | 4 | 40 | 1,595.749137 | 241.0675 | 73,512.664706 |
| 10 | DD | [dd10u](dd10u/vqk.json) | 24 | 3 | 39 | 1,658.751727 | 241.0675 | 74,131.949078 |
| 6 | CR | [cr6q35](cr6q35/vqk.json) | 23 | 3 | 35 | 1,996.014226 | 236.5764 | 78,149.422939 |
| 8 | CR | [test23](test23/vqk.json) | 23 | 4 | 37 | 2,072.255729 | 249.7682 | 85,951.886780 |
| 6 | CR | [cr6q34](cr6q34/vqk.json) | 23 | 3 | 34 | 6,324.745488 | 236.5764 | 223,093.445187 |

## Additional m=9 checks

The two additional natural-scale m=9 circuits use 39 qubits. Independent native QHDL simulation with seeded measurement outcomes verified every x for [continued root](cr9n/native_check.json) and [direct division](dd9n/native_check.json). Both restored the input and cleared scratch. Their expected scores from the emitted schedules are 69,458.91 and 71,135.66. The table above includes only builds with successful vqk receipts. The shared WSL service returned E_UNEXPECTED on the extra runs. These native checks are not vqk receipts.

## Verification and provenance

* [All-input receipt](cr8n/vqk.json) reports worst error 0.999902512929 of tolerance at x=217. The minimum absolute margin is 7,276,405 units at x=51,996. The qubit register and binary were checked by Kickmix.
* [Affine proof](cr8n/affine_proof.json) verified 22 substitutions, including 3 measurement erasures, on all 3,133,452 original rows.
* [Independent measurement proof](cr8n/measurement_proof.json) checked 1270 measurements in the generated grammar, including 84 conditional intervals and 232 controller assignments. No residual sign coefficient remained. The fixed, unconditional sign is included in the integer phase.
* [QHDL alloutcome](cr8n/alloutcome.json) checked all x in disjoint batches. All 3 activation targets were covered without a phase or data difference. This check samples outcomes. The sign-coefficient proof is separate.
* [Rebuild receipt](rebuild.json) binds a fresh source extraction to byte-identical KMX, KMB and build metadata. The archive excludes binary inputs and external per-input data. [Formula checks](analysis/formula_check.json) verify the inherited Boolean programs and the derived direct carry law.
* The one-shot validator and mathematical checks are local evidence. No official Google score or leaderboard claim is made.

Winner KMB SHA-256 `3ff1d3935a83e1151f7447976e12760798672183210ca8af582e38644c33d403`.
