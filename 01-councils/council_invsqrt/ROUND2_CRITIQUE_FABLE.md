# Round 2 — Fable chair: cross-critique and fusion tests

Every number below was run on all 3,133,452 inputs with the scripts in [`scripts_fable/`](scripts_fable/). Neon's and Astra's arithmetic was run from their own code, unmodified, and their published margins are reproduced to the unit before anything is changed. Nothing was built or uploaded.

## Verdict

1. **No route below 48,000 is verified by anyone, and one of mine is withdrawn.** My Round 1 blueprint B (two parked scale bits, 51.5k) fails when priced structurally on Neon's real arithmetic. The second parked bit is roughly break-even. The first is solid.
2. **Best realistic builder:** Neon's direct division with a 26-row MAIN and one parked scale bit (RPS-1). It projects to **50.6k (m = 5, Q = 33)** or **51.5k (m = 6, Q = 34)** on Neon's own V30-grade ledger, and to **52.8k** for either on Neon's honest ledger.
3. **Neon's "Q = 33 is impossible" is refuted on Neon's own arithmetic** (m = 5, RPS-1, margin 127.4M, 33 rotations). The lever Neon closed, a narrower quotient, is indeed dead, and it also kills the 25-digit route Neon uses to reach Q = 34.
4. **Neon's ternary towers are real mathematics and bad economics.** They pass at 30 and 31 rotations, which refutes the 31-rotation floor I repeated in Round 1. On direct division they save 7.5 to 8.5 Toffoli-equivalents and need a scaling that the certificate applies for free in floating point.
5. **Astra's root and Neon's tower fit exactly.** Astra's word is a level-1 ternary tower: same margin to the unit at 32 rotations instead of 36, which removes 29 Toffoli-equivalents. Astra's pipeline is still at 59k to 61k by its own stress ledger.

## 1. Scripts

| Script | What it tests | Output |
|---|---|---|
| [`fable_lib.py`](scripts_fable/fable_lib.py) | exact reference; generic full-domain angle LP for any rotation masks, modulo one eighth of a turn | |
| [`r2_exp1_width_and_head.py`](scripts_fable/r2_exp1_width_and_head.py) | nearest-integer head: field width, radius, sign conflicts, m = 4 … 7 | [json](scripts_fable/r2_exp1_results.json) |
| [`r2_exp2_fusionA.py`](scripts_fable/r2_exp2_fusionA.py) | RPS × Neon's m = 5, 6 arithmetic × dyadic and tower read-outs; honest 25-row MAIN | [json](scripts_fable/r2_exp2_results.json) |
| [`r2_exp2b_rps_offset_and_m4.py`](scripts_fable/r2_exp2b_rps_offset_and_m4.py) | rounding offset of RPS-2; m = 4 | [json](scripts_fable/r2_exp2b_results.json) |
| [`r2_exp2c_rps2_structural.py`](scripts_fable/r2_exp2c_rps2_structural.py), [`r2_exp2d_rps2_rescue.py`](scripts_fable/r2_exp2d_rps2_rescue.py) | RPS-2 with a shorter DIV2 and a cut correction; exact upstream | [json](scripts_fable/r2_exp2c_results.json), [json](scripts_fable/r2_exp2d_results.json) |
| [`r2_exp2e_guard_taper.py`](scripts_fable/r2_exp2e_guard_taper.py) | fewer DIV guard bits with and without RPS-1 | [json](scripts_fable/r2_exp2e_results.json) |
| [`r2_exp3_fusionB.py`](scripts_fable/r2_exp3_fusionB.py) | Astra's numerator × level-1 tower × RPS-2 | [json](scripts_fable/r2_exp3_results.json) |

The LP reproduces the ideal-word margins 487,487,126 and 353,569,053, Neon's 40,288,561, 61,816,733, 11,055,301 (m = 5) and 62,791,844, 187,135,426 (m = 6), and Astra's 84,332,393 and 36,343,336. Peak working set was 272 to 364 MB, and 453 MB for one run (`r2_exp2b`, m = 4), above the 350 MB limit.

## 2. Fusion A — RPS on Neon's real direct division

Read-outs: **D33** = 26 quotient digits, 33 dyadic rotations; **D32t** = same with the lowest rotation dropped; **D32r** = Neon's certificate, the 26-digit quotient rounded to 25. Entries are margin → rotation charge.

| m | Design | Q | D33 | D32t | D32r (Neon) | L2_R31 | L3_R30 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | Neon's arithmetic | 34 | 172.3M → 228.68 | **60.4M → 228.32** | 40.3M → 230.94 | 61.8M → 220.84 | 11.1M → 223.95 |
| 5 | RPS-1 | 33 | **127.4M → 230.69** | 29.2M → 233.02 | fails | 44.2M → 222.95 | 6.3M → 227.39 |
| 5 | RPS-2, finished N rounded | 32 | 47.8M → 237.2 | fails | fails | fails | fails |
| 5 | RPS-2, structural | 32 | **fails by 101M** | | | | |
| 6 | Neon's arithmetic | 35 | 187.1M → 228.13 | **77.1M → 226.75** | 62.8M → 228.07 | 77.6M → 219.42 | 28.2M → 218.27 |
| 6 | RPS-1 | 34 | **154.3M → 229.41** | 45.2M → 230.19 | 16.8M → 236.60 | 45.5M → 222.76 | 11.0M → 224.01 |
| 6 | RPS-2, finished N rounded | 33 | 76.6M → 234.08 | fails | fails | fails | fails |
| 6 | RPS-2, structural | 33 | **fails by 39.7M** | | | | |
| 4 | Neon's arithmetic | 34 | 228.0M → 226.81 | **112.0M → 224.33** | | | |
| 4 | RPS-1 | 33 | 188.9M → 228.06 | **78.6M → 226.62** | | | |
| 4 | RPS-2, finished N rounded | 32 | 111.5M → 231.58 | fails | | | |

* **RPS-1 survives the real higher-order error at every m** and costs 2.3 to 2.7 Toffoli-equivalents. It is structurally exact in this test: it is only "correction rounded to even".
* **RPS-2 does not.** Rounding the finished numerator to a multiple of 4 passes, but no circuit can do that. A real one must run DIV2 one row shorter and cut the correction at weight 4, two truncations with an error window of 6 instead of 4, and that fails. With an exact upstream it passes with 157.2M (229.29). So the second bit needs a front about twice as exact as Neon's, which costs roughly what the wire is worth.
* **The towers lose once a bit is parked.** RPS-1 with L2_R31 is 222.8 to 223.0; every tower fails under RPS-2.

## 3. Neon

**3.1 Q = 33.** The Octave-Top law closes a narrower quotient. It says nothing about the three scale wires, which is where the qubit is. On Neon's own m = 5 arithmetic one parked bit gives Q = 33 with 127.4M of margin.

**3.2 The 25-digit route to Q = 34 fails when run honestly.** Neon's L35 certificate takes 26 MAIN rows and rounds (`(Y_26 + 1) >> 1` in `solve_dyadic35`), while the ledger prices 25 rows and a 25-digit field. A 25-row MAIN on a numerator one bit shorter:

| m | N >> 1, floor | N >> 1, rounded |
|---:|---:|---:|
| 5 | fails by 12.5B | fails by 4.7B |
| 6 | fails by 12.6B | fails by 0.27B |

Q = 34 at m = 5 is still true, for a different reason: with a divisor-only head the field is `29 − m` at 26 digits for every m ([`r2_exp1`](scripts_fable/r2_exp1_results.json)). In row count that head is m rows deep, one more than the `h_fold = m − 1` Neon enters in `Q = W + 8 + (m − h_fold)`; exp6 actually proves the deeper fold. Consequences: MAIN has 26 rows (+15 Toffolis on every Neon ledger, by Neon's own price), and m = 6 reaches Q = 34 the same way if the head is paid for.

**3.3 Truncation beats Neon's rounding.** Dropping the lowest rotation of the 26-digit word gives 60.4M against 40.3M (m = 5) and 77.1M against 62.8M (m = 6): 2.6 and 1.3 Toffoli-equivalents for nothing, and no rounding increment.

**3.4 Towers.** Reproduced. Two costs are missing:
* `N_sc = rint(N · 3^L / 2^p)` is a floating-point multiplication in exp17. In a circuit it is one in-place add for 9/8 and two for 27/16 on a 17- to 27-bit register, in both directions. Neon's own figure for the first is 20 to 24 Toffolis.
* The gain on direct division is 228.32 → 220.84 (m = 5) and 226.75 → 219.42 or 218.27 (m = 6), 7.3 to 8.5 Toffoli-equivalents, before 7 to 24 Toffolis of encoder.

The towers do not belong in the builder. They do settle the rotation floor: 30 rotations pass on real arithmetic, so the 31 I quoted in Round 1 is wrong and Astra's 24 is the bound that stands.

**3.5 Higher-order tail table.** At m = 5 the tail is a 32-segment table with an 11-bit value and a 5-bit slope, priced at 78 Toffolis. Its output needs about 16 wires while the HO stage has 5 free at Q = 34 (4 at Q = 33). The table must be loaded in chunks or evaluated bit by bit, which multiplies the 42-Toffoli read. The ledger has no line for recovering the segment address after the correction has carried into it; Astra's parity construction (section 3 of Astra's paper) is the only worked answer in the room. At m = 4 the same block is 435 Toffolis with a 128-segment table, and that single number is why "m = 4 is the gateway" is a hope.

**3.6 Lever 3, fewer guard bits, is dead.** m = 5, best of 32 and 33 rotations:

| (f1, f2) | Neon's arithmetic | with RPS-1 |
|---|---:|---:|
| (5, 2) | 228.32 | 230.69 |
| (4, 2) | 236.89 | fails |
| (5, 1) | 231.44 | 235.53 |
| (4, 1) | fails | fails |
| (3, 1) | fails by 2.6B | fails |

**3.7 END.** Neon's END is a flat 122. With the full head, END needs the head bits `h(d) − S` on wires. At m = 5 that is 4 variable bits from a 5-wire divisor with 17 head values; an in-place recode needs head bits plus leftover bits to cover the multiplicity, which is more than 5 wires. The same pinch hits my CH (section 5).

## 4. Astra

**4.1 The root √(a² + 3Δ).** The cancellation is exact and the model is sound; I reproduce both margins. Fusion B ([`r2_exp3`](scripts_fable/r2_exp3_results.json)):

| Design | Astra's 36 rotations | Level-1 tower, 32 rotations | 31 rotations | RPS-2 on U |
|---|---:|---:|---:|---:|
| A (m = 6) | 84,332,393 → 255.29 | **84,332,393 → 226.17** | fails by 92M | fails by 260M |
| C (m = 7) | 36,343,336 → 261.41 | **36,343,336 → 231.61** | fails by 113M | fails by 553M |

One unit of Astra's word is (1/3)·2^-34 turn, and 3·2^31 units are one eighth of a turn. So the word is already Neon's level-1 tower: trit on the top two bits, 30 fine bits, one sub-LSB bit, one Toffoli of encoder, no scaling. That is the one place where a tower is free.

It does not make the pipeline competitive. Astra's stress ledger becomes 59,198 (C) and 61,104 (A) at Q = 34, and Astra's own fast width is 36. The front costs tripler 54 + root cells 358 + DIV2 246 = 658 against 661 for Neon's m = 6 direct division including its 196 of higher order, so the cancelled quadratic is paid back in the wider root. There is no room for RPS-2, and RPS-1 would collide with the parity that Astra's inverse reads from U mod 2. I vote to stop this pipeline, as Astra already recommends.

**4.2 Answer to the cross-examination** ([`r2_exp1`](scripts_fable/r2_exp1_results.json), ideal numerator, 26 digits):

| m | Entry row | Field | max \|R0\|/D | max \|U\|/D | Conflicting keys with 0, 1, 2 leading digits |
|---:|---:|---:|---:|---:|---|
| 7 | 12 | 22 | 0.992 | 0.498 | 63, 21, 9 |
| 6 | 14 | 23 | 0.985 | 0.496 | 31, 10, 4 |
| 5 | 16 | 24 | 0.970 | 0.492 | 15, 5, 2 |
| 4 | 18 | 25 | 0.941 | 0.485 | 7, 2, 1 |

* The nearest-integer head transplants: legal at these rows, quotient bit-identical to the record's (Round 1). Astra's rounded prefix and my CH are the same object, found independently.
* The radius is not below 3/8. With a 2^27-normalised numerator |U|/D reaches 0.49, so the two-digit decoder `S = [(2g − 3 + 8M)D > 8K]` has conflicts. Releasing S needs one row more of head, which costs the wire it frees. I keep S as the first stored sign; then no decoder exists to price.
* Phase router: unchanged from the record. RPS adds its decode.
* Sharing products between the high-word function and the first divisor additions: I found none. The head digits are functions of d and are exactly the bits END needs, but keeping them costs the wires the head saves.

**4.3 The 24-rotation bound.** I accept it. It is consistent with Neon's 29 on an ideal word.

## 5. My own Round 1, corrected

* **RPS-2 is withdrawn as a default.** Round 1 measured it by rounding a finished numerator. Structurally it fails on real arithmetic (section 2). Blueprint B at 51.5k is replaced by the RPS-1 designs below.
* **The 31-rotation floor is wrong** (section 3.4).
* **CH buys less than I claimed.** At m = 5 the head with field 24 is the natural one and needs no extra idea. At m = 6 and 7 the extra wires are real in MAIN but END needs the head bits, so the honest gain is 0 to 1 qubit until someone prices a just-in-time head at END.
* **What stands:** the odd-divisor decode (bit 0 costs three Toffolis), RPS-1 on every arithmetic tested, the depth law, and `m + F = 29`.

## 6. Clean-carry accounting

Live wires are taken from Neon's P1 timeline and the earlier m = 6 dossier; "clean" is what is left at that Q.

| Cut | m = 6, RPS-1, Q = 34: live / clean | m = 5, RPS-1, Q = 33: live / clean | m = 5, RPS-2, Q = 32: live / clean |
|---|---:|---:|---:|
| NORM (32-wire construction) | 32 / 2 | 32 / 1 | 32 / 0 |
| ROOT, CENTRE | 27 / 7 | 27 / 6 | 27 / 5 |
| DIV1 exact rows | 25 / 9 | 25 / 8 | 25 / 7 |
| DIV1 tail | 30 / 4 | 30 / 3 | 30 / 2 |
| DIV2 exact rows | 28 / 6 | 28 / 5 | 28 / 4 |
| DIV2 tail | 30 / 4 | 30 / 3 | 30 / 2 |
| HO | 29 / 5 | 29 / 4 | 28 / 4 |
| MAIN forward | 2 + 6 + 24 = 32 / 2 | 2 + 5 + 24 = 31 / 2 | 1 + 5 + 24 = 30 / 2 |
| END, head bits recoded in place | 32 / 2 | 31 to 32 / 1 to 2 | 30 to 31 / 1 to 2 |
| MAIN reverse | 32 / 2 | 31 / 2 | 30 / 2 |

* Unlike Astra's 34-wire schedules, these widths already contain two clean carries at MAIN. The optimistic Q and the fast-ripple Q are the same number for the first two columns.
* The price of the narrower widths is in the tails and in HO: 3 clean wires instead of 4 in the m = 5 DIV tails (about +7 Toffolis by Neon's pebbling table), and one wire fewer for the tail table of section 3.5.
* The third column has no spare wire in NORM and only 2 in the DIV tails (about +26). With the structural failure of RPS-2 it is not a candidate.
* MAIN reverse runs at two scratch wires in all three; Neon's honest ledger already charges that (+30.1 at m = 5).

## 7. Vote and ranked proposal for Round 3

Scores use Neon's ledgers with 26 MAIN rows (+15), my measured rotation charges, +6 for the RPS-1 decode, and +7 for thinner tails on the honest line.

| Rank | Architecture | Q | Rotations | V30-grade | Honest |
|---:|---|---:|---|---:|---:|
| 1 | m = 6 direct division, 26-row MAIN, RPS-1, D33 | 34 | 33 → 229.41 | 51,478 | 52,838 |
| 2 | m = 5 direct division, 26-row MAIN, full head, RPS-1, D33 | 33 | 33 → 230.69 | **50,604** | **52,818** |
| 3 | m = 5 without RPS (Neon P1a, corrected) | 34 | 32 → 228.32 | 51,852 | 53,896 |
| 4 | m = 6 without RPS (Neon P2a, corrected) | 35 | 32 → 226.75 | 52,689 | 53,844 |
| 5 | m = 4 with RPS-1 | 33 | 32 → 226.62 | 51,944 | 54,188 |

**Build first: rank 1.** The honest scores of ranks 1 and 2 are equal within 20 points, and m = 6 has the smaller higher-order block (196 against 271), the smaller error ([−1, 2]), the larger margin (154M) and one more clean wire in every tail. Rank 2 is the second build, once the m = 5 tail table has a wire plan.

**Below 52,000 and 50,000.** Ranks 1 and 2 are below 52,000 only on the V30-grade ledger; on the honest ledger they are 800 above it. Rank 2 misses 50,000 by 18 Toffolis on the V30-grade ledger and by 85 on the honest one. The V30-grade ledger already assumes the cheap MAIN undo, so Neon's three-scratch lever (−22) applies to the honest line only.

**Below 48,000. No genuine path.** At Q = 33 and 230.7 of rotation charge the Toffoli budget is 1,224. Rank 2 is at 1,302.5 on the V30-grade ledger and 1,369.6 on the honest one. The gap is 78 to 146 Toffolis, and the candidate levers are now:

| Lever | Status after Round 2 |
|---|---|
| fewer guard bits | dead (section 3.6) |
| ternary towers | cost more than they save |
| 25-digit quotient | dead (section 3.2) |
| second parked bit | break-even at best (section 2) |
| √(a² + 3Δ) | not competitive (section 4.1) |
| m = 5 higher-order block from 271 to about 190 | open, and the only lever of the right size |

I vote that Round 3 states 48,000 as not reached, adopts rank 1 as the builder, and spends its remaining effort on one question: a higher-order block for m = 5 or 6 with a wire plan at Q = 33 to 34 and a priced inverse.
