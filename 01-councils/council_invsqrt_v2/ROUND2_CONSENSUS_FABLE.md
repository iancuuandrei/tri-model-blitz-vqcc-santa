# Round 2 — Fable chair: triage, audit of the real Cut 9 source, build decision

I read `ROUND1_ASTRA.md`, `ROUND1_NEON.md` and the zero-division study (#52). I did not read either peer's Round 2 file. This round I audited the certified Cut 9 circuit itself: its emitter source, its row ledger (`output/build.json`) and its circuit text (`output/invsqrt.kmx`), replayed on all 3,133,452 inputs. New scripts: [`r2_chassis_audit.py`](scripts_fable/r2_chassis_audit.py), [`r2_kmx_audit.py`](scripts_fable/r2_kmx_audit.py). Nothing was built, run in WSL or uploaded.

## Decision

**Build at Q = 36 on the continued-root chassis (Lane 1, 61,442.59). None of the five diamonds adds a verified Toffoli saving to it, and no Q = 35 design beats it on emitted numbers.**

| Diamond | Hoped for | What the real source shows | Booked saving |
|---|---|---|---:|
| 1. Drop CENTRE with a centred root | 18–36 | CENTRE **is** row 9 of the same recurrence. ROOT + CENTRE = 35 + 9 = 44 each way = my closed form for nine digits, on every input | **0.00** |
| 2a. Two-clean-wire rolling forward adder | on DIV1, DIV2, MAIN | Already there (`NW.fwd`). 54 of 55 rows run at the ripple minimum on two clean wires | **0.00** |
| 2b. Q = 35 with Astra's increment and Neon's `d`-assisted correction | below 56,500 | Emitted Q = 35 designs score 63,482 and 64,279. The increment (42.5) is dearer than the lift row Cut 9 already has (24.25) | none |
| 3. Measurement-based uncomputation | large | Of 1,560 Toffoli-like gates, **none** uncomputes anything. All 157 conditional gates are already outcome-guarded repairs | **0.00** |
| 4. Bipolar multiplier, carry-save, don't-cares | stacks on all | Every row is already a signed row with no mask ANDs; the top-pair test is already two CNOTs; carry-save needs 9+ wires where 2–5 are free | **0.00** |
| 5. Rotations 234.99 → 219 or 196.5 | 16–38.5 | The binary floor is real (216.9) but needs a correctly rounded word; the tower needs the whole word scaled by 3^L | at most a few |

What remains is stage work the sibling lanes are already doing. Matching every V30 stage estimate takes Lane 1 to about **58.4k** (projected). I can identify no source for the further 50 Toffoli equivalents that 56,000 needs. Even granting every ceiling I can measure, the chassis bottoms out at about **56.0k**; 54,000 is not reachable by tuning it.

## 1. Triage of M1–M12

| | Stamp | Basis | Cross-check |
|---|---|---|---|
| M1 | **RETIRE** | Astra: the unchanged division needs 28 + 12 + 4 = 44 wires; even with free recovery that is 61,324. Sparse factors leave `e` ≥ 0.0066 | Agrees with my menu search (4 ternary factors: 2⁻⁵·¹⁵) and Neon's (0.0317). Three independent counts |
| M2 | **RETIRE** | Neon: 126k–654k; odd denominators fail for every `k ≤ 14` | Neon's fused tick is `2k−2` each way, one better than my `2k−1`; my lower bound is `k−1`. The price per bit stands |
| M3 | **RETIRE** | Mine: 72k–78k. See below for the bipolar check | Neon agrees on the numerics (cubic 0.0049, two-factor reciprocal 0.059 at 7 bits) |
| M4 | **RETIRE** | Neon: 198k–248k; 63–79 rotations | I recomputed the 451.10 charge from their margin: correct. One 128-entry lookup per modulus (187) × 9 already exceeds the champion |
| M5 | **RETIRE** | Mine: floor 63.9k, buildable above 350k | Neon and Astra reproduce the 24-wire packing and the `k`-shift trap; #52 prices the same family at 137.9k honest, 55.7k floor |
| M6 | **RETIRE** deletion and dirty adders; **KEEP** Astra's carry game as the pricing tool | Astra: one bit of `v` cannot be dropped (explicit witnesses); conditionally clean increment 200 against 42.5 with two clean wires | Agrees with my count (1.06M–1.62M inputs lose `v`) |
| M7 | **RETIRE** | Astra: 1,111 products for the inverse against 716.25 for the real backward pass | Agrees with my ~900 estimate and the symmetry argument. Neon adds the sign-debt objection |
| M8 | **RETIRE** | Neon: tripled root 59.9k–64.7k; no lattice at 28 rotations in 37,964 tried | The 28-rotation result is a search, not a proof. It does not matter: see Diamond 5 |
| M9 | **KEEP as a tool, book 0** | Astra: classical XOR/AND/OR control works in Kickmix | My gate audit: nothing left to convert |
| M10 | **KEEP as a tool, book 0** | Neon: `m(n−1)` multiplier verified; phase heap loses | The chassis has no masked multiplier to halve |
| M11 | **RETIRE** | Astra: local gains only | Circuit text confirms the affine top-pair test is in place |
| M12 | **RETIRE** | Neon: 69–303 Walsh terms; direct `CS` reaches 16 inputs | Keep only the slack table: 4.62 per bit at 33 rotations |

**M3 with the bipolar multiplier.** Neon asked whether a 12 × 13 bipolar multiply-accumulate rescues M3. It does not. The cheapest M3 (form A, three divisions) has no multiplier: its rows are sign-framed already. The only M3 form with a multiplier needs `c_1(s) = 1/(2s³)` in a register first (a 512-entry lookup, about 574) and a 27-wire sum word. Priced with the bipolar product at 338 round trip: about 2,014 Toffolis at Q 68, **152k**. M3 stays retired.

One thing the source makes clear: the champion already contains M3's idea. DIV1 is literally "the root continued": it extends the non-restoring square root to 26 digits with truncated operands. An exact 11-digit root costs 65 forward; the chassis gets 26 digits for 44 + 150 by tapering.

## 2. The five diamonds against the real source

### Diamond 1 — CENTRE (verified, all inputs)

`vendor/root.py::st_centre` frames the 11 low remainder wires by the last sign and adds `[1, carry] + root bits + [1]`. That is one more row of the root recurrence, on the next input pair. I checked it against my Round 1 recurrence run to nine digits:

* the ninth digit is forced, and the nine-digit odd root equals `2q + 1 = d` on every input;
* `16·R₉ + (n mod 16)` equals the source's `delta = n − (8q+4)²` on every input;
* cost: `Σ_{j=2}^{8} j = 35` (ROOT) plus 9 (row 9) = 44 each way, exactly the emitted 35/35 and 9/9.

Net change from "switching to the centred root": **0.00**. CENTRE halves the expansion variable (max `|δ|/c²` is 0.00780 with it, 0.01556 without). Dropping it is the `m = 6` chassis, not a saving. My Round 1 hypothesis is withdrawn.

### Diamond 2a — rolling-carry forward adder (verified from the row ledger)

`build.json` lists all 55 arithmetic rows with width, clean wires and price.

| Stage | Rows | Forward | Reverse | Reverse premium |
|---|---:|---:|---:|---:|
| DIV1 | 14 | 139 | 155.5 | 16.5 |
| DIV2 | 11 | 87 | 87.5 | 0.5 |
| FIVE | 5 | 37 | 40.5 | 3.5 |
| LIFT | 1 | 10 | 14.25 | 4.25 |
| BM_HEAD | 3 | 21 | 30.75 | 9.75 |
| BM | 14 | 112 | 145.5 | 33.5 |
| BM_TAIL | 7 | 37 | 43.75 | 6.75 |
| **All rows** | **55** | **443** | **517.75** | **74.75** |

Forward: 54 of 55 rows cost `w−2` or `w−1`, the ripple minimum, with as few as two clean wires. `NW.fwd` returns the measurement debts and `NW.game_add` repays them on the way back. That is the primitive I verified in Round 1, already deployed on variable-divisor rows. Saving at C = 2 or C = 3: **0.00**. My in-place MAJ/UMA reverse (14–16 for these rows) is worse than the game the chassis plays (12.25 at two wires, 10.25 at three).

The useful number is the premium. **74.75 Toffolis is everything any carry scheduling can still save**, and only by adding clean wires on the way back: 40.75 of it sits at three clean wires, 14.5 at five, 14.0 at two. For the 14 full MAIN rows: one more reverse wire saves 11.75, seven wires save 33.5, one fewer costs 26, and one fewer forward wire costs at least 28. A wire is worth 48.76 at Lane 1. So **Q = 37 loses** (62.7k) and **CR7 at Q = 35 loses** (at least +54 against 48.76; I measured +197 for one-clean-wire MAIN rows on the 39-wire line). Q = 36 is a local optimum from both sides, which is consistent with the Lane 1 result that MAIN has zero gap to the three-wire game.

### Diamond 2b — Q = 35 against Q = 36 (projected from emitted ledgers)

* **Astra's increment** (8 forward, 34.5 back, two clean wires) does the job of the LIFT row. Cut 9's LIFT row costs 10 + 14.25 = 24.25 at three clean wires. The increment is not a saving here. Astra says the same about the six-bit case: the 249 it was hoped to replace is carry prediction and recovery, which the increment does not touch.
* **Neon's zero-collision result** proves a `d`-assisted inverse exists. It does not price one. Astra's explicit decoders cost 219, 335 and 462 products for one, two and three low bits. A wire is worth 48.76.
* **Thresholds.** Lane 1 is beaten at Q = 35 only below 1,520.5 Toffolis at equal rotation charge.

| Q = 35 design (Council #1 emitted) | Score | Its correction block | Needed to tie Lane 1 | Needed for 58,584 | Needed for 56,500 |
|---|---:|---:|---:|---:|---:|
| Direct division, 6 bits | 63,482 | 365.0 | 306.7 | 225.0 | 165.5 |
| Continued root, 6 bits | 64,279 | 323.5 | 242.5 | 160.8 | 101.2 |

If every Cut 9 improvement transferred to the six-bit continued root, its tie point would be about 261. Cut 9's own seven-bit block costs 134.75. So the six-bit correction, which is four to eight times larger, would have to come in near the seven-bit price to reach 56,500. Nothing verified does that. **Q = 36 is strictly ahead on every emitted number.**

### Diamond 3 — measurement-based uncomputation (verified, all inputs)

I wrote a text interpreter for the circuit and ran the certified `invsqrt.kmx` on all 3,133,452 inputs with random measurement outcomes. It restores `x` and clears every scratch wire, and reproduces the certified count exactly: **1,476.25** = 1,403 + 136/2 + 21/4.

| Class of Toffoli-like gate | Static | Expected |
|---|---:|---:|
| AND into a wire that is 0 on every input | 1,225 | 1,141.25 |
| Toffoli that rewrites live data | 245 | 245 |
| CSWAP | 90 | 90 |
| Toffoli that returns a wire to 0 (an uncompute) | **0** | 0 |
| Dead (target 0 before and after) | 0 | 0 |

Of the 1,225 temporary ANDs, 1,041 are released by HMR and 184 become data. All 157 conditional gates sit in the reverse half and fire only when an outcome asks for a repair (expected 73.25).

Measurement-based uncomputation replaces a paid uncompute by a measurement and a guarded repair. **This circuit has no paid uncompute left.** Exact additional saving from converting uncomputes: **0.00**. The leading-zero skip applies to phase-only repair of a measured sum; every sum here is in place, and an inverse adder must rebuild all its carries to restore the data. The degree-3 half-price erase is already what the eight NORM repairs cost (Astra). The only quantity still open is the reverse premium of Diamond 2a, and that is a wire question.

On the obstruction you asked about: a measured carry's sign can only be repaid where the same carry reappears. That is why the forward debts are free (the reverse recomputes them) and the reverse debts are not.

### Diamond 4 — bipolar multiplier, carry-save, don't-cares

* **Bipolar rows.** A bipolar row removes the mask ANDs of a controlled add. The chassis rows have none: they frame the target by the sign (`A.frame`) and add unconditionally. The row ledger confirms it (forward price = ripple minimum). Saving: 0.
* **Carry-save.** FIVE is the only place with several additions in a row (37 forward in five rows). A 3:2 tree would save a few Toffolis at most and needs a second 9-wire word where 2 to 5 wires are free. Neon's own break-even rules out phasing the pair. Saving: 0 at Q 36.
* **Don't-cares.** The circuit opens with `CX q21 q22; CX q20 q22; X q22`: the top-pair test already costs nothing. Astra's exhaustive four-bit search found one more product in the first root threshold and no demonstrated Cut 9 saving. Saving: 0 booked, at most 1.

### Diamond 5 — rotations

| Word | Rotations | Margin | Charge | Status |
|---|---:|---:|---:|---|
| Cut 9 / Lane 1 | 33 + 2 T | 72.0M | 234.99 | certified |
| Correctly rounded 2⁻³⁵ word (#52) | 32 | — | 216.91 | floor for binary words |
| Nearest 34-bit word (Astra) | 31 + 1 T | 84.7M | 219.12 | verified, ideal word |
| My accurate words (Round 1) | 32 / 33 | 256M / 402M | 218.98 / 223.03 | verified, ideal source |
| Ternary tower, five levels (Neon) | 29 | — | 196.50 | verified, ideal word |

**Binary route.** The most the chassis could gain is 234.99 − 216.91 = **18.1** (651 points). It needs the word correctly rounded; Cut 9's word uses 0.89 or more of the tolerance at its 34 tight inputs where an ideal word uses 0.22, and its fit is infeasible at 32 rotations (−14.2M, from its own method notes). Each doubling of margin is worth 4.62. The builders report that removing one product from the terminal carry costs about 5 in rotation charge, so the trade is near balance. I book 0 and estimate at most 5.

**Tower route.** The tower's fine weights are `2^j / (3^L · 2^f)`, so the whole word must be an integer multiple of `1/3^L`, not just its top digits. On a binary chassis that is `L` full-width triplings of the numerator: about 45 each for the 21-bit correction word at Neon's own tripler price, before reworking the folded head for a numerator that is no longer a power of two. Five levels: 225 or more for 38.5. Two levels: 90 or more for about 18. **Both lose.** Neon's own re-pricing of the natively tripled root says the same (61.4k, level with Lane 1). Stop chasing rotations below 29; the open question at 28 is moot.

## 3. Build specification

### Stage ledger, Q = 36 (Cut 9 from `build.json`; Lane 1 is 4.50 lower in total)

| Stage | Cut 9 forward / reverse | Total | V30 estimate | Gap | What closes it |
|---|---|---:|---:|---:|---|
| NORM | 52 / 45 | 97.0 | 83.78 | 13.2 | switch network and flag logic |
| ROOT + CENTRE | 44 / 44 | 88.0 | 88.0 | 0 | at the closed form (verified) |
| DIV1 | 150 / 182.5 | 332.5 | 332.5 | 0 | rows 139 / 155.5; low-residue bundle 11 / 27 |
| DIV2 | 122 / 122.5 | 244.5 | 241.0 | 3.5 | |
| Correction (FIVE, LIFT, RECOVER) | 59 / 75.75 | 134.75 | 120.0 | 14.75 | |
| MAIN | 188 / 240.5 | 428.5 | 397.4 | 31.1 | zero gap to the three-wire game: needs more reverse wires or different rows |
| END + FOLD_K | 145 / 12 | 157.0 | 126.0 | 31.0 | router and class recovery |
| Affine pass | | −6.0 | 0 | −6.0 | |
| **Total** | | **1,476.25** | **1,388.66** | **87.6** | |

### Path from Lane 1 (1,471.75 + 234.99, 61,442.59)

| Target | Toffolis to remove at Q 36 | Identified source | Status |
|---|---:|---|---|
| 58,584 (V30) | 79.4 | V30 parity in NORM, END, correction, DIV2, MAIN: 83.1 after Lane 1's 4.5 | **projected** from forensic stage estimates; MAIN's 31.1 needs a new row plan |
| 56,500 | 137.3 | parity (83.1) + rotations (≤ 18.1) = 101.2 | 36 short |
| 56,000 | 151.2 | same | **50 short, no source** |
| 54,000 | 206.7 | every ceiling: stage gaps outside rows 62.5 + whole reverse premium 74.75 + rotation floor 18.1 = 155.3 from Cut 9, 150.8 from Lane 1 | **56 short even at the ceiling** |

The ceiling row is generous: it assumes unlimited clean wires on every reverse row and a correctly rounded word. It gives 36 × (1,711.24 − 155.3) = **56,014**. So 56,000 is the ceiling itself, not a target.

### Verified and projected

| Item | Status |
|---|---|
| CENTRE = row 9; ROOT + CENTRE at the closed form; net 0.00 | Verified, all inputs, against the source's own reference model |
| Row ledger: forward at ripple minimum on two clean wires; reverse premium 74.75 | Verified from the emitter's receipt (`build.json`), not re-emitted by me |
| Gate classes of the certified circuit; no uncompute gates; 1,476.25 reproduced | Verified, all inputs, random outcomes; phases not simulated |
| Effect of one clean wire more or less on the MAIN rows | Computed from the measured row prices (12.25, 10.25, 9.5, 9, 8.5, 8) |
| Q = 35 thresholds | Arithmetic on Council #1 emitted ledgers |
| V30 parity at about 58.4k, ceiling 56,014 | **Projected**; the V30 column is a forensic estimate, not a circuit I have |
| Rotation floor 216.91 and tower 196.50 | Verified by #52 and Neon on ideal words; my statement about the chassis is an argument, not a fit |

### Recommendation

1. Keep Q = 36 and the continued-root arithmetic. Do not fund a Q = 35 build until a six-bit correction block is emitted below about 260.
2. Spend effort where the gap is and the method is known: END + FOLD_K (31), NORM (13), correction (15).
3. For MAIN, the question is no longer carry scheduling. It is whether inverse MAIN can run with more than three clean wires. The first extra wire is worth 11.75 on the full rows and each further one 7, up to 50 in MAIN and 16.5 in DIV1. The Cut 9 method notes record a failed search for that fourth wire by retiring a second sign bit, so whatever frees it must cost under about 17 and must be something else. I do not know how V30 reaches its MAIN figure; this lever or a different row plan are the two candidates.
4. Stop work on M1–M8, M11, M12, on tower encoders and on rotation lattices below 29.

## 4. Corrections to my Round 1

* The CENTRE saving (18–36) does not exist. I had not read the emitter.
* The rolling forward adder is not new to the chassis.
* My modular-doubling tick (`2k−1`) is one worse than Neon's (`2k−2`).
* My Round 1 ledgers used the direct-division numbers from Council #1. The champion is the continued root. The conclusions do not change, but the stage names and prices above are the right ones.

## Resources and reproduction

Native Windows Python, one thread. Peak working sets: `r2_kmx_audit` 90 MB (14 s), `r2_chassis_audit` 77 MB. Read-only inputs: `src_cr/vendor/imodel.py`, `src_cr/output/build.json`, `src_cr/output/invsqrt.kmx`. No process other than my own was touched and nothing is left running.

    cd scripts_fable
    python -B r2_chassis_audit.py     # -> r2_chassis_audit.json
    python -B r2_kmx_audit.py         # -> r2_kmx_audit.json
