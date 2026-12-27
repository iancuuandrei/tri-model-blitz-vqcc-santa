# Zero-division reinvention of `invsqrt` (n_p = 10): audit and verdict

Claude Fable 5.2, research sub-agent. All numbers below come from the scripts in this folder, run on all 3,133,452 legal inputs in exact integer arithmetic, CPU only. Machine-readable copy: [RESULTS.json](RESULTS.json).

## 0. Verdict

**No zero-division paradigm comes near 52,000. The best one costs more than twice the current record.** I found no route to 45,000 or 40,000, and Section 7 says what such a route would have to look like.

| Paradigm | Passes all inputs | Q | Toffolis (round trip) | Rotation charge | Score | Evidence |
|---|---|---:|---:|---:|---:|---|
| Current record (triple division, m = 7) | yes (official) | 36 | 1,476.25 | 234.99 | **61,604.70** | supplied |
| 1 · piecewise quadratic, 256 segments, coefficients loaded by QROM | yes | 162 | 1,285.78 | 220.57 | 244,029 | gates emitted and run |
| 1 · same, products accumulated in place | yes | 122 | 1,885.78 | 220.57 | 256,975 | gates emitted and run |
| 1 · same, best packing I can defend | yes | 94 | 1,239.8 | 227.07 | 137,884 | row model calibrated on the emitted gates |
| 1 · coefficient bits streamed, never stored | yes | 126 | 1,797.8 | 227.07 | 255,132 | primitive emitted, rest priced |
| 2 · one Householder step of order 2, 256-entry seed | yes | 124 | 1,850 | ~223 | 257,077 | exact accuracy, priced |
| 2 · one plain Newton step | needs 4,096 segments | 112 | 5,078 | ~223 | 593,833 | exact accuracy, priced |
| 3 · 25-bit integer square root + one reciprocal | yes | 137 | 2,363.78 | 223.88 | 354,509 | gates emitted and run |
| 3 · root shorter than 25 bits + one reciprocal | **fails** | – | – | – | – | exact accuracy |
| 4 · octave-adaptive precision, separate phase kicks | no saving exists | – | – | – | – | exact accuracy |

Two floors show how far the polynomial family is from the target, even when I grant it things no circuit can have:

| Assumption set for the best polynomial configuration | Q | Score |
|---|---:|---:|
| Honest: products undone, coefficient registers and a 3-wire carry bank held | 94 | 137,884 |
| Products never undone (as if every carry were kept at no cost) | 94 | 102,728 |
| Products never undone **and** zero wires for coefficients and carries | 53 | 55,736 |

The last row is the floor of the family under this accounting. It is still above 52,000.

**Why division wins.** Both approaches do about the same amount of nonlinear work on the way in: the certified wave-11 chassis spends about 690 forward Toffolis (its ledger shows 765 with the whole exponent stage booked forward), the best polynomial about 740 (254 table, 321 products, 53 merges, about 110 for normalisation and the exponent shift). The difference is where the result lives. Division by a 7-bit quantum divisor overwrites its dividend one bit per row, so the whole record circuit needs 34 live wires. A table-driven product cannot overwrite its operand: the input (26 wires), the accumulator (31) and the slope (24) must coexist, and the product has to be undone at full price. Throwing away the divisions does not remove work. It removes the only cheap in-place primitive.

**What the brief's estimate missed** (details in Section 2.5):

1. The claimed Q = 32–36 is impossible. The input must survive, so Q ≥ 26 + 26 + 1 = 53 before any coefficient or carry.
2. The linear product needs the slope in a register (22–24 wires) or 16 Toffolis per streamed bit per use.
3. The quadratic term needs the top 10 or 11 bits of δ and an 11-bit coefficient. The "8 × 8, under 80 Toffolis" figure fails tolerance.
4. An arithmetic result cannot be measured away for free. Undoing the products costs as much as building them. Only table lookups unload cheaply (28 Toffolis for 256 entries, confirmed).
5. A separate phase kick costs about 7 Toffoli equivalents per bit. An adder that merges the same bit costs 2.

## 1. Rules actually in force

Read from `sim.h` and `verify_submission_invsqrt.py` (both untouched):

- `CCX`, `CCZ`, `CSWAP` cost 1 each. A classically conditioned gate is charged only when its condition bit is 1.
- `HMR` outcomes come from the seeded RNG and never depend on x. There is no Hadamard and no Z-basis measurement, so scratch wires stay in basis states and nothing in the cost can depend on the input.
- An AND is uncomputed for free only while both of its inputs are still on wires. An adder's sum is not such an object: recovering the operand needs the carries again.
- `Z_POW` is counted per executed gate (`z_pow_level_counters[...]` at line 385), so two kicks with the same angle are two rotations. Level ≤ 3 angles (Z, S, T) are free or 0.25.
- One arbitrary rotation costs 6.87–7.33 Toffoli equivalents at the margins seen here ([exp6](exp6_phase_economics.py)). The brief's "~7 T-eq" is really ~7 Toffoli-eq, about 28 T.
- The best possible phase word needs 31 rotations (2⁻³⁴ grid, charge 218.87) or 32 (2⁻³⁵ grid, charge 216.91, the minimum). A 2⁻³³ grid fails at 1.73× tolerance. This reproduces the earlier council figure independently.

## 2. Paradigm 1 · piecewise polynomial, no division

Layout used throughout: x = 2^L (1 + f/2²¹), s = L mod 2, e = L div 2, so 1/√x = 2⁻ᵉ g with g = (2ˢ(1 + f'))^(−1/2) in (½, 1]. The segment index j is s followed by the top p − 1 bits of f. δ is the remaining D = 22 − p bits.

### 2.1 Smallest widths that pass every input

[exp1_poly_accuracy.py](exp1_poly_accuracy.py) fits near-minimax coefficients per segment, evaluates the integer circuit arithmetic for all x (row-truncated products, floor on the final word) and shrinks each width until the phase leaves less than 10% of tol(x_max) for synthesis.

| Degree | p | Segments | δ bits | Slope bits | Quadratic coeff / δ bits used | Cubic coeff / δ bits used | Margin (2⁻⁶⁴ turn) | Worst error / tol | Rotation charge (32 rot) |
|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| 1 | 11 | 2,048 | 11 | – | – | – | fails | 1.29 | – |
| 1 | 12 | 4,096 | 10 | 14 | – | – | 128,821,419 | 0.849 | 223.68 |
| 2 | 7 | 128 | 15 | – | – | – | fails the margin rule | 1.09 (0.94 with 33 rot) | – |
| **2** | **8** | **256** | **14** | **18** | **11 / 10** | – | 76,160,402 | 0.899 | 227.07 |
| 2 | 9 | 512 | 13 | 17 | 7 / 8 | – | 65,222,673 | 0.928 | 228.08 |
| 2 | 10 | 1,024 | 12 | 18 | 5 / 7 | – | 115,279,422 | 0.896 | 224.39 |
| 3 | 5 | 32 | 17 | – | – | – | fails | 2.88 | – |
| 3 | 6 | 64 | 16 | 22 | 14 / 13 | 10 / 9 | 103,837,220 | 0.859 | 225.07 |
| 3 | 7 | 128 | 15 | 20 | 12 / 12 | 4 / 5 | 90,400,096 | 0.871 | 225.97 |

The brief's accuracy claims are right in outline: degree 2 first passes at 256 segments and degree 3 at 64. Its width guesses are too small. At p = 8 the slope needs 18 bits (22 once it is itself a sum, see below), the quadratic coefficient 11, and the square needs the top 10 bits of δ.

### 2.2 The circuit, emitted and run on every input

[exp2_emit_poly.py](exp2_emit_poly.py) emits real gates on a bit-sliced tape ([rsim.py](rsim.py)): each wire is a packed vector over all 3,133,452 inputs, every gate executes on all of them, AND uncomputation is allowed only when the target equals the AND of two live wires (asserted), and wires come from a lowest-free-index allocator so the peak is the true `num_qubits`.

Design (p = 8, Horner form g ≈ β₀ − τ(β₁ − β₂τ)):

1. One unary-iteration QROM writes the constant into the accumulator (31 wires), the slope into R1 (24 wires, 3 guard bits) and the quadratic coefficient into R2 (11 wires): 254 Toffolis.
2. Inner product R1 −= β₂ · (top 11 bits of δ), as signed ± rows. A row is one adder with a free conditional complement, so it costs its addend width plus one and no gating ANDs.
3. Outer product: 14 rows of ± R1 controlled by δ's bits, tapered, then merged into the accumulator.
4. Phase (exponent shift credited at the V30-grade 126), then steps 3 and 2 in reverse.
5. The three registers are measured out. The leftover sign is a one-bit table of j, repaid by CZs between two 4-bit one-hot decoders: 28 Toffolis, emitted.

The constant table is calibrated from the circuit's own output (mid-range of the residual per segment), so the check below is of the emitted gates, not of a model.

| Emitted variant | Forward | Reverse | NORM + END credit | Total | Peak wires | Live at phase | Margin | Rotation charge | Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wide (short product windows kept) | 651 | 425 | 209.78 | 1,285.78 | 162 | 132 | +208,291,609 | 220.57 | 244,029 |
| Narrow (products straight into R1 and accumulator) | 951 | 725 | 209.78 | 1,885.78 | 122 | 92 | +208,291,609 | 220.57 | 256,975 |

Stage ledger of the wide variant: QROM 254, inner product 127, outer product 270, their undos 270 and 127, unload 28. Wire timeline: 26 at entry, 99 during the load, 131 in the inner product, 162 in the outer product (30 of those are one adder's carries), 58 during the unload.

These two circuits use full carry banks. With a 3-wire bank the narrow schedule cannot go below 92 + 3 = 95 wires and its Toffoli count can only rise, so it scores at least 95 × (1,885.78 + 220.57) = **200,103**. The wide schedule likewise gives at least 135 × 1,506.35 = 203,357.

### 2.3 The whole frontier

[exp3_poly_pareto.py](exp3_poly_pareto.py) prices every passing configuration with the same row rule (it reproduces the emitted 217-Toffoli outer rows, the 254 QROM and the 28 unload exactly). "Honest" assumes tapered rows, in-place accumulation, registers for the coefficients and a 3-wire carry bank, which is kinder than either emitted schedule.

| Degree, p | QROM | Products (one way) | Honest T | Honest Q | **Honest score** | No-undo score at honest Q | No-undo score at Q = 53 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1, 12 | 4,094 | 135 | 4,757.8 | 79 | 393,535 | 380,500 | 255,272 |
| 2, 8 | 254 | 321 | 1,239.8 | 94 | **137,884** | 102,728 | 57,921 |
| 2, 9 | 510 | 252 | 1,371.8 | 89 | 142,387 | 115,331 | 68,680 |
| 2, 10 | 1,022 | 207 | 1,809.8 | 87 | 177,775 | 155,242 | 94,573 |
| 3, 6 | 62 | 498 | 1,423.8 | 109 | 180,493 | 118,363 | 57,553 |
| 3, 7 | 126 | 396 | 1,285.8 | 101 | 153,179 | 106,214 | **55,736** |

Table size and product size trade against each other and the sum is flat: about 575–600 forward Toffolis whichever degree is chosen. No point on this frontier is within a factor of two of the record.

### 2.4 "Never store c₁(j)": streaming the coefficient bits

[exp8_streamed.py](exp8_streamed.py) emits the proposed primitive: keep one-hot decoders of the two halves of j, form one coefficient bit as ⊕ₕ hot_hi[h] ∧ parity(hot_lo), use it as a row control, measure it away (free: CZ between the decoders). It works on every address and every bit. Its price:

| Address split | Decoder wires held | Toffolis per coefficient bit | Bit uses (c₀ once, c₁ and c₂ twice) | Table Toffolis | Total T | Q | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 \| 6 | 68 | 4 | 95 | 508 | 1,473.8 | 154 | 261,931 |
| 3 \| 5 | 40 | 8 | 95 | 832 | 1,797.8 | 126 | 255,132 |
| 4 \| 4 | 32 | 16 | 95 | 1,576 | 2,541.8 | 118 | 326,725 |

The decoders cost as many wires as the registers they replace (32–68 against 35), and each streamed bit costs 4–16 Toffolis every time it is used against 254 once for everything. Streaming is dominated at every split. An arbitrary 8-input Boolean function is not a 20-Toffoli object once there are 53 of them and no wires to cache on.

### 2.5 Where the 1,050-Toffoli, Q = 32 estimate breaks

| Brief's assumption | What the exact check gives |
|---|---|
| Q = 32–36 because only a ~25-bit phase register is needed | The input cannot be overwritten by a polynomial of itself, so input 26 + word 26 + carry 1 = 53 is a hard floor, and the slope register and guard bits make it 94 |
| δ² from the top 8 bits of δ, c₁ in 17 bits, c₂ in 9 bits | Fails outright. With 8 bits for the square the worst error is 1.146× tolerance (1.002× with a 26-bit mantissa) even at generous coefficient widths. With 17- and 9-bit coefficients it is 1.20–1.40× (1.004× at best). The smallest passing set is 18 / 11 / 10 |
| c₁ never has to be loaded | Then each of its 21 bits costs 4–16 Toffolis per use and the decoders hold 32–68 wires (Section 2.4) |
| c₁ · δ in about 450, δ² term under 120 | 217 for the outer rows plus 53 for merges one way, 127 for the quadratic part one way, and **all of it again on the way back**: 794 round trip |
| QROM unload ~16 | 28 with two 4-bit decoders (22 with the optimal decoder); this part of the brief is right |
| c₀(j) · 2ᵏ kicked directly from a small phase table | That is 32 more rotations (~225 Toffoli-eq) and each needs its own Boolean function of 12 address bits on a wire. Adding c₀ costs 30 Toffolis |
| In-place overwrite of δ as its bits are consumed | An exact in-place product keeps every low product bit, so it occupies exactly the wires an out-of-place truncated product would (14 + window). Truncation is legal for a quotient, never for a product |

## 3. Paradigm 2 · one Newton or Householder step

[exp4_newton.py](exp4_newton.py). The cheapest algebraic form uses two tables and avoids the squaring: r(j) ≈ 1/n_mid and y₀(j) = n_mid^(−1/2), then h = 1 − n·r(j) = −r(j)(n − n_mid) is one product and y = y₀(j)(1 + h/2 + 3h²/8 + …) is a second. The accuracy test rounds the ideal real value of that formula to the mantissa and checks every input, so a failure is a failure of the mathematics.

| Step | Smallest passing p | Fails for | QROM | Products (one way) | Honest T | Honest Q | Honest score | No-undo, Q = 53 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Newton (order 1) | 12 | p ≤ 11 | 4,094 | 325 | 5,078 | 112 | 593,833 | 257,213 |
| Householder order 2 | 8 | p ≤ 7 | 254 | 679 | 1,850 | 124 | 257,077 | 72,408 |
| Householder order 3 | 6 | p = 5 | 62 | 932 | 2,148 | 130 | 308,190 | 75,615 |

Costs here are priced with the row rule, not emitted. No emission is needed for the verdict: the first product is the polynomial's outer product, the second is a new product of the same size, and the table has the same address width. Every Newton variant is the polynomial of Section 2 plus one extra multiplication. The exact one-step bit-serial Pareto the brief asked for is therefore the table above; nothing on it is within a factor of four of the record.

## 4. Paradigm 3 · integer square root, then a single reciprocal

The identity is 1/√x = 2⁻ᵉ · 2ᴾ/(2s + 1) with s = ⌊√(n · 4^(P−11))⌋ the P-bit root of the normalised 22-bit n (2s + 1 is the midpoint of the root cell).

**Accuracy ([exp5_isqrt_recip.py](exp5_isqrt_recip.py), exact).** The error halves with each root bit and first enters tolerance at P = 25:

| Root bits P | 11 (the exact root of n) | 16 | 20 | 23 | 24 | **25** | 26 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Worst error / tol | 8,188 | 256 | 16.2 | 2.23 | 1.24 | **0.746** | 0.621 |

So "isqrt(x) is only ~250 Toffolis" is true (88 one way for the 11-bit root) and useless on its own: it gives 11 bits. Reaching 25 bits needs a 25-bit root, whose rows grow to 27 bits, and a divisor that is 26 bits wide.

**Gates ([exp7_emit_isqrt.py](exp7_emit_isqrt.py), emitted and run on all inputs).** In-place non-restoring root (the freed sign copy of each row becomes the next root bit), then non-restoring division by 2s + 1 with the quotient kept as its sign digits (the word is affine in them, so no conversion is needed). The root equals `math.isqrt` and the quotient equals the integer formula on every input.

| P = 25 | Value |
|---|---:|
| Root, one way | 375 |
| Division, one way (26 rows × 27) | 702 |
| Core round trip | 2,154 |
| With NORM and END credits | 2,363.78 |
| Peak wires / live at phase | 137 / 110 |
| Margin, rotation charge (32 rotations) | +124,902,373, 223.88 |
| **Score** | **354,509** |

The closed forms Σ(i + 2) and (Br + 1)(P + 2) match the emitted counts exactly, so the table for other P in [RESULTS.json](RESULTS.json) is exact for this construction. A 3-wire carry bank brings Q to 112 and raises T; the score stays near 356,000.

**Why the record does ROOT(7) + DIV1 + DIV2 + MAIN instead.** A division row costs its divisor width plus one. With the full root as divisor every one of the 26 rows costs 27 Toffolis. With a 7-bit partial root every row costs 8, at the price of two extra short divisions to reduce the argument. 3 × 21 × 8 is far less than 26 × 27 + 375.

## 5. Paradigm 4 · octave-adaptive precision and split phase kicks

[exp6_phase_economics.py](exp6_phase_economics.py), exact:

- **Every octave needs 24 mantissa bits.** Rounding the true mantissa to 23 bits fails in each of the 11 octaves. The tolerance is relative, so low octaves need the same mantissa and only a coarser absolute grid, which is exactly what the exponent shifter already provides. Without a shifter, one angle set per octave is 258 rotations (~1,800 Toffoli-eq).
- **Nothing in the Toffoli count can adapt to the octave**, because no classical bit depends on x (Section 1).
- **Free coarse bits:** only weights ½, ¼ and ⅛ turn. Every count above already excludes them (32 = 35 − 3).
- **Phase additivity:** kicking a w-bit term separately costs w rotations at 6.87–7.33 each. Merging it with an adder costs 2 per bit round trip. Splitting only pays when a merge costs more than about 3.4 Toffolis per bit and direction. It never removes a multiplier, because a product is bilinear and its partial products would each need their own rotation.

## 6. Paradigm 5 · other bridges, and the law underneath

Checked and closed (my own counts unless attributed):

| Bridge | Obstruction |
|---|---|
| CORDIC, BKM, multiplicative normalisation n·∏(1 + dᵢ2⁻ⁱ)² → 1 | Each of ~26 iterations is two or three 26-bit shift-adds: at least 1,350 Toffolis one way |
| Table-driven short multiplications (y₀(j) a 7-bit table value, h = 1 − n·y₀², then × y₀) | In place, and each row costs 8, but exact products keep their low bits: h is 30 bits wide where the division chassis holds 20. Three passes, 10 more wires |
| Single division by the top bits d of n (no root) | Leaves the factor d^(−1/2). Writing it as K(d)/e(d) with short K and e gives 14 good bits; the residual folds back into the argument and the pass count returns to three |
| Padé / Halley single long division | Divisor is 24+ bits, so each row costs 25; closed earlier by the alien dossier at 133,366 |
| Bipartite / multipartite tables (no multiplier at all) | 24-bit accuracy needs at least 2¹⁴ entries; one table of 2¹⁸ in the two-table form |
| Exact phase polynomials over parities | Walsh spectrum of the mantissa is dense (alien dossier: 800 terms for a 10-bit mantissa) |
| Midpoint reflection, one root and one division | Best prior build 72,975 at Q = 47; best prior estimate 62,251 at Q = 42 (not re-verified here) |

**The law.** Linear operations are free and the phase read-out is real-linear in whatever bits are on wires, so the only thing paid for is nonlinear bit operations, and the only cheap in-place ones are multiplication and division by a short quantum operand: about m + 1 Toffolis per result bit for an m-bit operand. Of the two, only division may truncate (a floor quotient of a padded dividend is injective and the remainder is m bits and clearable). A slope that must be right to 25 − m bits needs ⌈(25 − m)/m⌉ short passes, which is 3 at m = 7, plus the series correction. With m = 7, v the partial root and d = v², those three passes are exactly δ/v, /v, and N/v, with no table at all. The triple division is not a habit of the Kaggle field. It is the fixed point of this cost model.

Forward work is the same in every family I measured (about 575–600 for the polynomial core, about 540 for the division rows plus the series correction). The families differ in width and in whether the undo is forced.

## 7. What 52,000, 45,000 and 40,000 would take

Allowed Toffolis at a rotation charge of 225, and what is left for the arithmetic core after NORM and END at V30-grade prices (209.78):

| Target | Q = 32 | Q = 34 | Q = 36 | Q = 40 | Q = 53 |
|---|---:|---:|---:|---:|---:|
| 52,000 | 1,400 (core 1,190) | 1,304 (1,095) | 1,219 (1,010) | 1,075 (865) | 756 (546) |
| 45,000 | 1,181 (971) | 1,099 (889) | 1,025 (815) | 900 (690) | 624 (414) |
| 40,000 | 1,025 (815) | 951 (742) | 886 (676) | 775 (565) | 530 (320) |

For scale: the record's core is about 1,214 (1,476.25 − 262 for NORM, END and scale), V30's is about 1,179, and both sit at Q = 36. Q = 32 is the information floor for any design that holds a 26-bit mantissa, four exponent bits and two carries; the earlier council measured 34 as the floor inside root-and-divide.

- **52,000** needs the core cut by a sixth at Q = 36, or V30-grade Toffolis at Q = 32, two wires below the family's measured floor. That is the territory the council already mapped (m = 6 direct division at Q = 35: 53.5k–56.4k projected, nothing established below 52k). Nothing in this audit changes it.
- **45,000** needs a core of 815 at Q = 36 or 971 at Q = 32. The first is a third less nonlinear work than any method measured here or before. The second needs a garbage-free Q = 32 layout and a fifth less work at once.
- **40,000** needs a core of 676 at Q = 36: a little over half of today's.

The division family has its own asymptote. Take the V30 stage estimates in the wave-11 ledger (602 forward, 660.66 reverse, END 126) and set the undo premium to zero: 1,330 Toffolis. At 225 for rotations that is 55,980 at Q = 36 and 52,870 at Q = 34, the family's measured wire floor. This is arithmetic on supplied figures, not a measurement of mine, but it says the same thing as the table: below 52,000 the rows themselves have to get fewer or cheaper.

I have no construction for either of the last two targets and I did not find a mathematical lead toward one. If one exists it is an in-place short-operand algorithm with fewer than three passes, not a table and not a polynomial.

## 8. Agreement with earlier work

The Neon sub-50k dossier priced polynomial, Newton and QROM hybrids by formula at 105k–147k "honest" with floors of 59k–128k. My figures agree in kind: 137,884 from a row model calibrated on gates, and 244,029 for a circuit that was actually emitted and run. Its floor for the polynomial family (58,936) and mine (55,736) differ in accounting: mine charges no undo at all and no merge discount. New here: gate-level emission of the polynomial and of the root-plus-reciprocal circuits, the streamed-coefficient variant, exact minimal widths, and the exact root-length threshold (25 bits).

## 9. Limits of these claims

- NORM and END are credited at the V30-grade 83.78 and 126, not emitted. The emitted blocks start from the normalised input.
- Measurement-based uncomputation is modelled by its legality condition (target equals the AND of two live wires; table unload repaid by Clifford gates on emitted decoders). Random outcome plans were not simulated.
- Angles are dyadic with a calibrated constant. An LP fit could add margin worth a few Toffoli equivalents.
- Emitted circuits use full carry banks; the tight-packing bounds in Section 2.2 are arithmetic on the measured live widths, not emissions.
- Paradigm 2 is priced, not emitted.
- The floors are for these families under this accounting. They are not lower bounds on all circuits.

## 10. Reproduce

    python -B run_all.py

runs the eight experiments one at a time, single-threaded, writes a log per experiment and rebuilds RESULTS.json with wall time and peak working set of each (`python -B run_all.py exp2_emit_poly.py` re-runs one). No GPU, no WSL, no `.kmb`, no upload. Nothing outside this folder is written.

Receipts of the final run (peak working set as tracked by the OS):

| Experiment | Seconds | Peak MB |
|---|---:|---:|
| exp1_poly_accuracy | 864.7 | 204.6 |
| exp2_emit_poly | 53.0 | 279.2 |
| exp3_poly_pareto | 1.5 | 25.7 |
| exp4_newton | 21.7 | 151.1 |
| exp5_isqrt_recip | 15.9 | 159.0 |
| exp6_phase_economics | 7.9 | 237.3 |
| exp7_emit_isqrt | 23.9 | 309.8 |
| exp8_streamed | 1.9 | 29.7 |

During development two of my own processes went over the 350 MB cap before I measured them: an early exp1 reached about 495 MB for roughly 13 minutes and one exp2 run peaked at 362 MB. I stopped the first by its PID, rewrote both to work in 2¹⁹-input chunks with 32-bit inputs, and the numbers above are from the rewritten code. Results are bit-identical before and after.

| File | Purpose |
|---|---|
| [common.py](common.py) | Official target and tolerance in 2⁻⁶⁴ turn, rotation pricing |
| [rsim.py](rsim.py), [rarith.py](rarith.py), [rblocks.py](rblocks.py) | Bit-sliced tape, adders and QROM, ± row products, decoders, measured unload |
| [poly_model.py](poly_model.py), [exp1_poly_accuracy.py](exp1_poly_accuracy.py) | Exact widths for every degree and segment count |
| [exp2_emit_poly.py](exp2_emit_poly.py) | Emitted quadratic oracle, two schedules |
| [exp3_poly_pareto.py](exp3_poly_pareto.py) | Frontier and floors |
| [exp4_newton.py](exp4_newton.py) | Newton and Householder |
| [exp5_isqrt_recip.py](exp5_isqrt_recip.py), [exp7_emit_isqrt.py](exp7_emit_isqrt.py) | Root plus one reciprocal: accuracy by root length, emitted circuit |
| [exp6_phase_economics.py](exp6_phase_economics.py) | Grid floor, octaves, rotation price, requirement table |
| [exp8_streamed.py](exp8_streamed.py) | Streamed coefficient bits |
