# VQCC Benchmark I (`invsqrt`, n_p = 10) — what the triple division is, and two exact identities that remove qubits

Research sub-agent report, Fable 5.2, 2026-12-26. No circuit was built, nothing was uploaded.
Every statement marked **verified** was checked on all 3,133,452 legal inputs by a script in this folder.
Every score marked **projected** is a stage ledger for a circuit that does not exist yet.

## 0. Verdict

1. **No architecture below 48,000 survives exact audit.** I found no route below 50,000 that rests only on verified facts.
2. **Two new exact identities are verified, and both act on the qubit count, where every earlier lane was stuck:**
   * **RPS (remainder-parked scale).** Two of the three scale wires can ride in the two lowest wires of the MAIN dividend. They come out of the division as an affine function of the two remainder wires. Price: 2 to 6.4 Toffoli-equivalents of rotation charge depending on upstream error, and about 20 Toffolis of decode. Gain: **two qubits on every member of the family** (section 4).
   * **CH (centered divisor-only head).** The 22-wire MAIN field at m = 7 (23 at m = 6), which earlier lanes priced at thousands of Toffolis, exists with zero data dependence: the head quotient is the single integer `round(2^15/d)`, and the quotient is bit-identical to the record's on 100% of inputs (section 5).
3. **Projected consequence.** `m = 6` direct division with RPS is 33 qubits and projects to **51.5k** at V30-grade stage costs, 53.6k at conservative ones, against 54.0k and 55.4k without it. Reaching 48.6k to 48.9k additionally needs CH and a sibling lane's unverified 40% higher-order saving. On our certified 62,514 chassis, RPS-1 alone projects to 61.1k with no arithmetic change; RPS-2 plus CH projects to 57.0k to 59.1k but needs a better higher-order block first (section 7).
4. **The five research questions get mostly negative answers, each with a reason that can be checked** (section 6): the three divisions are forced by a convergence law, fusing them saves nothing, a two-division design fits in 34 qubits but costs more Toffolis, and measurement-based uncomputation has at most 59 Toffolis left in it.

## 1. Calibration of the lab

[`lab.py`](lab.py) reproduces the verifier's reference in exact integers and solves the angle LP by cutting planes over the full domain; the reported margin is the exact integer margin of the rounded angles. [`exp1_baseline_lp.py`](exp1_baseline_lp.py) → [`exp1_results.json`](exp1_results.json):

| Word | 33 rotations | 32 rotations | 31 rotations |
|---|---:|---:|---:|
| ideal positional word | 487,487,127 → 221.743 | 353,569,053 → 216.901 | 85,520,623 → 218.811 |
| ideal N, record MAIN, m = 7 | 418,871,591 → 222.754 | 299,250,579 → 217.979 | |
| same, tail without its carry ANDs | 376,650,315 → 223.463 | 255,248,411 → 219.007 | |
| ideal N, record MAIN, m = 6 | 430,088,796 → 222.578 | 308,370,425 → 217.785 | |
| ideal N, record MAIN, m = 5 | 447,569,477 → 222.313 | 327,277,751 → 217.400 | |

Entries are margin in units of 2^-64 turn, then the rotation charge in Toffoli-equivalents. The first row agrees with the earlier dossier (487.36M, 353.39M, 85.2M) to 0.03%.

Notation: `n = x·4^k ∈ [2^20, 2^22)`, `Q = ⌊√n / 2^(10−m)⌋`, `d = 2Q+1` (odd, m variable bits), `c = 2^(9−m) d`, `δ = n − c²`, `N = 2^27 c/√n = 2^27 + N_reg`, `y = 2^m N/d` (26 bits), phase word `W = y·2^k`. One N-LSB is 1/8 of the tolerance for every input.

## 2. Why there are three divisions (verified)

`√(c² + δ) = c + δ/(2c + δ/(2c + δ/(2c + …)))`. Each level is one division by `2c + small`, which is a division by the short odd `d`, and it contracts the error by about `|ε|/4` with `ε = δ/c²`, `|ε| ≤ 2^-m`. [`exp5_cf_depth_law.py`](exp5_cf_depth_law.py) truncates the fraction at depth L on all inputs:

| m | max \|ε\| | worst error / tolerance at depth 2, 3, 4 | L_min | schoolbook rows × width, forward ANDs |
|---:|---:|---|---:|---:|
| 3 | 2^-3.05 | 3.1e4, 9.3e2, 28 | 5 | 394 |
| 5 | 2^-5.01 | 2.0e3, 15.6, 0.12 | 4 | 459 |
| 6 | 2^-6.01 | 508, **1.98**, 0.0077 | 4 | 497 |
| 7 | 2^-7.00 | 127, **0.249**, 4.8e-4 | 3 | 500 |
| 8 | 2^-8.00 | 31.9, 0.031 | 3 | 540 |
| 10 | 2^-10.0 | 2.00, 4.9e-4 | 3 | 605 |
| 11 | 2^-11.0 | **0.50**, 6.1e-5 | 2 | 594 |
| 12 | 2^-12.0 | 0.125 | 2 | 637 |

* At m = 7 exactly three division-like recurrences are necessary. They are the record's stages: the root continued (innermost level), DIV2, MAIN. Depth 2 misses by a factor 127.
* At m = 6 depth 3 misses by 1.98×. That is the fourth-order term that made every m ≤ 6 higher-order block expensive.
* Two divisions suffice only from m = 11, where each row is 12 to 13 ANDs wide. The model cost rises from 500 to about 600.
* The cost column is flat within 394 to 500 for m = 3 to 7. Level l needs `27 − (l−1)(m+1)` quotient digits of width `m+1`; the sum tends to the bit-serial limit 26²/2 = 338, the cost of a plain 26-digit square root. No choice of m and no regrouping of levels leaves this plateau. A multiplicative-normalisation variant and a single tapered long division by the full root land on the same totals (section 6b).

## 3. Odd-divisor lemmas (verified, [`exp2_odd_divisor_lemmas.py`](exp2_odd_divisor_lemmas.py))

Let `R ← R − σ·d·2^t`, `σ = ±1` by the sign `s` of R (s = 1 for negative), d odd, `d_1` the second bit of d.

* **L1.** After the exact rows `t = top … 0`, with `r_0, r_1` the two low remainder bits and `s_0` the sign that row 0 consumed:
  `N_0 = 1 ⊕ r_0`, `N_1 = 1 ⊕ r_0 ⊕ r_1 ⊕ d_1 ⊕ s_0`. Proof: `N = Σσ_t d 2^t + R`; modulo 4 only rows 1 and 0 survive, `2σ_1 d ≡ 2`, and `σ_0 d ≡ 1 + 2(d_1 ⊕ s_0)`. True for all inputs, m = 5, 6, 7.
* **L2.** A fractional row `R' = 2R − σd` with R odd is a bijection on the odd residues of `(−d, d)`, and the consumed sign is affine in the new remainder: `s = d_1 ⊕ r'_1`, `r'_0 = 1`. True on every fractional row.
* **L3.** After f fractional rows the exact remainder satisfies `R^(f) ≡ −d·S_j (mod 2^j)` for `j ≤ f`, where `S_j` is the integer made of the last j signed digits. So the j-th lowest remainder bit is a degree-(j−1) function of the last j−1 signs and of `d_1 … d_{j−1}`: constant, affine, quadratic, cubic.

L3 explains the record's tail rules, which until now were read out of the netlist. The tail window stops at wire 0, so row `−f` is missing the remainder bits below wire 0. Its carry-in is exactly those bits: row −1 needs a constant (rule `c = y`), row −2 an affine bit (`c = 1 − y`), row −3 a quadratic bit (the one-AND mux), and from row −4 the same one-AND rule is an approximation. Measured deviation of the truncated register from the exact remainder under its own signs:

| Tail row | −1 | −2 | −3 | −4 | −5 | −6 | −7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| max \|register − exact\| in N-LSB | 0.5 | 0.25 | 0.375 | 0.5625 | 0.969 | 1.42 | 1.70 |

Rows −1 to −3 are exact to nearest. The quotient error is [−1.31, +0.75] word-LSB with the record's rules, [−1.62, +1.05] without the three ANDs and [−1, 0] for exact fractional rows.

## 4. RPS — the scale rides in the remainder (verified arithmetic, structural gate count)

**Construction.** Let DIV2 and the higher-order block produce `N_hi ≡ 0 (mod 2^p)`, p = 1 or 2: DIV2 runs one row fewer for p = 2 and the correction C is not produced below `2^p`. The p freed wires are positions 0 … p−1 of the MAIN field. Put p scale bits on them. No gate is needed: the scale wires simply are those field wires. MAIN then runs unchanged and divides `N' = N_hi + passenger`.

**Why it is recoverable.** By L1 the passenger is an affine function of `(r_0, r_1, s_0, d_1)` after the exact rows. The tail rows keep adding into wires 0 and 1, so at END the passenger is `(U_fin + Σ_rows σ_row·op_row) mod 4`, where `op_row` is the low two bits of that row's operand including its carry-in. Checked with random passengers on all inputs, m = 5, 6, 7: **decode correct on 100%**. Bit 0 is `U_0 ⊕ 1 ⊕ ⊕_j (d_j ⊕ c_j)`, affine except for the three rule ANDs of rows −3, −4, −5. Bit 1 needs one carry AND per tail row. Decode is the 2-bit slice of the tail's own inverse: about `m + 3` Toffolis, in place on the two wires, and the same again to re-encode before MAIN is undone.

**Why it is affordable.** The passenger perturbs the quotient by exactly `passenger/8` of the tolerance for every d, and the margin is absolute. Any assignment that puts passenger 0 on class k = 0 leaves the margin to the rounding of N_hi alone. Six assignments were run; the margin is the same to the unit ([`exp3_results_m7.json`](exp3_results_m7.json)).

Full-domain LP, m = 7, margin → rotation charge ([`exp3_rps_lp.py`](exp3_rps_lp.py)):

| Upstream error | Design | 33 rotations | 32 rotations |
|---|---|---:|---:|
| exact | 20-bit N | 418.9M → 222.75 | 299.3M → 217.98 |
| exact | RPS-1 | 381.9M → 223.37 | 260.5M → 218.88 |
| exact | RPS-2 | 303.9M → 224.89 | 181.2M → 221.22 |
| ±2 N-LSB | 20-bit N | 277.0M → 225.51 | 155.2M → 222.22 |
| ±2 N-LSB | RPS-1 | 244.0M → 226.36 | 121.5M → 223.81 |
| ±2 N-LSB | RPS-2 | 169.0M → 228.81 | 44.6M → 230.28 |
| ±3 N-LSB | 20-bit N | 200.2M → 227.68 | 76.7M → 226.78 |
| ±3 N-LSB | RPS-1 | 166.1M → 228.92 | 43.8M → 230.40 |
| ±3 N-LSB | RPS-2 | 90.7M → 232.96 | fails by 30.2M |
| ±3 N-LSB, m = 6 | 20-bit N | 209.4M → 227.38 | 86.1M → 226.03 |
| ±3 N-LSB, m = 6 | RPS-2 | 97.4M → 232.48 | fails by 20.8M |

Every case passes all inputs except the two marked. The ±e rows add a uniform pseudo-random error of that size to the numerator, as a stand-in for DIV and higher-order errors; they are a model, not a circuit. The m = 6 row at ±3 and 32 rotations (226.03) sits next to the earlier dossier's 228.45 for a real m = 6 block, which is the calibration of that model.

So RPS-1 costs 0.6 to 1.2 Toffoli-equivalents of rotation charge. RPS-2 costs 2.1 to 3.3 with exact or ±2 upstream arithmetic and 6.2 to 6.4 at ±3, where it also needs the 33rd rotation.

**What it buys.** The record keeps `[k ≥ 4]` and `k mod 4` on three wires through MAIN and END. RPS-2 parks two of them; the third stays. `Q = 1 + m + 24 + 2`: 34 at m = 7, 33 at m = 6, 32 at m = 5. RPS-3 is not available: N ≡ 0 (mod 8) costs ±4 N-LSB of rounding plus passengers up to 7/8 of the tolerance.

**Relation to earlier work.** The record XORs `[k = 9]` onto the lowest wire of N for 12 inputs and recovers it by a Boolean fit. Our wave-7 lane found that the recovery function of N's bit 0 in V155 has support 17 and gave the fold up as a netlist patch. Both are the same object: support 17 is the affine form above plus the three rule ANDs. What is new is making the low bits of N zero by construction and using the algebraic decode, which turns a 12-input trick into a general two-wire saving.

## 5. CH — the 22-wire field with a divisor-only head (verified arithmetic, cost estimated)

The record materialises the remainder after five head rows on wires 14 … 23, because digits 6 and 7 are data dependent, although `(y6, y7) = f(d, y8)`. Earlier lanes tried to drop those two wires inside the ±1 digit recurrence and measured 2,175 to 18,904 Toffolis.

Take instead the head quotient as one integer that depends on d only:

`h(d) = round(2^(27−t0)/d)`, `ρ(d) = 2^(27−t0) − h(d)·d`, `|ρ| ≤ d/2`, `R_t0 = N − h(d)·d·2^t0 = N_reg + ρ(d)·2^t0`.

If `|N_reg| + |ρ|·2^t0 ≤ d·2^t0`, then `R_t0` is a legal non-restoring remainder with its sign on wire `t0 + m + 2`, and the field is `F = t0 + m + 3`. [`exp4_centered_head.py`](exp4_centered_head.py), all inputs, with 8 N-LSB of slack:

| m | smallest legal t0 | F | m + F | head values | ρ range | quotient equal to record's | modular head rows |
|---:|---:|---:|---:|---:|---|---:|---|
| 7 | 12 | **22** | 29 | 65 | [−212, 230] | 100% | widths 4,5,6,7,8,9,9 → 41 ANDs |
| 6 | 14 | **23** | 29 | 33 | [−103, 107] | 100% | 4,5,6,7,8,8 → 32 ANDs |
| 5 | 16 | 24 | 29 | 17 | [−58, 50] | 100% | 4,5,6,7,7 → 24 ANDs |

One step lower is illegal in each case, so `m + F = 29` is exact and is reached without any data-dependent head digit. The only arithmetic is one in-place addition of the d-only constant `ρ(d)·2^t0` into the top of N_reg, reduced modulo `2^F`: the overflow of the head never has to exist on a wire.

**What is not verified.** The Toffoli cost. Counted structurally for m = 7: 41 ANDs for seven modular rows, about 25 for five non-constant digit functions of d, 7 for one row whose digit can be zero (h may be even); about 73 forward against the record's 55 for the same seven rows, similar in reverse. END must produce six head bits `h(d) − s_8` instead of three; they do not fit an in-place recode of d (multiplicity 4 needs two leftover bits), so they are computed one at a time into a scratch wire. My estimate is +35 to +75 Toffolis in total. Whether END then fits in the same width as MAIN is open. CH gains two wires at m = 7, one at m = 6, none at m = 5.

## 6. The five questions

**(a) Fusing DIV1 and DIV2.** No saving. A fused row has to update two remainders, each by a full add of d, so the AND count per digit is unchanged; our earlier lane proved at least 16 products for two fused binary rows by a degree-17 witness. A pipelined version holds two exact remainders (L2 makes its digits free to erase, but each stage then needs its own 10-wire remainder), which is wider than the 24-wire in-place field. An exact integer division with remainder first (`δ = q·d + r`) needs 48 rows instead of 38.

**(b) Fewer divisions.** One division is impossible below about 53 qubits: `1/√n ≈ 2c/(n + c²)` has a 22-bit divisor that must stay live beside 26 quotient digits. Two divisions are possible at m ≥ 11 and even fit `m + F = 29`, hence 34 qubits, but the rows are 12 to 13 ANDs wide and the model cost is about 100 forward ANDs higher (section 2). The minimum width for the three-division family is `k + 29 + 2`: 34 before this work, **32 with RPS-2**. Three other formulations were costed by formula (not simulated) and land on the same total: multiplicative normalisation `n·Π(1 ± 2^-i)²` (301 forward ANDs for the first seven factors against 315 for ROOT, CENTRE and two divisions; the factors i ≥ 8 cost only about 72, which is the existing pair-sum block in another form), a single division by the full 26-digit root with tapered rows (377 against DIV2 + HO + MAIN = 362), and midpoint reflection at the record's own divisor width (about 340 against 371, with six more qubits).

**(c) Non-dyadic or folded phase.** The rotation count cannot fall below 31 (earlier covering bound) and the LP optimum is 32 or 33 depending on upstream error. What is new is RPS: the fold that pays is not in the angles but in the dividend. A phase-polynomial substitute for an AND never pays: one rotation costs about 7.1 Toffoli-equivalents, and CCZ as a T-only phase polynomial costs 7 T against 4.

**(d) Measurement-based uncomputation.** Exhausted. The operation set has no Z-basis measurement into a classical bit (`op_type.h`: only `HMR`, whose outcome is independent of the data), so every gate count is input independent. An in-place add of two quantum operands needs its carries in both directions. V30's reverse costs 660.7 against a forward of 602 without END, so the whole undo premium is 58.7 Toffolis. The zero-premium row needs seven scratch wires, three more than V30 has, and a wire is worth 45 to 48 Toffolis.

**(e) How a 48k to 54k circuit could look.** Section 7. A top team at about 54k most likely runs m = 6 direct division at 35 qubits. Below 52k needs a width trick of the RPS kind.

## 7. Blueprints (projected; [`exp6_blueprints.py`](exp6_blueprints.py) → [`RESULTS.json`](RESULTS.json))

| Blueprint | Kind | Q | Toffolis | C_rot | Score | Ratio |
|---|---|---:|---:|---:|---:|---:|
| P0 V30 public record (m=7 CR) | measured | 36 | 1,388.7 | 237.68 | **58,598** | 35.44× |
| P1 our wave-11 certified chassis (m=7 CR) | measured | 36 | 1,501.5 | 234.49 | **62,514** | 33.22× |
| A  m=6 DD, Q=35 (prior dossier X2, V30-grade) | projected | 35 | 1,316.8 | 226.03 | **54,008** | 38.45× |
| A′ m=6 DD, Q=35 (conservative stages) | projected | 35 | 1,355.8 | 226.03 | **55,373** | 37.51× |
| B  A + RPS-2 → Q=33 | projected | 33 | 1,327.8 | 232.47 | **51,497** | 40.33× |
| B′ A′ + RPS-2 → Q=33 (conservative) | projected | 33 | 1,392.8 | 232.47 | **53,642** | 38.72× |
| C  B + CH23 → Q=32 (needs END to fit) | projected | 32 | 1,362.8 | 232.47 | **51,057** | 40.68× |
| C′ B′ + CH23 → Q=32 (conservative) | projected | 32 | 1,467.8 | 232.47 | **54,417** | 38.16× |
| D  V30 stage costs + RPS-2 → Q=34 | projected | 34 | 1,425.7 | 232.96 | **56,440** | 36.80× |
| E  V30 stage costs + RPS-2 + CH22 → Q=32 | projected | 32 | 1,500.7 | 232.96 | **55,520** | 37.41× |
| F1 our chassis as is + RPS-1 → Q=35 | projected | 35 | 1,507.5 | 238.75 | **61,136** | 33.97× |
| F2 our chassis + RPS-2 → Q=34 | projected | 34 | 1,512.5 | 232.96 | **59,362** | 34.98× |
| F2′ our chassis + RPS-2 → Q=34 (conservative) | projected | 34 | 1,538.5 | 232.96 | **60,246** | 34.47× |
| F3 our chassis + RPS-2 + CH22 → Q=32 | projected | 32 | 1,547.5 | 232.96 | **56,990** | 36.44× |
| F3′ our chassis + RPS-2 + CH22 → Q=32 (conservative) | projected | 32 | 1,613.5 | 232.96 | **59,102** | 35.14× |
| G  m=5 DD + exact product-form HO + RPS-2 → Q=32 | projected | 32 | 1,425.8 | 232.47 | **53,073** | 39.13× |
| H  B + rescaled-root HO at 60% (sibling 2CR claim, unverified here) | projected | 33 | 1,249.8 | 232.47 | **48,923** | 42.45× |
| I  C + H (every stretch item at once) | projected | 32 | 1,284.8 | 232.47 | **48,561** | 42.77× |

Rotation charges of projected rows are the best of 32 and 33 rotations under the ±3 error model. Rows D, E, F2, F3 need a higher-order block of that class: with the present blocks (±4.5) RPS-2 has no margin. F1 uses our chassis exactly as it is: its own margin of 71,998,893 less the 34M that RPS-1 costs. H and I include a 40% higher-order saving claimed by a sibling lane and not checked here. G's higher-order cost (373) is a count by formula for a multiplicative digit recurrence that is exact to all orders; it was not simulated.

| Target | Q = 35 | Q = 34 | Q = 33 | Q = 32 | Q = 31 |
|---|---:|---:|---:|---:|---:|
| 52,000 | 1,255.7 | 1,299.4 | 1,345.8 | 1,395.0 | 1,447.4 |
| 50,000 | 1,198.6 | 1,240.6 | 1,285.2 | 1,332.5 | 1,382.9 |
| 48,000 | 1,141.4 | 1,181.8 | 1,224.5 | 1,270.0 | 1,318.4 |
| 46,000 | 1,084.3 | 1,122.9 | 1,163.9 | 1,207.5 | 1,253.9 |

Toffoli budget for each target when rotations and direct T gates total 230. The best verified-math row (B) is at 1,327.8 Toffolis and 33 qubits: 48,000 is 103 Toffolis away at that width, and 46,000 is 164 away.

Toffoli deltas used: RPS-2 = decode and re-encode +18 to +22, DIV2 one row −13 to −10, narrower higher-order adds −4 to 0, two fewer scratch wires in the DIV tails and HO +10 to +25. CH = head +25 to +45, END head bits +10 to +30.

Qubit lifecycle of blueprint B (m = 6 direct division with RPS-2, 33 qubits):

| Stage | Live wires | Free |
|---|---|---:|
| NORM (32-wire construction, 53 + 53) | x 22, scale flags and prefix scratch 10 | 1 |
| ROOT, CENTRE | k 4, d 6, δ 16 | 7 |
| DIV1 exact rows / tail | k 3, d 6, 16 → 24 | 8 → 3 |
| DIV2 exact rows / tail | k 3, d 6, 19 → 24 | 5 → 3 |
| HO | k 3, d 6, P 19, sign | 4 |
| MAIN forward | k 1, d 6, field 24 = 2 passengers + 22 | 2 |
| END | k 1 + 2 decoded, d 6 recoded, 22 digits | 2 |
| MAIN reverse (y6, y7 retired as in V30) | k 1, d 6, 22 | 4 |

**Order of work I would recommend.** F1 first: RPS-1 on our certified chassis needs only the correction's lowest bit forced to zero and six Toffolis of decode, and it is a complete end-to-end test of the decode algebra at 35 qubits. Then RPS-2 with a 17-row DIV2. CH last; its cost is the open number.

## 8. Traps closed in this session

* **Streaming the quotient digits** to avoid holding 26 of them. L2 makes fractional digits free to erase, but a digit's weight depends on k, so each digit must stay alive across 11 rotation times. Feeding the dividend at k-dependent rows moves the router to the input and needs the same wires.
* **Stern–Brocot and continued-fraction arithmetic.** The reciprocal is free in that representation (swap L and R), but converting to and from binary is Euclid's algorithm, a division.
* **Residue or Diophantine phase lattices.** The rotation count is bounded by the number of distinguishable phases whatever the angles are; residue arithmetic cannot divide.
* **Lifting and Feistel maps.** A division row is a lifting step. Scaling by the non-dyadic `1/d²` in place needs the same digit-by-width work.
* **The 25% of unused inputs.** For k = 0 only d ≤ 443 occurs, but classes cannot be separated by a classical bit, so no row can be skipped.
* **Three parked scale bits, a parked bit above the dividend, dirty scratch wires.** All fail on precision or double the row cost.

## 9. Reproduction

`python -B exp1_baseline_lp.py` and so on, CPython 3.13 with NumPy and SciPy/HiGHS. One thread, about 0.3 GB resident (the full-domain LPs commit about 1 GB). The LP scripts take 1 to 3 minutes per fit on a loaded machine.

| Script | Content | Output |
|---|---|---|
| [`lab.py`](lab.py) | reference, normalisation, MAIN model with the record's tail, cutting-plane LP | `cache/` |
| [`exp1_baseline_lp.py`](exp1_baseline_lp.py) | calibration | [`exp1_results.json`](exp1_results.json) |
| [`exp2_odd_divisor_lemmas.py`](exp2_odd_divisor_lemmas.py) | L1 to L3, RPS decode | [`exp2_results.json`](exp2_results.json) |
| [`exp3_rps_lp.py`](exp3_rps_lp.py) | precision price of RPS | `exp3_results_*.json` |
| [`exp4_centered_head.py`](exp4_centered_head.py) | CH legality, field width, quotient identity | [`exp4_results.json`](exp4_results.json) |
| [`exp5_cf_depth_law.py`](exp5_cf_depth_law.py) | continued-fraction depth law | [`exp5_results.json`](exp5_results.json) |
| [`exp6_blueprints.py`](exp6_blueprints.py) | ledgers and scores | [`RESULTS.json`](RESULTS.json) |
