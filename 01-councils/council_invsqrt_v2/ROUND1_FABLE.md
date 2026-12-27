# Round 1 — Fable chair (Chair 3): M3, M5 and the cost-model audit

Blind round. I read the dossier, the official verifier and the three Council #1 Round 3 files, and nothing else in this room. Every number marked **verified** was computed by a script in [`scripts_fable/`](scripts_fable/) on all 3,133,452 inputs (or on all 3,145,728 normalised values for the gate simulations). Every score is a **projection**: no circuit was emitted, nothing ran in WSL, nothing was uploaded.

## Verdict

**Neither M3 nor M5 reaches the champion (61,604.70), and none of M1, M2, M7 survives its sharpest test.** The arithmetic claims in the dossier mostly hold. The wire counts and prices do not.

| Hypothesis | Dossier target | What I measured or priced | Verdict |
|---|---|---|---|
| **M3** isqrt bijection + rational `1/s` | 31k–46k, Q 27–31 | The bijection is real and cheap (65 Toffolis forward, verified). The rest is direct division with a 10-bit root: about 1,660–1,720 Toffolis at Q 38–40, **72k–78k** | Dead as an architecture |
| **M5** windowed accumulation + `x = T(v) + r` | 33k–47k, Q 27–31 | Bijection verified (24 wires). Buildable price **357k–529k** at Q 51–77. Even a floor that gives away the `2^k` factor, the coefficient bits and every carry is **63.9k** at Q 42 | Dead |
| **M2** `R -> 2R mod D` streaming | `3k`–`5k` Toffolis per bit for a `k`-bit pole | Verified tick: `2k−1` Toffolis each way, `4k−2` per output bit. One 11-bit pole to 36 bits costs 1,512, more than the whole champion | Dead |
| **M1** power-of-two preconditioning | 3–4 factors | 4 ternary factors reach `eps = 2^-5.15`; removing the higher-order term needs `eps ≤ 2^-12.3`, i.e. 12 binary or at least 8 ternary factors | Dead |
| **M6** spooky deletion of `v` | Q 28–34 | `v` is not a function of the other live registers before MAIN (1.06M–1.62M inputs would lose it). One wire is worth 46.5–48.9 Toffolis; every measured price is 74–197 | Only the clean-ancilla part stays open |
| **M7** polynomial inverse | cheaper than 736 | Degree 3 is enough, but it needs about 900 forward products and far more than 36 wires; a cheaper inverse would also be a cheaper forward pass | Dead |

The one route with every block emitted is still Council #1's direct division at Q 36 (projected 58.1k). Nothing here moves it below 52k.

Three by-products are worth keeping: a verified non-restoring in-place root that reproduces the emitted ROOT prices exactly; a verified forward adder that needs two clean wires at the full-ancilla price; and exact words that reach a rotation charge of 219–224 at 32–33 rotations when the correction terms are accurate.

## 1. M3 — in-place isqrt and the `1/s` series

### 1a. Numerics on all inputs ([`m3a`](scripts_fable/m3a_isqrt_numeric.py), [`m3a2`](scripts_fable/m3a2_quadratic_and_finalists.py))

`x <-> (k, n)` with `n = x·4^k` in `[2^20, 2^22)`; `n = s² + r`. Three bijections, all exact (2,350,089 distinct `(s, r)` pairs, one per distinct `n`):

| Variant | Distinct `s` | Wires for `s` | `r` range | Wires for `r` | max `|r|/s²` | Truncation error after order 0 / 1 / 2 / 3 (units of the tolerance) |
|---|---:|---:|---|---:|---:|---|
| round, `|r| ≤ s` | 1,025 | 11 | −2,045 … 2,047 | 12 | 2⁻¹⁰ | 8,190 / 6.00 / 0.0049 / 0.0000 |
| floor, `0 ≤ r ≤ 2s` | 1,024 | 10 | 0 … 4,092 | 12 | 2⁻⁹ | 16,376 / 23.98 / 0.039 / 0.0001 |
| odd `s` (what a ±1 digit recurrence gives) | 512 | 9 | −4,093 … 4,091 | 13 | 2⁻⁹ | 16,368 / 23.95 / 0.039 / 0.0001 |

So the cubic term vanishes, as claimed. The floor and odd forms fit exactly 22 wires. The rounded form needs 23.

**Leading `1/s`.** Maximum relative error over `s = 1024…2048`, in tolerance units:

| Method | Error | |
|---|---:|---|
| Euler–Goldschmidt, `s = 32·s_hi + s_lo`, `(1−v)(1+v²)` | 14.09 | fails |
| same, low part centred | 0.94 | passes with no margin |
| same, three factors `(1−v)(1+v²)(1+v⁴)` | < 0.0001 | degree 7 |
| Chebyshev quadratic in `s_lo`, 33 coefficient rows | 13.92 | fails |
| Chebyshev cubic in `s_lo`, 33 rows | 0.103 | passes |
| 7-bit `s_hi`, 4-bit `s_lo`: two factors plain / centred | 0.77 / 0.061 | |
| 8-bit `s_hi`, 3-bit `s_lo`: two factors / Chebyshev quadratic | 0.037 / 0.16 | |
| Digit recurrence (radix 2 or radix 4 `4R mod s`), quotient to 2⁻³⁶ / 2⁻³⁷ / 2⁻³⁸ | 0.49 / 0.24 / 0.12 | exact digits |

"Short division by `s_hi`" has the same formula error as the Euler–Goldschmidt rows; it only changes how `1/s_hi` is obtained.

**Linear term.** Exact verifier check, coefficient `1/(2s³)` kept to `b` significant bits, quadratic exact:

| Variant | 12 bits | 13 bits | 14 bits | 15 bits |
|---|---|---|---|---|
| round | 31,258 inputs fail | passes, margin 199M | 482M | 573M |
| odd | 484,193 fail | 30,992 fail | passes, 197M | 490M |

The "13 bits" claim holds for the rounded form only.

**Quadratic term. The 32-entry table is falsified.** The term is at most 6.0 tolerance units (rounded form), so its *value* fits three bits, but its *address* does not. A flat table over the top bits of `|r|` and `s`:

| Address bits (`|r|` + `s`) | Entries | Rounded form | Odd form |
|---|---:|---|---|
| 3 + 2 | 32 | 258,039 inputs fail | 1,321,000 fail |
| 4 + 3 | 128 | 29,406 fail | 575,952 fail |
| 6 + 4 | 1,024 | 10 fail | 151,674 fail |
| 5 + 5 | 1,024 | passes, margin 214M | — |
| 6 + 6 | 4,096 | 555M | 3,169 fail |
| 7 + 7 | 16,384 | 576M | passes, 191M |

The reason is that the term is `6·(r/s)²·(1024/s)²`: it depends on the ratio, and `s` varies by a factor of two. The cheap form is a product: a 5-bit squarer times a 32-entry table over `s` passes with margin 156M (6 bits × 64 entries: 513M). So "32 entries" survives only as one factor of a small multiplier.

**Complete words, exact uint64 check, verifier rotation price:**

| Word | Rotations | Margin | Rotation charge |
|---|---:|---:|---:|
| round, coefficient 15 bits, squarer 7 bits × 64-entry table | 33 | 402,122,068 | 223.03 |
| same | 32 | 256,136,269 | 218.98 |
| round, coefficient 14 bits, 6 bits × 64 entries | 33 | 232,121,898 | 226.69 |
| odd, coefficient 16 bits, 8 bits × 256 entries | 34 | 16,243,231 | 252.03 |

The champion pays 234.99. An accurate word is worth 8 to 16 Toffoli equivalents; it is not worth an architecture.

### 1b. The in-place root, gate-exact ([`m3b`](scripts_fable/m3b_isqrt_gates.py))

Non-restoring recurrence with digits ±1. Step `j` is one add on `j+2` wires, `R' = 4R + pair + ((Q xor ¬σ) << 2 | 3)`. Two facts make it cheap. The operand's low three bits are the constants 1, 1, 0. The old sign wire is left untouched and *is* the new root bit, so no quotient wire is ever allocated. A step costs exactly `j` ANDs.

Simulated bit-packed on all 3,145,728 values of `M`, with random measurement outcomes per input and exact tracking of every phase debt:

| Forward adder | Reverse adder | Forward | Reverse | Round trip | Clean wires | Wires (no `k`) |
|---|---|---:|---:|---:|---:|---:|
| all carries alive | all carries alive | 65 | 65 | **130** | 11 | 33 |
| rolling carry, measured at once | all carries alive | 65 | 65 | 130 | 11 | 33 |
| rolling carry | in-place MAJ/UMA on the root wires | 65 | 110 | **175** | 2 | 24 |
| MAJ/UMA | MAJ/UMA | 110 | 110 | 220 | 2 | 24 |

All four restore `M`, leave scratch clean and cancel every phase debt. The rolling forward adder measures each carry as soon as the next exists and leaves a debt `(−1)^(m·carry)`; the reverse pass repays it for free, because the carries of `T + O` equal the carries of `¬(T+O) + O`. That is a full-price forward pass on two clean wires.

Alternatives. A restoring step needs a compare and a conditional write: `2j−1` with the fused form I verified for the M2 tick, 120 forward in all. Radix 4 needs `3Q` or three comparisons per step and costs at least the two radix-2 steps it replaces. Non-restoring radix 2 is the minimum of the three.

The closed form `2·Σ_{j=2}^{m+1} j` gives 28, 54, 70 for `m = 4, 6, 7`. Those are exactly the emitted ROOT prices in the Round 3 ledgers. I take that as evidence the chassis already runs this recurrence; the separate CENTRE stage (18–36) may be removable because this form lands on the centred odd divisor directly. I did not read the emitters, so this is a question for a builder.

### 1c. The `2^k` factor

This is where the Q 27–31 claim breaks. A rotation has a fixed angle, so every rotated wire must sit at a fixed absolute weight. With `(s, r)` there are three ways to get there.

1. **Assemble one word, then route it** (what the chassis does: 126–168 Toffolis, no extra wires). This needs the word register, which is the 24-wire field M3 was meant to avoid.
2. **Clock-delayed injection** (from M2). It works only for a stream with a constant numerator, i.e. the leading `1/s`. It adds no rotations but forces restoring ticks, and the linear term has no clock.
3. **Shift `r` by `k`.** `r·2^k` needs 10 more wires. Encoding `(k, r)` as `(2r+1)·2^k` to drop the `k` wires needs 7 more than it frees.

Taking the root of the un-normalised `x` does not help: `|r|/s²` reaches 2 at `s = 1`, and the series needs `s ≥ 2^10`.

### 1d. Complete round trip ([`m3c`](scripts_fable/m3c_roundtrip_pricing.py)) — projected

After `M -> (s, r)` the phase is `2^k·(1/s − r/(2s³) + 3r²/(8s⁵))`. The leading term is a 26-bit reciprocal of a 10-bit number and the linear coefficient is `1/s³`. The only cheap in-place way to multiply by powers of `1/s` is to divide by `s`. So **M3 is the existing direct-division family at `m = 10`**: the higher-order block shrinks to a small product, and every row widens from 8 to 11 bits.

Row model, calibrated on emitted ledgers: a front division has `23 − m` rows at `m+1` ANDs forward, reverse ×1.05, plus 12 for repair (reproduces 265.5 / 276.5, 251.5 / 263.5 and 202.75 / 209.25 within 4%). MAIN grows 58.5 per unit of `m` (emitted 247.5, 304.25, 371.5, 423.0). The model gives 1,520 for the emitted 1,513.25 at `m = 7`.

| Finish | Q | Toffolis | Rotation charge | Score |
|---|---:|---:|---:|---:|
| A. Three divisions at `m = 10`, higher-order block 60, 24-wire field | 38 | 1,661 | 228 | **71,784** |
| A. Same, higher-order 120, field 26 (no cheap head at this `m`) | 40 | 1,721 | 228 | 77,962 |
| B. Streamed `1/s` (zero quotient wires) + divided linear term | 54 | 2,859 | 326 | 171,974 |
| C. Chebyshev cubic for `1/s` + divided linear term | 76 | 2,493 | 228 | 206,773 |

Against `m = 7`, form A saves about 140 in the higher-order block and pays about 280 in wider rows and a longer root, plus two to four wires. This is the known optimum in `m` seen from the other side.

## 2. M5 — reciprocal-root bijection and windowed accumulation

### 2a. The bijection on all inputs ([`m5a`](scripts_fable/m5a_bijection_numeric.py))

`v = round(C/√n)`, `C = Mb·2^11`, `T(v) = round(C²/v²)`, `r = n − T(v)`.

| `Mb` | Values of `v` | Wires `v` | `r` range | Wires `r` (two's complement) | Top bits cleared | `v + r` | Wrap |
|---:|---:|---:|---|---:|---:|---:|---|
| 64 | 65 | 7 | −64,772 … 63,287 | 17 | 5 | 24 | none |
| 96 | 97 | 7 | −43,348 … 42,683 | 17 | 5 | 24 | none |
| 128 | 129 | 8 | −32,576 … 32,196 | 16 | 6 | 24 | none |
| 192 | 193 | 8 | −21,760 … 21,588 | 16 | 6 | 24 | none |

The packing claim holds: 24 wires, no wrap, at every `Mb`. With `k` that is 27–28 live wires before any work register.

**"`c_0` is `v` itself" is false to tolerance.** `T(v)` is rounded, so `1/√T(v)` differs from `v/C` by up to `2^-22` relative.

| `Mb` | Literal form, degree 3 | Exact anchor, degree 2 | Exact anchor, degree 3 | Inputs failing without the anchor term |
|---:|---:|---:|---:|---:|
| 64 | 3.36 | 19.65 | 0.27 | 1,590,543 |
| 96 | 3.70 | 5.86 | 0.053 | 1,557,478 |
| 128 | 3.33 | 2.48 | 0.017 | 1,413,080 |
| 192 | 3.69 | 0.74 | 0.0033 | 1,567,768 |

(Errors in tolerance units.) The repair is a small per-`v` constant, `(T(v) − C²/v²)·c_1(v)`, at most about 4 units: a table over `v`, or fraction bits appended to `r`. The cubic term is needed for `Mb ≤ 128` (2.5 to 19.7 units), as the dossier says.

**Coefficient width.** `c_1(v) = v³/(2C³)` needs 17 significant bits (16 fails at `Mb = 64`, passes at 96 with margin 0.58M and at 128 with 177M). Because `c_1` spans three octaves, it occupies **23 fixed-point positions**, not 17.

**Best-case single word** (17-bit coefficient, exact quadratic and cubic, anchor table), exact uint64 check: `Mb = 128` gives margin 334M at 33 rotations (224.26) and 198M at 32 (220.66); `Mb = 192` gives 411M (222.89) and 245M (219.28); `Mb = 64` gives only 59M at 33 (235.81).

### 2b. Windowed accumulation, gate-accurate ([`m5a` part D](scripts_fable/m5a_bijection_numeric.py), [`m5b`](scripts_fable/m5b_window_pareto.py))

I computed every window accumulator of the product `r × c_1(v)` on all inputs and checked that the windows sum to the exact product.

| `w` | Windows | Accumulator bits per window (`Mb = 128`) | Carry bits | Rotation bits, linear product alone |
|---:|---:|---|---:|---:|
| 4 | 10 | 4, 6, 7, 8, 9, 9, 8, 8, 5, 1 | 5 | 65 |
| 5 | 8 | 6, 8, 9, 10, 10, 9, 7, 2 | 5 | 61 |
| 6 | 7 | 8, 9, 10, 11, 10, 7, 1 | 5 | 56 |
| 8 | 5 | 10, 12, 13, 12, 4 | 5 | 51 |

The carry width is **5 bits at every `w` and every `Mb`**, so the accumulator is `w + 5` wires. The product itself has 39 bits. Carry-free windows therefore cost 12 to 26 extra rotations on the linear term alone, at about 7 Toffoli equivalents each.

Four things the dossier's sheet leaves out, each priced in `m5b`:

* **Wires.** `k` (4) + `v` (7–8) + `r` (16–17) + accumulator (`w+5`) + coefficient supply + mask and two carries. That is 41 at `w = 4` before the `2^k` factor, not 27–31.
* **The `2^k` factor.** Windows live at absolute weights, so `r` and `v` must be shifted by `k` first: 10 more wires and 236 Toffolis round trip. With the shift, the windows span 43 weights and the count rises to 75–96 rotations.
* **The coefficient.** Holding `c_1(v)` costs 23 wires. Recomputing one bit per slice add costs at least 16 ANDs each, 2,750–5,120 in all. Chunked lookups are worse (5,700–19,900), because each window must re-read every chunk.
* **Each direction pays.** Reversing an accumulation recomputes its ANDs. Measurement cannot remove an accumulator whose bits are sums.

| Configuration | Q | Rotations | Rotation charge | Toffolis | Score |
|---|---:|---:|---:|---:|---:|
| `Mb` 64, `w` 5, coefficient register, optimistic | 74 | 77 | 544.6 | 4,275 | 356,673 |
| `Mb` 64, `w` 8, coefficient register, optimistic | 77 | 75 | 530.1 | 4,123 | 358,308 |
| `Mb` 128, `w` 8, one coefficient wire, optimistic | 55 | 75 | 519.5 | 6,824 | 403,905 |
| `Mb` 128, `w` 4, one coefficient wire, optimistic | 51 | 96 | 669.7 | 9,440 | 515,609 |
| `Mb` 64, `w` 5, coefficient register, two clean wires | 74 | 77 | 544.6 | 5,942 | 480,019 |
| **Floor**: free `2^k`, free coefficient bits, free carries, cheap bijection (`Mb` 64, `w` 5) | 42 | 67 | 472.0 | 1,050 | **63,936** |

"Optimistic" assumes full-ancilla adders and a bijection that borrows a 22-wire table register. The floor row is not buildable: it counts only the 251–268 partial-product ANDs each way, the bijection, NORM and a placeholder 150 for the correction terms. It still loses to the champion by 2,300 and to the public record by 5,350.

The model's linear term is 1,545–1,844 forward for 86–160 slice adds. That part is pessimistic by perhaps a factor of two (every slice add ripples to the top of its accumulator). The floor is the argument that does not depend on it.

**Closest viable relative.** Keeping the additive form `v/C − W` and computing `W` in place needs three multiplications by `v` where the chassis has two divisions and MAIN. It drops the 24-wire field but pays a table-driven bijection (the chassis pays 88 for root and centre; `n -> (v, r)` needs a 22-bit table subtraction, 270–740). My estimate is no gain at the same Q. I did not price it at gate level.

## 3. Cross-audit ([`x_audit`](scripts_fable/x_audit_m1_m2_m6_m7.py))

**M2 — verified.** One tick `R -> 2R mod D` for odd `k`-bit `D`, zero quotient wires, exhaustive over every `(D, R < D)`:

| `k` | Cases | Forward | Reverse | Round trip per output bit | 36 ticks |
|---:|---:|---:|---:|---:|---:|
| 7 | 3,072 | 13 | 13 | 26 | 936 |
| 8 | 12,288 | 15 | 15 | 30 | 1,080 |
| 10 | 196,608 | 19 | 19 | 38 | 1,368 |
| 11 | 786,432 | 21 | 21 | 42 | 1,512 |

Construction: one borrow chain (`k` ANDs) gives the quotient bit, `k−1` conditional writes apply it, the top wire is measured away for free, and the quotient wire is cleared from the new low bit.

Lower bound ([`x_m2_degree_bound`](scripts_fable/x_m2_degree_bound.py)). A circuit only has to be right on the legal domain, so I computed the minimum algebraic degree over every Boolean extension, by GF(2) elimination on the legal points (`k = 4…7`). An output of degree `g` needs at least `g−1` ANDs.

| `k` | Minimum degree of quotient bits 1 / 2 / 3 / 4 | Radix 2: ANDs per bit, bound / construction | Radix 4 fused step, per bit | Radix 16 fused step, per bit |
|---:|---|---|---:|---:|
| 5 | 5 / 6 / 7 / 7 | 4 / 9 | ≥ 2.5 | ≥ 1.5 |
| 6 | 6 / 9 / 8 / 9 | 5 / 11 | ≥ 4.0 | ≥ 2.0 |
| 7 | 7 / 10 / 11 / 10 | 6 / 13 | ≥ 4.5 | ≥ 2.5 |

So a radix-2 tick needs at least `k−1` ANDs and my construction is within a factor of about two. For higher radix the degree argument saturates near `2k−3` per step and cannot exclude a cheap fused step. I know of no construction below `2k−1` per bit: a fused step still needs each quotient digit exactly (a redundant remainder would break the bijection) and one conditional subtraction per digit.

Two consequences. The price is `4k−2` per bit, better than the dossier's `5k`, and still about 1.6 times a MAIN row (emitted 16.1 and 18.9 round trip per digit for 7-bit and 8-bit divisors, against 26 and 30), because without stored digits the step must be restoring. And the trick is legal only for digits that carry no numerator information: `(R, b) -> ((2R+b) mod D, q)` is a bijection only with `q` kept. It can replace the tail of a division, which the chassis already approximates at 10.75 per row.

**M1 — verified.** Best `eps = max_n min |M²n/4^K − 1|` over all menus of `j` factors `(1 ± 2^-s)`, `s ≤ 8`:

| Factors | Binary (on/off) | Ternary (off/+/−) | Information bound, ternary | Leftover quadratic term (ternary, tolerance units) |
|---:|---:|---:|---:|---:|
| 3 | 2⁻³·⁰⁰ | 2⁻³·⁹¹ | 2⁻⁵·²⁷ | 27,962 |
| 4 | 2⁻⁴·⁰⁰ | 2⁻⁵·¹⁵ | 2⁻⁶·⁸⁶ | 5,012 |
| 6 | 2⁻⁶·⁰⁰ | 2⁻⁷·⁸³ | 2⁻¹⁰·⁰⁴ | 122 |

Dropping the higher-order term needs `eps ≤ 2^-12.29`: 12 binary factors or at least 8 ternary ones by counting, more in practice. Three or four factors leave a correction 3 to 18 times larger than the one `m = 7` already pays for (about 1,536 units at `|δ|/c² ≤ 2^-6`). Bit growth is not the problem: `W + (W >> s)` is strictly increasing, hence injective, and costs one guard bit per factor. The price is: each squared factor is two controlled shift-adds of a 22-bit word, 30–40 ANDs per normalisation bit, against 2 to 8 for a root digit. The second mechanism (deleting `B`) fails for a different reason: `B` is the divisor of the last step, so it is live at the peak. I infer that from the dossier's formula; I did not open the reflection lane.

**M6 — verified counts, projected break-even.**

| Question | `m = 6` | `m = 7` |
|---|---:|---:|
| Distinct `(k, P)` against distinct `(k, v, P)` | 2,072,019 / 3,133,452 | 1,514,262 / 3,133,452 |
| Inputs whose `v` cannot be rebuilt after deletion before MAIN | 1,061,433 | 1,619,190 |
| Is `v` a function of the 26-bit result word? | yes | yes |

Deletion by measurement is legal only where the register is a function of what stays. Before MAIN it is not. After MAIN it is, but `v` is the divisor in every MAIN row, and MAIN is the peak. So deletion frees wires only at END, which does not set Q.

| Chassis | Q | One wire is worth | Toffoli budget at Q 36 / 35 / 34 / 33 for 52k | for 45k |
|---|---:|---:|---|---|
| Champion (1,476.25 + 234.99) | 36 | 48.9 | 1,209 / 1,251 / 1,294 / 1,341 | 1,015 / 1,051 / 1,089 / 1,129 |
| Public record | 36 | 46.5 | | |

Measured prices of one wire: +74.25 (23-wire head fold, Neon Round 3), +83 (`m = 7` at Q 36 to `m = 6` at Q 35, emitted), +197 (MAIN on one clean wire, my earlier measurement on the 39-wire line). Each is above break-even. The part of M6 I cannot kill is conditionally clean ancillas inside MAIN and the higher-order block: it must remove a clean wire for under 47 Toffolis in total, and nobody has priced it.

**M7 — verified numerics.** With the 26-bit word `Y` and `t = Y·c/2^36 − 1`, `n = c²(1+t)^-2` is recovered exactly at degree 3 (worst error 0.25 at `m = 7`, 0.32 at `m = 6`; degree 2 misses by 2.0 and 16.2). It needs `Y × d` (208 partial products), a 19-bit `t`, two truncated products of `t`, and a product by `d²` (352): about 900 forward ANDs out of place, against 736 for the entire emitted reverse pass, on far more than 36 wires. More basically, a circuit that inverts the forward map more cheaply is, run backwards, a cheaper forward map. The best forward and best backward costs are equal; asymmetry cannot beat twice the better of the two. The un-normalised word saves the `k` wires and adds a 10-bit wider word and two rotations.

## 4. Ranking and blueprint

### Ranking

1. **Direct division at Q 36 with stage-level work** (Council #1 consensus). The only route with every block emitted. Projected 58.1k.
2. **M6, clean-ancilla part only.** Open. Gate: one clean wire removed from MAIN for under 47 Toffolis.
3. **M9–M12 force multipliers.** Not audited here. Bounded by what they touch.
4. **M3.** It is direct division at `m = 10`: 72k–78k.
5. **M5.** Floor 63.9k, buildable above 350k.
6. **M2, M1, M7.** Each fails a counted test above.

### What is verified and what is projected

| Item | Status |
|---|---|
| `(s, r)` and `(v, r)` ranges, wire counts, wrap freedom | Verified, all inputs |
| Truncation errors, coefficient widths, quadratic address widths | Verified, all inputs (double-precision sweeps; finalists in exact uint64) |
| Margins and rotation charges of the single words in 1a and 2a | Verified with the verifier's integers and price formula; the words assume an ideal source for the stated bits |
| In-place root: 65 forward, 130 / 175 / 220 round trip | Verified by gate simulation on all 3,145,728 `M`, including phase debts |
| Modular doubling tick: `2k−1` each way | Verified exhaustively, `k = 6…11` |
| Lower bound `k−1` ANDs per radix-2 tick (minimum-degree extension) | Verified, `k = 4…7` |
| Window accumulator widths (carry 5 bits) and the window identity | Verified, all inputs |
| Preconditioning `eps` by number of factors | Verified by exhaustive menu search |
| `v` not recomputable before MAIN; recomputable from the result word | Verified, all inputs, with my own `m = 6, 7` arithmetic (floor-rounded `P` at 2⁻²⁶), not the lanes' emitters |
| All M3 and M5 scores, the M5 window Toffoli counts, the M7 product count | **Projected** from the models stated in each script |
| Root + centre in one recurrence saving 18–36 | **Projected**; depends on what the emitted CENTRE does |
| 58.1k for direct division with stage work | **Projected** by Council #1, not re-derived here |

### Blueprint

I have no architecture below 52k to offer, and I do not think one exists among M1–M7. What Round 2 should use:

* **A three-line filter for every remaining sheet.** (1) List the wires live at the phase kick: the 22 wires of `x`-information, `k`, and every register being rotated. None of the Tier S sheets counts `k` and its work register together. (2) Rotations equal rotated wires; each one beyond 33 costs about 7. (3) Multiplying or dividing a `p`-bit quantity by an `m`-bit one costs at least `p·m` ANDs each way, and the reverse pass pays again.
* **The budget.** Below 52k needs 1,209 Toffolis at Q 36 (267 fewer than the champion) or 1,294 at Q 34. Below 45k needs 1,015 at Q 36. The champion's forward pass holds about 740 ANDs; 45k at Q 36 allows about 510.
* **Stackables from this round**, all small: the rolling-carry forward adder with debts repaid by the reverse pass (full-ancilla price on two clean wires); the possible removal of CENTRE; accurate correction terms for 8–16 off the rotation charge.

Questions for the other chairs. For M2 and M4: where do the 22 wires of `x`, the `k` wires and the pole or residue registers sit at the kick? For M1: what is `B`'s wire at the final division? For M6: which register is deleted at which cut, and what is it a function of there?

## Resources and reproduction

Native Windows Python, one thread, no WSL, no GPU, no pools, no circuit files. Final peak working sets: `m3a` 141 MB, `m3a2` 125 MB, `m3b` 199 MB, `m3c` 30 MB, `m5a` 137 MB, `m5b` 30 MB, `x_audit` 77 MB, `x_m2_degree_bound` 33 MB. Three first runs exceeded the 250 MB cap before I fixed them (`m5a` 469 MB from one mapping per checker, `x_audit` 372 MB from concatenated keys, `m3b` 259 MB); the numbers did not change. No process other than my own was touched. Nothing is left running.

    cd scripts_fable
    python -B m3a_isqrt_numeric.py
    python -B m3a2_quadratic_and_finalists.py
    python -B m3b_isqrt_gates.py
    python -B x_audit_m1_m2_m6_m7.py
    python -B x_m2_degree_bound.py
    python -B m3c_roundtrip_pricing.py
    python -B m5a_bijection_numeric.py
    python -B m5b_window_pareto.py

Each writes a `*_results.json` next to itself. `m3c` and `m5b` read the others' results, so run them in this order.
