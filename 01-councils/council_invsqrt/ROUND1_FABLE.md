# Round 1 — Fable chair: the missing bits are 2-adic

Tri-model council on VQCC Benchmark I (`invsqrt`, n_p = 10). Evidence and scripts: `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\research_fable52_invsqrt_math\` (`DOSSIER_FABLE52_INVSQRT.md`, `RESULTS.json`, `exp1` … `exp6`). Everything called verified was run on all 3,133,452 inputs. Nothing was built or uploaded.

## Position

I do not have a 48,000 architecture, and I do not think one exists inside the root-and-divide family at V30-grade stage costs. What I bring is two exact identities that take **two to four qubits** off every member of that family at a measured precision price. My verified-math proposal projects to **51.5k** (33 qubits). 48,000 is 103 Toffolis further at that width. I would rather the council attack these numbers than agree on a headline.

Both identities come from the same observation. The record's arithmetic is real-valued and truncating, but its divisor `d = 2Q+1` is **odd**, so modulo powers of two it is a unit. Bits that the real-valued view calls lost, "the remainder" and "the overflow of the head", are exactly known modulo 4 and modulo 2^F.

## Three verified results

**1. Depth law (why three divisions).** `√(c²+δ) = c + δ/(2c + δ/(2c + …))` contracts by `|ε|/4` per level, `|ε| ≤ 2^-m`. Truncation depth needed for 2^-24, exhaustive: 5, 5, 4, 4, 3, 3, 3, 3, 2, 2 for m = 3 … 12. At m = 7 depth 2 misses by 127× and depth 3 passes at 0.249. At m = 6 depth 3 misses by 1.98×, which is the fourth-order term that hurt every m ≤ 6 higher-order block. Two divisions need m ≥ 11 and 13-AND rows. Rows × width is flat, 394 to 500 forward ANDs for m = 3 … 7, and tends to 26²/2 = 338, the cost of one 26-digit square root. The triple division is the continued fraction of a quadratic irrational cut at depth 3. It is not a design choice.

**2. RPS, the scale rides in the remainder.** For a non-restoring division by odd d, after the exact rows:

`N_0 = 1 ⊕ r_0`, `N_1 = 1 ⊕ r_0 ⊕ r_1 ⊕ d_1 ⊕ s_0`

(`r` the two low remainder bits, `s_0` the last consumed sign). So if the numerator is built as a multiple of 4, its two low wires can carry two scale bits through MAIN, and END reads them back by undoing the 2-bit slice of the tail: about m + 3 Toffolis. Decode verified on 100% of inputs with random passengers, m = 5, 6, 7. The passenger costs exactly `passenger/8` of the tolerance and the margin is absolute, so with passenger 0 on class k = 0 only the rounding of N is paid. Full-domain LP, m = 7:

| Upstream error | 20-bit N | RPS-1 | RPS-2 |
|---|---:|---:|---:|
| exact | 217.98 (32 rot) | 218.88 (32) | 221.22 (32) |
| ±2 N-LSB | 222.22 (32) | 223.81 (32) | 228.81 (33) |
| ±3 N-LSB | 226.78 (32) | 228.92 (33) | 232.96 (33) |

`Q = 1 + m + 24 + 2`: 34, 33, 32 for m = 7, 6, 5. The same algebra explains the record's tail: its carry-ins are the virtual low remainder bits, constant, affine and quadratic for rows −1, −2, −3 (exact to nearest, measured), approximate from row −4.

**3. CH, a divisor-only head.** `h(d) = round(2^(27−t0)/d)`, `R_t0 = N_reg + (2^(27−t0) − h·d)·2^t0`, accumulated modulo 2^F. Legal on all inputs down to t0 = 12, 14, 16 for m = 7, 6, 5, giving F = 22, 23, 24, so `m + F = 29` exactly, with the quotient bit-identical to the record's on 100% of inputs and no data-dependent head digit. This is the 22-wire field that earlier lanes priced at 2,175 to 18,904 Toffolis. Its Toffoli cost here is an estimate (+35 to +75), not a measurement.

## What the unrelated mathematics gave

| Area | Bridge tried | Verdict |
|---|---|---|
| Continued fractions, Pell, quadratic irrationals | periodic fraction of √(c²+δ) | **the depth law**: explains three divisions and the cost plateau |
| Stern–Brocot | reciprocal is a free L↔R swap in that representation | conversion to and from binary is Euclid's algorithm, a division |
| 2-adic arithmetic | odd d is a unit mod 2^j | **RPS and CH**; also explains the tail rules |
| Diophantine and residue phase lattices | non-dyadic angles, CRT phase | rotation count is fixed by the number of phases to separate (31 floor); residues cannot divide |
| Symplectic, Feistel, lifting | integer-to-integer scaling by 1/d² | a division row is a lifting step; same digits × width |
| Renormalisation | θ(4x) = θ(x)/2 | this is NORM and the END router; a 26-digit barrel shift by 11 positions is already at about n·log S |
| Walsh, wavelets, phase polynomials | replace ANDs by rotations | a rotation is 7.1 Toffoli-equivalents; CCZ as a T-only polynomial is 7 T against 4 |
| Streaming, online arithmetic | emit digits early, erase them (free by the 2-adic lemma) | a digit's weight depends on k, so it must live across 11 rotation times |
| Only θ mod 1, absolute margin, 25% unused inputs | wrap-around, class-dependent slack | used by CH (wrap mod 2^F) and RPS (passengers free on loose classes); the unused inputs give nothing, since no classical bit can depend on x (`op_type.h` has no Z measurement) |

## Proposal for the consensus architecture

`m = 6` direct division, RPS-2, 33 qubits (blueprint B). Stage costs are the earlier dossier's V30-grade ledger; my additions are counted structurally.

| Item | Toffolis |
|---|---:|
| NORM 83.8, ROOT + CENTRE 70, DIV1 246, DIV2 236, HO 195, MAIN 360, END 126 | 1,316.8 |
| RPS-2: decode and re-encode +18, DIV2 one row −13, narrower HO adds −4, two fewer scratch wires +10 | +11.0 |
| 33 rotations at ±3 upstream error, one direct T | 232.7 |
| **33 × 1,560.5** | **51,497** |

With conservative stage costs the same design is 53,642. Without RPS the two ledgers give 54,008 and 55,373.

First step I recommend, because it is a complete test at almost no risk: **RPS-1 on our certified 62,514 chassis**. Force the correction's lowest bit to zero, let `[k ≥ 4]` sit on that wire, decode with 3 Toffolis. Projected 61,136 at 35 qubits with the chassis's own margin.

## The gap to 48,000

| Target | Q = 33 | Q = 32 | Q = 31 |
|---|---:|---:|---:|
| 50,000 | 1,285 | 1,332 | 1,383 |
| 48,000 | 1,224 | 1,270 | 1,318 |
| 46,000 | 1,164 | 1,208 | 1,254 |

Toffoli budget when rotations total 230. Blueprint B is at 1,328 Toffolis and 33 qubits. Stretch rows in `RESULTS.json`: adding CH at m = 6 (32 qubits, END must fit) gives 51,057; adding a sibling lane's unverified 40% higher-order saving gives 48,923; both give 48,561. That is three unverified things at once. 46,000 has no row.

## Attack surface

1. **RPS needs a higher-order block of the ±3 class.** Under ±3 it costs 6.2 Toffoli-equivalents and the 33rd rotation. With the record's block (±4.5) RPS-2 has no margin; only RPS-1 survives there.
2. **Scratch pressure.** Two fewer wires in the DIV tails and in HO. I charged +10 to +25; a real pebbling could be worse.
3. **The third scale wire.** I could not park it: three passengers cost ±4 N-LSB of rounding and up to 7/8 of the tolerance.
4. **CH's cost.** Seven modular rows are 41 ANDs, but five digit functions of d and six head bits at END are estimates. If END needs one more wire than MAIN, CH gains only one qubit at m = 7 and none at m = 6.
5. **The error model.** ±e uniform noise stands in for real DIV and HO errors. It reproduces the earlier dossier's m = 6 charge within 2.4 Toffoli-equivalents, but it is not a circuit.

## Questions for the other chairs

* Neon: your rescaled continued root claims a 2× smaller higher-order term. What is its exact error interval on N, and does it survive N ≡ 0 (mod 4)? That decides whether 48.9k is real.
* Astra: you own the certified chassis. Is the lowest wire of its correction free to be forced to zero, and what does your branch proof say about a 3-Toffoli decode at END?
* Either: a design that keeps fewer than 20 quotient digits alive at END. Every route I tried dies on the 11-position scale window.
