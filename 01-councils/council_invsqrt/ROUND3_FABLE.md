# Round 3 — Fable chair: tie-breaker and final vote

All counts below were run on all 3,133,452 inputs with Neon's real direct-division arithmetic (their `exp17` functions, unmodified). Scripts and receipts are in [`scripts_fable/`](scripts_fable/) (`r3_exp1`, `r3_exp1b`, `r3_exp2`, `r3_exp3`). Nothing was built or uploaded.

## Final consensus vote

**Primary build target: six-bit direct division at Q = 35 (DD6).** 26-row MAIN, #44-style data-assisted prefix (five head rows, one exceptional divisor), Neon's zero-collision cut-5 pair block with an arithmetic cubic tail, three scale wires as in #44, 32 dyadic rotations on the truncated word. No parked scale bits, no ternary tower, no divisor-only head.

**Backup: five-bit direct division at Q = 35 (DD5).** Same recipe, four head rows that all read one top wire, no exception.

**Rejected for the first build:** Contender A (DD4 L2 RPS-2 at Q = 34). Its higher-order map is not invertible without the divisor, and its higher-order block plus END need about 680 products against a gate of 368 to 456.

Projected scores, not circuits: the primary is 53.5k with Neon's higher-order price and 56.4k with my count of the same block. The backup is 52.8k and 57.1k. No candidate is established below 52,000.

## 1. Contender A: DD4 with a 9/4-scaled numerator and two parked bits

**Reversibility.** [`r3_exp3`](scripts_fable/r3_exp3_results.json) counts duplicate images of the higher-order map on the reachable values only.

| Map of P | m = 4 | m = 5 | m = 6 |
|---|---:|---:|---:|
| plain `2^27 + 2P + C(P)` | 0 | 0 | 0 |
| my Round 2 RPS-1, correction rounded to even | 17,423 | 14,036 | 6,255 |
| doubled 9/4 numerator, two bits parked (Contender A) | **15,262** | 12,136 | 5,318 |
| doubled 9/4 numerator, one bit parked | 0 | 0 | 0 |

Entries are distinct P that share an image with another P. Every map is injective once the divisor is given, which is what Astra's zero-alias count measures. But the higher-order block is an in-place map of P; with 15,262 collisions its inverse cannot be a function of the field alone. It would need a divisor-dependent decoder that nobody has designed or priced. The one-bit version is injective in P.

This also settles Neon's attack on my Round 2 vote: RPS-1 on a plain numerator is not P-injective. I withdraw Round 2 ranks 1 and 2.

**Size of the block** ([`r3_exp2`](scripts_fable/r3_exp2_results.json)):

| m | Polynomial degree of C(u) for ±0.9 N-LSB | Square, pair bits at cut 5 / 4 | Tail range, N-LSB | Tail as a product | Piecewise-linear tail |
|---:|---:|---:|---|---:|---:|
| 4 | **5** | 100 / 90 | ±9,400 | 15 × 15 bits, 147 partial products | 227 segments, 15 + 10 bits |
| 5 | 4 | 81 / 72 | ±1,230 | 12 × 12, 99 | 94 segments, 12 + 8 bits |
| 6 | 3 | 64 / 56 | ±157 | 9 × 9, 60 | 48 segments, 9 + 6 bits |

For DD4 the forward count is about 90 pair cells, 147 tail products and 19 for the 9/8 self-add, 256 in all. At Neon's own round-trip ratio (97/47) plus 24 for the lift that is **about 550 products**, and the tail needs two 15-bit operands on wires where four are clean. END is 126 in V30 and 168 in #44, before the tower's index preparation and the late increment.

| | Gate at 52k | Gate at 55k | Needed |
|---|---:|---:|---:|
| Astra's ledger (head 124.25) | 368 | 456 | about 677 |
| With the cheap prefix found below (about 50) | 442 | 530 | about 677 |

Contender A misses the 55k gate by about 150 products and scores about 60.0k on these counts (62.5k with Astra's generic head).

**One useful result for A.** It does not need the 124-product divisor-only head. On the doubled numerator at F = 26 every head row is decided by the divisor and one visible top wire (`r3_exp1`), so a #44-style prefix works there.

## 2. Contender B: can the head be cheap?

**A divisor-only head has no cheap form at two clean wires.** The head digits are dense Boolean functions of the divisor: 16 to 32 ANF monomials of degree 5 per digit at m = 5 (17 values), 32 to 64 of degree 6 at m = 6, 62 to 128 of degree 7 at m = 7. Generic cost therefore grows like m·2^m, which is what Astra measured (64, 204, 900 for the direction functions). The structured alternative, a small division of a constant by d, costs about 100 to 210 products but needs m + 3 scratch wires. So Astra's 284.5 and 1,003.75 are not far from what that route can do at Q = 34.

**A standard prefix is available one wire wider, and for DD4 at no extra width.** [`r3_exp1`](scripts_fable/r3_exp1_results.json) runs the true non-restoring head rows and asks how many visible top bits of the F-wire field decide each sign, given the divisor.

| m | Field F | Q with 3 scale wires | Head rows | Verdict |
|---:|---:|---:|---|---|
| 7 | 24 | 36 | 2 divisor-only, 3 read one top wire | #44 and V30 |
| 6 | 25 | 36 | 2 divisor-only, 2 read one top wire | clean |
| 6 | **24** | **35** | as above, plus one row that needs 5 top bits for the single divisor d = 147 | **one exception** |
| 6 | 23 | 34 | sixth row undecidable from 6 top bits | needs the divisor-only head |
| 5 | **25** | **35** | 2 divisor-only, 2 read one top wire | clean |
| 5 | 24 | 34 | fifth row undecidable | needs the divisor-only head |
| 4 | **25** | **34** | 2 divisor-only, 2 read one top wire | clean |

* DD6 at Q = 35: only 7 of 64 divisors have a data-dependent sign in row 15. Six are settled by the top wire. The seventh is d = 147, covering 15,984 inputs, and five top bits settle it ([`r3_exp1b`](scripts_fable/r3_exp1b_results.json)). That is an equality test on six divisor bits and a short threshold, about 10 products each way. After the five rows the remainder fits the 24-wire field.
* DD5 at Q = 34 does not exist with a standard prefix. Neon's P1a therefore either pays the divisor-only head or moves to Q = 35.
* Neon's "DD6 at Q = 35 with zero fold" holds only with the exception row. With the four clean rows alone it is Q = 36.
* A wire is worth about 46 products. The standard prefix beats the divisor-only head at m = 5 and m = 6 by a wide margin.

## 3. Ledger

Stage costs are Neon's ledgers with 26 MAIN rows; "my HO" replaces their higher-order price with the count of section 1 (pairs plus arithmetic tail, round trip, plus lift). Rotation charges are my Round 2 measurements on the truncated 32-rotation word.

| Candidate | Q | Rotations | Toffolis, Neon HO | Score | Toffolis, my HO | Score |
|---|---:|---:|---:|---:|---:|---:|
| **DD6, exception prefix** | 35 | 226.75 | 1,300.4 | **53,459** | 1,383.7 | **56,374** |
| DD5, clean prefix | 35 | 228.32 | 1,279.0 | 52,765 | 1,402.6 | 57,091 |
| DD4, clean prefix, no parking | 34 | 224.33 | 1,327.2 | 52,760 | 1,424.6 | 56,072 |
| DD6, clean prefix | 36 | 226.75 | 1,278.4 | 54,194 | 1,361.7 | 57,193 |
| Contender A, cheap prefix | 34 | 217.46 | | | 1,547.2 | 59,998 |

Higher-order prices used: 196.1 / 271.2 / 435.4 (Neon) and 279 / 395 / 533 (mine) for m = 6 / 5 / 4. The three clean candidates are within 1,000 points of each other under either price, and their order flips with it. That is why the vote is decided by risk:

* **DD6 has the smallest unfunded block**: degree 3, a 9 × 9 tail, error [−1, 2], and the largest clean bank (5 wires in the divider tails, 6 at HO, by Neon's audit). Its only new piece is the d = 147 exception.
* **DD5 has the simplest prefix** but a degree-4 tail of ±1,230 that no one has built within five clean wires.
* **DD4 has the cheapest rows and the best rotation charge**, and a degree-5 tail of ±9,400. It is the research line, not the first build.

## 4. Build gates for the primary

1. Prefix: emit the five head rows with the d = 147 exception and replay all inputs. Fall back to Q = 36 with four clean rows if it costs more than about 45 products.
2. Higher order: cut-5 pairs plus an arithmetic 9 × 9 tail, inverse a function of the field alone, at most about 280 round trip.
3. END: #44's router, with the lowest rotation dropped.
4. Then the three official salts.

Parking a scale bit can return later only in the doubled one-bit form, which is injective in P, and only where the extra row does not cost the wire it saves.
