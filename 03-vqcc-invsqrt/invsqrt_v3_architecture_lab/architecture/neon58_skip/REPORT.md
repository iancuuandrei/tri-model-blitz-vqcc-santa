# Skip-Carry Arithmetic on Q36 `fusion36` — Rigorous Challenge, Original Extensions & Verified Drop-In Implementation

## 1. Executive Summary & Measured Conclusions

We audited every arithmetic row in the Q36 control `architecture/chair/fusion36` (`Q = 36`, `expected_toffolis = 1422.0`, `phase_eq = 238.8844426`, `score = 59791.839933`, KMB `117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2`), rigorously challenged Theorem 3 (`Bit-0/1 HMR+CCZ Skip-Carry Adder`, `THEOREM_LAB_A_REPORT.md` lines 79–90), developed four original extensions, and delivered a verified drop-in KMB upgrade under `architecture/neon58_skip/`.

### Headline Results

| Metric | Control (`chair/fusion36`) | Upgraded (`neon58_skip`) | Delta |
|---|---:|---:|---:|
| Qubits (`Q`) | `36` | **`36`** | `0` |
| Expected Toffolis (`A`) | `1422.0000` | **`1421.0000`** | **`-1.0000`** |
| Rotation + direct-T charge | `238.884443` | `238.884443` | `0.000000` |
| Analytical Score `Q * C` | `59791.839933` | **`59755.839933`** | **`-36.000000`** |
| Static product gates (`CCX/CCZ/CSWAP`) | `1554` | **`1552`** | **`-2`** |
| Expected `CCX` / `CSWAP` / `CCZ` | `1309.25 / 83.00 / 29.75` | **`1299.25 / 83.00 / 38.75`** | `-10.0 / 0 / +9.0` |
| Total `HMR` measurements | `1222` | **`1202`** | **`-20`** |
| Total KMX operations | `22002` | **`21843`** | **`-159`** |
| KMB binary size (bytes) | `200679` | **`199060`** | **`-1619`** |
| Post-hoc `affine_rewrites` needed | `6` | **`2`** | **`-4`** |
| `invsqrt.kmb` SHA-256 | `117e7a3c...4efbbf2` | **`df43e6992f94bb2a46a7192a71eaf728d7d7718096f69abb35ed99cf1b36e06a`** | New KMB |
| `invsqrt.kmx` SHA-256 | `5a15e0e3...fd2faf20` | **`fa5c7d70eacc9942c314a9fa9bdd5e0d1da73b39835e79a679691eb6a6d8f656`** | New KMX |

### Why `< 58,000` Cannot Be Reached by Skip-Carry Arithmetic Alone at `Q = 36`
Clearing `58,000` at `Q = 36` with unchanged phase charge (`238.884443`) requires **`-49.774` net Toffolis** (`A < 1372.226`). Our complete audit proves two hard facts:
1. **Why the "0.5 Toffoli per row" Theorem 3 estimate fails on `fusion36`:** Theorem 3 compares a 2-ancilla self-contained adder (`2n - 4.5` Tof) against a 2-ancilla Cuccaro/Takahashi hybrid (`2n - 4` Tof). **`fusion36` invokes `NW.hybrid_add` ZERO times.** Instead, its forward pass (`NW.fwd`) already pays `L + 1` (`1.0` Tof/carry via rolling 2-wire carry + immediate `HMR`), and its reverse pass (`NW.game_add`) **already prices Theorem 3's cubic `HMR + CCZ` carry-skipping identity via `pay2`** (`vendor/invsqrt_fc_narrow.py:536-550`) combined with `CREDIT` (`BIT_STORE0`) cascades.
2. **Exact single-row optimality proof (`exact_pebble_dp.py`):** Across the entire `fusion36` circuit, total reverse checkpointing overhead above the `L + 1` ripple lower bound is **`57.50` Toffolis** (`13.50 DIV1 + 2.25 FIVE + 1.50 LIFT + 5.25 BM_HEAD + 29.25 BM + 5.75 BM_TAIL`). Our exact Dijkstra/DP solver over all single-row carry-pebbling schedules—allowing `pay2`, multi-level `CREDIT`, inline `HMR + pay2`, and recursive ghosting—proves **`fusion36` already hits the exact global single-row minimum (`delta = 0.000`) on 100% of `(L, C)` pairs occurring in the control** (including `10.25` for `L=7, C=3`, which we also prove analytically via a tight superlinear lower bound $\text{ovh}(\frac{C(C+1)}{2}+1, C) \ge \frac{1}{2}(L-C) + \frac{1}{4}$).
3. **Where real savings beyond existing paths DO exist:** Combining **free affine pre-addition target bits** with **early target-wire release** and our **generalized live-wire `cin` Theorem 3 `HMR + CCZ` erasure** simultaneously shifts `(L, C) -> (L - 1, C + 1)` (`-1.00` checkpoint overhead) while paying only `+0.50` Tof for `HMR + CCZ`, netting **`-0.50` Tof on `DIV1 j=6`** and **`-0.50` Tof on `DIV1 j=7`** (`-1.00` net Toffoli, `-36.0` score, `-20` HMRs, `-159` gates) while keeping cross-row `cross` settlement at `0.00` Tof. Reaching `< 58,000` therefore requires structural changes outside single-row carry pebbling (e.g., fewer qubits `Q <= 35` or a lower-division-width/lower-rotation approximation architecture).

---

## 2. Complete Control Row-Signature Inventory (`fusion36`)

Extracted directly from `audit_rows.py` (`row_inventory.json`): **8 `A.add` calls**, **49 `c.rows`**, and **77 `NW.game_add` calls** (`0` calls to `NW.hybrid_add`).

### 2.1 Stage-by-Stage Control vs. Upgraded Cost Table

| Stage | Entry Q | Peak Q | Control Fwd | Control Rev | Control Removed | Control Total | Upgraded Fwd | Upgraded Rev | Upgraded Removed | Upgraded Total | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NORM` | 22 | 36 | 52.00 | 42.75 | 0 | 94.75 | 52.00 | 42.75 | 0 | 94.75 | 0.00 |
| `ROOT` | 27 | 36 | 35.00 | 35.00 | 0 | 70.00 | 35.00 | 35.00 | 0 | 70.00 | 0.00 |
| `CENTRE` | 27 | 36 | 9.00 | 9.00 | 0 | 18.00 | 9.00 | 9.00 | 0 | 18.00 | 0.00 |
| **`DIV1`** | 27 | 36 | 149.00 | 177.50 | 5 | **321.50** | 149.00 | **172.50** | **1** | **320.50** | **`-1.00`** |
| `FOLD_K` | 30 | 36 | 0.00 | 9.00 | 0 | 9.00 | 0.00 | 9.00 | 0 | 9.00 | 0.00 |
| `DIV2` | 28 | 36 | 122.00 | 122.00 | 1 | 243.00 | 122.00 | 122.00 | 1 | 243.00 | 0.00 |
| `FIVE` | 29 | 36 | 43.00 | 41.25 | 0 | 84.25 | 43.00 | 41.25 | 0 | 84.25 | 0.00 |
| `LIFT` | 31 | 36 | 13.00 | 13.75 | 0 | 26.75 | 13.00 | 13.75 | 0 | 26.75 | 0.00 |
| `RECOVER` | 31 | 36 | 0.00 | 8.00 | 0 | 8.00 | 0.00 | 8.00 | 0 | 8.00 | 0.00 |
| `BM_HEAD` | 30 | 36 | 47.00 | 55.25 | 0 | 102.25 | 47.00 | 55.25 | 0 | 102.25 | 0.00 |
| `BM` | 34 | 36 | 104.00 | 133.25 | 0 | 237.25 | 104.00 | 133.25 | 0 | 237.25 | 0.00 |
| `BM_TAIL` | 34 | 36 | 35.00 | 40.75 | 0 | 75.75 | 35.00 | 40.75 | 0 | 75.75 | 0.00 |
| `END` | 34 | 36 | 131.50 | 0.00 | 0 | 131.50 | 131.50 | 0.00 | 0 | 131.50 | 0.00 |
| **TOTAL** | — | **36** | **740.50** | **687.50** | **6** | **1422.00** | **740.50** | **682.50** | **2** | **1421.00** | **`-1.00`** |

### 2.2 Every Control Row with Non-Zero Checkpointing Overhead (`57.50` Tof Total)

| Stage | Row(s) | `n` | `F` | `L` | `C` | `cin` type | `L+1` | Control `rT` | Overhead | Single-Row Opt (`exact_pebble_dp`) | New `rT` |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `DIV1` | `j=6` (1 row) | 11 (inner) | 0 | 9 | 7 | live (`c1`, affine!) | 10 | 11.00* | +1.00 | 11.00 (fixed `L,C`) | **`10.50`** (`-0.50`) |
| `DIV1` | `j=7` (1 row) | 11 (inner) | 0 | 9 | 5 | live (`c3`, affine!) | 10 | 12.00* | +2.00 | 12.00 (fixed `L,C`) | **`11.50`** (`-0.50`) |
| `DIV1` | `j=8..13` (6 rows) | 13..8 | 0 | 11..6 | 5 | live (`sig`) | 12..7 | 15.0..7.5 | +10.50 | 15.0..7.5 (`+0.000`) | 15.0..7.5 (`pay2` on) |
| `FIVE` | `last_word` (4 br.) | 8 / 7 | 0 | 6 / 5 | 3 | live (`x`) | 6 / 6 | 7.5 / 7.0 (avg 7.25) | +1.25 | 7.5 / 7.0 (`+0.000`) | 7.25 |
| `FIVE` | rows `2, 1` (`m8=1`) | 9 | 0 | 7 | 5 | live (`maj`) | 7 | 8.00 (avg 7.00) | +1.00 | 8.00 (`+0.000`) | 7.00 |
| `LIFT` | upper 8-bit (1 row) | 8 | 0 | 6 | 3 | live (`c3`) | 7 | 8.50 | +1.50 | 8.50 (`+0.000`) | 8.50 |
| `BM_HEAD` | `t=13` (1 row) | 10 | 1 | 7 | 3 | `None` (`src[0]=1`) | 8 | 10.25 | +2.25 | 10.25 (`+0.000`) | 10.25 |
| `BM_HEAD` | `t=14,15,16` (3 rows) | 9,8,7 | 1 | 6,5,4 | 3 | `None` (`src[0]=1`) | 7,6,5 | 8.5, 7.0, 5.5 | +3.00 | 8.5, 7.0, 5.5 (`+0.000`) | 8.5, 7.0, 5.5 |
| `BM` | `t=12..0` (13 rows) | 10 | 1 | 7 | 3 | `None` (`src[0]=1`) | 8 | 10.25 x 13 | +29.25 | 10.25 (`+0.000`) | 10.25 x 13 |
| `BM_TAIL` | `j=1` (1 row) | 9 | 0 | 7 | 3 | live (`reg[9]`) | 8 | 10.25 | +2.25 | 10.25 (`+0.000`) | 10.25 |
| `BM_TAIL` | `j=2,3,4` (3 rows) | 8,8,6 | 0 | 6,6,4 | 3 | live (`reg`/`v`) | 7,7,5 | 8.5, 8.5, 5.5 | +3.50 | 8.5, 8.5, 5.5 (`+0.000`) | 8.5, 8.5, 5.5 |

*\*After post-hoc `affine_erase` (`12.0 -> 11.0` on `j=6`, `15.0 -> 12.0` on `j=7`). Zero-overhead rows: `ROOT` (7 rows, `A.add`), `CENTRE` (1 row, `A.add`), `DIV1 j=1..5` & `j=14..17`, all `DIV2` rows (`C >= L`), `FIVE` rows `4, 3`, `BM_TAIL j=5,6,7`.*

---

## 3. Challenge to Theorem 3 (`THEOREM_LAB_A_REPORT.md` Lines 79–90)

### 3.1 Exact Verification of Theorem 3 & Why the `0.5 T/row` Claim Fails on `fusion36`
We implemented Theorem 3 and tested it directly on `fusion36`'s `Tape`/`Sim` (`challenge_thm3.py`) across all widths `n in {4,5,6,7,8,9,10,12}` and ancilla pools `C in {2,3,5}`, confirming **0 state mismatches and 0 HMR sign mismatches**.

| Mode | `n` | `C` | `NW.hybrid_add` | `thm3_skip` (hybrid core) | `thm3 - hybrid` | `fusion36` `NW.game_add` | `thm3 - f36` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `const_cin0` | 8 | 2 | 13.00 | 11.50 | `-1.50` | — | — |
| `const_cin0` | 10 | 3 | 16.00 | 14.50 | `-1.50` | — | — |
| `live_cin` | 8 | 3 | 11.00 | 10.50 | `-0.50` | — | — |
| `live_cin_with_debts` | 6 | 3 | 7.00 | 6.50 | `-0.50` | **5.50** | **`+1.00`** |
| `live_cin_with_debts` | 8 | 3 | 11.00 | 10.50 | `-0.50` | **8.50** | **`+2.00`** |
| `live_cin_with_debts` | 10 | 3 | 15.00 | 14.50 | `-0.50` | **12.00** | **`+2.50`** |
| `live_cin_with_debts` | 12 | 3 | 19.00 | 18.50 | `-0.50` | **16.625** | **`+1.875`** |

**Four concrete reasons Theorem 3's `-0.5 T/row` (`~18 T`) projection fails on `fusion36`:**
1. **Wrong baseline architecture:** Theorem 3 reduces `2n - 4` (2-ancilla Cuccaro/Takahashi hybrid) to `2n - 4.5`. `fusion36` never runs Cuccaro/Takahashi (`0` calls to `NW.hybrid_add`): forward is `NW.fwd` (`L + 1` Tof, rolling 2 wires), and reverse is `NW.game_add` (`L + 1 + ovh`, strictly beating `2n - 4.5` by `1.0–2.5` Tof/row).
2. **Already priced in `pay2`:** `NW.game_add`'s `pay2(r, g)` (`invsqrt_fc_narrow.py:536-550`) already implements the exact `s`-form cubic `HMR + CCZ` identity $c_{r} = c_{r-2} \oplus (a_{r-1} \oplus c_{r-2})(a_{r-1} \oplus s_{r-1}) \oplus (a_{r-2} \oplus c_{r-2})(a_{r-2} \oplus s_{r-2})(1 \oplus a_{r-1} \oplus s_{r-1})$. Replacing `cand_compute(c_{g-1}) + repay(g) + cand_erase(c_{g-1})` (`0.5` Tof) with `pay2(g)` (`0.5` Tof) saves a wire during repair, not `0.5` Toffoli.
3. **Hypothesis mismatch on `cin` and `src[0]`:** Every constant-`cin` row in `fusion36` (`ROOT`, `CENTRE`, `DIV1 j=1,2`, `DIV2 j=1..9`, `BM_HEAD`, `BM`) has `src[0] = ONE, cin = None`, where carry `c_1 = alias(b_0)` is **already free (`F = 1`, 0 ANDs, 0 wires)**. Conversely, every row with `F = 0` (`DIV1 j=3..17`, `DIV2 j=10..17`, `FIVE`, `LIFT`, `BM_TAIL`) has a **non-constant live-wire `cin`**.
4. **Tight carry-pebbling lower bound (`exact_pebble_dp.py`):** For generic independent carries with `L` carries in `C` wires:
   - When $L \le C(C+1)/2$, $\text{ovh}(L, C) \ge \frac{1}{2}(L - C)$ (achieved by `fusion36` on every row in `DIV1`, `FIVE`, `LIFT`, `BM_HEAD t=14..16`, `BM_TAIL j=2..4`).
   - When $L = C(C+1)/2 + 1$ (specifically `L = 7, C = 3` across all 15 rows of `BM` + `BM_HEAD t=13` + `BM_TAIL j=1`), at least one carry must be ghosted prior to `top()`, forcing a shared-anchor pair with offset $\ge 2$ and proving $\text{ovh}(7, 3) \ge \frac{1}{2}(7 - 3) + \frac{1}{4} = 2.25$ (`10.25` Tof total), which `fusion36` already achieves!
   - *(Note: `exact_pebble_dp.py` DID discover new optimal schedules strictly beating `NW.plan` for regimes outside `Q=36`: `(L=5, C=2): 8.625 -> 8.125`, `(L=6, C=2): inf -> 10.3125`, `(L=7, C=2): inf -> 12.78125`, and `(L=9, C=3): 14.25 -> 13.75` — useful if future work compresses to `Q=35`.)*

---

## 4. Original Extensions Developed & Tested

### Extension A: Generalized Theorem 3 `HMR + CCZ` for Non-Constant Live-Wire `cin`
For arbitrary live wire $c_0$ (or `None`/`ONE`), let $b_1' = b_1 \oplus c_1$ after computing $c_2 = \operatorname{MAJ}(a_1, b_1, c_1)$ and erasing $c_1 = c_0 \oplus (a_0 \oplus c_0)(b_0 \oplus c_0)$ via `and_erase` (`0` Tof):
$$c_2 = c_0 \oplus (b_1' \land c_0) \oplus (a_1 \land b_1') \oplus \big(\neg b_1' \land (a_0 \oplus c_0) \land (b_0 \oplus c_0)\big).$$
Under `m2 = HMR(w2)`, the first three terms are Clifford (`Z(c0)`, `CZ(b1', c0)`, `CZ(a1, b1')` = `0` Tof) and the fourth is **1 conditioned `CCZ` (`0.50` Tof, `0` extra qubits)** using basis CNOTs `_form_b`. Verified in `challenge_thm3.py` for `n = 4..12`, `C = 2, 3, 5` with 0 state/sign errors.

### Extension B: Adjacent Forward Measurement Debts & Exact Net-Gain Law
Paying adjacent debts `debts[1]`, `debts[2]` via `Z(w1, debts[1])` before `and_erase(w1)` and `Z(w2, debts[2])` before the upper adder costs `0` Tof (`challenge_thm3.py`, mode `live_cin_with_debts`). Moreover, for a **quadratic `cin` ancilla** `cin = L_0 ^ (L_1 & L_2)` (such as `x = s ^ (A & D)` in `FIVE last_word` or `fold_maj_a/b` in `FIVE` rows 1–2), erasing `cin` right after `c_1` yields the cubic erasure identity:
$$c_1 = L_0 \oplus (L_1 \land L_2) \oplus (a_0 \oplus L_0)(a_0 \oplus s_0) \oplus \big(L_1 \land L_2 \land (a_0 \oplus s_0)\big)$$
(`1` `CCZ if m1` = `+0.50` Tof). We proved the **Exact Net-Gain Condition**:
- Shifting `(L, C) -> (L - 1, C)` saves $\Delta_{\text{ovh}} = \text{ovh}(L, C) - \text{ovh}(L - 1, C) = 0.50$ Tof in the linear regime $L \le C(C+1)/2$ -> exact `0.00` tie on `FIVE` rows `1, 2` and `last_word`.
- **Simultaneously shifting `(L, C) -> (L - 1, C + 1)` saves `1.00` Tof while `HMR + CCZ` costs `0.50` Tof -> strict `-0.50` Tof net saving!**

### Extension C: Free Affine Target/Carry Release + Live-Wire `HMR + CCZ` (Implemented in `front.py`!)
Scanning every `NW.fwd` row across `fusion36` (`find_all_affine_free.py`, `probe_deep.py`) revealed exact algebraic identities (valid on all $2^{22}$ inputs) for pre-addition target bits in `DIV1 j=6` and `DIV1 j=7` that were previously only patched post-hoc by `affine_erase.py` (which saved the `CCX`s but **still wasted the carry wires**):

1. **`DIV1 j=6` (`undo_div1_j6`, `front.py`): `-0.50` Tof net (`11.00 -> 10.50`)**
   - Pre-add values (inside frame + `neg`): `pre_0 = q9 ^ q10 ^ q11` (`tgt[0] = r[-3]`), `pre_1 = 1 ^ q9 ^ q11 ^ q12` (`tgt[1] = r[-2]`).
   - Instead of allocating a wire for `c1`: restore & free `tgt[0]` (`free: 7 -> 8`), transform `tgt[1]` in-place to `c1` (`0` Tof, `0` wires), pay `d6[1]`, compute `w_c2 = MAJ(bits[1], pre_1, c1)` (`1` `ANDC`), pay `d6[2]`, **pay `cross` for `0` Tof while both `c1` (`tgt[1]`) and `c2` (`w_c2`) are live**, erase `c1` on `tgt[1]` via `HMR + CZ` (`c1 = cin ^ (bits[0] ^ cin)(s5 ^ s4)`, `0` Tof!) and **free `tgt[1]` (`C = 8` for `L = 8`!)**.
   - `NW.game_add(L=8, C=8)` runs at **`9.00` Tof (`0.00` overhead, down from `11.00`)**.
   - Erase `w_c2` via generalized live-wire Theorem 3 `HMR + CCZ` (`c2 = MAJ(B, P, cin) ^ (B ^ P)(bits[0] ^ cin)(s5 ^ s4)`, disjoint pivots `(bits[1], bits[0], s5)` -> **`0.50` Tof**).
   - Total: `1.00 + 9.00 + 0.50 = 10.50` Tof (vs `11.00` in control -> **`-0.50` Tof net**!).

2. **`DIV1 j=7` (`undo_div1_j7`, `front.py`): `-0.50` Tof net (`12.00 -> 11.50`)**
   - Pre-add values (inside frame + `neg` + `flip`): `pre_1 = q8 ^ q9 ^ pre_0` (`rm5`), `pre_2 = q8 ^ q9 ^ q11` (`rm4`), `pre_3 = q8 ^ q9 ^ pre_0 ^ q11 ^ q12` (`rm3`).
   - Transform `rm5` in-place to `c1`, pay `d7[1]`, erase via `HMR + CZ` (`0` Tof) & free `rm5` (`free: 5 -> 6`).
   - Transform `rm4` in-place to `c2` (kept on `rm4`), pay `d7[2]`; transform `rm3` in-place to `c3`, pay `d7[3]`.
   - Compute `w_c4 = MAJ(src_f[3], pre_3, c3)` (`1` `ANDC`), pay `d7[4]`, then **erase `c3` on `rm3` using `c2` on `rm4` (`and_erase`, `0` Tof) & free `rm3` (`C = 6` for `L = 8`!)**.
   - `NW.game_add(L=8, C=6)` runs at **`10.00` Tof** (down from `12.00` at `L=9, C=5`).
   - Erase `w_c4` directly from `c2` on `rm4` via generalized Theorem 3 `HMR + CCZ` (`c4 = MAJ(src_f[3], pre_3, rm4) ^ (src_f[3] ^ pre_3)(src_f[2] ^ rm4)(pre_2 ^ rm4)`, disjoint pivots `(src_f[3], src_f[2], a)` -> **`0.50` Tof**).
   - Erase `c2` on `rm4` via `HMR(rm4, cross)` (`0` Tof, paid in `j=6`).
   - Total: `1.00 + 10.00 + 0.50 = 11.50` Tof (vs `12.00` in control -> **`-0.50` Tof net**!).

3. **Enabling `pay2` in `DIV1` (`vendor/invsqrt_fc_narrow.py:645`):**
   - Replaces 20 `CANDC + CANDE` repair triples in `DIV1 j=8..13` with 0-ancilla `pay2` (`CCZ if g`), preserving exact expected cost while eliminating `20` HMRs, `~159` total instructions, and `1,619` bytes in `invsqrt.kmb`.

### Extension D: Shortcuts Across Directional Additions (Positive Integration + Obstruction Theorem)
- **Positive:** Cross-row `cross` settlement between `DIV1 j=7` and `DIV1 j=6` was cleanly preserved inside the new in-place affine/skip-carry framing (`0.00` Tof), allowing both `-0.50` Tof wins to stack to **`-1.00` Tof net**.
- **Obstruction for `BM` (`13` rows):** Although in reverse `BM` consecutive sign digits `(s_t, s_{t+1})` are simultaneously live—meaning algebraically rows `t` and `t+1` collapse to a single radix-4 addition `reg[t..t+10] += (±d or ±3d)`—**fusion is blocked by forward measurement debts `debts_t` and `debts_{t+1}`**. Because forward `BM` runs at `free = 2` in descending order `t = 12 -> 0`, `s_t` is not known before row `t+1` completes, forcing `NW.fwd` to emit separate per-row carry debts that bind the reverse pass to reproduce each row's exact individual carry trajectory.

---

## 5. Independent Verification Summary

All tests ran locally on Windows using `D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe -B` with single-thread BLAS (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`) and modest RAM (`< 50 MiB` peak for bit-packed verification):

1. **Primitive & Extension Unit Suite (`challenge_thm3.py`):** Passed all widths `n in {4,5,6,7,8,9,10,12}`, `C in {2,3,5}`, modes `{const_cin0, const_cin1, live_cin, alias0_src1, live_cin_with_debts}` with `0` state mismatches and `0` HMR sign mismatches.
2. **Exact Single-Row DP Solver (`exact_pebble_dp.py`):** Exhaustively verified all `(L, C)` pairs from `(4, 2)` through `(11, 5)` and `(9, 7)`.
3. **Full Circuit Build & Built-in Checks (`build.py`, `ledger.py`, `verify_logic.py`, `edges.py`):**
   - `build.py` 25,000-input `sample`: `0` state errors, `0` dirty scratch, `0` phase mismatches.
   - `ledger.py`: exact rational probability walk matches `expected_toffolis = 1421.0`, `expected_score = 59755.83993347414`.
   - `verify_logic.py`: all prefix bins (`22853`), signed lift (`523267` words), and 255-row scale decoding checks passed.
   - `edges.py`: all 255 small inputs + all dyadic boundaries across 8 random outcome seeds passed.
4. **Independent Self-Contained KMX/KMB Verifier (`verify_kmx_independent.py`):**
   - **KMB binary round-trip:** Independently decoded `output/invsqrt.kmb` (`199,060` bytes) instruction-by-instruction against `output/invsqrt.kmx` (`21,843` ops, `36` qubits, `1,202` classical bits) — 100% exact match.
   - **Independent exact rational cost audit (`audit_cost.count`):** Confirmed `expected = 1421.000000`, `static = 1552`, `measurements = 1202`, `score = 59755.839933`.
   - **Full symbolic HMR-sign & branch-rejoin proof:** Checked all `8` `BIT_INVERT` overflow scenarios x `4,096` stratified inputs across all `28` conditional repair intervals (`largest_group = 2`) — **`residual_signs = 0`** and exact state rejoin everywhere.
   - **Multi-seed random-HMR simulation of `invsqrt.kmx`:** `8` seeds x `8,192` inputs — `0` state, scratch, or phase mismatches.
   - **Full-domain `3,133,452`-input `invsqrt.kmx` proof:** Passed in `29.2s` (`output/independent_verification.json`: `margin = 38,669,880`, `worst_x = 346,169`, `max_ratio = 0.999048`, `0` phase/state/scratch mismatches across all `3,133,452` legal inputs).

---

## 6. Deliverables in `architecture/neon58_skip/`

- Modified drop-in source files: `front.py`, `vendor/invsqrt_fc_narrow.py` (all LICENSE/NOTICE/LICENSES files preserved).
- Unified diff patch vs `architecture/chair/fusion36`: `skip_carry_fusion36.patch`
- Complete compiled artifacts: `output/invsqrt.kmb` (`df43e6992f94bb2a46a7192a71eaf728d7d7718096f69abb35ed99cf1b36e06a`), `output/invsqrt.kmx`, `output/stages.json`, `output/build.json`, `output/edges.json`, `output/independent_verification.json`.
- Runnable analysis & verification scripts: `audit_rows.py`, `challenge_thm3.py`, `exact_pebble_dp.py`, `find_all_affine_free.py`, `probe_opportunities.py`, `probe_deep.py`, `verify_kmx_independent.py`, `make_deliverables.py`.
- Structured machine-readable summary: `results.json`.
