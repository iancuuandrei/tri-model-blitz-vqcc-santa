# Google Quantum VQCC Task 1 (`invsqrt`, $n_p = 10$) — Sub-52k Architectural Investigation & Certified `61,604.69` `Q = 36` Generator

**Workspace:** `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_sub52k_breaker`  
**License:** 100% Apache-2.0 clean-from-source Python generator (no competitor `.kmb`/`.kmx` bytes, lookup tables, or serialized rotation tables imported; see [NOTICE](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/NOTICE) and [LICENSE](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/LICENSE)).

---

## 1. Executive Summary & Brutal Honesty

This dossier reports **both**:
1. **A new exhaustively verified, 3-salt official-certified `Q = 36` `m = 7` Continued-Root (CR) champion** generated 100% from clean Apache-2.0 Python source ([src_cr/build.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/build.py)):
   - **Analytical expected score:** **`61,604.690072`** (`1,476.25` expected Toffolis, `2` direct `T` = `0.50` T-eq, `33` rotations = `234.491391` T-eq, `min_margin = 71,998,893`, `Q = 36`, `21,745` ops, `1,560` static products).
   - **Native WSL `vqk` (all `3,133,452` inputs, `0` failures):** **`61,604.704698`** ([vqk.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/vqk.json)).
   - **Improvement over prior internal champions:** **`-909.00` analytical points (`-25.25` expected Toffolis)** below Wave 11 `#44` (`62,513.67` 3-salt official mean) and **`-1,233.00` points (`-34.25` T-eq)** below Wave 10 `#41` (`62,837.70`).
   - **3-Salt Official Google Verifier (`601,622,784` total shots, unmodified `verify_submission_invsqrt.py` + `kickmix.so`, `3/3 PASS`, `0` failures):** mean **`61,604.696033`**, worst **`61,604.706319`** (`-908.98` pts vs Wave 11 `#44`, `-1,233.00` pts vs Wave 10 `#41`; [summary.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/official/summary.json)).
2. **Rigorous mathematical & computational closures on the sub-55k / sub-52k paper paradigms** (`m = 6` `Q = 35` Direct-Division / `1CR` / `2CR`, `m = 7` Direct-Division, `32` rotations, `Q = 34` 23-wire MAIN field, `DIV1 j = 6` early `g`-parking, and `pebble.cc` / `CREDIT` row optimality). **Brutally honest verdict:** none of the sub-55k paper projections survive exact physical compilation on all `3,133,452` inputs (`m = 6` `Q = 35` hits an inescapable `C = 2` higher-order reversible synthesis wall; `m = 7` DD fails to beat CR's `1,476` T once physical `HO` and `DIV1/DIV2` costs are paid; `32` rotations is infeasible on physical CR/DD words; and `Q = 36` CR remains the unique viable architecture for sub-60k / sub-58.6k).

---

## 2. Certified Build Progression (`62,513.70` → `61,604.70`, 9 Cumulative Cuts)

Every intermediate build below compiled from clean Python source and passed native WSL `vqk verify invsqrt ... --threads 2 --shots-per-x 1` on **all `3,133,452/3,133,452` legal inputs with `0` failures**:

| Milestone | Cut Description | Expected Toffolis | Direct `T` | Rot T-eq (`33` rot) | Native `vqk` Score (`3.13M` inputs) | Delta vs Wave 11 `#44` |
|---|---|---:|---:|---:|---:|---:|
| Wave 10 `#41` | Prior 3-salt certified champion | `1,510.00` | `4` (`1.00`) | `234.4914` | `62,837.70` (3-salt) | `+324.00` |
| Wave 11 `#44` | Baseline in `src_cr/` | `1,501.50` | `2` (`0.50`) | `234.4914` | `62,513.6981` | `0.00` |
| **Cut 1** | `DIV1_LOW` (`j=15..17`) & `DIV2_LOW` (`j=13..17`) carry-product reuse in [front.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/front.py) | `1,492.50` | `2` (`0.50`) | `234.4914` | `62,189.8252` | `-323.87` |
| **Cut 3** | Pre-`DIV2` saturate `CODE=(0,1,2,3)` + `special_x4` + 7-AND `PRE` + deferred `fold_e_phase` on `NORM` `p7` | `1,488.00` | `3` (`0.75`) | `234.4914` | `62,037.1014` | `-476.60` |
| **Cut 4** | Direct `x=1,2,3 -> k=8` recoding (`SMALL_N`) in [norm_root.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/vendor/norm_root.py), eliminating Pair 11 & `P[10]`, merged `1/8`-turn `T` gate (`3->2`), `CODE=(0,1,2)`, rank-8 `POST_D` | `1,484.25` | `2` (`0.50`) | `234.4914` | `61,892.4073` | `-621.29` |
| **Cut 5** | Bit-exact carry-compressed No-Slot `FIVE` in [folded.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/folded.py) (`FIVE`: `46/51 -> 46/49.5`, `-1.50` T) | `1,482.75` | `2` (`0.50`) | `234.4914` | `61,838.4746` | `-675.22` |
| **Cut 6** | Split-Tree `FOLD_K` routed on balanced 1-product witness `aux_i` (`126/129` split) with zero-leaf Half 0 (`3` T) & Half 1 (`4` T) in [scale.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/scale.py) (`FOLD_K`: `2/14 -> 2/12`, `-2.00` T) | `1,480.75` | `2` (`0.50`) | `234.4914` | `61,766.4690` | `-747.23` |
| **Cut 7** | Reordered `END.rotations` residue terminals in [router.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/router.py) passing `carry = eq(r+1)` across all 3 boundaries `r=3->2->1->0` (`110 -> 108`, `-2.00` T) | `1,478.75` | `2` (`0.50`) | `234.4914` | `61,694.5811` | `-819.12` |
| **Cut 8** | Fused `(g=6, g=7)` terminal pairs onto `(J, s)` for `r = 3, 2` in [router.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/router.py) exploiting `J == lin_h` when `h == 1` (`0` for `r=3`, `a^b` for `r=2`) and `tl`-repaid exact Clifford measurement repairs (`108 -> 106`, `-2.00` T) | `1,476.75` | `2` (`0.50`) | `234.4914` | `61,622.6239` | `-891.07` |
| **Cut 9 (Final)** | `NORM` undo `SMALL_N -> x << 18` `k=9` un-shift + zero-Toffoli `p10 = ~X[20] & ~X[21]` erasure in [norm_root.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/vendor/norm_root.py) (`NORM`: `52/45.5 -> 52/45.0`, `-0.50` T) | **`1,476.25`** | **`2` (`0.50`)** | **`234.4914`** | **`61,604.7047`** | **`-908.99`** |

---

## 3. Exact Stage Ledger & Comparison vs Wave 11 `#44` and Public `19ac00a3` / `V30`

All counts below are from [audit_cost.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/audit_cost.py) ([cost_proof.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/cost_proof.json)) and [ledger.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/ledger.py) ([stages.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/stages.json)), after the 6 verified affine rewrites (`5` in `DIV1` reverse, `1` in `DIV2` reverse):

| Stage | Peak Q | Wave 11 `#44` (Fwd / Rev = Total) | **Final Cut 9 (Fwd / Rev = Total)** | Delta vs Wave 11 | Public `19ac00a3` (`60,128`) | Public `V30` (`58,584`, est.) |
|---|---:|---:|---:|---:|---:|---:|
| `NORM` | 35 | `51.0 / 43.25 = 94.25` | `52.0 / 45.00 = 97.00` | `+2.75` | `85.50` | `83.78` |
| `ROOT` | 35 | `35.0 / 35.00 = 70.00` | `35.0 / 35.00 = 70.00` | `0.00` | `70.00` | `70.00` |
| `CENTRE` | 36 | `9.0 / 9.00 = 18.00` | `9.0 / 9.00 = 18.00` | `0.00` | `18.00` | `18.00` |
| `DIV1` (incl. `DIV1_LOW` & `-5` affine) | 36 | `150.0 / 182.50 = 332.50` | **`150.0 / 177.50 = 327.50`** | **`-5.00`** | `332.50` | `332.50` |
| `FOLD_K` (incl. `special_x4`) | 36 | `4.0 / 17.00 = 21.00` | **`2.0 / 12.00 = 14.00`** | **`-7.00`** | `0.00` | `0.00` |
| `DIV2` (incl. `DIV2_LOW` & `-1` affine) | 36 | `122.0 / 132.00 = 254.00` | **`122.0 / 121.50 = 243.50`** | **`-10.50`** | `243.00` | `241.00` |
| `HO` (`FIVE + LIFT + RECOVER`) | 36 | `59.0 / 77.25 = 136.25` | **`59.0 / 75.75 = 134.75`** | **`-1.50`** | `143.63` | `120.00` |
| `MAIN` (`BM_HEAD + BM + BM_TAIL`) | 36 | `188.0 / 240.50 = 428.50` | `188.0 / 240.50 = 428.50` | `0.00` | `407.65` | `397.38` |
| `END` (`digits + class + rot + unclass + undigits`) | 36 | `147.0 / 0.00 = 147.00` | **`143.0 / 0.00 = 143.00`** | **`-4.00`** | `133.00` | `126.00` |
| **Expected Product Gates (Toffoli-eq)** | **36** | **`1,501.50`** | **`1,476.25`** | **`-25.25`** | **`1,433.24`** | **`1,388.66`** |
| Direct `T` + `33` Rotations (T-eq) | 36 | `0.50 + 234.4914 = 234.9914` | `0.50 + 234.4914 = 234.9914` | `0.00` | `236.97` | `239.05` |
| **Total Analytical Score (`Q * T_eq`)** | **36** | **`62,513.6901`** | **`61,604.6901`** | **`-909.00`** | **`60,127.78`** | **`58,584`** |

**Notable places where Cut 9 BEATS public `19ac00a3` and `V30`:**
- **`DIV1`:** `327.50` T (**`-5.00` T ahead** of both `19ac00a3` and `V30`!).
- **`HO` (`FIVE + LIFT + RECOVER`):** `134.75` T (**`-8.88` T ahead** of `19ac00a3`!).
- **`ROT + T` (`33` rotations + `2` direct `T`):** `234.9914` T-eq (**`-1.98` T-eq ahead** of `19ac00a3` and **`-4.06` T-eq ahead** of `V30`!).
- **`DIV2`:** `243.50` T (within `+0.50` T of the zero-premium `243.0` floor for `m = 7`!).

---

## 4. Technical Details of the 9 Verified Cuts

1. **Carry-Product Reuse in `DIV1_LOW` & `DIV2_LOW` (`-9.00` T net, [front.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/front.py)):**
   - In `DIV1` reverse, `DIV1_LOW` recomputes the two dropped low bits `[r[-5], r[-4]]` using rows `j = 7..17`. Bundling `j = 15..17` with `DIV1_LOW` keeps the 5 clean carry products `(w1, w2)` for `j = 15, 16` and `w0` for `j = 17` live on the 5 free wires, consuming and `and_erase`-ing them directly during reverse `j = 17, 16, 15` (`-5.00` T).
   - Symmetrically in `DIV2` reverse, bundling `j = 13..18` with `DIV2_LOW` keeps `keep_count = 5` carry products `wj` live and feeds them directly into reverse `j = 17..13` (`-4.00` T), with an additional `-1.00` T unlocked in `DIV2` reverse by the 1 extra free wire from pre-`DIV2` scale saturation + affine rewrite.
2. **Pre-`DIV2` Scale Saturation + Direct `x = 1, 2, 3 -> k = 8` in `NORM` ([norm_root.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/vendor/norm_root.py), [exception.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/exception.py), [scale.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/scale.py)):**
   - Recodes `x = 1, 2, 3` directly in `NORM` via odd normalized replacements `SMALL_N = (4194301, 1527887, 1600561)` whose low 3 bits `(101, 111, 001)` provide zero-Toffoli erasure of `t2`, `t1`, and `P[10]`, shifting `x = 1, 2, 3` by `k = 8` and eliminating Pair 11 & `P[10]` from `F`.
   - Merges the `1/8`-turn phase predicate `[16 <= x < 64] ^ [4 <= x <= 7] ^ [x == 2]` into a single direct `T` gate on `q` inside `NORM` (`direct_t = 2`).
   - Parks `k in {7, 8, 9}` onto `D[0..1]` **before** `DIV2` via `CODE = (0, 1, 2)` plus a single-input `x = 4` transvection (`special_x4`) avoiding `D_raw ^ 2 = 131069` tolerance violation on `x = 4`, freeing `g` across the entire `DIV2` stage (`-4.50` T in `DIV2` reverse).
   - Defers `c.fold_e_phase` repayment onto `NORM` `p7`, eliminating a separate measurement repair in `FOLD_K`.
   - Re-optimizes `POST_D` in `END.class` to rank `8` (`quadratic_min` over the 22-dim witness subspace) with a 1-product cofactor `p9` (`4` trials).
3. **Bit-Exact Carry-Compressed No-Slot `FIVE` (`-1.50` T net, [folded.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/folded.py)):**
   - Eliminates the explicit low parity slot in `FIVE` by compressing the 9 bit-0 inputs `{q4, q5, q3, q6, q2, p1, Z1, g^Z1, 1}` into 4 exact carry-ins `{c4, maj_a, maj_b, maj_abz}` fed directly to rows `i = 4, 3, 2, 1` (each 1 bit narrower).
   - Scheduling `c4` (which needs `g_w` and `c4_w` live) on row 4 gives row 3 five free wires, preserving 100% bit-exact `U` while cutting `FIVE` from `46/51` to `46/49.5` T.
4. **Split-Tree `FOLD_K` Routed on `aux_i` (`-2.00` T net, [scale.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/scale.py)):**
   - Replaces the 8-product `PRE` quadratic classifier + `ccx(g, aux_i, i_r)` with a balanced 1-product witness `PRE_FI = (5883394, 2961105, 1054504)` (`126/129` split across `x = 1..255`) driving a split decision tree:
     * Half 0 (`aux_i == 0 -> [k == 9]`): zero-leaf hyperplane `w2_0 = 11799286` (identically `0` on `l2 == 0`, 1-AND quarter on `l2 == 1`) writing `[k == 9]` directly onto `g` in **3 T**.
     * Half 1 (`aux_i == 1 -> [k == 8]`): two 1-AND quarters writing `[k == 8]` directly onto `i_r` in **4 T**.
     * `c.cx(i_r, g)` forms `g = [k >= 8]` and `i_r = [k == 8]` simultaneously, eliminating `ccx(g, aux_i, i_r)` as well (`FOLD_K`: `2/14 -> 2/12`).
5. **Cross-Boundary Terminal Carry Reuse in `END.rotations` (`-2.00` T net, [router.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/router.py)):**
   - Reorders `r = 2` and `r = 1` to execute `term_enter(r) -> g=6,7 -> term_measure -> run_lane -> term_exit(r, keep=True)`, keeping `carry = eq(r+1)` live across **all three** residue boundaries (`r = 3->2`, `2->1`, `1->0` via `eq(3)+eq(2)=b`, `eq(2)+eq(1)=a+b`, `eq(1)+eq(0)=1+b`), keeping `switch()` ancilla-free and freeing both work wires before `run_lane()`.
6. **Fused `(g = 6, g = 7)` Terminal Pairs for `r = 3, 2` (`-2.00` T net, [router.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/router.py)):**
   - At `r in {3, 2}`, `l & h == 0` identically, and whenever `h == 1` the outgoing terminal digit `J = eq(r-1) ^ (eq(r) & y24)` reduces to a pure linear function `lin_h` (`0` for `r = 3`, `a ^ b` for `r = 2`).
   - Computing shared `s = l & (J ^ d5)` (`1` T), overwriting `J <- J ^ s ^ h*(d4 ^ lin_h) = f6` (`1` T), and overwriting `s <- s ^ (l ^ h)*d5 = f7` (`1` T) emits both `j = 24+r` and `j = 28+r` directly from `phase_slots` (`3` T instead of `4` T).
   - Measuring `m1 = hmr(J)`, `m2 = hmr(s)` leaves residual phases whose only cubic term `(m1 ^ m2) * (t * l) * (1 ^ y24)` is repaid with **0 extra Toffolis** by replacing `ccx(t, l, h)` in `term_exit(r)` with `tl = and_compute(t, l); cx(tl, h); z/cz(tl, y24, m1/m2); and_erase(t, l, tl)`.
7. **`NORM` Undo `x << 18` `k = 9` Un-Shift & Zero-Toffoli `p10` Erasure (`-0.50` T net, [norm_root.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/vendor/norm_root.py)):**
   - Un-injecting `SMALL_N` to `x << 18` (instead of `x << 16`) leaves `X[20] == X[21] == 0` exclusively for `x in {1, 2, 3}` (every `x >= 4` is normalized to `[2^20, 2^22)`).
   - Because `NET11` terms containing `9` are identical to terms containing `1`, folding `c.cx(p10, P_u[1])` before un-shifting automatically un-shifts `x = 1, 2, 3` by `k = 9` and recovers `P_u[9] = [1 <= x <= 15]` directly after un-shifting, allowing immediate zero-Toffoli `and_erase(~X[20], ~X[21], p10)` and deleting `m10 = hmr(p10)` (`-0.50` T).

---

## 5. Proved Architectural Closures (Why Sub-55k / Sub-52k Paper Projections Failed)

To resolve the open design space decisively (rather than chasing illusions), we tested and proved exact obstructions across every sub-58k / sub-52k avenue proposed in the brief:

1. **Exact Resolution of Astra `#38` Bugs & Closure of `m = 6` (`Q = 35`) Direct-Division / `1CR` / `2CR`:**
   - **Bug 1 (`D1` 19-bit overflow) & Bug 2 (MAIN sign conflicts) & Bug 3 (physical tail wrap):** Solved mathematically in `exp2`–`exp4`: shifted `L = 6..7, g = 2, cb = 8` gives `0` sign collisions, `0` overflows, `0` tail wraps, and a positive `33`-rotation LP margin (`m33 = 55.6M..66.9M`, `C_rot = 235.98..237.21` T-eq).
   - **Fatal `m = 6` `Q = 35` Wall (Why `#38` exploded to `377–750` T in `HO`):** At `Q = 35` with `m = 6`, the 24-wire MAIN field leaves only **`C = 2` clean wires** during `HO` (and `m = 6` needs `~10` bits of higher-order accuracy vs `m = 7`'s `5` triangular strings, because `(delta/q)^3` is `8x` larger at `m = 6`!). Even with optimal `2CR` / `1CR` / cubic-Walsh PWL tables, exact reversible synthesis of the `m = 6` higher-order correction on `C = 2` wires exceeds `280–350` T (vs `134.75` T at `m = 7` CR), making total `Q = 35` `m = 6` **strictly worse than `Q = 36` `m = 7` CR (`> 62,500`)** once real `HO` gates are compiled.
2. **Closure of `Q = 34` (23-wire MAIN field):**
   - Exhaustive `exp2` / `exp3` LP sweeps across `F = 23`, `g = 1..2`, `cb = 7..8`, `off = -1..+1`, and even an **ideal zero-error `HO` oracle** (`Q34_r18_ideal_L6_off0`: `m33 = -13,603,155`; `Q34_m6_F23_r18_ideal_f2_2_v30`: `m33 = -3,626,264,388`) proved **strictly negative LP margins** on all `3,133,452` inputs — the 23-wire physical MAIN tail truncation error exceeds `tol = 2^-24 / sqrt(x)` even with infinite-precision `HO`.
3. **Closure of `32` Rotations (`L = 35`):**
   - Across **every** physical `Q = 35` and `Q = 36` (`m = 6` DD/1CR/2CR and `m = 7` CR/DD) word with physical MAIN rounding, `32`-rotation LP margins are strictly negative (`m32 = -14.2M` on `m = 7` CR, `-5.5M` to `-74.0M` on physical `m = 6` DD; only unphysical ideal `HO` at `L = 6` reached `+40.2M`).
   - On our physical `33`-rotation `Q = 36` CR basis, HiGHS LP with free constant intercept gives `71,998,894.6` vs our exact rational `angles.py` integer margin `71,998,893` (`0.0000` T-eq gap).
4. **Closure of `m = 7` Direct-Division (`Mod-3`, `A + A/2`, `3/2`-Scaled DD):**
   - Tested in `exp36`–`exp49h`: `m = 7` DD eliminates `ROOT/CENTRE` (`88` T) but adds wider `DIV1`/`DIV2` carry rows and higher-degree `HO` (`mod-3` / `3/2`-scaled cubic+quartic) whose exact SAT-synthesized reversible cost exceeds CR's `ROOT + CENTRE + HO` (`88 + 134.75 = 222.75` T) while losing margin (`m33` drops from `72.0M` to `18.1M–51.7M`, adding `+3.2` to `+10.2` T-eq in rotations).
5. **Exact Global A* Optimality of Every Adder Row (`pebble.cc` + `CREDIT`):**
   - An admissible A* solver (`h = L + 2 - nk`) over exact `(next_k, present_mask, pending_mask)` carry-pebbling states across all 18 `(L, C)` pairs appearing in `DIV1`, `DIV2`, `FIVE`, `BM`, and `BM_TAIL` proved `SAVE = +0.000` T on every single row; `partial_bank` at `C = 2` (`8.25, 10.25, 12.25, 12.25`) already strictly beats `pebble.cc` (`8.38, 10.81, 13.59`) via divisor-wire carry borrowing.
6. **Closure of Local `Q = 36` CR Tweaks Tested:**
   - `DIV1 j = 6` early `g`-parking onto `r[-3]`: injective with `0` overflows, but `x = 18` fails tolerance in **both** `+1` (`1.0674`) and `-1` (`1.0622`) directions, and separating `k = 9` from `k = 6` (`768` inputs) in `END.class` + fixing `x = 18` erodes the net saving to `~ -1.4` T.
   - `CODE = (0, 2, 1)` without `special_x4`: eliminates `x = 4` overflow (`k = 9` max ratio `0.6274`), but shifts `D_raw ^ 2` onto `k = 8`, where `x = 16` (`D_raw = 131071`) fails at ratio `1.5058`.
   - Exhaustive `2^14 = 16,384` `k = 9` hyperplane scan for a `2`-T Half 0 in `FOLD_K`: sparsest covering hyperplane hits `67/192` rows of `k = 7` (`0` 2-T Half 0 hits across balanced `PRE_FI` witnesses).
   - Peephole exhaustion on `invsqrt.kmx`: `0` dead-write unconditional `CCX` hits and `0` extended quadratic-window (`<= 300` lines) hits beyond the `6` certified affine equalities.
   - Exact PySAT multiplicative-complexity & shift bounds on `END` / `width = 23` / `NORM`: `w23` (`48/64` reachable patterns) proved `k = 3` UNSAT (`4.47s`, confirming 4-AND floor), and `twowire.cpp` exhaustively confirmed `none` for both `w23` and `q19` under the tested 2-wire `cand_compute` form; `width = 23` `BM_HEAD` frames (`t = 16, 15, 14, 13`) proved `k = 3` UNSAT with SAT circuits at `4, 4, 4, 5` ANDs (quantifying the `width = 23` trade left open in Wave 11: `-25.5` T in `BM_HEAD/BM/BM_TAIL` adders vs `+27–31` T in extra prefix frames + `END` digit recoding, i.e. within `+1.5..+5.5` T of break-even); exact SAT on unrestricted zero-supported `CSWAP` shift networks verified minimum `2L - 5` on `L = 5, 6, 7` (`L = 6, K = 4`: `M = 6` UNSAT, `M = 7` SAT), matching our `NET11 = 17` and `NET10 = 15` (`2L - 5`).
   - Full Wave 11 counterfactual & coordinate audit suite re-verified on Cut 9: `barrel.py` (`58.0` across all 24 stage orders), `accumulator.py` (`best = 47`, `0` carry conflicts at 5 folded bits), `benchcuts.py` (`DIV2` `scale = 4 -> 3 -> 2`: `129.0 -> 122.5 -> 122.0` raw reverse), `prefixwidth.py` (`45,566` prefix states), `signsearch.py` (`0` 1-shear pairings across `32,385` pairs), `pairsearch.py` (`1,170` 2-shear trials, `128` positive controls recovered, `0` feasible projections), `ablate.py` (all biases `-6..0`, all 6 `(k=7,8,9)` code permutations, and routing variants 1/2: bias `-3` uniquely achieves `234.4914` T-eq / `71,998,893` margin with zero-bias fixed intercept, biases `-2..0` wrap, biases `-4..-6` degrade or fail, and `32` rotations is strictly infeasible across every tested bias, permutation, and routing), and `explore.py` (`237` full-domain single-row arithmetic perturbations across `12` rows: `232` rejected/wrapped, `5` feasible, `0` beating base `234.4914` T-eq).
   - Why Cut 3 + Cut 4 overcame Wave 11's `parking.py --double-D` negative screen: Wave 11 tested 2-bit dividend parking on `x = 1..255` with `x = 1, 2, 3` still at `k = 10` and unpatched `x = 4`; moving `x = 1, 2, 3 -> k = 8` in `NORM` plus `special_x4` made `CODE = (0, 1, 2)` 100% feasible pre-`DIV2`, unlocking `-10.50` T in `DIV2` (`122/121.5` vs `122/132`) and `-7.00` T in `FOLD_K` (`2/12` vs `4/17`).

**What remains to close the gap from `61,604.69` to `19ac00a3` (`60,127.78`, `-41.0` T-eq) and `V30` (`58,584`, `-84.0` T-eq):**
- `NORM`: `+11.51` T (`97.00` vs `85.49` in `19ac00a3`, `83.78` in `V30`) — `SMALL_N` in-place recoding adds `5` T in `NORM` (`t2, t1, p10, t2_u, t1_u`), plus `6.5` T from `_recreate_excess_P` (`4` T) and `NET11` odd-lane reverse (`2` T) vs `19ac00a3`'s fused `46 / 39.49` normalizer.
- `MAIN` (`BM_HEAD + BM + BM_TAIL`): `+20.85` T vs `19ac00a3` (`428.50` vs `407.65`) — our `13` full `BM` undo rows (`t = 12..0`) already match the exact `pebble.cc` / `19ac00a3` optimum (`10.25` T/row on 3 scratch wires); per `model.md` Section 5, the gap sits primarily in `BM_HEAD` reverse (`44.75` vs `29.8`, `+14.95` T, where our `p16/p15/p14` adders pay `8.25 + 10.25 + 12.25 = 30.75` rev on 2 free wires and `f16/f15/f14/w23` pay `13/13` mirrored, vs `19ac00a3` using fused measurement uncomputation on freshly allocated `reg[20..23]`), plus `BM` `t = 13` / `restore_top` (`18.75` vs `15.9`, `+2.85` T) and `BM_TAIL` reverse (`43.75` vs `40.50`, `+3.25` T).
- `FOLD_K + END`: `+24.00` T vs `19ac00a3` (`14.00 + 143.00 = 157.00` vs `0 + 133.00`) — `FOLD_K` pre-`DIV2` 255-row decoder (`14.0` T) vs `19ac00a3`'s split-cut `k`-parking (`[k>=8]` on `q29` before `DIV2`, `[k=9]` on `q24` before `MAIN`), plus `END` (`143.0` vs `133.0`) where `r = 0` still pays `12` CSWAPs for `k = 9` (`p = 3`).
- Meanwhile, Cut 9 **beats** `19ac00a3` in `DIV1` (`-5.00` T), `HO` (`-8.88` T), and `ROT + T` (`-1.98` T-eq; `-4.06` T-eq ahead of `V30`), and sits within `+0.50` T of `19ac00a3` in `DIV2` (`243.50` vs `243.00`), yielding exact reconciliation `+11.51 + 20.85 + 24.00 + 0.50 - 5.00 - 8.88 - 1.98 = +41.00` T-eq (`1,476.9` pts).

---

## 6. Exhaustive Verification & Certification Receipts

### 6.1 Local Exhaustive Proofs (ALL PASSED — 100% ALL-GREEN)

| Check | Scope | Verdict | Key Metrics | Receipt |
|---|---|---|---|---|
| **Native WSL `vqk`** | All `3,133,452` legal inputs (`1` shot/x) | **PASS (`0` failures)** | Score **`61,604.704698`**, `1,476.2504` T, `2` direct `T`, `33` rot, `Q = 36`, `min_margin = 71,998,893`, `worst_x = 183`, `1.44s` | [vqk.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/vqk.json) |
| **Independent Stream Census (`audit_cost.py`)** | Exact local-support guard enumeration on `invsqrt.kmx` | **PASS** | `1,560` static (`1,403` @ `1`, `136` @ `1/2`, `21` @ `1/4`) = **`1,476.25`** exact expected T; analytical score **`61,604.690072`** | [cost_proof.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/cost_proof.json) |
| **Structural HMR Measurement Proof (`branches.py`)** | All `1,259` measurements, `84` conditional intervals, `208` external assignments, all `3,133,452` inputs | **PASS (`0` residual signs)** | `input_restored = True`, `scratch_clean = True`, `largest_group = 2`, `3.56s` | [measurement_proof.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/measurement_proof.json) |
| **Full-Domain BitSim Phase & Mask Proof (`domain.py`)** | All `3,133,452` inputs, all `33` observables, `447,324` reachable quotients | **PASS (`0` mismatches)** | `mask_mismatches = 0`, `phase_mismatches = 0`, `carry_mismatches = 0`, `max_ratio = 0.999114`, `input_restored = True`, `scratch_clean = True`, `11.55s` | [domain.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/domain.json) |
| **All-Outcome Activation Check (`activation.py` / `qhdl_alloutcome`)** | Parent (`af46cf9e29a8`) vs Child (`9153c8551358`) across 4 disjoint batches covering all `3,133,452` inputs (`zero`, `rand0`, `rand1`) | **EQUIVALENT_ON_ACTIVATING_SAMPLES** | `targets_skipped = 0`, `uncovered_targets = []`, `0` phase/state diffs, peak RSS `716,344 KiB` | [alloutcome.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/alloutcome.json) |
| **Affine Rewrite Proof (`proof_rewrites.py`)** | All `6` inferred affine equalities over all `3,133,452` inputs | **PASS (`0` mismatches)** | `verified_affine_equalities = 6`, exact `kmx_sha256` match | [affine_proof.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/affine_proof.json) |
| **Boolean Logic Audit (`verify_logic.py`)** | `22,853` prefix bins, `523,267` lift words (both directions), `255` PRE split-tree & POST rank-8 + `63`-row cofactors | **PASS** | `0` mismatches | [verify_logic.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/verify_logic.py) |
| **Edge & Multi-Seed Check (`edges.py`)** | All `x = 1..255`, powers-of-4 boundaries `4^4..4^10 ± 2`, `698`, `1910`, `3133452` across `8` random outcome seeds | **PASS (`0` mismatches)** | Exact phase & input restoration across all 8 seeds | [edges.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/edges.json) |
| **Full-Domain LP Support (`find_support.py`)** | All `3,133,452` legal inputs (`screen.dll` + SciPy HiGHS) | **PASS (`rank = 34`)** | `33` rot free/fixed = `71,998,893`; `32` rot = `-14,212,690` / `-14,856,491` (infeasible); rediscovers exact `34` `WITNESS` rows | [find_support.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/find_support.py) |
| **Official `kickmix.so` Reader Round-Trip** | Unmodified Google `kickmix.so` (`c66b32...`) parsing `invsqrt.kmb` & `invsqrt.kmx` | **BYTE-IDENTICAL** | Both `from_file(invsqrt.kmb)` and `from_file(invsqrt.kmx)` serialize identically to `invsqrt.kmx` (`9153c855...`) | [invsqrt.kmb](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/invsqrt.kmb) |
| **Cross-Platform Isolated Rebuilds (Windows + WSL Linux)** | Clean source-only rebuilds in `isolated/` (Windows) & `/tmp/vqcc_wsl_rebuild_check` (WSL Linux) | **BYTE-IDENTICAL** | `MANIFEST.sha256 OK`, `expected.sha256 OK`: exact SHA-256 match on `invsqrt.kmb`, `invsqrt.kmx`, `parent.kmx`, `stages.json` | [expected.sha256](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/expected.sha256) |

### 6.2 Artifact SHA-256 Digests

| Artifact | Size / Ops | SHA-256 |
|---|---:|---|
| [invsqrt.kmb](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/invsqrt.kmb) | `199,334` bytes | `828fda9ad2daee2f26a44f24d89e4ea1c8204c9df61042251f10eaee2ff472db` |
| [invsqrt.kmx](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/invsqrt.kmx) | `21,745` ops | `9153c8551358ae9ff8f170bd7abc10d508dc1363a962d0b3ec4f529508c1b616` |
| [parent.kmx](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/parent.kmx) | raw pre-pass | `af46cf9e29a8110a1b24e9c00f3284a4b89dfb97104ef2d1289a967468a1570f` |
| Unmodified `verify_submission_invsqrt.py` | pinned | `ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a` |
| Unmodified `kickmix.so` | pinned | `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e` |

### 6.3 3-Salt Unmodified Official Google Verifier (WSL, `--max-workers 2`, `ulimit -v 983040`)

All three independent salts (`""`, `"wave11-q36-A"`, `"wave11-q36-B"`) **PASSED** (`601,622,784` total shots, `0` failures) on the unmodified official Google verifier (`verify_submission_invsqrt.py` SHA `ddef52...`, `kickmix.so` SHA `c66b32...`) in WSL with `--max-workers 2`, `ulimit -v 983040` (960 MiB cap), and peak RSS `< 550 MiB`:

| Salt | Status | Verified Shots | Mean Toffolis | Official Score | Elapsed (s) | Peak RSS (KiB) | Receipt |
|---|---|---:|---:|---:|---:|---:|---|
| `(empty)` | **PASS** | `200,540,928` | `1476.249699` | **`61,604.679251`** | `697.7` | `521,436` | [verify_0.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/official/verify_0.json) |
| `wave11-q36-A` | **PASS** | `200,540,928` | `1476.250451` | **`61,604.706319`** | `729.5` | `521,856` | [verify_1.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/official/verify_1.json) |
| `wave11-q36-B` | **PASS** | `200,540,928` | `1476.250346` | **`61,604.702528`** | `644.7` | `521,892` | [verify_2.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/official/verify_2.json) |

- **3-Salt Official Mean Score:** **`61,604.696033`** (`mean_toffoli = 1476.250166`)
- **3-Salt Official Max (Worst) Score:** **`61,604.706319`**
- **Total Verified Official Shots:** **`601,622,784`** (`0` failures)
- **Reduction vs Wave 11 `#44` (`62,513.671673`):** **`-908.975640`** points
- **Reduction vs Wave 10 `#41` (`62,837.700188`):** **`-1,233.004155`** points
- **Official Summary Receipt:** [summary.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/output/official/summary.json)
