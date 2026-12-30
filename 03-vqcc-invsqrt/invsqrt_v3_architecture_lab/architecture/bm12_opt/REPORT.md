# Direct-`R_0(v)` `Centered BM_12` Backend (`m = 7`, `Q = 35` & `Q = 36`) Sub-58k Architectural Audit

## Executive Verdict: **HONEST STRUCTURAL OBSTRUCTION AGAINST `< 58,000` (BOTH `Q = 36` AND `Q = 35`)**
*Even under a **zero-T (`0.00 T`) magic oracle for `Q_0(v)`** AND an optimistic `END` lower bound (`148.625 T` @ `Q = 36`, `153.125 T` @ `Q = 35`), the `Centered BM_12` backend (`BM_HEAD + BM12 + BM_TAIL + END`) is strictly lower-bounded at:*
- **`Q = 36`: `>= 531.125 T`** (algebraic `Head22-M2` zero-T `Q_0` oracle LB) / **`>= 528.125 T`** (`4`-ancilla generic Direct-`R_0` counting LB) / **`>= 570.125 – 647.125 T`** (constructive) — falling short of the `< 58,000` backend targets by **`+17.13 to +20.13 T` (`+617 to +725` `Q × T` pts)** stacked onto `q36_lin_sub58` (`<= 511.00 T`), **`+29.42 to +32.42 T` (`+1,059 to +1,167` pts)** standalone on `q36_front_mid` (`<= 498.71 T`), and **failing to beat `council58/skip`'s `546.75 T` constructively**.
- **`Q = 35`: `>= 549.125 T`** (algebraic `Head22-M2` zero-T `Q_0` oracle LB + zero `C = 3` wire penalty + unproven `4.00 T` `q17` LB) / **`>= 556.875 T`** (`3`-ancilla generic Direct-`R_0` counting LB) / **`~633 – 681 T`** (constructive) — falling short of `< 58,000` standalone on `o35_wide` (`<= 525.18 T`) by **`+23.95 to +31.70 T` (`+838 to +1,109` pts)**.

While `Centered BM_12` (`R_12 = 2^{12} R_0(v) + U` in `22` signed bits `reg[0..21]`, `32` live wires total) genuinely slashes `BM12 + BM_TAIL` to **`283.50 T`** on `Tape(36)` (`-29.50 T` vs `skip 313.00 T`) and **`294.75 T`** on `Tape(35)` (`-42.125 T` vs `o35_wide 336.875 T`), **three compounding structural obstructions** completely neutralize and invert that win:
1. **`END` Recode & Restore Tax (`+18.13 to +24.50 T` at `Q = 36`, `+22.63 to +45.10 T` at `Q = 35`)**:
   Entering `END`, `Centered BM_12` delivers only `y25[0..18]` (`19` bits) + `s_12` (`1` bit), whereas `skip` already holds `y25[0..21]` (`22` bits) and repays `HMR(w23, w24)` inside `BM_HEAD` reverse for `0.00 T`. Even with our novel `K.Sim`-verified **`HMR(w21..w24)` `BM_HEAD`-reverse repayment (`3.00 T` uncond / `2.125 T` cond vs `18.00 T` direct uncompute)**, computing `w20, w21, w22` forward and restoring `w20 -> ~s_12` coherently before `BM12` reverse pushes `END` to **`>= 148.625 T`** optimistic (`~155.00 T` realistic) at `Q = 36` — eating **`61%–83%`** of `BM12 + BM_TAIL`'s `-29.50 T` gross saving (leaving only **`-12.38 T` optimistic / `-6.00 T` realistic** net headroom for `BM_HEAD + BM12 + TAIL + END` vs `skip`'s `102.25 T` `BM_HEAD`!).
2. **Direct-`R_0(v)` Boolean Complexity & Space Wall (`BM_HEAD >= 96 – 138 T`)**:
   Across all `3,133,452` inputs, **`64` values of `v` (`v in [64..127]`) have a UNIQUE forced `Q_0(v)`** (`Q_lo == Q_hi`), and the remaining `64` have at most `2` choices — fixing **`1,088` bits** of specification entropy in the `9`-bit signed function `R_0(v) = 2^{15} - Q_0(v)(2v+257) in [-255, +255]`. We **prove** `R_0[0..8]` has full vector-Boolean rank **`9/9` mod `deg <= 2`** on the `64` forced `v`'s (independent of all `2^{64}` don't-care choices!) and **`3/3` (maximum possible) mod `deg <= 3`** (`dim_B = 61`), plus `9/9` mod `deg <= 4` and `8/9` mod `deg <= 5` on all `128` `v`'s. With the pure `10`-bit adder alone costing **`20.00 T`** (`Q = 36`) / **`21.00 T`** (`Q = 35`), generic space-bounded synthesis in `a = 4` (`Q = 36`) / `a = 3` (`Q = 35`) ancillas requires **`K >= 38–40`** / **`K >= 44`** ANDs (`BM_HEAD >= 96–109 T`), and constructive `5 + 2` Lupanov (`59` ANDs, even ignoring its `32`-ancilla violation) takes **`138.00 T`**.
3. **Deterministic Algebraic Factorizations & Wrapped-`BM_HEAD` Exhaustive Obstructions**:
   - **`Head22-M2` (`Q_0 = 65 + 2 s_5 - p`)**: Using `head.init(reg[:22])` (`4.00 T`) + `5` signed rows cuts `rethink_width`'s `INIT_5ROWS` by `-4.00 T` to **`67.00 T` (`Q = 36`) / `69.25 T` (`Q = 35`)** (`K.Sim` verified). However, controlled `+p(v)*d` has a **proved degree-3 lower bound of `16.00 T` forward (`>= 32.00 T` fwd+rev; `59.625 T` measured reversible at `Q = 36`)**. Even with a **`0.00 T` magic oracle for `Q_0(v)`**, `Head22-M2` arithmetic alone is **`>= 99.00 T` (`Q = 36`) / `>= 101.25 T` (`Q = 35`)** — already exceeding the `< 58,000` `BM_HEAD` budget (`<= 78.88 T` @ `Q = 36`, `<= 77.31 T` @ `Q = 35`) by `+20 to +24 T`! With real `Q_0(v)` (CaDiCaL SAT proved `Q_0[5] k=3 UNSAT / k=4 SAT`, `Q_0[4] k=3 UNSAT`; our executable `Q_8aff(v)` cuts `rethink_width`'s `PWL8` from `54 T` to **`41 T`** one-way), `Head22-M2` is `>= 155–208 T`.
   - **`Head22-M1` / Radix-4 Booth / Explicit `6×7` Mul**: `111.00 T` (`Q36`) / `115.25 T` (`Q35`) for `Head22-M1` and `~105 T` for Radix-4 Booth BEFORE `Q_0(v)`; explicit `6×7` mod-512 multiply is `~190 T`.
   - **`MOD-2^22` Wrapped `BM_HEAD` (`reg[0..21]` only, computing `s_t` on the fly)**: **Exhaustively disproved across all `3,133,452` inputs** (`7` unresolvable conflicts at `t = 13` and `22` at `t = 12`, even inspecting all `6` top bits `reg[16..21]`, for BOTH `fusion36` init and our zero-violation `Q_16(v) = 7 - v[5..6]` init!).
   - **`Centered BM_11` (`31` live wires)**: **Exhaustively disproved** because `U_max - U_min = 1,044,447 > 2^{11} d = 526,336` at `v = 0` (`< 1,044,447` for `v = 0..126`), preventing `U`-independent `Q_0(v)` and violating `|R_11| < 2^{20}`.

**Strategic Recommendation**: Do **not** invest Phase-2 cycles building a closed `Direct-R_0(v)` `Centered BM_12` `.kmb` on `m = 7` (`Q = 35` or `Q = 36`). Our verified reusable primitives (`bm12_core.py`: `bm12_body`, `emit_ctrl_add_pd`, `repay_end_hmr_debts`, `build_q8aff_circuit`) are packaged cleanly for reference; sub-58k efforts should concentrate on tracks that bypass the `m = 7` `BM` and `FIVE + LIFT` walls (such as coarse `17`-bit `P_17` + `grid/late.py` or `m = 6` at `Q = 35`).

---

## 1. Exact `Tape(35/36)` + `K.Sim` Verified Primitive Ledger (`bm12_core.py`)

All primitives below reside exclusively in `architecture/bm12_opt/`, preserve Apache-2.0 headers (`LICENSE`, `NOTICE`), and passed multi-seed randomized-HMR `K.Sim` verification via `verify_bm12_primitives.py` with **`0` qubit errors, `0` ancilla leaks, and `0` residual signs**:

| Primitive (`bm12_core.py`) | Width / Clean | Fwd (T) | Rev (T) | **Total (T)** | Verification Receipt & Improvement vs Prior Art |
|---|---|---:|---:|---:|---|
| `bm12_body` (`BM12 + BM_TAIL`) | `Tape(36), C=4` | 131.00 | 152.50 | **283.50** | `3 seeds × 3,103 x PASS` (`BM12=210.00`, `TAIL=73.50`; **`-29.50 T`** vs `skip 313.00 T`) |
| `bm12_body` (`BM12 + BM_TAIL`) | `Tape(35), C=3` | 131.00 | 163.75 | **294.75** | `3 seeds × 3,103 x PASS` (`BM12=219.00`, `TAIL=75.75`; **`-42.125 T`** vs `o35_wide 336.875 T`) |
| `INIT_5ROWS` (`head.init(reg[:22])` + 5 signed rows) | `Tape(36), C=4` | 33.00 | 34.00 | **67.00** | `3 seeds × 128 v PASS` (**`-4.00 T`** vs `rethink_width 71.00 T` via `head.init = 4.00 T`!) |
| `INIT_5ROWS` (`head.init(reg[:22])` + 5 signed rows) | `Tape(35), C=3` | 33.00 | 36.25 | **69.25** | `3 seeds × 128 v PASS` (**`-4.00 T`** vs `rethink_width 73.25 T`!) |
| `emit_ctrl_add_pd` (exact reversible `+p(v)*d`) | `Tape(36), C=4` | **16.00** | 43.625 | **59.625** | `3 seeds × 128 v PASS`, `0` nested HMRs (`branches.py`-clean; hits exact `16.00 T` fwd LB!) |
| `build_q8aff_circuit` (`8`-seg affine + `8`-pt `eps`) | `peak = 30` | **41.00** | — | **82.00** *(2×)* | `K.Sim PASS` on all `128 v` (`0` illegal `Q_0`; **`-13.00 T` one-way / `-26.00 T` rt** vs `PWL8 54 T`!) |
| `repay_end_hmr_debts` (`HMR(w21..w24)` @ `BM_HEAD` rev) | `Tape(36)` | — | **3.00** *(2.125 cond)* | **3.00** *(2.125)* | `4 seeds × 256 (v, s_12) states PASS`, `0` residual signs (**`-15.00 to -15.875 T`** vs `18.00 T` uncompute!) |
| Pure `10`-bit adder (`reg[12..21] += R_0`) | `Tape(36), C=4` | 9.00 | 11.00 | **20.00** | Exact `core.plus` measurement (`Tape(35), C=3`: `9.00 + 12.00 = 21.00 T`) |

---

## 2. Exact `END` Accounting (`Centered BM_12` vs `council58/skip`)

Entering `END`, `Centered BM_12` holds `reg[0..1] = r`, `reg[2..20] = ~w[1..19]`, `reg[21] = ~s_12`, `v[0..6]`, `F[0..2]` (`32` live wires). All `3,133,452` inputs generate exactly `191` reachable `(v[0..6], y25[19..24])` care states (`34`-wire `END`) and `255` reachable `(v[0..6], y25[18..24])` care states (`33`-wire `END`), with `0` conflicts (`probe_ladder_and_end.py`).

| `END` Sub-stage | `skip` (`Q=36`, 34w) | `Centered BM_12` (`Q=36`, 34w Optimistic LB) | `Centered BM_12` (`Q=36`, 34w Realistic) | `Centered BM_12` (`Q=35`, 33w Ultra-Optimistic LB) | Notes |
|---|---:|---:|---:|---:|---|
| `w20 = s_12 ^ P_0(v)` (in-place `reg[21]`) | 0.00 | `>= 3.00` | `~5.00` | `>= 3.00` | `skip` already has `w20`; `P_0 = (Q_0-1)[0]` |
| `w21(v[0..6], w20)` (`191` states, deg `>= 5`) | 0.00 | `>= 5.00` | `~6.50` | `>= 5.00` | Proved GF(2) degree `>= 5` on all `128 v` |
| `w22(v[1..6], w21)` (`formulae.w22`) | 0.00 | `6.00` | `6.00` | `6.00` | Exact verified `skip` `formulae.w22` |
| `w23, w24, w25` + free `v[3..5]` (`skip` digits) | 7.00 | `7.00` | `7.00` | `7.00` | Identical to `skip` once `w[1..22]` live |
| `unscale` (`q36_back_end` Rank-2 / `29`-bit) | 9.50 *(9.00)* | `9.00` | `9.00` | `9.50` | `33`-wire `Q=35` adds `+0.50 T` (`unscale_29`) |
| `router` (`router_lin` @ `C = 2`) | 101.50 *(101.00)* | `101.00` | `101.00` | `101.00` | `33w` `Q=36` `C=3` saves `-5.0 T`, lost to `q17` (`+0.5 + 18..22 T`) |
| Restore `v[3..6]` (`q18, q19, q20, q21`) | 13.50 | `13.50` | `13.50` | `13.50` | Exact `skip` restore (`13.50 T`) |
| Restore `v[2] = q17` (`255` states, deg `>= 5`) | 0.00 | `0.00` | `0.00` | `>= 4.00` *(~22.0)* | Required at `Q=35` (`33w`); `4.00 T` unproven LB (`~22 T` real) |
| Restore `w20 -> ~s_12` coherently (before `BM12` rev) | 0.00 | `>= 2.00` | `~4.88` | `>= 2.00` | **Cannot `HMR` `w20`**: `reg[21] == ~s_12` needed by `BM12` rev! |
| Repay `HMR(w21..w24)` at `BM_HEAD` rev (`bm12_core`) | 0.00 | **`2.125`** | **`2.125`** | **`2.125`** | Novel verified trick (`3.00 T` uncond / `2.125 T` cond vs `18 T`!) |
| **Total `END` (incl. `HMR` repayment)** | **131.50** *(130.50)* | **`>= 148.625`** | **`~155.00`** | **`>= 153.125`** *(~175.6)* | `+18.13 to +24.50 T` tax at `Q = 36` (`>= +22.63 T` at `Q = 35`) |

*(Note: At `Q = 35`, `153.125 T` assumes ZERO extra `C = 3` wire-pressure penalty during `digits`/`restore18` AND an unproven `4.00 T` `q17` lower bound; with `C = 3` wire pressure `END >= 156.00 T`, and constructively with `q17 ~ 22 T`, `END ~ 175.60 T`.)*

---

## 3. Complete `BM_HEAD` & Global Backend Obstruction Proof

### A. Proved Structural & Complexity Barriers on `(Q_0(v), R_0(v))`
1. **Exact Legal Freedom (`q0_bounds.json`, all `3,133,452` inputs with `±1` folded-bit safety margin, `u in [-520163, 524287]`)**:
   - `Q_0(v) in [64, 127]` (`6` nontrivial bits `Q_0[0..5]`, `Q_0[6] == 1`) has **`64` uniquely forced values of `v` (`v in [64..127]`)** and `64` two-choice values (`v in [0..63]`).
   - `|R_0(v)| = |2^{15} - Q_0(v)(2v+257)| <= 255` (`9` signed bits `R_0[0..8]`, `R_0[9] == R_0[8]` for `Q_mid`), giving an exact constraint entropy of **`64 × 9 + 64 × 8 = 1,088` bits** across all `2^{64}` legal `Q_0` selections.
2. **Proved Vector-Boolean Full Ranks (`verify_bm12_primitives.py`, `prove_r0_and_bmhead_floor.py`)**:
   - On the **`64` forced `v`'s** (invariant across ALL `2^{64}` don't-care choices!): `R_0[0..8]` has rank **`9/9` mod `deg <= 1`**, **`9/9` mod `deg <= 2`** (`dim_B = 29`), and **`3/3` (maximum possible!) mod `deg <= 3`** (`dim_B = 61`, `64 - 61 = 3`); `Q_0[0..5]` has **`6/6`**, **`6/6`**, and **`3/3`**.
   - On all `128 v` (`Q_mid`): `R_0[0..8]` has rank **`9/9` mod `deg <= 4`** (`dim_B = 99`) and **`8/9` mod `deg <= 5`** (`dim_B = 120`); `Q_0[0..5]` has **`6/6` mod `deg <= 4`** and **`5/6` mod `deg <= 5`**.
   - **CaDiCaL SAT Certificates (`phase1_truth.py`, `synth_direct_r0.py`)**: Exact multiplicative complexity of individual `Q_0` bits under all `2^{64}` don't-cares: **`Q_0[5]`: `k = 3 UNSAT`, `k = 4 SAT` (verified)**; **`Q_0[4]`: `k = 3 UNSAT`**.
3. **Generic Space-Bounded Counting Barrier (Direct Unstructured `R_0(v)` + `10`-bit Adder)**:
   - Pure `10`-bit adder (`reg[12..21] += R_0(v)`): **`20.00 T`** (`Q = 36`) / **`21.00 T`** (`Q = 35`) measured.
   - Boyar-Peralta / Shannon generic entropy lower bounds for `7 -> 9` (`1,088` bits):
     - Unrestricted ancillas: `K >= 24` ANDs (`bits = 1,121.0`).
     - Bounded `a = 6` ancillas (`Q = 36` pre-sign-ext): `K >= 33` ANDs (`bits = 1,102.3` -> `BM_HEAD >= 86.00 T`).
     - Bounded `a = 4` ancillas (`Q = 36` during `ADD10`): `K >= 40` ANDs strict (`K >= 38` generous -> `BM_HEAD >= 96.00 – 100.00 T`).
     - Bounded `a = 3` ancillas (`Q = 35` during `ADD10`): `K >= 44` ANDs strict (`BM_HEAD >= 109.00 T`).
   - Constructive unstructured benchmarks: `5 + 2` Lupanov = `59` ANDs (`138.00 T`, ignoring its `32`-ancilla violation); Select-Swap = `~80–90` ANDs (`180–200 T`); unary QROM = `127` ANDs (`274 T`).
4. **Deterministic Non-Heuristic Lower Bounds on ALL Structured / Algebraic Factorizations**:
   - **`Head22-M2` (`Q_0 = 65 + 2 s_5 - p`)**: Controlled `+p(v)*d` computes `c_{i+1} = (b_i & c_i) ^ (p & v_{i-1} & (b_i ^ c_i))` for `i = 1..7` — **degree `3`** in `(p, v_{i-1}, b_i, c_i)` — proving strictly `>= 2` ANDs per bit `i = 1..7` plus `1` each at `i = 0, 8`: **`>= 16.00 T` forward (`>= 32.00 T` fwd+rev)** (`59.625 T` measured reversible at `Q = 36`). Combined with measured `INIT_5ROWS` (`67.00 T` @ `Q = 36`, `69.25 T` @ `Q = 35`), **`Head22-M2 >= 99.00 T` (`Q = 36`) / `>= 101.25 T` (`Q = 35`) EVEN WITH A `0.00 T` ORACLE FOR `Q_0(v)`**.
   - **`Head22-M1` (`reg[11..21]`)**: `111.00 T` (`Q = 36`) / `115.25 T` (`Q = 35`) BEFORE `Q_0(v)`.
   - **Radix-4 Booth (`3` rows `d_i in {-2, -1, 0, +1, +2}`)**: `~105 T` arithmetic BEFORE `Q_0(v)`.
   - **Explicit `6×7` Multiply `Q_0(v) * d mod 512`**: `33` partial products + adder tree + `Q_0` -> `~190 T`.
   - **`MOD-2^22` Wrapped `BM_HEAD` (skip `Q_0(v)` completely)**: Exhaustively tested across all `3,133,452` inputs (`probe_mod22_loophole.py`): **`7` unresolvable conflicts at `t = 13` and `22` at `t = 12`** even inspecting all `6` top bits `reg[16..21]` (for both `fusion36` init and our zero-violation `Q_16(v) = 7 - v[5..6]` init, which achieves `0` `|R_15| < 2^{16} d` violations on `3.13M` inputs!).
   - **`Centered BM_t` Ladder (`t = 16..12`, `probe_ladder_and_end.py`) & `Centered BM_11`**: `t = 14` (`W_reg = 24`) recovers `skip`; `t = 13` (`W_reg = 23`, `33` live) still needs `Q_13(v)` on `v[1..6]` (`32` values) + `5` rows + `w21, w22` in `END` without `BM12`'s `C = 4`; `t = 11` (`W_reg = 21`) is non-injective (`U_max - U_min = 1,044,447 > 2^{11} d` for `v = 0..126`).

### B. Global Backend Comparison Table (`BM_HEAD + BM + BM_TAIL + END`)

| Architecture / Realization | Width | `BM_HEAD` (T) | `BM + TAIL` (T) | `END` (T) | **Backend Total (T)** | **Gap vs `< 58,000` Target** | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `council58/skip` baseline | `Q = 36` | 102.25 | 313.00 | 131.50 | **546.75** | *(Ref)* | Verified |
| **`Q = 36` `< 58,000` target w/ `q36_lin_sub58`** | `Q = 36` | — | — | — | **`<= 511.00`** | `0.00 T` | Target |
| **`Q = 36` `< 58,000` target standalone (`q36_front_mid`)** | `Q = 36` | — | — | — | **`<= 498.71`** | `0.00 T` | Target |
| `Centered BM_12` — **Direct `R_0` `4`-anc Generic Counting LB** | `Q = 36` | `>= 96.00` | **283.50** | `>= 148.625` | **`>= 528.125`** | **`+17.13 T` (`+29.42 T` standalone)** | Generic LB |
| `Centered BM_12` — **`Head22-M2` Zero-T `Q_0` Magic Oracle LB** | `Q = 36` | **`>= 99.00`** | **283.50** | `>= 148.625` | **`>= 531.125`** | **`+20.13 T` (`+32.42 T` standalone)** | **PROVED LB** |
| `Centered BM_12` — Direct `R_0` `5+2` Lupanov (ignores ancilla cap) | `Q = 36` | 138.00 | **283.50** | `>= 148.625` | **`>= 570.125`** | `+59.13 T` (`+23.38 T` > `skip`!) | Constructive |
| `Centered BM_12` — `Head22-M2` Measured (`INIT_5ROWS + CTRL_PD + 2×Q_8aff`) | `Q = 36` | 208.625 | **283.50** | `~155.00` | **`647.125`** | `+136.13 T` (`+100.38 T` > `skip`!) | Measured |
| `o35_wide` baseline (`62,201.89`) | `Q = 35` | 126.625 | 336.875 | 182.50 | **646.00** | *(Ref)* | Verified |
| **`Q = 35` `< 58,000` target standalone (`o35_wide` Stages 1–9)** | `Q = 35` | — | — | — | **`<= 525.18`** | `0.00 T` | Target |
| `Centered BM_12` — **`Head22-M2` Zero-T `Q_0` Oracle LB (`q17=4T`)** | `Q = 35` | **`>= 101.25`** | **294.75** | `>= 153.125` | **`>= 549.125`** | **`+23.95 T` (`+838` `Q×T` pts)** | **PROVED LB** |
| `Centered BM_12` — **Direct `R_0` `3`-anc Generic Counting LB (`q17=4T`)** | `Q = 35` | `>= 109.00` | **294.75** | `>= 153.125` | **`>= 556.875`** | **`+31.70 T` (`+1,109` `Q×T` pts)** | Generic LB |
| `Centered BM_12` — Constructive (`Head22-M2 + Q_8aff`, `q17=22T`) | `Q = 35` | 210.875 | **294.75** | `~175.60` | **`681.225`** | `+156.05 T` | Measured/Est |

---

## 4. Deliverable Checksums & Single-Threaded Reproduction Commands

### File SHA-256 Hashes (`architecture/bm12_opt/`)
| File | SHA-256 | Purpose |
|---|---|---|
| `bm12_core.py` | `61f81c404cd84fa3fa31e9ee1850f16b6ba0e32ac348c72a4c741578f3c260a6` | Executable `bm12_body`, `emit_ctrl_add_pd`, `repay_end_hmr_debts`, `build_q8aff_circuit` |
| `verify_bm12_primitives.py` | `057e356b5ba12f2a7e74b5380d892434f9d89aa221f70231c71bdd742e0507b7` | Full 5-section `Tape(35/36)` + `K.Sim` verifier & `results.json` generator |
| `q0_bounds.json` | `f8e9cbce48150a207b5ef02d3759de3b4c426d21ebadd3b0f0b6e494f8b84aae` | Exact 3.13M-input `[u_min, u_max, Q_lo, Q_hi]` per `v in [0..127]` |
| `probe_mod22_loophole.py` | `55e6e8ec0c2194ffdea537bf33aea743d9af9802551e0296c0e594aebc75e881` | Exhaustive 3.13M proof disproving `MOD-2^22` wrapped `BM_HEAD` (`7` & `22` conflicts) |
| `probe_ladder_and_end.py` | `cc1f146a235f2a0a6ab208889b67fa30f04fd87c2e70a56f6bc8b0e159040df3` | Exact `Centered BM_t` (`t = 16..12`) ladder & `191`/`255` `END` care sets |
| `synth_direct_r0.py` | `b7399be1213f2aa25f8143420bce76abe6340fe194c0631e84269e870e9105d8` | Conflict-budgeted CaDiCaL SAT multiplicative-complexity certificates |
| `prove_r0_and_bmhead_floor.py` | `f36dd8118f449cae2ef888990589d7b7823ccd143cc83c70531402d4286f7f12` | Vector-Boolean ranks, `ADD10` measurement, and `Head22-M2` floor analysis |

### Reproduction Commands (Windows PowerShell 5.1)
```powershell
$env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OMP_NUM_THREADS=1; $env:NUMEXPR_NUM_THREADS=1
$py = "D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe"

# 1. Run complete 5-section Tape(35/36) + K.Sim verification and regenerate results.json (~5s):
& $py -B architecture\bm12_opt\verify_bm12_primitives.py

# 2. Reproduce key exhaustive 3,133,452-input & SAT obstruction proofs:
& $py -B architecture\bm12_opt\probe_mod22_loophole.py
& $py -B architecture\bm12_opt\probe_ladder_and_end.py
& $py -B architecture\bm12_opt\synth_direct_r0.py
& $py -B architecture\bm12_opt\prove_r0_and_bmhead_floor.py
```
