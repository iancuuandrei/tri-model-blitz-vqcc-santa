# Q = 35 (`m = 6` & `m = 5`) Coarse-U + `grid/late.py` + `r150` Taps + `DIV1_lin` Sub-58k Architectural Audit

## Executive Verdict: **HONEST STRUCTURAL OBSTRUCTION ACROSS ALL FOUR TRACKS**

Exhaustive **`3,133,452`-input** precision audits and **`Tape(35)` / `Tape(34)` + `K.Sim`** circuit audits prove that **none** of the four tested levers breaks `< 58,000` (`< 1,657.1429 T` at `Q = 35`, `< 1,705.8824 T` at `Q = 34`):

1. **Coarse `19`-bit `P_19` (`step = 4`) & `18`-bit `P_18` (`step = 8`) on `m = 6` (`DIV1_lin` AND `j6_1` continued-root):** **Falsified by the universal `spanU < 16.0` U-unit tolerance wall** (mirroring `q36_coarse17`'s `0/207` obstruction on `m = 7`). Across all `m in {5, 6, 7}`, phase tolerance is invariant at `tol_U = ±8.0` U-units (`span = 16.0` U). Dropping `P` to step `4` adds `±2.0` U from `DIV2` truncation plus `±2.0` U from `H_19` rounding, causing **every `L >= 5` `P_19` and every `P_18` config to fail on `3,133,452` inputs** (`-116.3M` to `-5,185M`). The sole `P_19` survivor (`LIN mux+m18 P19 L=4`, `+24.5M`) inflates `C` to `[0, 190]` (8-bit carry — strictly worse than `P_20`).
2. **`grid/late.py` (`U[0..2]` delayed) + `r150` Taps on `Q = 35, m = 6` `20`-bit `P_20`:**
   - **Audited & `K.Sim`-verified exact saving (`bench_late_main_m6.py`, `peak = 35`):** Delaying `U[0]` until `BM` row `t = 0` (`C_rev = 4` across `BM_HEAD` + `13` `BM` rows) saves **exact `-8.00 T`** (`365.50 -> 357.50 T`, NOT `-12.75 T`, because `m = 6`'s `L = 6` rows save `-0.50 T`/row at `C = 3 -> 4`, vs `-0.75 T`/row on `m = 7`'s `L = 7` rows). Delaying `U[1]` (`U[0]` live) saves `-7.50 T`; `U[2]` saves `-7.00 T`; `U[0,1]` (`C = 5`) saves `-15.00 T`; `U[0,1,2]` (`C = 6`) saves `-21.00 T`.
   - **Why it cannot close the `+16 T` gap on `630.50 T` (`L = 6`) or `+20 T` gap on `646.00 T` (`L = 7`):**
     - `630.50 T` (`F5dm1 + D2dm1`) **fails** both `RAW0` (`-1.7M`) and `t = 0` rank-32 taps (`-27.7M`) even on exact Taylor — so it **cannot** delay `U[0]`! With full `r160`-style rank-150 physical taps (`+27` new 0-T dims over `short_body.py`'s `123`), `630.50 T` reaches `+35.7M (239.42 T)` -> **`BUD_58k = 286.72 T`** vs `>= 305 T` `L = 6` `FIVE + LIFT` floor (**`+18 to +53 T` shortfall**).
     - `649.00 T` (`L = 6`) and `664.50 T` (`L = 7`) DO pass `RAW0` (`+72.8M`, `+51.3M`) on exact Taylor, so `delay U[0]` beats `r150(std)` by `+7.41 T` and `+8.75 T` net (`BUD = 280.97 T` and `263.15 T`), but their `+18.5/+34.0 T` pricier frontends still leave them **`+24 to +33 T` short** (`ij17+oct8`: `649 T` drops to `RAW0 = +20.1M -> BUD = 272.40 T`, `664.5 T` fails `RAW0` at `-41.2M`).
     - `j6_1 L = 7` (`o35_l7_mid`, `61,521.75`) passes `RAW0 = +65.6M` on exact Taylor (`BUD = 167.53 T` with `-8.00 T` delay), still `< 176.75 T` bare-square + tight `LIFT` floor (`0.00 T` cubic) and `254.50 T` actual `K10`.
3. **`m = 5` (`q in [32..63], d in [65..127]`) on `Q = 35` AND `Q = 34`:**
   - **Verified massive outer savings:** `Tape(35)` / `Tape(34)` + `K.Sim`-audited outer stages (`ROOT+CENTRE = 54.00 T`, `DIV1_lin(F1=5, dm1) ~ 215 T`, `DIV2(r20, F2=1, dm1) = 208.00 T`, `BM+TAIL = 228.00 T / 221.00 T delay0` at `Q = 35`, `237.00 / 230.00 T` at `Q = 34`, `v_alive_in_END = 1`) expand the `< 58,000` `P -> U` budget to **`403 – 418 T` at `Q = 35`** and **`420 – 433 T` at `Q = 34`**!
   - **Precision wall forces `L <= 6` (`C <= 376`) or `L = 5` (`C <= 753`):** All `m = 5` `L >= 7` (`P_21`) and `P_20` (`step = 4`) configs **fail** on `3,133,449` inputs (`-121.8M` to `-320,215M`) due to `2×` steeper `dH/dP = 3/65`. Both `L = 6` (`+81.2M` mux / `+43.3M` dm1) and `L = 5` (`+163.3M` mux / `+146.6M` dm1, `RAW0 = +94.4M`) pass `3.13M` (`x >= 4`), including realistic `ij18 + bin32` on `D1_dm1+D2_mux L=5` (`+44.4M`, `RAW0 = +13.6M`).
   - **Compounding `FIVE + LIFT` explosion (`>= 475 – 570 T` vs `403 – 433 T` budget, `+55 to +152 T` shortfall):**
     - `K.Sim`-verified `m_top` Mod-3x 6-ROW SQ bare kernels (`audit_m5_lower_bound.py`): **`127.625 T`** (`w = 9, L = 6`) and **`103.500 T`** (`w = 8, L = 5`).
     - Mandatory fractional pairs (`ij <= 19`: `26–29` pairs, `>= 30–36 T`) + mandatory `±611 H` cubic & `16.96 H` quartic (derivative `1833 H` mathematically requires **`11` mag bits + sign = `12` bits** for `<= 0.45 H`; even 41-triple Inside-Mod-3x Walsh `ijk <= 14` has `2.86 H` error!) -> **`FIVE >= 250 – 285 T`**.
     - Mandatory `15`/`16`-bit `LIFT` (`L = 13/14` at `C_rev = 3` blocked in `NW.game_add` -> `6–7` ghost bits!) with `s`-mandatory forward **`A7 + s` (`L = 6`, `1,226` states, `c_hi in 0..47`)** / **`A8 + s` (`L = 5`, `2,432` states, `c_hi in 0..94`)** and signed cubic shift `±9.55` / `±19.09` in `C` -> **`LIFT >= 215 – 295 T`**.
     - `m = 5` continued-root `CR (alpha = 1)` requires `F1 = 5` (`F1 = 4` fails at `-950.2M`), adding `+140 T` in `DIV1` (`BUD ~ 263–280 T`) while `L = 6` (`C in [0, 252]`, `±244 H` cubic) still needs `FIVE + LIFT >= 380 T` (**`+100 T` shortfall**).
4. **Bonus `Q = 34` Check on `m = 6`:** Dropping `Q = 35 -> 34` adds `+48.74 T` budget (`58,000/34 = 1,705.88 T`), but losing 1 wire across `NORM (+8 T)`, `DIV1 (+5 T)`, `DIV2 (+9 T)`, `FIVE+LIFT (+20 T)`, and `END (+15 T, 1 clean wire in router)` incurs `~+57 T > +48.74 T` net penalty even with `U[0]` delayed in `MAIN`.

---

## 1. Exact `Tape(35)` + `K.Sim`-Verified `grid/late.py` Port on `m = 6` `MAIN` (`bench_late_main_m6.py`)

All 7 delayed-bit schedules were verified on `Tape(35)` through `MAIN + endpoint.recode + restore + MAIN_rev` across 3 random HMR seeds (`1,799` inputs, `0` qubit errors, `0` residual signs):

| Configuration (`Q = 35, m = 6`) | `BM_HEAD` (T) | `BM` (T) | `BM_TAIL` (T) | **Total `MAIN` (T)** | **Delta vs `365.50`** | `U[0]` Taps Available? |
|---|---:|---:|---:|---:|---:|---|
| Baseline (no delay, `C_rev = 3`) | 91.00 | 217.00 | 57.50 | **365.50** | `0.00` | Full `r150` (`rank = 150`) |
| **`delay U[0] = 1` (`C_rev = 4`, 13 BM rows)** | **89.50** | **210.50** | **57.50** | **357.50** | **`-8.00`** | `t = 0` only (`rank = 32`) |
| `delay U[1] = 1` (`C_rev = 4`, 12 BM rows) | 89.50 | 211.00 | 57.50 | **358.00** | **`-7.50`** | Full `r150` (`U[0]` live!) |
| `delay U[2] = 1` (`C_rev = 4`, 11 BM rows) | 89.50 | 211.50 | 57.50 | **358.50** | **`-7.00`** | Full `r150` (`U[0..1]` live!) |
| `delay U[0,1] = (0,1)` (`C_rev = 5`, 12 BM rows) | 88.50 | 204.50 | 57.50 | **350.50** | **`-15.00`** | `t = 0` only |
| `delay U[1,2] = (0,1)` (`C_rev = 5`, 11 BM rows) | 88.50 | 205.50 | 57.50 | **351.50** | **`-14.00`** | Full `r150` (`U[0]` live!) |
| `delay U[0,1,2] = (0,0,1)` (`C_rev = 6`, 11 BM rows) | 88.00 | 199.00 | 57.50 | **344.50** | **`-21.00`** | `t = 0` only |

*Audited `m = 6` `NW.game_add` reverse table (`n = 6, 7, 8, 9`, `F = 1`, `L = 3, 4, 5, 6`): `C = 3 -> (4.0, 5.5, 7.0, 8.5)`, `C = 4 -> (4.0, 5.0, 6.5, 8.0)`, `C = 5 -> (4.0, 5.0, 6.0, 7.5)`, `C = 6 -> (4.0, 5.0, 6.0, 7.0)`. Audited `m = 6` GF(2) tap ranks (`bench_div2_coarse_and_taps.py`): `short_body` = `123` (`149` cols), full `r160`-style `BM_HEAD + BM` = **`150`** (`201` cols), `t = 0`-only = **`32`** (`32` cols).*

---

## 2. Full `3,133,452`-Input Physical Tap & `grid/late.py` Audit on `m = 6` `20`-Bit `P_20` `DIV1_lin`

| Frontend (`Q = 35, m = 6`) | `H(T)` Model | `RAW0` (M) | `REL33` (M) | `t = 0` (`-8 T` MAIN) | `r150` (std `500.5 T`) | **Best Physical `BUD_58k`** | `FIVE + LIFT` Floor |
|---|---|---:|---:|---:|---:|---:|---:|
| `630.5 T L=6` (`F5dm1+D2dm1`) | Exact Taylor | `-1.7M` | `+91.8M` | `-27.7M` (FAIL) | `+35.7M (239.42 T)` | **286.72 T** (`r150`) | `>= 305 T` (`+18 T`) |
| `649.0 T L=6` (`F5mux+D2dm1`) | Exact Taylor | **`+72.8M`** | `+125.0M` | **`+72.8M` (`RAW0`, 234.67 T)** | `+79.5M (234.08 T)` | **280.97 T** (`delay0`) | `>= 305 T` (`+24 T`) |
| `649.0 T L=6` (`F5mux+D2dm1`) | `ij17+oct8` | **`+20.1M`** | `+63.0M` | **`+20.1M` (`RAW0`, 243.24 T)** | `+22.9M (242.39 T)` | **272.40 T** (`delay0`) | `>= 305 T` (`+33 T`) |
| `649.0 T L=7` (`F5mux+D2dm1`) | Exact Taylor | `-4.1M` | `+67.2M` | `-31.4M` (FAIL) | `+29.4M (240.71 T)` | **266.94 T** (`r150`) | `>= 290 T` (`+23 T`) |
| `646.0 T L=7` (`F5dm1_1ms+m19`) | Exact Taylor | `-6,175.1M` | `+57.9M` | `-52.8M` (FAIL) | `+29.9M (240.59 T)` | **270.05 T** (`r150`) | `>= 290 T` (`+20 T`) |
| `664.5 T L=7` (`F5mux+D2m19`) | Exact Taylor | **`+51.3M`** | `+96.1M` | **`+51.3M` (`RAW0`, 237.00 T)** | `+45.9M (237.75 T)` | **263.15 T** (`delay0`) | `>= 290 T` (`+27 T`) |
| `664.5 T L=7` (`F5mux+D2m19`) | `ij17+oct8` | `-41.2M` | `+60.5M` | `-56.8M` (FAIL) | `+25.0M (241.79 T)` | **250.35 T** (`r150`) | `>= 290 T` (`+40 T`) |

---

## 3. Full `3,133,452`-Input Coarse `P_19` (`step = 4`) & `P_18` (`step = 8`) Screen on `m = 6`

*(Ideal `U_exact` probe ceilings on `m = 6`: `step = 2` -> `+426.8M`, `step = 4` -> `+350.7M`, `step = 8` -> `+186.0M`. Real `DIV1 + DIV2` hits `spanU > 16.0` everywhere!)*

| Architecture (`m = 6`, ALL `3,133,452` inputs) | `P` (step) | `L_eff` | `H` Range | `C` Range | `3M_R33` Margin | `RAW0` Margin | Verdict |
|---|---|---:|---|---|---:|---:|---|
| `LIN F5_mux + D2_r18_m18` (`u0_p0`) | `P_19 (4)` | 6 | `[0, 3040]` | `[0, 48]` | `-338.6M` | `-370.6M` | **FAIL** (`sp = 17.7`) |
| `LIN F5_mux + D2_r18_m18` (`u0_p0`) | `P_19 (4)` | 5 | `[0, 3040]` | `[0, 95]` | `-2,668.6M` | `-3,474.1M` | **FAIL** (`x <= 3` + tail) |
| `LIN F5_mux + D2_r18_m18` (`u0_p0`) | `P_19 (4)` | 4 | `[0, 3040]` | **`[0, 190]`** | `+24.5M (241.93 T)` | `-142.2M` | **OBSTRUCTED** (`8b` carry!) |
| `LIN F5_mux + D2_r18_dm1` (`u0_p0`) | `P_19 (4)` | 5 | `[0, 3040]` | `[0, 95]` | `-116.3M` | `-1,071.3M` | **FAIL** (`sp = 16.7`) |
| `LIN F5_dm1 + D2_r18_m18` (`u0_p0`) | `P_19 (4)` | 5 | `[0, 3040]` | `[0, 95]` | `-268.2M` | `-2,409.7M` | **FAIL** (`sp = 17.7`) |
| `LIN F5_dm1 + D2_r18_dm1` (`u0_p0`) | `P_19 (4)` | 5 | `[0, 3040]` | `[0, 95]` | `-742.3M` | `-1,791.6M` | **FAIL** (`sp = 18.0`) |
| `LIN F5_mux + D2_r17_m17` (`u_tag`) | `P_18 (8)` | 4, 5 | `[0, 1520]` | `[0, 95/48]` | `-3,929M / -4,588M` | `-8,692M` | **FAIL** (`sp = 23.5..25.0`) |
| `j6_1` CR `P_20` (`p_xor`, ref) | `P_20 (2)` | 6 / 7 | `[0, 4064]` | `[0, 64 / 32]` | **`+155.8M / +100.9M`** | `-4,583M / +65.6M` | Reference (`L=7` `RAW0` PASS) |
| `j6_1` CR `P_20` (`p_xor`) | `P_20 (2)` | 8 | `[0, 4063]` | `[0, 16]` | `-44.9M` | `-277.5M` | **FAIL** (`sp = 17.2`) |
| `j6_1` CR `P_19` (`u0_p0` / `u_tag`) | `P_19 (4)` | 5 | `[0, 2032]` | `[0, 64]` | `-146.2M` | `-266.1M` | **FAIL** (`sp = 16.7`) |
| `j6_1` CR `P_19` (`u0_p0` / `u_tag`) | `P_19 (4)` | 6 | `[0, 2032]` | `[0, 32]` | `-201.5M / -435.2M` | `-261.5M` | **FAIL** (`sp = 17.2`) |
| `j6_1` CR `P_19` (`u0_p0`) | `P_19 (4)` | 7 | `[0, 2032]` | `[0, 16]` | `-407.6M` | `-1,229.0M` | **FAIL** (`sp = 20.9`) |
| `j6_1` CR `P_18` (`u_tag`) | `P_18 (8)` | 4, 5 | `[0, 1016]` | `[0, 64/32]` | `-5,185M / -4,886M` | `-7,873M` | **FAIL** (`sp = 24.0..25.7`) |

---

## 4. Exhaustive `3,133,449`-Input (`x >= 4`) & `Tape(35)`/`Tape(34)` `m = 5` Audit

### A. Verified `m = 5` Outer Stages & Budget
- **`Q = 35` (`< 58,000` = `1,657.14 T`)**: `NORM U5 (95.0)` + `ROOT (40.0, Tape)` + `CENTRE (14.0, Tape)` + `DIV1_lin(F1=5, dm1) (~215.0, Tape)` + `DIV2(r20, F2=1, dm1) (208.0, Tape; mux ~220)` + `SCALE (10.5)` + `MAIN (~305.0 std / ~296.0 delay0; BM+TAIL = 228.0 / 221.0 K.Sim verified)` + `END (~128.0; v_alive = 1 -> 4 clean wires)` + `Phase (230–238 T)` = **`1,239 – 1,254 T`** -> **`BUD_58k = 403 – 418 T`**.
- **`Q = 34` (`< 58,000` = `1,705.88 T`)**: `NORM mirror (103.0)` + `RC (54.0)` + `DIV1 (~216.0)` + `DIV2 (215.0)` + `SCALE (10.5)` + `MAIN (~317.0 std / ~307.5 delay0; BM+TAIL = 237.0 / 230.0 K.Sim verified)` + `END (~135.0; 3 clean wires)` + `Phase (230–235 T)` = **`1,273 – 1,286 T`** -> **`BUD_58k = 420 – 433 T`**.

### B. Full `3,133,449`-Input Precision & Realistic `H(T)` Ablation (`m = 5`)

| `m = 5` Variant (`x >= 4`) | `L` | `H(T)` Model | `sp` | `H` / `C` Range | `3M_R33` Margin | `RAW0` Margin | `Q = 35` `BUD_58k` |
|---|---:|---|---:|---|---:|---:|---:|
| `DIV1_lin (F5_mux+D2_mux)` `P_21` | 7, 8, 9 | Exact | `20.0..54.5` | `[0, 24072]` / `[0, 188..47]` | `-695M..-320B` | `-1.3B..-321B` | FAIL |
| `DIV1_lin (F5_mux+D2_mux)` `P_20 (s=4)` | 5, 6, 7 | Exact | `18.7..32.9` | `[0, 12037]` / `[0, 376..94]` | `-318M..-34.5B` | `-547M..-35.3B` | FAIL |
| `CR (a=1, F5)` `P_21` | 7, 8, 9 | Exact | `18.5..38.8` | `[0, 16132]` / `[0, 126..32]` | `-122M..-27.5B` | `-753M..-35.0B` | FAIL |
| `CR (a=1, F5)` `P_21` | 6 / 5 | Exact | `15.1` | `[0, 16132]` / `[0, 252 / 504]` | `+54.7M / +110.5M` | `+14.7M / +24.7M` | `~263 / 268 T` (`+100 T` short) |
| **`DIV1_lin (D1_dm1+D2_dm1)` `P_21`** | **6** | **Exact** | `15.0` | `[0, 24073]` / **`[0, 376]`** | **`+43.3M (238.13 T)`** | `+0.9M` | **403.5 T** |
| `DIV1_lin (D1_dm1+D2_dm1)` `P_21` | 6 | `ij18 + bin32` | `17.1` | `[0, 24073]` / `[0, 376]` | `-70.5M` | `-453.2M` | FAIL |
| **`DIV1_lin (D1_dm1+D2_dm1)` `P_21`** | **5** | **Exact** | `13.7` | `[0, 24074]` / **`[0, 753]`** | **`+146.6M (230.00 T)`** | **`+94.4M (232.94 T)`** | **417.7 T (`delay0`)** |
| `DIV1_lin (D1_dm1+D2_dm1)` `P_21` | 5 | `ij18 + bin32` | `17.1` | `[0, 24074]` / `[0, 753]` | `-2.8M` | `-232.8M` | FAIL |
| **`DIV1_lin (D1_dm1+D2_mux)` `P_21`** | **5** | **Exact** | `12.3` | `[0, 24074]` / **`[0, 753]`** | **`+183.8M (228.49 T)`** | **`+128.2M (230.90 T)`** | **407.7 T (`delay0`)** |
| **`DIV1_lin (D1_dm1+D2_mux)` `P_21`** | **5** | **`ij18 + bin32`** | `16.5` | `[0, 24074]` / **`[0, 753]`** | **`+44.4M (237.96 T)`** | **`+13.6M (245.83 T)`** | **392.8 T (`delay0`)** |

### C. Why `m = 5` `FIVE + LIFT` Still Exceeds `403 – 433 T` by `+55 to +152 T`
- **`FIVE` (`>= 260–285 T` at `L = 6`, `>= 250–275 T` at `L = 5`)**:
  - `K.Sim`-verified `m_top` Mod-3x bare 6-ROW SQ kernel (`Q = 35`): **`127.625 T`** (`w = 9`: `DIV3 11.0 + SQ6 97.5 + MUL3 19.125`) / **`103.500 T`** (`w = 8`: `DIV3 9.0 + SQ6 82.5 + MUL3 12.0`).
  - Mandatory `26–29` fractional pairs (`ij <= 19`, `>= 30–36 T`) + mandatory `±611 H` cubic (`11` mag bits + sign = `12` bits for `<= 0.45 H`; `10b` -> `0.90 H`, `9b` -> `1.81 H`, `8b` -> `3.63 H`, `7b` -> `7.29 H`; even 41-triple Inside-Mod-3x Walsh `ijk <= 14` has `2.86 H` error!) + `16.96 H` quartic (`5` bits) = **`>= 115–140 T`**.
- **`LIFT` (`>= 215–245 T` at `L = 6`, `>= 255–295 T` at `L = 5`)**:
  - `T += C` (`15`-bit at `L = 6`, `16`-bit at `L = 5`) hits `NW.game_add` block (`L = 13/14` unsupported at `C_rev = 3`), forcing `6–7` ghost bits!
  - Exhaustive audit across all `1,195,040` unique reachable `P`: `s`-oblivious forward is **impossible** (`min_A_k = None`), minimum exact forward requires **`A7 + s + c0..c2` (`11` bits, `1,226` states, `c_hi in 0..47`)** at `L = 6` and **`A8 + s + c0..c2` (`12` bits, `2,432` states, `c_hi in 0..94`)** at `L = 5`; signed cubic shifts `C` by **`±9.55` (`L = 6`) / `±19.09` (`L = 5`)**, forcing both quadratic AND signed cubic inside `LIFT` forward AND reverse!
- **Combined `m = 5` `DIV1_lin` floor = `>= 475–570 T` vs `403–433 T` budget (`+55 to +152 T` shortfall at BOTH `Q = 35` and `Q = 34`).**

---

## 5. Reusable Assets & Reproduction (`architecture/o35_coarse_lin/`)

All files live exclusively inside `architecture/o35_coarse_lin/` with Apache-2.0 `LICENSE` & `NOTICE`:
- `bench_late_main_m6.py`: `K.Sim`-verified `Q = 35, m = 6` `grid/late.py` delayed-`U[0..2]` `MAIN` builder (`357.50 T` for `U[0]` delayed, `-8.00 T`).
- `bench_div2_coarse_and_taps.py`: Exact `m = 6` tap GF(2) rank audit (`123` vs `150` vs `32`) and `18/17`-row `DIV2` `Tape(35)` audit.
- `bench_m5_outer.py` & `audit_m5_lower_bound.py`: `Tape(35)`/`Tape(34)` + `K.Sim`-verified `m = 5` outer stages & `w = 9 / 8` `m_top` Mod-3x bare kernels (`127.625 / 103.500 T`).
- `phase1_3m_decisive.py`, `phase1_m5_l6_and_m6_taps.py`, `check_m5_sub58_viability.py`, `audit_m5_and_walsh_mod3.py`: Full `3,133,452`-input verification suites and JSON outputs consolidated in `results.json`.
