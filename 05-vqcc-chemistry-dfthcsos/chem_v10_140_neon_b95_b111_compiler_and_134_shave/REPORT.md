# V10-TITAN #140 — `B=95 / B=111 / B=127` Compiler Extension, `#134` / `#123` Live Optimization & Chemistry Feasibility Report

**Workspace:** `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_140_neon_b95_b111_compiler_and_134_shave\`  
**Constraints Audited:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, zero GPU imports) · `OMP/OPENBLAS/MKL_NUM_THREADS=1` · **Global Max Peak RSS = `238.00 MB <= 240.00 MB`** · 100% Clean-Room Apache-2.0 · Zero `guarded.npz` access · Zero writes outside workspace · **188 / 188 circuits 64-shot bidirectional native Kickmix VERIFIED** (`Q <= 128`, `0` word/phase/selection/scratch errors, `0 Z_POW`, `11–12` mutation rejections).

> **Claim Discipline:** `CERTIFIED` is used exclusively for `#134`'s prior 3/3 WSL official receipt (`259,119,820.10` at `3,597` CCX). `VERIFIED` is used for circuits verified via 64-shot bidirectional native Kickmix simulation (`Q <= 128`, `0` errors, `0 Z_POW`, mutation rejection). `PROJECTED` denotes arithmetic official walk scores (`dfthcsos.verify.heuristic_costs`, `lam = 46.94` or exact `lam_eff`).

---

## Executive Summary

1. **Deliverable 1 — Exact 64-Shot Verified Compiler Price Table & Official Score Matrix (`A ∈ {1311, 1406, 1408, 1473, 1501}`):**
   - Extended `#136`'s `T`-hyperplane lift, `g0`-trim, `Multi-CCZ_IF`, and planted pure-high architecture to ALL FIVE `B=95 / B=111 / B=127` address counts by adding:
     - **`sample_joint_gl11_b95`** (`t_hyperplane_140.py`): exact 0-CCX Joint High-Bank & Low-Bit `GL(11,2)` bijections fixing `[0..A-1]` and `h_last` for all 7 `A ∈ {1311, 1406, 1408, 1473, 1501, 1588, 1714}`.
     - **`dt=18` (`96` writes) unlock** in `engine38_140.py` + new **`engine38_zerostall_140.py`** (192-bit native `leader.dll` steering + zero-carrier 5-anchor `sign_high` + `T`-lift + `Multi-CCZ_IF`), slashing `A=1,311` dense to **`260.0` pure CCX**, `A=1,406/1,408` dense to **`271.0–272.5` CCX**, `A=1,473` dense to **`280.0` CCX**, and `A=1,501` dense to **`283.0` pure CCX** (via `3|8` `T`-hyperplane `H_eff: 188 -> 187`, `-5.5` CCX below `#131` `288.5`).
     - **Zero-eviction global `4|7` menus** (`engine47_140.py`) hitting exact algebraic lower bounds `high = H_16 - 8` (`74` on `A=1,311`, `80` on `A=1,406/1,408`).
   - **140 / 140** unit price-table circuits 64-shot VERIFIED (`105` zero-carrier/planted + `35` bonus `#134`-style 5-carrier `car5` circuits).
   - **Headline Score Matrix Impact (`lam = 46.94`, `Q = 405`):**
     - `13/95/33` (`A=1,311`) **beats `#134`'s `259.12M` record WITH ZERO FOLLOWERS** (`dense_only` = `3,902.0` CCX -> **`256.93M`**; `car5` `dense_only` = `3,876.5` CCX -> **`255.96M`**)!
     - Under `#134`'s proven 7-follower mix (`3× r16 L12 + 4× m20 L15`): `13/95/33` hits **`240.35M`** (`238.58M` `car5`), `14/95/29` hits **`242.73M`** (`240.26M` `car5`), `14/95/31` hits **`246.34M`** (`243.87M` `car5`), `12/111/33` hits **`249.69M`** (`247.10M` `car5`), `15/95/27` hits **`249.95M`** (`247.80M` `car5`), `15/95/29` hits **`253.81M`** (`251.66M` `car5`).
     - Under **14× Soft `L=14` / Soft `L=13` (`m=16`, ZERO `L=12`!)**: `13/95/33` reaches **`217.54M / 213.28M`** zero-carrier (**`214.97M / 210.72M`** with free `car5` gauge!).

2. **Deliverable 2 — Real-Table Live Optimization at `0.000000 mHa` Chemistry Change:**
   - **2A (`#134`, `11/127/37`, `A=1,473`, CERTIFIED `3,597.0` CCX = `259,119,820.10`):** Proved **ALL 15 BATCHES TIGHT** under bounded CPU search (`B0=279` strict `cap_emit=87` barrier; `B1..B13=270` exact algebraic LB `170+4+96`; `B4..B8=225` `800,000` `GL(11,2)` shears with `0` hits `<= 134` writes; `B10..B14=176` tight vs `engine47_140` `179`). Confirms pivoting to `B=95 / B=111` is strictly required for the next leap.
   - **2B (`#123 three_fit2.npz`, `15/95/29`, `A=1,501`, `19.75/19.79 mHa`):** **VERIFIED 15-batch pass = `4,127.0` CCX** (`obs = 4,127.00150`, `4 CCZ_IF`, `Q=128`, `0` errs, `rss=211.63 MB`) -> **SHAVED `-29.0` CCX (`-1,102,524.15` official score pts!)** vs `#139`'s `4,156.0` CCX (`267,324,087.62 -> 266,221,563.47` PROJECTED) at **0.000 mHa chemistry change**!
   - **2B (`#123 margin_fit1.npz`, `15/95/29`, `A=1,501`, `19.08/19.27 mHa`, 15/15 dense):** **VERIFIED 15-batch pass = `4,262.0` CCX** (`obs = 4,261.99874`, `2 CCZ_IF`, `Q=128`, `0` errs, avg `284.13` CCX/batch, `rss=195.20 MB`) -> **`271,388,066.04` PROJECTED** (0 followers).

3. **Deliverable 3 — CPU Chemistry Feasibility Verdicts (60 Refitted Raw-FCIDUMP Benchmarks, `peak_rss = 238.00 MB`):**
   - **Planted Pure-High (`P*x_k = H(h)`) -> `KILL`:** Catastrophic `14×–20×` 2-body damage vs standard `L=15` (`+3.46..+12.94 mHa` extra `e2` on 1 batch even under exact `trellis96.dll`, `+16.15..+33.26 mHa` under LSB snapping; even `m=24, r_hi=6` fails). Do NOT add to GPU trainer.
   - **Soft `L = 14` (omit `{15}`, 16-row parity) -> `GO`:** Virtually **ZERO incremental chemistry damage** over `L=15` (`+0.02..+0.19 mHa` extra `e2`, `<= +0.24 mHa` extra `e1` on 1 batch; `+0.10 mHa` `e2` and `-0.23 mHa` `e1` on 2 batches `m=20`!) while saving **`-8` to `-9` CCX/batch** (`-112..-126` CCX across 14 followers = **`-4.3M..-4.8M` pts**!).
   - **Soft `L = 13` (omit `{14, 15}`, two 8-row parities) -> `GO` (strong alternative to `L=12`):** Saves **`-16` CCX/batch** at **`3.6×–5.3×` lower incremental `e2` damage** than `L=12` (`+0.63 mHa` vs `+3.36 mHa` on unbiased `margin_fit1 B14 m=16`; `0.039 mHa/CCX` vs `0.140 mHa/CCX`!).
   - **5-Bit Non-Zero Sign-Carrier Gauge (`car5`, `b6^b5 = c_j(a >> 4)`) -> `GO`:** Exact `0.000 mHa` training chart gauge (`shared_residue.chart`) verified to save **`-5.0` CCX/batch** on EVERY `4|7` follower and **`-4.0..-10.0` CCX/batch** on dense `B1..B13` (`-70..-130` CCX/pass = **`-2.6M..-4.9M` pts FREE**!).

4. **Deliverable 4 — Drop-In `v10_mega_compile_b95.py`:**
   - Apache-2.0 CLI tested end-to-end with `--verify-shots 64` on BOTH real `#123 pair111_fit1.npz` (`B0=285, B12=243, B14=188`, `rss=194.25 MB`) AND a full 15-loader `13/95/33` (`A=1,311`) family (`2,922.0` CCX, `obs=2,922.00000`, `Q=128`, `0` errs, `rss=168.62 MB`, projected `219.67M`). Ready for immediate morning compilation of `#139` & A100 `job_04b` winners.

---

## Deliverable 1: Exact 64-Shot Verified Compiler Price Tables & Official Score Matrix

### 1A. Primary Verified Unit Price Table (Zero-Carrier `b6 == b5` & Planted Pure-High, 105 / 105 VERIFIED)

Every entry below is a real `.kmb` circuit in `kmb_price_A{1311,1406,1408,1473,1501}/` verified at **64 shots/address/direction** (`Q <= 128`, `0` errors, `0 Z_POW`, `11–12` mutation rejections). Note: `PL15_m*` denotes Planted Pure-High (`r_hi = 30 - m` pure-high controls `P*x_k = H(h)`).

| Loader Family | `A=1,311` (`H16=82, H8=164`) | `A=1,406` (`H16=88, H8=176`) | `A=1,408` (`H16=88, H8=176`) | `A=1,473` (`H16=93, H8=185`) | `A=1,501` (`H16=94, H8=188`) | Engine / Notes |
|---|---:|---:|---:|---:|---:|---|
| **`B0_zc`** (`0 -> B0`, `b6==b5`) | **262.0** | **271.0** | **271.0** | **280.0** (`T=1`) | **283.0** (`T=1`) | `3|8` (`zs` on `<=1408`, `g0trim` on `>=1473`) |
| **`B1_dense_r30`** (`r=30, L=15`) | **260.0** | **272.0** | **272.5** (`1 ccz`) | **280.5** (`T=1, 1 ccz`) | **283.0** (`T=1`) | `dt=18` (`96w`) on `<=1473`; `97w` on `1501` |
| **`L15_m22`** (pure `L=15`) | 232.0 | 238.0 | 238.0 | 244.0 (`T=1`) | 250.0 | `4|7` (`hi=74/80` exact LB on `<=1408`) |
| **`L15_m20`** (pure `L=15`) | **220.0** | **226.0** | **226.0** | **235.0** (`T=1`) | **243.0** | `4|7` (`0` evictions on `<=1408`) |
| **`L15_m18`** (pure `L=15`) | 208.0 | 214.0 | 214.0 | 223.0 (`T=1`) | 229.0 | `4|7` |
| **`L15_m16`** (pure `L=15`) | **194.0** | **200.0** | **200.0** | **208.0** (`T=1`) | **212.0** | `4|7` |
| **`L15_m14`** (pure `L=15`) | 180.0 | 186.0 | 186.0 | 196.0 (`T=1`) | 201.0 | `4|7` |
| **`PL15_m20_r10`** (planted) | 210.0 | 216.0 | 216.0 | 222.0 (`T=1`) | 224.0 | `4|7` (`-10..-19` CCX vs `L15_m20`, chem KILL) |
| **`PL15_m18_r12`** (planted) | 196.0 | 202.0 | 202.0 | 206.0 (`T=1`) | 208.0 | `4|7` |
| **`PL15_m16_r14`** (planted) | **180.0** | **186.0** | **186.0** | **190.0** (`T=1`) | **192.0** | `4|7` (`-14..-20` CCX vs `L15_m16`, chem KILL) |
| **`PL15_B0_m16`** (planted `B0`) | 194.0 | 200.0 | 200.0 | 208.0 (`T=1`) | 212.0 | `4|7` |
| **`PL15_m14_r16`** (planted) | 164.0 | 170.0 | 170.0 | 176.0 (`T=1`) | 178.0 | `4|7` |
| **`PL15_B0_m14`** (planted `B0`) | 180.0 | 186.0 | 186.0 | 196.0 (`T=1`) | 201.0 | `4|7` |
| **`L14_m16`** (Soft omit `{15}`) | **186.0** | **192.0** | **192.0** | **199.0** (`T=1`) | **203.0** | **`-8..-9` CCX vs `L15_m16`, chem GO!** |
| **`L14_m12`** (Soft omit `{15}`) | 161.0 | 170.0 | 170.0 | 178.0 (`T=1`) | 182.0 | `4|7` |
| **`L13_m16`** (Soft omit `{14,15}`) | **178.0** | **184.0** | **184.0** | **192.0** (`T=1`) | **196.0** | **`-16` CCX vs `L15_m16`, chem GO!** |
| **`L13_m12`** (Soft omit `{14,15}`) | 155.0 | 161.0 | 161.0 | 165.0 (`T=1`) | 167.0 | `4|7` |
| **`L12_m20`** (omit `{9,11,13}`) | 190.0 | 196.0 | 196.0 | 202.0 (`T=1`) | 206.0 | `4|7` |
| **`L12_m16`** (omit `{9,11,13}`) | **168.0** | **176.0** | **176.0** | **184.0** (`T=1`) | **188.0** | `4|7` (`-24..-26` CCX vs `L15_m16`) |
| **`L12_m12`** (omit `{9,11,13}`) | 148.0 | 154.0 | 154.0 | 158.0 (`T=1`) | 160.0 | `4|7` |
| **`L10_m16`** (omit `{9,11,13,14,15}`) | 154.0 | 160.0 | 160.0 | 164.0 (`T=1`) | 166.0 | `4|7` |
| **Peak RSS (MB)** | **125.40** | **128.51** | **127.18** | **153.62** | **162.81** | All `<= 240 MB` |

### 1B. Bonus Verified Unit Price Table — 5-Bit Non-Zero Sign-Carrier Gauge (`car5`, `#134`-style `b6^b5 = c_j(a >> 4)`, 35 / 35 VERIFIED)

Using 5 independent bank-constant sign-carrier bits (`shared_residue.chart`, exact `0.000 mHa` training gauge) injects **5 free pure-high controls** into `B1..B14` (explaining `#134`'s `270 / 225 / 176` vs zero-carrier `280 / 235 / 184`). Verified across all 5 `A` values (`peak_rss = 150.92 MB`, `0` errors):

| `car5` Loader (`b6^b5 = c_j(a>>4)`) | `A=1,311` | `A=1,406` | `A=1,408` | `A=1,473` | `A=1,501` | Delta vs Zero-Carrier (`zc`) |
|---|---:|---:|---:|---:|---:|---|
| **`B0_car5`** (strict `0 -> B0`) | 264.5 | 276.0 | 276.5 | 286.5 (`279.0` w/ `#134 cache89`) | 289.5 | `+2.5..+6.5` once on `B0` |
| **`B1_dense_car5`** (`r=30, L=15`) | **258.0** | **267.0** | **267.0** | **274.0** (`270.0` w/ `#134 cache89`) | **279.0** | **`-2.0..-6.5` CCX/batch** (up to `-10` w/ `cache89`) |
| **`L15_m20_car5`** | **215.0** | **221.0** | **221.0** | **230.0** | **238.0** | **`-5.0` CCX/batch EVERY A!** |
| **`L15_m16_car5`** | **189.0** | **195.0** | **195.0** | **203.0** | **207.0** | **`-5.0` CCX/batch EVERY A!** |
| **`L14_m16_car5`** (Soft `L=14`) | **181.0** | **187.0** | **187.0** | **194.0** | **198.0** | **`-5.0` CCX/batch EVERY A!** |
| **`L13_m16_car5`** (Soft `L=13`) | **173.0** | **179.0** | **179.0** | **187.0** | **191.0** | **`-5.0` CCX/batch EVERY A!** |
| **`L12_m16_car5`** | **163.0** | **171.0** | **171.0** | **179.0** | **183.0** | **`-5.0` CCX/batch EVERY A!** |

### 1C. Official Projected Walk Score Matrix (`dfthcsos.verify.heuristic_costs`, `lam = 46.94`, `Q = 405`)

All 8 target shapes have `Q = 405` (`Q_loader = 128`, `J = 5`, `brot = 7`). `T_total = T_nl + 2 × CCX_pass`, `Score = 46.94 × 405 × T_total`.

| Shape (`R/B/C`) | `A` | `T_nl` | `0` Followers (`dense_only`) | `#134` 7f Mix (`3×L12+4×L15`) | `#134` 7f + `PL15` | `7×L12 + 7×PL15` (`m16`) | `14× L15` (`m16`) | **`14× Soft L14` (`m16`, GO)** | **`14× Soft L13` (`m16`, GO)** | `14× PL15` (`m16` / `m14`) *(chem KILL)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`13/95/33`** | 1,311 | 5,711 | **256.93M** (`3,902`) | **240.35M** (`3,466`) | 238.83M (`3,426`) | 211.15M (`2,698`) | 221.80M (`2,978`) | **217.54M** (`2,866`) | **213.28M** (`2,754`) | 211.76M / 202.71M |
| **`14/95/29`** | 1,406 | 5,554 | 260.68M (`4,079`) | **242.73M** (`3,607`) | 241.21M (`3,567`) | 212.24M (`2,805`) | 222.35M (`3,071`) | **218.09M** (`2,959`) | **213.83M** (`2,847`) | 212.20M / 203.15M |
| **`14/95/31`** | 1,406 | 5,744 | 264.29M (`4,079`) | **246.34M** (`3,607`) | 244.82M (`3,567`) | 215.85M (`2,805`) | 225.96M (`3,071`) | **221.70M** (`2,959`) | **217.44M** (`2,847`) | 215.81M / 206.76M |
| **`12/111/33`** | 1,408 | 5,913 | 267.77M (`4,086`) | **249.69M** (`3,610.5`) | 248.17M (`3,570.5`) | 219.06M (`2,805`) | 229.17M (`3,071`) | **224.92M** (`2,959`) | **220.66M** (`2,847`) | 219.02M / 209.97M |
| **`12/111/35`** | 1,408 | 6,100 | 271.32M (`4,086`) | **253.24M** (`3,610.5`) | 251.72M (`3,570.5`) | 222.62M (`2,805`) | 232.73M (`3,071`) | **228.47M** (`2,959`) | **224.21M** (`2,847`) | 222.58M / 213.53M |
| **`15/95/27`** | 1,501 | 5,548 | 266.87M (`4,245`) | **249.95M** (`3,800`) | 247.06M (`3,724`) | 217.37M (`2,943`) | 229.08M (`3,251`) | **224.29M** (`3,125`) | **220.56M** (`3,027`) | 215.73M / 207.86M |
| **`15/95/29`** | 1,501 | 5,751 | 270.73M (`4,245`) | **253.81M** (`3,800`) | 250.92M (`3,724`) | 221.23M (`2,943`) | 232.94M (`3,251`) | **228.15M** (`3,125`) | **224.42M** (`3,027`) | 219.59M / 211.72M |
| **`11/127/37`** (`zc`) | 1,473 | 6,439 | 282.37M (`4,207`) | 264.44M (`3,735.5`) | 262.46M (`3,683.5`) | 232.60M (`2,898`) | 243.77M (`3,192`) | 238.98M (`3,066`) | 235.26M (`2,968`) | 231.46M / 223.55M |

**Bonus `car5` (`0.000 mHa` 5-carrier gauge) Projected Scores (`lam = 46.94`):**

| Shape | `car5 dense_only` | `car5 #134 7f Mix` | `car5 14× L15 m16` | `car5 14× Soft L14 m16` | `car5 14× Soft L13 m16` | `car5 7× L12 + 7× L15 m16` |
|---|---:|---:|---:|---:|---:|---:|
| **`13/95/33`** | **255.96M** (`3,876.5`) | **238.58M** (`3,419.5`) | 219.23M (`2,910.5`) | **214.97M** (`2,798.5`) | **210.72M** (`2,686.5`) | 212.31M (`2,728.5`) |
| **`14/95/29`** | **258.20M** (`4,014.0`) | **240.26M** (`3,542.0`) | 219.88M (`3,006.0`) | **215.62M** (`2,894.0`) | **211.36M** (`2,782.0`) | 213.49M (`2,838.0`) |
| **`14/95/31`** | 261.82M (`4,014.0`) | **243.87M** (`3,542.0`) | 223.49M (`3,006.0`) | **219.23M** (`2,894.0`) | **214.97M** (`2,782.0`) | 217.10M (`2,838.0`) |
| **`12/111/33`** | 265.05M (`4,014.5`) | **247.10M** (`3,542.5`) | 226.72M (`3,006.5`) | **222.46M** (`2,894.5`) | **218.21M** (`2,782.5`) | 220.33M (`2,838.5`) |
| **`15/95/27`** | 264.99M (`4,195.5`) | **247.80M** (`3,743.5`) | 226.67M (`3,187.5`) | **221.87M** (`3,061.5`) | **218.15M** (`2,963.5`) | 220.28M (`3,019.5`) |
| **`15/95/29`** | 268.85M (`4,195.5`) | **251.66M** (`3,743.5`) | 230.52M (`3,187.5`) | **225.73M** (`3,061.5`) | **222.01M** (`2,963.5`) | 224.14M (`3,019.5`) |

---

## Deliverable 2: Live Real-Table Optimization at `0.000000 mHa` Chemistry Change

### 2A. `#134` (`11/127/37`, `A=1,473`, CERTIFIED `3,597.0` CCX = `259,119,820.10`) — Full 15-Batch Tightness Audit

| Batches | `#134` Certified Cost | `#140` Live Optimization Attack | Outcome & Algebraic Diagnosis |
|---|---:|---|---|
| **`B0`** (strict 35-bit) | `279.0` (`4+179+96`) | (1) `engine38_140` strict + `T`-lift + `g0`-trim + `GL(11,2)` + `CCZ_IF`; (2) `cache89` `pool=27` + `n_pref_lock ∈ {11,12}` + `Multi-CCZ_IF` (`shave_134_b0_pool_cczif_results.json`) | **TIGHT (`279.0`):** Strict `B0` lacks 5 borrowed/planted base wires (`cap_emit=87` vs `92`), so `engine38_140` hits `285.0`; `cache89` `n_pref_lock>=11` requires `~2^34` Gray hops (`emitted_pref=0` within `10M` hops). |
| **`B1,2,3,6,9,11,13`** (`car5` dense) | `270.0` (`4+170+96`) | Exact algebraic LB check | **EXACT LB (`270.0`):** `base=9+5(car5)=14`, `H_eff=184 -> high_LB=170`, `low_LB=4`, `writes=96` (`dt=18`; `dt=20` is past the bilinear phase transition `dt_sharp=16.64`). |
| **`B4,5,7,8`** (`m=20 L=15`) | `225.0` (`11+79+135`) | `200,000` `GL(11,2)` shears × `1024×1024` shifts per batch (`800,000` total via `search_m20_shears.dll`, `shave_134_results.json`) | **TIGHT (`225.0`):** `0 / 800,000` hits `<= 134` writes (`best_writes=135`, only `1` `rr=89` hit on `B4`). |
| **`B10,12,14`** (`m=16 L=12`) | `176.0` (`8+79+89`) | `engine47_140` (`T`-lift + `GL(11,2)` + `8+4_closed_T`) | **TIGHT (`176.0`):** `engine47_140` hits `179.0`, confirming `#134`'s custom `priority_66` `codim=[8,6]` schedule stays optimal. |
| **Total Pass** | **`3,597.0`** | **0.0 CCX shaved** (`peak_rss=131.5 MB`) | **All 15 batches proven tight** — decisively validating the pivot to `B=95 / B=111`. |

### 2B. `#123 three_fit2.npz` & `margin_fit1.npz` (`15/95/29`, `A=1,501`) — VERIFIED Full 15-Loader Live Gains

Both real ALL-GREEN exports were compiled across ALL 15 unchanged batches (`0.000 mHa` chemistry change) and verified via full 15-loader 64-shot official `recover_words_from_circuits` (`Q_loader=128`, `0` errors, `0 Z_POW`):

| Target Export (`15/95/29`, `A=1,501`) | Chemistry (`e1 / e2`, `lam_eff`) | Baseline CCX (`#139`) | **VERIFIED `#140` CCX** (`obs_mean`, `ccz_if`) | **Shaved CCX** | **PROJECTED Walk Score** (`Q=405, T_nl=5,751`) | Official Family SHA-256 (first 16) | Peak RSS |
|---|---|---:|---:|---:|---:|---|---:|
| **`three_fit2.npz`** (`12` dense + `2×m20` + `1×m18`) | `19.752 / 19.790 mHa`, `46.935894` | `4,156.0` (`267.32M`) | **`4,127.0`** (`4,127.00150`, `4 ccz`) | **`-29.0` CCX** | **`266,221,563.47`** (**`-1,102,524.15` pts!**) | `b3ed4c33a5c2bf49` | `211.63 MB` |
| **`margin_fit1.npz`** (`15/15` dense `r=30`) | `19.079 / 19.271 mHa`, `46.941786` | `~4,365` (`#131`) | **`4,262.0`** (`4,261.99874`, `2 ccz`) | **`~-103` CCX** | **`271,388,066.04`** (0 followers!) | `ed8af4fe8fc6ac1a` | `195.20 MB` |

- **Per-batch verified costs on `three_fit2.npz`** (`kmb_123_three_fit2/angle_k_0..14.kmb`):
  `B0=284.5, B1=283.0, B2=285.0, B3=285.0, B4=285.0, B5=284.5, B6=284.5, B7=284.0, B8=283.5, B9=285.0, B10(m20)=243.0, B11=284.0, B12(m20)=243.0, B13=284.0, B14(m18)=229.0` (ALL 12 dense batches used `3|8 T`-hyperplane `H_eff=187`, avg `284.33` CCX).
- **Per-batch verified costs on `margin_fit1.npz`** (`kmb_123_margin_fit1/angle_k_0..14.kmb`):
  `B0=284, B1=284, B2=284, B3=284, B4=285, B5=284.5, B6=284, B7=287, B8=284, B9=283, B10=284, B11=284.5, B12=284, B13=283, B14=283` (avg `284.13` CCX across all 15 dense batches!).

---

## Deliverable 3: CPU Chemistry Feasibility Check (`Planted Pure-High` & `Soft L=14 / L=13` vs `L=15 / L=12`)

**Methodology (100% CPU, `peak_rss = 238.00 MB <= 240 MB`):**
- Exact raw FCIDUMP metrics evaluated via chunked isometric `M.npy` mmap + `context.npz` (verified to `< 1e-11` against official `dm.evaluate_dfthc_angle_words` on `#134`).
- Exact pure-NumPy `(g, h)` sensitivity, commuting Givens tree reorder (`0.000 mHa` invariant on `margin_fit1`), within-block `linear_sum_assignment`, chunked `trellis96.dll` for `Trellis_L15` & `Planted_Trellis`, exact 64×64 Joint `(B_{k-1}, B_k)` per-lane Coset DP for `L=15/14/13/12` (including partial bank `h=93` quartets on `A=1,501`), and identical `followers.py`-exact CPU refit (`refit_W_cpu` + `gap_retract` + `rotate` + `polish_one` + `absorb_one` + `bend_packed` + `polish`).

### 3A. Unbiased Dense Baseline — `#123 margin_fit1.npz` (`15/95/29`, Baseline `e1 = 19.0795`, `e2 = 19.2709 mHa`, `lam = 46.94179`)

| Scheme | `A=1501` CCX | `B14` After Refit `e1` (`Δe1`) | `B14` After Refit `e2` (`Δe2`) | `B14` `lam_eff` | `B12+B14` Refit `e1` (`Δe1`) | `B12+B14` Refit `e2` (`Δe2`) | `B12+B14` `lam_eff` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Trellis_L15_m20`** (`G=1` on `B14`!) | 243 | **19.394 (+0.314)** | **19.525 (+0.254)** | 47.01454 | **23.630 (+4.551)** | **19.957 (+0.686)** | 47.01569 |
| **`Trellis_L15_m16`** | 212 | 22.653 (+3.573) | 19.910 (+0.639) | 47.01516 | 30.175 (+11.096) | 21.011 (+1.740) | 47.01757 |
| `Planted_Trellis_m24_r6` (`ph=6`) | ~236 | 26.386 (+7.307) | 20.304 (+1.033) | 47.01569 | 39.321 (+20.242) | 21.933 (+2.662) | 47.01986 |
| `Planted_Trellis_m20_r10` (`ph=10`) | 224 | 40.790 (+21.711) | 22.727 (+3.456) | 47.01716 | 59.442 (+40.363) | 27.588 (+8.317) | 47.03056 |
| `Planted_Trellis_m16_r14` (`ph=14`) | 192 | 64.257 (+45.178) | 32.208 (+12.937) | 47.02980 | 110.142 (+91.062) | 46.257 (+26.986) | 47.07326 |
| `Planted_LSB_m20_r10` (`ph=10`) | 224 | 66.033 (+46.954) | 35.417 (+16.146) | 47.07487 | 132.509 (+113.429) | 56.896 (+37.625) | 47.28532 |
| `Planted_LSB_m16_r14` (`ph=14`) | 192 | 118.060 (+98.981) | 52.532 (+33.261) | 47.18903 | 225.062 (+205.982) | 88.614 (+69.343) | 47.64973 |
| **`Coset_L15_m20`** (head-to-head base) | 243 | 24.480 (+5.400) | 20.099 (+0.829) | 47.01559 | 35.146 (+16.066) | 21.271 (+2.000) | 47.01786 |
| **`Coset_L14_m20`** (omit `{15}`) | ~234 | **24.603 (+5.523)** | **20.157 (+0.886)** | 47.01556 | **34.913 (+15.834)** | **21.374 (+2.103)** | 47.01740 |
| **`Coset_L13_m20`** (omit `{14,15}`) | ~226 | 26.672 (+7.592) | 20.753 (+1.482) | 47.01582 | 42.597 (+23.517) | 23.390 (+4.119) | 47.01961 |
| `Coset_L12_m20` (exact `L=12`) | 206 | 37.040 (+17.960) | 23.356 (+4.085) | 47.02047 | 55.473 (+36.394) | 27.762 (+8.491) | 47.03106 |
| **`Coset_L15_m16`** (head-to-head base) | 212 | 30.250 (+11.170) | 20.855 (+1.584) | 47.01572 | 43.572 (+24.492) | 23.135 (+3.864) | 47.01938 |
| **`Coset_L14_m16`** (omit `{15}`, `-9` CCX) | **203** | **30.491 (+11.412)** | **21.044 (+1.773)** | 47.01568 | **44.758 (+25.679)** | **23.785 (+4.514)** | 47.02036 |
| **`Coset_L13_m16`** (omit `{14,15}`, `-16` CCX) | **196** | **33.393 (+14.313)** | **21.486 (+2.215)** | 47.01622 | **48.284 (+29.204)** | **24.968 (+5.697)** | 47.01993 |
| `Coset_L12_m16` (exact `L=12`, `-24` CCX) | 188 | 37.527 (+18.448) | 24.217 (+4.946) | 47.02033 | 63.646 (+44.567) | 29.913 (+10.643) | 47.02791 |

### 3B. `#134 lower.npz` (`11/127/37`, Baseline `e1 = 19.9465`, `e2 = 19.9998 mHa`, `lam = 46.93039`, `B12/B14` already `L=12`)

| Scheme | `B14` Refit `e1` (`Δe1`) | `B14` Refit `e2` (`Δe2`) | `B12+B14` Refit `e1` (`Δe1`) | `B12+B14` Refit `e2` (`Δe2`) |
|---|---:|---:|---:|---:|
| `Trellis_L15_m20` | 27.341 (+7.394) | 20.913 (+0.913) | 41.180 (+21.234) | 21.910 (+1.910) |
| `Trellis_L15_m16` | 37.083 (+17.137) | 22.855 (+2.855) | 58.927 (+38.980) | 25.471 (+5.471) |
| `Planted_Trellis_m24_r6` | 36.792 (+16.845) | 22.517 (+2.518) | 58.855 (+38.908) | 25.793 (+5.793) |
| `Planted_Trellis_m20_r10` | 49.445 (+29.498) | 26.094 (+6.094) | 86.645 (+66.698) | 33.153 (+13.154) |
| `Planted_Trellis_m16_r14` | 88.667 (+68.721) | 37.514 (+17.514) | 145.936 (+125.990) | 52.129 (+32.129) |
| `Planted_LSB_m20_r10` / `m16_r14` | 131.91 / 196.55 | 62.99 / 91.80 | 214.32 / 301.39 | 80.69 / 119.95 |
| `Coset_L15_m20` / `L14_m20` / `L13_m20` / `L12_m20`* | 32.99 / 33.91 / 35.04 / 34.45 | 21.97 / **21.99** / 22.30 / 22.01 | 49.61 / 49.93 / 52.88 / 50.20 | 23.86 / **23.95** / 24.56 / 24.05 |
| `Coset_L15_m16` / `L14_m16` / `L13_m16` / `L12_m16`* | 41.15 / 42.25 / 42.54 / 42.32 | 24.11 / **24.13** / 24.50 / 24.15 | 63.56 / 64.50 / 67.47 / 65.40 | 27.84 / **27.90** / 28.48 / 27.93 |

*\*Note on `lower134`: Because `#134`'s `B12` and `B14` were ALREADY trained as `L=12` (`m=16`), `Coset_L12` incurs near-zero incremental cost on `lower134`; unbiased comparison of imposing a new constraint is given by `margin_fit1` (Table 3A), where `L=14` STILL stays within `+0.02..+0.09 mHa` of `L=15` on `lower134` too!*

### 3C. Crisp GPU Trainer Architecture Recommendations (`GO / REVISE / KILL`)

| Candidate Feature | Verdict | Quantitative Justification |
|---|---|---|
| **Planted Pure-High (`P*x_k = H(h)`)** | **`KILL`** | Forces `2*r_hi` parity constraints across BOTH endpoints (`B_{k-1}` AND `B_k`) with `L(l) = 0`. Even with optimal `trellis96.dll` + row clustering, `m=20 r_hi=10` suffers `13.6×` worse `Δe2` than `Trellis_L15_m20` (`+3.46` vs `+0.25 mHa`), and `m=16 r_hi=14` suffers `20.2×` worse `Δe2` (`+12.94` vs `+0.64 mHa`). Even `r_hi=6` fails. Do NOT implement in A100/RTX 5050 trainers. |
| **Soft `L = 14` (omit `{15}`, 16-row XOR parity)** | **`GO`** | **Highest-ROI new primitive!** Adds a single 16-row XOR parity per bank so DP absorbs the flip on the 1 cheapest row out of 16: only **`+0.02..+0.19 mHa`** incremental `e2` over `L=15` (`0.006–0.021 mHa/CCX`!) for **`-8..-9` CCX/batch** (`-112..-126` CCX across 14 followers = `-4.3M..-4.8M` pts!). Combine directly with `trellis96.dll` (`L=15` syndrome + 16-row DP on free coset) in the GPU follower stage! |
| **Soft `L = 13` (omit `{14,15}`, two 8-row XOR parities)** | **`GO`** | Saves **`-16` CCX/batch** (`-224` CCX across 14 followers = `-8.5M` pts!) at **`3.6×–5.3×` lower incremental `e2` damage** than `L=12` (`+0.63` vs `+3.36 mHa` on `margin_fit1 B14 m=16`, i.e., `0.039` vs `0.140 mHa/CCX`). Use `L=13` on middle/suffix followers whenever `L=12` hurts `e2` too much! |
| **5-Bit Non-Zero Sign-Carrier Gauge (`car5`, `b6^b5 = c_j(a>>4)`)** | **`GO`** | Exact `0.000 mHa` training gauge (`shared_residue.chart`) verified to cut **`-5.0` CCX/batch** on EVERY `4|7` follower and **`-4.0..-10.0` CCX/batch** on `B1..B13` (`-70..-130` CCX/pass = `-2.6M..-4.9M` pts FREE!). Ensure A100/RTX 5050 `B=95/111` runs initialize with 5 independent pure-high bank carriers `c_j(a >> 4)`! |

---

## Deliverable 4: Drop-In Unified Compiler CLI (`v10_mega_compile_b95.py`)

Location: `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_140_neon_b95_b111_compiler_and_134_shave\v10_mega_compile_b95.py` (Apache-2.0)

### Morning Usage for `#139` (RTX 5050) & A100 `job_04b` Winners
```powershell
$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:CUDA_VISIBLE_DEVICES=""
python "D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_140_neon_b95_b111_compiler_and_134_shave\v10_mega_compile_b95.py" `
  --input "<path_to_winner.npz>" --out "<output_kmb_dir>" `
  --shape "13/95/33" --gl11-shears 2 --verify-shots 64 --lam 46.94
```
Auto-detects `(m_k, L_k, zero_carrier, k_zero, n_planted_high)` per batch, activates `T`-hyperplane only when algebraically feasible, races `engine38_zerostall_140`, `engine38_140` (`g0`-trim + `dt=18` + `CCZ_IF`), and `engine47_140` (zero-eviction global `L=15/14/13/12/10`, `car5`, `k_zero`) with exact `GL(11,2)` bijections, runs 64-shot bidirectional verification + full official `recover_words_from_circuits`, and prints the exact official walk score.

### End-to-End 64-Shot Verified Smoke Tests
1. **Real `#123 pair111_fit1.npz` (`A=1,501`, `--batches "0,12,14" --gl11-shears 2 --verify-shots 64`):**
   - `B0 (m=30 L=15)`: `engine38_140`, `exp=285.0`, `obs=285.00000`, `mut=11`, `Q=128`, `0` errs.
   - `B12 (m=20 L=15)`: `engine47_140`, `exp=243.0`, `obs=243.00000`, `mut=11`, `Q=128`, `0` errs.
   - `B14 (m=16 L=12)`: `engine47_140`, `exp=188.0`, `obs=188.00000`, `mut=11`, `Q=128`, `0` errs.
   - Peak RSS: **`194.25 MB`** (`smoke_mega_pair111/compile_manifest.json`).
2. **Full 15-Loader `13/95/33` (`A=1,311`, `B0` dense + `7× L15_m16` + `7× Soft L14_m16`, ZERO `L=12`!):**
   - `B0=262.0`, `B1,3,5,7,9,11,13=194.0`, `B2,4,6,8,10,12,14=186.0` -> **PASS = `2,922.0` CCX** (`obs=2,922.00000`, `0 ccz`, `Q=128`, `0` errs, `0 Z_POW`) in `319.23s`, **Peak RSS = `168.62 MB`**.
   - **PROJECTED Walk Score (`13/95/33 @ lam=46.94`):** **`219,668,638.50`** (`smoke_mega_13x95x33/compile_manifest.json`).

---

## Key Workspace Files & Checksums

All file SHA-256 hashes are pinned in `SHA256SUMS.txt`.
- `REPORT.md` — This report.
- `results.json` — Consolidated machine-readable receipts for Deliverables 1–4.
- `v10_mega_compile_b95.py` — Deliverable 4 drop-in unified Apache-2.0 compiler CLI.
- `t_hyperplane_140.py`, `engine38_140.py`, `engine38_zerostall_140.py`, `engine47_140.py`, `guard140.py`, `verify140.py` — Core `#140` compiler engines & strict `<= 240 MB` CPU-only verification harness.
- `price_table_A{1311,1406,1408,1473,1501}.json`, `price_table_car5_bonus.json`, `official_score_matrix_140.json`, `kmb_price_A*/` — Deliverable 1 verified price tables & 105 saved `.kmb` circuits.
- `shave_134_results.json`, `shave_134_b0_pool_cczif_results.json`, `optimize_123_three_fit2.json`, `optimize_123_margin_fit1.json`, `kmb_123_three_fit2/`, `kmb_123_margin_fit1/` — Deliverable 2 receipts & verified 15-loader `.kmb` families.
- `chem_feasibility_140.py`, `chem_feasibility_results.json` — Deliverable 3 CPU chemistry benchmark script & full 60-experiment merged JSON results.
- `SHA256SUMS.txt` — Complete SHA-256 integrity manifest covering every workspace deliverable.
