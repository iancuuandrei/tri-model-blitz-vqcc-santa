<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10-TITAN #153 Report: Generalized `A ∈ [900..1536]` Compiler (`v10_mega_compile_v153.py`), Super-Orbital `B = 79` 56-Circuit Verified Price Table, `#148` Rolling `B0`, and `#152` Batched `CCZ_IF` Integration

> **Strict Hardware, Memory, Clean-Room & Verification Receipt**
> - **Hardware / Threading:** 100% CPU-ONLY (`CUDA_VISIBLE_DEVICES=""`), Single-Threaded (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `BLIS_NUM_THREADS=1`). ZERO `torch`/CUDA imports (RTX 5050 untouched).
> - **Memory Guard:** Hard `SetProcessWorkingSetSizeEx` working-set cap `<= 240 MB` enforced in [`guard153.py`](guard153.py) across every process. Maximum observed Peak RSS across all scripts/workers: **`186.00 MB <= 240 MB`** (Deliverable 1 price table max worker: `168.09 MB`; Deliverable 2 rolling `B0` + batched `CCZ_IF`: `139.84 MB`; Deliverable 3 full 15-loader `16/79/25` official smoke test + `A = 900` `ns = 10` check: `186.00 MB`).
> - **Clean-Room Policy:** 100% Apache-2.0, exclusive Chemistry (`dfthcsos`), ZERO `guarded.npz`, ZERO Kaggle/Drive uploads, ZERO WSL invocations, ZERO modifications to `#143`/`#148`/`#152` (reused `#143`'s `search_143.dll` and `planes143.dll` read-only).
> - **Verification Labels:**
>   - **VERIFIED:** Real `.kmb` circuits verified via **exact symbolic proof over all `A` addresses and all `2^M` HMR trajectories** + **64-shot bidirectional native Kickmix simulation** via unmodified `dfthcsos.scoreinfra.circuits.recover_words_from_circuits` (`repeats = 16`, `Q <= 128`, `0` word/phase/selection/scratch errors, `0 Z_POW`, **`11–13` mutation rejections per circuit**). Total 64-shot verified `.kmb` circuits in workspace: **`107`** (`56` Deliverable 1 price table + `34` Deliverable 2 ablations/prototypes + `15` Deliverable 3 full `16/79/25` smoke test + `2` `A = 900` `ns = 10` CLI check).
>   - **PROJECTED:** Exact official walk scores computed via unmodified `dfthcsos.verify.heuristic_costs` (`λ_eff = 46.94`) strictly from 64-shot **VERIFIED** unit prices.

---

## Executive Summary

V10-TITAN `#153` extends `#143`'s clean-room compiler to **ALL 8 NEW PARETO ADDRESS COUNTS** (Super-Orbital `B = 79 > N = 76` `A ∈ {1261, 1340, 1419, 1498}` and Secondary Pareto `A ∈ {1294, 1297, 1336, 1381}`) AND arbitrary `A ∈ [900..1536]` (`ns ∈ {10, 11}`), integrates `#148`'s generalized `B0` Early-Anchor Rolling Quadratic Protection and `#152`'s Batched `k`-Qubit Shared-Factor `CCZ_IF` Merging (`1 - 2^{-k}`), and resolves six `#143` edge-case bugs:

1. **Six `#143` Generalization Bugs Found & Fixed Cleanly:**
   - **Low-`A` `cut` Intersection Violation (`cache89_153.py`):** `#143` set `cut = max(n_pref_lock + 12, 24)` for `B1`, violating `pool_size + n_base + 2*(W - cut) - H_steer >= n_keep_anc` on low `A` (`A = 1261, 1294, 1297`). Fixed by computing `pool_size` first and bounding `cut` analytically via `max_cut_ok`.
   - **`pre_lift` DOF Guard (`cache89_153.py`):** `#143` attempted `pre_lift` whenever `(rem8-1)*30 + 9 + n_car < H_main`, which lacked the `>= 34` residual quadratic DOF on `A = 1261` (`rem8 = 5`, DOF `23`). Enforcing `pre_dof >= 34` cleanly activates `pre_lift` on **`A = 1340, 1381, 1419, 1498, 1501`** (`H_eff = H_8 - 1`, saving `-1` CCX/loader!) while falling back cleanly to `full` on `A = 1261` and `post_rem1` on **`A = 1297, 1473`** (`rem8 = rem16 = 1`, collapsing `A = 1297` identically to `A = 1294`!).
   - **`balanced_555` `resR` Drop Bug (`priority66_153.py`):** `#143` only passed `[dt_t, dt_t - 2]` to `resR`, causing `balanced_555` to silently fail whenever `d_base >= 16` (`A <= 1340`). Passing full descending `dt_r_list` and realistic `dt_phys_cap` fixed `balanced_555` across all `A <= 1381`.
   - **`priority_66` `H_work = 89` (`A = 1419`) Zero-Eviction Threshold (`priority66_153.py`):** `#143` hardcoded `H_work <= 88` instead of `H_work <= cap_total - 5` (`90`), missing zero-eviction full-beam `Q66` on `A = 1419` (`H_16 = 89`, `free_slots = 6 >= 5`). Now all 5 followers on `A = 1419` compile at **EXACT `0` evictions**!
   - **Full `ns = 10` (`A ∈ [900..1024]`) Support (`Emit153`, `gl_general_153.py`, `verify153.py`):** Eliminated every hardcoded `ns = 11` / `q >= 46` / `free = 82` / `o << 11` assumption; verified `car5_quad` rank `+5` across all 637 `A ∈ [900..1536]` (`0` failures) and live 64-shot CLI compilation on `A = 900` (`ns = 10`, `B0 = 227`, `B1 = 219`, `L15_m20 = 191`, `L12_m16 = 139`).
   - **General `GL(ns, 2)` High-Bank Automorphism Sampler (`sample_joint_gl_153`):** Automatically extracts exact valid high-bank `GL(k, 2)` / `S_k` / shear subgroups fixing `[0..A-1]` and `h_last` for ANY `A ∈ [513..2048]`.

2. **Deliverable 1 — 56/56 64-Shot Verified `car5_quad` Price Table (`price_table_v153.json`):**
   - All **8 new Pareto `A` values × 7 loader types = 56 circuits** compiled & 64-shot bidirectionally verified (`Q <= 128`, `0` errors, `0 Z_POW`, `11` mutation rejections each, max worker Peak RSS **`168.09 MB`**, all `.kmb` saved in `kmb_price_v153/`).
   - On `A = 1498` (`18/79/23`, `H_8 = 188`), generalized `#148` rolling `B0` + `pre_lift` hit **`B0 = 284.0` (`-4.0` vs `#143`'s `H_8 = 188` `288.0`)** and **`B1 = 276.0` (`-2.0` vs `#143`'s `278.0`)**!

3. **Deliverable 2 — `#148` Generalized Rolling `B0` & `#152` Batched `CCZ_IF` (`d2_batched_cczif_b0_results.json`):**
   - **Generalized `#148` Rolling `B0` (`anc = 4 + 6 rolling` vs `anc = 7`, ALL regimes `post_rem1`/`pre_lift`/`full`):** Verified **`-1.50` to `-3.50` CCX** free savings on `B0`: `A = 1473 real #148` (`280.5 -> 279.0`), `A = 1473 car5_quad` (`282.5 -> 279.0`), `A = 1498` (`287.5 -> 284.0`), `A = 1501` (`287.5 -> 285.0`), `A = 1297` (`261.0 -> 259.0`; `--deep`: `258.0`)!
   - **Integrated `#152` Batched `k`-Qubit Shared-Factor `CCZ_IF` (`combo_hmr_batched_cczif` + `Emit153` + exact symbolic & 64-shot `verify153`):**
     - Verified standalone `k = 2, 3, 4` on `A = 1498` & `A = 1501`: exact `1 - 2^{-k}` (`3.75036`, `4.87397`, `5.93703` on `1498`; `3.75068`, `4.87534`, `5.93645` on `1501`, `mut = 13`).
     - Verified **FIRST FULL-SCALE `k = 2` BATCHED `CCZ_IF` LOADER (`A = 1501 B1`, `anc = 2`)**: **`277.7500`** (**64-shot obs `277.74901`**, `ccx = 277, ccz = 1, bks = [2], Q = 128, mut = 13`), beating unbatched `278.00` by `-0.250` CCX and pure bridge `279.00` by `-1.250` CCX!
     - At `max_pair_tries = 2400`, deep shared-pair `CCZ_IF` pushed `A = 1501 B1_anc2` even further to **`277.5000`** (`obs = 277.49959`, `-1.50` vs bridge, `-0.50` vs `#143`'s `278.0`), `A = 1498 B1_anc2` to `278.5000` (`-1.50` vs bridge), `A = 1501 B0_anc2` to `291.0000` (`-1.00` vs bridge), and `A = 1473 B0_anc2` to `283.5000` (`-1.50` vs bridge).
     - **Honest Net Production Takeaway:** Because `#148` rolling `B0` + auto `n_keep_anc = 4` already achieves `br = 0, ccz = 0` on all 56/56 price-table circuits, batched `CCZ_IF` adds `0.0` CCX on top of `0`-bridge circuits while acting as a verified `-0.25..-1.50` CCX terminal-cliff shield on high-`A` / tight-anchor tables.

4. **Deliverable 3 — Unified Production CLI [`v10_mega_compile_v153.py`](v10_mega_compile_v153.py), Official Score Matrix [`official_score_matrix_v153.json`](official_score_matrix_v153.json), and 15-Loader `16/79/25` Smoke Test:**
   - **Full 15-Loader Synthetic `16/79/25` (`A = 1,340`) `car5_quad` Dense-Only Smoke Test (`--fast --verify-shots 64`):**
     - **VERIFIED** via unmodified `dfthcsos.scoreinfra.circuits.recover_words_from_circuits`: **`3,851.00 CCX/pass`** (`obs = 3851.00000`, `Q = 128`, `z_pow = 0`, `0` errors across all 15 loaders, Peak RSS **`186.00 MB`**).
     - Exact projected official walk score @ `λ_eff = 46.94`: **`242,394,780.32` (`242.395M < 243.730M`!)** — beating public SOTA `243.73M` by `-1.335M` with **ZERO followers** even in `--fast` mode (`241.712M` in `--deep`, **`225.707M` with `H1 (7F)`**, **`222.293M` with `H4full`**)!

---

## Deliverable 1: Full 64-Shot Verified `car5_quad` Price Table (`price_table_v153.json`)

Every number below is a **64-shot bidirectional Kickmix VERIFIED** `.kmb` circuit saved under `kmb_price_v153/` (`Q <= 128`, `0` errors, `0 Z_POW`, `11` mutation rejections each, max worker Peak RSS **`168.09 MB`**).

| Loader Type | `A=1261` (`15/79/27`) | `A=1294` (`14/87/29`) | `A=1297` (`11/111/39`) | `A=1336` (`20/63/22`) | `A=1340` (`16/79/25,26`) | `A=1381` (`15/87/27`) | `A=1419` (`17/79/24,25`) | `A=1498` (`18/79/23`) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H_16 / r_16`** | `79 / 13` | `81 / 14` | `82 / 1` *(T_post)* | `84 / 8` | `84 / 12` | `87 / 5` | `89 / 11` | `94 / 10` |
| **`H_8 / r_8` (`3\|8` regime)** | `158 / 5` *(full)* | `162 / 6` *(full)* | `163 / 1` *(T_post)* | `167 / 0` *(full)* | `168 / 4` *(T_pre)* | `173 / 5` *(T_pre)* | `178 / 3` *(T_pre)* | `188 / 2` *(T_pre)* |
| **`B0_car5`** (`st`, `ccz`) | **253.0** (`4, 0`) | **257.0** (`4, 0`) | **258.0** (`5, 0`) | **262.0** (`4, 0`) | **263.0** (`5, 0`) | **268.0** (`5, 0`) | **273.0** (`5, 0`) | **284.0** (`5, 0`) |
| **`B1_dense_car5`** (`st`, `ccz`) | **246.0** (`2, 0`) | **250.0** (`2, 0`) | **250.0** (`2, 0`) | **255.0** (`2, 0`) | **255.0** (`2, 0`) | **259.0** (`1, 0`) | **264.0** (`1, 0`) | **276.0** (`2, 0`) |
| **`L15_m20_car5`** (`ev`, `Q`) | **212.0** (`0, 117`) | **214.0** (`0, 119`) | **214.0** (`0, 119`) | **217.0** (`0, 122`) | **217.0** (`0, 122`) | **220.0** (`0, 125`) | **222.0** (`0, 127`) | **238.0** (`12, 128`) |
| **`L14_m20_car5`** (`ev`, `Q`) | **204.0** (`0, 119`) | **206.0** (`0, 121`) | **206.0** (`0, 121`) | **209.0** (`0, 124`) | **209.0** (`0, 124`) | **212.0** (`0, 127`) | **214.0** (`0, 128`) | **227.0** (`14, 128`) |
| **`L13_m20_car5`** (`ev`, `Q`) | **193.0** (`0, 118`) | **195.0** (`0, 120`) | **195.0** (`0, 120`) | **198.0** (`0, 123`) | **198.0** (`0, 123`) | **201.0** (`0, 126`) | **203.0** (`0, 128`) | **215.0** (`12, 128`) |
| **`L15_m16_car5`** (`ev`, `Q`) | **186.0** (`0, 120`) | **188.0** (`0, 122`) | **188.0** (`0, 122`) | **191.0** (`0, 125`) | **191.0** (`0, 125`) | **194.0** (`0, 128`) | **197.0** (`0, 128`) | **207.0** (`9, 128`) |
| **`L12_m16_car5`** (`ev`, `Q`) | **160.0** (`0, 117`) | **162.0** (`0, 119`) | **162.0** (`0, 119`) | **165.0** (`0, 122`) | **165.0** (`0, 122`) | **168.0** (`0, 125`) | **172.0** (`0, 127`) | **183.0** (`8, 128`) |

- **Exact `T`-Hyperplane Verification:** `A = 1297` (`rem8 = rem16 = 1`) collapses identically onto `A = 1294` (`H_eff = 162, 81`), and `A = 1340` (`rem8 = 4`, `pre_lift`) collapses identically onto `A = 1336` (`H_eff = 167, 84`)!

---

## Deliverable 2: `#148` Rolling `B0` & `#152` Batched `CCZ_IF` Controlled Verification (`d2_batched_cczif_b0_results.json`)

All 34 circuits verified via 64-shot bidirectional Kickmix (`recover_words_from_circuits`, `Q <= 128`, `0` errors, `0 Z_POW`, `11–13` mutation rejections, Peak RSS **`139.84 MB`**).

### 2A. Generalized `#148` `B0` Early-Anchor Rolling Quadratic Protection (`anc = 4 + 6 rolling` vs `anc = 7`, same seed & 36M budget)

| Case (`A`, Regime) | `anc = 7` (No Roll) | `anc = 4 + 6 Rolling` (`#153`) | **Verified Savings** | Stalls / `CCZ` Change |
|:---|---:|---:|---:|:---|
| **`A = 1473` Real `#148` `B0`** (`post_rem1`) | `280.50` (`obs 280.49992`) | **279.00** (`obs 279.00000`) | **`-1.50 CCX`** | `st: 5 -> 4`, `ccz: 1 -> 0` |
| **`A = 1473` `car5_quad` `B0`** (`post_rem1`) | `282.50` (`obs 282.50001`) | **279.00** (`obs 279.00000`) | **`-3.50 CCX`** | `st: 7 -> 4`, `ccz: 1 -> 0` |
| **`A = 1498` `car5_quad` `B0`** (`pre_lift`) | `287.50` (`obs 287.49934`) | **284.00** (`obs 284.00000`) | **`-3.50 CCX`** | `st: 8 -> 5`, `ccz: 1 -> 0` |
| **`A = 1501` `car5_quad` `B0`** (`pre_lift`) | `287.50` (`obs 287.49839`) | **285.00** (`obs 285.00000`) | **`-2.50 CCX`** | `st: 8 -> 6`, `ccz: 1 -> 0` |
| **`A = 1297` `car5_quad` `B0`** (`post_rem1`) | `261.00` (`obs 261.00000`) | **259.00** (`obs 259.00000`) | **`-2.00 CCX`** | `st: 8 -> 6` (`--deep`: `258.0`) |
| **`A = 1340` `car5_quad` `B0`** (`pre_lift`) | `265.00` (`obs 265.00000`) | **265.00** (`obs 265.00000`) | `+0.00 CCX` | `st: 7 -> 7` (`--deep`: `263.0`) |

### 2B. Integrated `#152` Batched `k`-Qubit Shared-Factor `CCZ_IF` (`1 - 2^{-k}`) & Deep Shared-Pair Terminal Solver (`A = 1498, 1501, 1473`)

| Test Case (`A`, Loader, `anc = 2`) | Pure Bridge (`max_ccz=0`) | Unbatched `CCZ_IF` (`220` tries) | **V153 Batched / Deep Shared-Pair** | **64-Shot Obs Mean** | Gain vs Bridge / Unbatched |
|:---|---:|---:|---:|---:|---:|
| **`A = 1501` `B1_dense`** *(k=2 batched, 1600 tries)* | `279.00` (`br=2`) | `278.00` (`ccz=2`) | **277.75** (`ccz=1, bks=[2], mut=13`) | **277.74901** | **`-1.25 / -0.25 CCX`** |
| **`A = 1501` `B1_dense`** *(deep 2400 tries)* | `279.00` (`br=2`) | `278.00` (`ccz=2`) | **277.50** (`ccz=1, br=0, mut=12`) | **277.49959** | **`-1.50 / -0.50 CCX`** |
| **`A = 1498` `B1_dense`** *(deep 2400 tries)* | `280.00` (`br=2`) | `279.00` (`ccz=2`) | **278.50** (`ccz=1, br=0, mut=12`) | **278.49974** | **`-1.50 / -0.50 CCX`** |
| **`A = 1501` `B0_car5`** *(deep 2400 tries)* | `292.00` (`br=6`) | `291.50` (`ccz=1`) | **291.00** (`ccz=2, br=4, mut=12`) | **290.99576** | **`-1.00 / -0.50 CCX`** |
| **`A = 1498` `B0_car5`** *(deep 2400 tries)* | `290.00` (`br=6`) | `289.00` (`ccz=2`) | **289.00** (`ccz=2, br=4, mut=12`) | **289.00054** | **`-1.00 / +0.00 CCX`** |
| **`A = 1473` `B0_car5`** *(deep 2400 tries)* | `285.00` (`br=6`) | `284.00` (`ccz=2`) | **283.50** (`ccz=1, br=4, mut=12`) | **283.49945** | **`-1.50 / -0.50 CCX`** |

- **Standalone `k = 2, 3, 4` `Emit153` Batched `CCZ_IF` Receipts (`A = 1498` & `A = 1501`, `recover_words_from_circuits`, `mut = 13`):**
  - `A = 1498`: `k=2` `3.75036` (`theo 3.75`), `k=3` `4.87397` (`theo 4.875`), `k=4` `5.93703` (`theo 5.9375`, saves `+1.063` vs unbatched).
  - `A = 1501`: `k=2` `3.75068` (`theo 3.75`), `k=3` `4.87534` (`theo 4.875`), `k=4` `5.93645` (`theo 5.9375`, saves `+1.064` vs unbatched).

---

## Deliverable 3: Exact Official Walk Score Matrix (`official_score_matrix_v153.json`) & End-to-End Smoke Tests

**PROJECTED** official walk scores computed via unmodified `dfthcsos.verify.heuristic_costs` at **`λ_eff = 46.94`** strictly from 64-shot **VERIFIED** unit prices (`v153` for all 10 new Pareto shapes; `v143` for the 6 `job_04db` reference shapes). Bold entries beat public SOTA `243.73M`.

| Shape | `A` | `RB` | `RC` | `Q` | `T_nl` | **`dense_only`** | **`3xL12`** | **`H1 (7F)`** | **`H4full (8F)`** | **`H1_L13`** | `14xL15_m20` | `14xL12_m16` |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`18/79/23`** *(04da2)* | `1498` | **1422** | 414 | 406 | 5162 | 256.478M | 245.844M | **240.050M** | **236.505M** | **236.543M** | **236.200M** | **206.852M** |
| **`17/79/25`** *(04da2)* | `1419` | 1343 | 425 | 406 | 5227 | 250.894M | **240.374M** | **233.971M** | **230.464M** | **231.074M** | **228.482M** | **201.801M** |
| **`17/79/24`** *(04da2)* | `1419` | 1343 | 408 | 405 | 5127 | 248.375M | **237.881M** | **231.493M** | **227.995M** | **228.604M** | **226.018M** | **199.403M** |
| **`16/79/26`** *(04da2)* | `1340` | 1264 | 416 | 405 | 5173 | 244.078M | **233.813M** | **228.033M** | **224.611M** | **225.144M** | **223.851M** | **196.171M** |
| **`16/79/25`** *(04da2)* | `1340` | 1264 | 400 | **404** | **5080** | **241.712M** | **231.472M** | **225.707M** | **222.293M** | **222.824M** | **221.535M** | **193.923M** |
| **`15/79/27`** *(04da2)* | `1261` | 1185 | 405 | **404** | 5111 | **237.142M** | **227.357M** | **222.198M** | **218.937M** | **219.316M** | **219.088M** | **191.477M** |
| **`14/87/29`** *(sec)* | `1294` | 1218 | 406 | 405 | 5538 | 248.128M | **238.090M** | **232.615M** | **229.269M** | **229.725M** | **228.965M** | **201.285M** |
| **`15/87/27`** *(sec)* | `1381` | 1305 | 405 | 405 | 5532 | 253.223M | **242.843M** | **236.911M** | **233.451M** | **234.022M** | **232.463M** | **204.783M** |
| **`20/63/22`** *(B=63)* | `1336` | 1260 | 440 | **389** | **4829** | **228.118M** | **218.258M** | **212.707M** | **209.420M** | **209.931M** | **208.690M** | **182.104M** |
| **`11/111/39`** *(rem1)* | `1297` | 1221 | 429 | 405 | 6172 | 260.218M | 250.181M | 244.706M | **241.360M** | **241.816M** | **241.056M** | **213.376M** |
| `11/127/35` *(04db ref)* | `1473` | 1397 | 385 | 405 | 6245 | 273.146M | 262.424M | 255.580M | 252.006M | 252.994M | 249.192M | **223.110M** |
| `12/111/35` *(04db ref)* | `1408` | 1332 | 420 | 405 | 6100 | 265.808M | 255.200M | 248.964M | 245.428M | 246.075M | 243.983M | **216.304M** |
| `12/111/33` *(04db ref)* | `1408` | 1332 | 396 | 405 | 5913 | 262.253M | 251.645M | 245.409M | **241.873M** | **242.519M** | **240.428M** | **212.749M** |
| `13/95/33` *(04db ref)* | `1311` | 1235 | 429 | 405 | 5711 | 252.671M | **242.519M** | **236.892M** | **233.508M** | **234.003M** | **232.976M** | **205.297M** |
| `14/95/29` *(04db ref)* | `1406` | 1330 | 406 | 405 | 5554 | 255.922M | 245.200M | **238.812M** | **235.238M** | **235.923M** | **233.565M** | **205.886M** |
| `15/95/27` *(04db ref)* | `1501` | 1425 | 405 | 405 | 5548 | 264.401M | 253.565M | 247.481M | 243.869M | 243.983M | **243.109M** | **213.832M** |

### End-to-End Unified CLI Usage & Verified Smoke Tests

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python v10_mega_compile_v153.py --input candidate.npz --out out_dir --shape 16/79/25 --fast --verify-shots 64
```

1. **Smoke Test (a) — Full 15-Loader Synthetic `16/79/25` (`A = 1,340`) `car5_quad` Dense Table (`--fast --verify-shots 64`):** [`smoke_16_79_25_v153/compile_manifest.json`](smoke_16_79_25_v153/compile_manifest.json)
   - **15/15 loaders verified** via unmodified `dfthcsos.scoreinfra.circuits.recover_words_from_circuits`: `B0 = 265.0`, `B4 = 255.0`, `B1..B14 ∈ [255, 257]`, total **`3,851.00 CCX/pass`** (`obs = 3851.00000`, `Q = 128`, `z_pow = 0`, `0` errors, `11` mutation rejections per loader).
   - **Exact projected `dense_only` walk score @ `λ_eff = 46.94`:** **`242,394,780.32` (`242.395M < 243.730M`!)**, elapsed `669.37s`, Peak RSS **`186.00 MB`**.
2. **Smoke Test (b) — `ns = 10` (`A = 900`) Arbitrary-`A` CLI Check (`--batches 0,1 --fast --verify-shots 64`):** [`smoke_A900_ns10_v153/compile_manifest.json`](smoke_A900_ns10_v153/compile_manifest.json)
   - `B0 = 227.0` (`obs = 227.00000`), `B1 = 219.0` (`obs = 219.00000`), `Q = 128`, `z_pow = 0`, `0` errors, `11` mutation rejections each, elapsed `15.75s`, Peak RSS **`186.00 MB`**.

---

## Deliverables & Integrity Checksums
All workspace files are checksummed in [`SHA256SUMS.txt`](SHA256SUMS.txt):
- **Core Compiler Suite:** [`guard153.py`](guard153.py), [`verify153.py`](verify153.py), [`batched_cczif_153.py`](batched_cczif_153.py), [`gl_general_153.py`](gl_general_153.py), [`cache89_153.py`](cache89_153.py), [`priority66_153.py`](priority66_153.py), [`v10_mega_compile_v153.py`](v10_mega_compile_v153.py).
- **Benchmark & Matrix Scripts:** [`bench_price_table_v153.py`](bench_price_table_v153.py), [`bench_d2_batched_cczif_and_b0_153.py`](bench_d2_batched_cczif_and_b0_153.py), [`build_score_matrix_v153.py`](build_score_matrix_v153.py), [`run_smoke_16_79_25_v153.py`](run_smoke_16_79_25_v153.py).
- **Verified Receipts & Artifacts:** [`REPORT.md`](REPORT.md), [`price_table_v153.json`](price_table_v153.json), [`official_score_matrix_v153.json`](official_score_matrix_v153.json), [`d2_batched_cczif_b0_results.json`](d2_batched_cczif_b0_results.json), `kmb_price_v153/` (`56` `.kmb`), `kmb_d2_v153/` (`34` `.kmb`), `smoke_16_79_25_v153/` (`15` `.kmb` + `synthetic_16_79_25_car5quad.npz` + `compile_manifest.json`), `smoke_A900_ns10_v153/` (`2` `.kmb` + `synthetic_A900_car5quad.npz` + `compile_manifest.json`), `price_shards_v153/` (`8` shards), and [`SHA256SUMS.txt`](SHA256SUMS.txt).
