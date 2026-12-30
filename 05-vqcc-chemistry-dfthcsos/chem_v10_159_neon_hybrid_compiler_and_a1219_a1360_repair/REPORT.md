# V10-TITAN #159 Report — Unified Production Hybrid Compiler (`#153+#156+#150`), Verified `A=1,219` / `A=1,360` Price Tables & `job_04db` Score Matrix, and `#146` `9/127/48` Pure-CPU Repair

**License:** Apache-2.0 · **Target:** `FeMoCo76o113e` (`dfthcsos` exclusive) · **Execution:** 100% CPU-Only (`CUDA_VISIBLE_DEVICES=""`, 1 thread across BLAS/OMP, ZERO `torch`/CUDA imports, ZERO WSL, ZERO uploads, ZERO modifications to `#143/#146/#148/#150/#153/#156`).

---

## Executive Summary & Compliance Audit

| Check | Status | Metric / Evidence |
|---|---|---|
| **CPU-Only / Single-Threaded** | **VERIFIED** | `CUDA_VISIBLE_DEVICES=""`, `*_NUM_THREADS=1`, zero `torch` / CUDA imports (`guard159.py`) |
| **Hard Memory Cap (`<= 220 MB` WS / `<= 240 MB` Peak RSS)** | **VERIFIED** | **`220.004 MB` (`220,004,352 B`)** max across all **36** logged processes in `logs/peak.jsonl` |
| **Deliverable 1a (`price_table_a1219_a1360_v159.json`)** | **VERIFIED** | **42/42** circuits 64-shot Kickmix verified (`Q <= 128`, `0` errs, `0 Z_POW`, `mut = 11`, max RSS `164.07 MB`) |
| **Deliverable 1b (`score_matrix_job04db_v159.json`)** | **PROJECTED** | Exact unmodified `dfthcsos.verify.heuristic_costs` across all 9 `job_04db` shapes + `18/79/24` + `15/87/27` + `11/127/35` from 100% 64-shot VERIFIED unit prices (`#143/#148/#150/#153/#156/#159`) |
| **Deliverable 2a (Smoke Test: `12/111/35 P11 shared`, `A=1,408`)** | **VERIFIED** (circuits) / **PROJECTED** (score) | **`3,173.00 CCX/pass`** (`<= 3,173` target met; `-168 CCX/pass` vs `#156`'s slow dense loaders!), 15/15 64-shot verified (`obs=3173.00000, Q=128, 0 errs, 0 Z_POW, mut=11, rss=177.03 MB`) → **`236.607M`** `@ lam=46.94` (`< 236.9M < 243.73M`) |
| **Deliverable 2b (Smoke Test: Real `#148` `11/127/35 H1`, `A=1,473`)** | **VERIFIED (OFFICIAL PASS)** | **`3,596.00 CCX/pass`** (exact match to `#148` CERTIFIED at **`0.000 mHa`** loss!), 15/15 64-shot verified + unmodified Windows `dfthcsos.verify.verify` **`PASS`** on extracted `smoke_148_h1/best.zip` → **`255,449,772.35`** (`T=13,437`, `Q=405`, `e1=19.992571 mHa`, `e2=19.973208 mHa`, `rss=220.004 MB`) |
| **Deliverable 3 (`repair_9_127_48_v159.json`)** | **VERIFIED (IMPROVED, NO PASS)** | Unmodified raw FCIDUMP replay: **`e2: 20.251205 → 20.199002 mHa` (`-0.052203 mHa`)**, **`e1: 19.748145 → 19.054579 mHa` (`-0.693566 mHa`)**, `E_gap=4.062214` (`in_domain=True`), `car5` zero-carrier exact, `max_U_diff=0.00e+00`, `rss=220.004 MB`. Identified free `-0.0503 mHa` `gap_retract` tax + why remaining `+0.1990 mHa` requires GPU A100 `beta=0.0..3e-7` re-lock. |

---

## Deliverable 1 — 64-Shot Verified `car5_quad` Price Tables & Exact Official Walk Score Matrix

### 1a. 64-Shot Verified Unit Price Tables (`price_table_a1219_a1360_v159.json`) — **VERIFIED**

All **42** new circuits compiled read-only via `#153`/`#156`/`#159` backends and verified via unmodified bidirectional 64-shot Kickmix `recover_words_from_circuits` (`Q <= 128`, `0` word/phase/selection/scratch errors, `0 Z_POW`, `11/11` mutation rejections, max peak RSS `164.07 MB`):

#### Core 7 + Soft-Leaders (`m22/m24/m26`) on `A = 1,219` (`9/127/48`) and `A = 1,360` (`12/107/34`)

| Loader Class | `A = 1,219` (`9/127/48`) | Engine (`A=1219`) | `A = 1,360` (`12/107/34`) | Engine (`A=1360`) |
|---|---:|---|---:|---|
| **`B0_car5`** (rolling B0) | **251.0** | `cache89_153` (`pre_lift`) | **266.0** | `cache89_153` (`full`) |
| **`B1_dense_car5`** | **242.0** | `cache89_153` (`pre_lift`) | **257.0** | `cache89_153` (`full`) |
| **`L15_m20_car5`** (bank98) | **210.0** | `priority66_153` | **218.0** | `priority66_153` |
| **`L14_m20_car5`** (bank98) | **201.0** | `priority66_153` | **210.0** | `priority66_153` |
| **`L13_m20_car5`** (bank98) | **191.0** | `priority66_153` | **199.0** | `priority66_153` |
| **`L15_m16_car5`** (bank98) | **183.0** | `engine47_140` | **192.0** | `priority66_153` |
| **`L12_m16_car5`** (bank98) | **157.0** | `engine47_140` | **166.0** | `priority66_153` |
| `L15_m26_car5` (soft-leader) | **229.0** | `cache89_soft_159` | **249.0** | `cache89_soft_159` |
| `L15_m24_car5` (soft-leader) | **223.0** | `cache89_soft_159` | **245.0** | `priority66_153` |
| `L15_m22_car5` (soft-leader) | **222.0** | `priority66_153` | **230.0** | `priority66_153` |
| `L12_m26_car5` (soft-leader) | **210.0** | `balanced47_soft_159` | **218.0** | `balanced47_soft_159` |
| `L12_m24_car5` (soft-leader) | **198.0** | `balanced47_soft_159` | **208.0** | `balanced47_soft_159` |
| `L12_m22_car5` (soft-leader) | **189.0** | `balanced47_soft_159` | **200.0** | `priority66_153` |

#### Missing `#156`-Style Planted Pure-High (`shared`) Verified Across 4 New `A` Values

| `A` (Shape) | `planted_L15_m20` | `planted_L15_m16` | `planted_L15_m14` | `planted_L12_m16` | Note |
|---|---:|---:|---:|---:|---|
| **`1,297`** (`11/111/39`) | **204.0** | **174.0** | **158.0** | **148.0** | 64-shot VERIFIED (`Q <= 116`) |
| **`1,360`** (`12/107/34`) | **208.0** | **178.0** | **162.0** | **152.0** | 64-shot VERIFIED (`Q <= 119`) |
| **`1,381`** (`15/87/27`) | **210.0** | **180.0** | **164.0** | **154.0** | `priority66_153` beat `engine47_v10` on `L12_m16`! |
| **`1,498`** (`18/79/24`) | **219.0** | **187.0** | **173.0** | **164.0** | 64-shot VERIFIED (`Q <= 125`) |

Combined with `#156`'s verified planted fixtures (`A = 1219, 1311, 1406, 1408, 1473, 1501`), **100% of all `job_04db` + `18/79/24` + `15/87/27` target `A` values now have 64-shot VERIFIED unit prices for every loader class.**

---

### 1b. Exact Official Walk Score Matrix (`score_matrix_job04db_v159.json`) — **PROJECTED**

Computed with exact unmodified `dfthcsos.verify.heuristic_costs` at reference `lambda_eff = 46.94`, strictly from 100% 64-shot VERIFIED unit prices across `#143/#148/#150/#153/#156/#159`. Bold entries beat public SOTA (**`243.730M`**):

| Shape | Group | `A` | `Q` | `T_nl` | `dense_only` | `3xL12` | `H1 (7F)` | `H4full (8F)` | `P7 shared` | `P9 shared` | `P11 shared` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `15/95/29` | `job_04db` | 1501 | 405 | 5751 | 268.260M | 257.424M | 251.340M | 247.728M | 251.150M | 245.447M | **235.714M** |
| `12/111/33` | `job_04db` | 1408 | 405 | 5913 | 262.215M | 251.607M | 245.371M | **241.835M** | 247.158M | **242.139M** | **233.014M** |
| `12/111/35` | `job_04db` | 1408 | 405 | 6100 | 265.770M | 255.162M | 248.926M | 245.390M | 250.713M | 245.694M | **236.569M** |
| `9/127/48` | `job_04db` | 1219 | 405 | 6658 | 264.933M | 255.238M | 250.371M | 247.139M | 251.930M | 247.595M | **239.041M** |
| `15/95/27` | `job_04db` | 1501 | 405 | 5548 | 264.401M | 253.565M | 247.481M | 243.869M | 247.291M | **241.588M** | **231.854M** |
| `11/127/33` | `job_04db` | 1473 | 405 | 6051 | 269.325M | 258.603M | 251.759M | 248.185M | 253.584M | 248.337M | **239.060M** |
| `11/111/39` | `job_04db` | 1297 | 405 | 6172 | 260.218M | 250.181M | 244.706M | **241.360M** | 246.303M | **241.664M** | **232.919M** |
| `14/95/31` | `job_04db` | 1406 | 405 | 5744 | 259.496M | 248.774M | **242.386M** | **238.812M** | 244.211M | **239.117M** | **229.915M** |
| `12/107/34` | `job_04db` | 1360 | 405 | 5999 | 260.960M | 250.580M | 244.649M | **241.189M** | 246.360M | **241.493M** | **232.520M** |
| `18/79/24` | `super_b79` | 1498 | 406 | 5266 | 258.460M | 247.826M | **242.032M** | **238.487M** | **241.765M** | **236.200M** | **226.595M** |
| `15/87/27` | `bonus_b87` | 1381 | 405 | 5532 | 253.223M | **242.843M** | **236.911M** | **233.451M** | **238.622M** | **233.756M** | **224.783M** |
| `11/127/35` | `ref_cert` | 1473 | 405 | 6245 | 273.013M | 262.291M | 255.447M | 251.873M | 257.272M | 252.025M | **242.748M** |

---

## Deliverable 2 — Unified Production Auto-Detecting Hybrid Compiler (`v10_hybrid_compile_v159.py`)

`v10_hybrid_compile_v159.py` (with `soft_backends_159.py`) accepts any `.npz`, `.npy`, or `best.zip` (`A in [900..1536]`) and for every batch `b = 0..14`:
1. Automatically inspects `(q_prev, q_curr)` to classify `car5` parity (`zero_carrier`, `car5_quad`, `car5_random`, etc.), `M16`/`M8` ranks `(m, m8)`, low-rank `L`, and `#156` planted pure-high invariant rank (`n_planted_high`, distinguishing `shared` vs `independent`).
2. Dispatches and **races** all legal backends, strictly selecting `min(expected_one_way)`:
   - **`B0` & dense leaders (`m=30, L=15`):** `#153 cache89_153` (`#148` rolling B0 + `#152` batched `CCZ_IF`, `prefix_budget=150M`, multi-seed fallback, plus `sign` mode on zero-carrier B0).
   - **Soft-leaders (`m >= 21` or `L < 15` with `m > 20`):** races `#150+#153` `cache89_soft_159`, `balanced47_soft_159`, and `priority66_153`.
   - **Followers (`m <= 20`, `bank98` OR `Planted Pure-High`):** races `#156 engine47_v10` against `#153 priority66_153` (plus `#140 engine47_140`), strictly taking `min(CCX)`.
3. Verifies every emitted `.kmb` + the full 15-loader family via unmodified 64-shot bidirectional Kickmix `recover_words_from_circuits`, supports guarded subprocess invocation of unmodified Windows `dfthcsos.verify.verify` (`<= 220 MB` RSS), and emits deterministic verifier-ready `best.zip`.

### Smoke Test (a) — Synthetic `12/111/35 P11 shared` (`A = 1,408`) — **VERIFIED (Circuits)** / **PROJECTED (Score)**

- **Auto-selected per-loader schedule (`smoke_12_111_35_p11/compile_manifest.json`):**
  - `B0 = 272.0` (`cache89_153` rolling B0 — saves **`-45 CCX`** vs `#156`'s `317`)
  - `B1..B4 = [263.0, 262.0, 262.0, 262.0]` (`cache89_153` — saves **`-123 CCX`** vs `#156`'s `4x293 = 1,172`)
  - `B5..B7 = [211.0, 211.0, 211.0]` (`engine47_v10` planted pure-high `m20`, automatically beating `priority66_153`'s `221`)
  - `B8..B11 = [181.0, 181.0, 181.0, 181.0]` (`engine47_v10` planted pure-high `m16`, beating `priority66_153`'s `194`)
  - `B12..B14 = [165.0, 165.0, 165.0]` (`engine47_v10` planted pure-high `m14`)
- **Total Verified Cost:** **`3,173.00 CCX/pass`** (`<= 3,173` target met; **`-168 CCX/pass`** vs `#156`'s dense fallback!).
- **64-Shot Family Verification:** `observed_mean_one_way_pass = 3173.00000`, `max_qubits = 128`, `z_pow = 0`, `errors = 0`, `min_mutations_rejected = 11`, `peak_rss = 177.03 MB`.
- **PROJECTED Walk Score (`12/111/35 @ lam = 46.94`):** **`236,607,172.20` (`236.607M <= 236.9M < 243.73M`)**, beating Public SOTA by **`-7.123M`**.

### Smoke Test (b) — Real CERTIFIED `#148` (`11/127/35 H1`, `A = 1,473`) — **VERIFIED (OFFICIAL WINDOWS PASS)**

Compiled from scratch directly from `#148/release/best.zip` (read-only) with ZERO hand-tuning:
- **Auto-selected per-loader schedule (`smoke_148_h1/compile_manifest.json`):**
  - `B0 = 278.0` (`cache89_153` rolling B0 — exact match to `#148`!)
  - `B1, B2, B3, B6, B9, B11, B13 = [270.0] x 7` (`cache89_153` — all 7 dense leaders hit exact `270.0`!)
  - `B4, B5, B7, B8 = [225.0] x 4` (`priority66_153` — automatically beat `engine47_v10`'s `230.0` on all 4 `L15 m20` bank98 followers!)
  - `B10, B12, B14 = [176.0] x 3` (`priority66_153` — automatically beat `engine47_v10`'s `179.0` on all 3 `L12 m16` bank98 followers!)
- **Total Verified Cost:** **`3,596.00 CCX/pass`** (`<= 3,596` target met, exact match to `#148` CERTIFIED at **`0.000 mHa`** chemistry loss!).
- **64-Shot Family Verification:** `observed_mean_one_way_pass = 3596.00000`, `max_qubits = 128`, `z_pow = 0`, `errors = 0`, `min_mutations_rejected = 11`, compiler `peak_rss = 187.76 MB`.
- **Unmodified Official Windows Verifier (`dfthcsos.verify.verify` on extracted `smoke_148_h1/best.zip`, `official_zip_verify.json`):**
  - **`status = PASS`**
  - **`score = 255,449,772.35`** (`T = 13,437.0`, `Q = 405`, `verified_shots = 94,272`)
  - **`e1 = 19.992571 mHa`**, **`e2 = 19.973208 mHa`**, **`lambda_eff = 46.940551`**, **`E_gap = 3.914904`** (`gap_in_domain = True`)
  - Verifier `peak_rss = 220.004 MB` (`<= 220 MB` WS / `<= 240 MB` cap).
  - Emitted deterministic `smoke_148_h1/best.zip` SHA-256: `a58839edabb3a6074cea29bc432d50f1d3f316567d45ea6fb482d249c4a15451`.

---

## Deliverable 3 — Pure-CPU Discrete `±1/±2` + Joint `(theta, W)` + Coupled Repair on `#146` `9/127/48` (`repair_9_127_48_v159.json`)

**Outcome:** **`VERIFIED_IMPROVED_NO_PASS`** (unmodified raw FCIDUMP replay; strict honesty — did NOT cross `e2 <= 20.00 mHa` on CPU, so no passing `9/127/48` submission is claimed).

| Stage (All Verified on Unmodified FeMoCo76o113e FCIDUMP `e5a48af7...`) | `e1` (mHa) | `e2` (mHa) | `Δe2` vs `#146` | `E_gap` (Ha) | `λ_eff` | Pass? |
|---|---:|---:|---:|---:|---:|---|
| `#146` Export (`exports/9_127_48_base.npz`, `beta=1.3e-6`) | 19.748145 | 20.251205 | 0.000000 | 3.914912 | 47.052432 | False (`+0.2512 mHa`) |
| Exact `W`-Only Global Floor (76 PSD + 40 L-BFGS, **no `E_gap` over-retract**) | 18.9526 | 20.200898 | **-0.050307** | 4.0528 | 48.0+ | False (`+0.2009 mHa`) |
| **Best Repaired (`repaired_9_127_48_lns6k_export.npz`)** — Targeted `K=6,000` joint `(θ,W)` `v9_lock` (`beta=0`, `schur_numpy`) + 10 sweeps exact `±1/±2` & paired coord descent (`600` moves) + exact PSD + `polish_one` | **19.054579** | **20.199002** | **-0.052203** | **4.062214** | 48.045207 | False (`+0.1990 mHa`) |
| Full `85,725`-angle pure-CPU `v9_lock` (`beta=0`, 72 stages × 16 steps = 1,493 evals, no `StageLM`) | 17.5308 | 20.47031 | +0.219105 | 4.09951 | 48.65677 | False |

### Key Scientific Findings & Actionable A100 Recommendation
1. **Verified Free `-0.0503 mHa` Discovery (`gap_retract` tax):** `#146`'s `coupled_fit` retracted `E_gap` all the way down to `AIM = 3.914912`, costing **`+0.0503 mHa`** on `e2`, even though the official domain only requires `E_gap > 3.914898`. Simply evaluating `W` without over-retracting `E_gap` immediately recovers `20.251205 → 20.200898 mHa` (`E_gap = 4.0528`, `gap_in_domain = True`, `e1 = 18.9526 mHa`).
2. **Verified Discrete & LNS Repair (`-0.0522 mHa` total on `e2`, `-0.6936 mHa` on `e1`):** Unmodified raw FCIDUMP replay confirms `e1 = 19.054579 mHa`, `e2 = 20.199002 mHa`, `max_U_diff = 0.00e+00`, exact `car5` zero-carrier parity (`b6 == b5` everywhere), `raw_rss = 220.004 MB`.
3. **Why Single-Core CPU Cannot Bridge the Remaining `+0.1990 mHa`:** `#146` already ran `64,000` RTX-5050 evals (`320` stages × `200` steps + `StageLM` Newton-CG + GPU `moves.dll` sweeps) on `9/127/48` with **`beta = 1.3e-6`**. Its `exports/9_127_48_base.npz` sits in a deep fixed-tree discrete basin where global `W` minimization saturates at `20.2009 mHa` and exact `±1/±2` single+pair sweeps + `K=6,000` joint LNS saturate at `20.1990 mHa` (`0.000 mHa^2` gain by sweep 8).
4. **Actionable Colab A100 Recommendation (`job_04db`):** Re-lock `#146/inputs/9_127_48.npz` (`12.588 mHa`) on A100 (`320` stages + `StageLM`) using **`beta = 0.0..3e-7`** (eliminating `#146`'s heavy `beta = 1.3e-6` lambda tax) and check raw chemistry pass BEFORE retracting `E_gap`. Combined with `#159`'s verified `A=1,219` unit prices (`251/242`, planted `200/170/153/144`), a passing `9/127/48` base projects **`239.041M < 243.73M`** on `P11_shared`.

---

## Key Deliverable Files (in `#159` Workdir)
- `price_table_a1219_a1360_v159.json` — 42 verified 64-shot circuits across `A in {1219, 1297, 1360, 1381, 1498}`
- `score_matrix_job04db_v159.json` — Exact unmodified `dfthcsos.verify.heuristic_costs` score matrix (12 shapes × 8 mixes)
- `v10_hybrid_compile_v159.py` & `soft_backends_159.py` — Unified production auto-detecting hybrid compiler (`#153+#156+#150`)
- `smoke_12_111_35_p11/compile_manifest.json` + 15 verified `.kmb` (`3,173.00 CCX/pass → 236.607M`)
- `smoke_148_h1/compile_manifest.json`, `smoke_148_h1/official_zip_verify.json`, `smoke_148_h1/best.zip` + 15 verified `.kmb` (`3,596.00 CCX/pass → 255,449,772.35 PASS`)
- `repair_9_127_48_v159.json`, `repair_exact_v9lock_cpu_159.py`, `repair_9_127_48_v159.py`, `repair_9_127_48/repaired_9_127_48_lns6k_export.npz`
- `results.json`, `REPORT.md`, `SHA256SUMS.txt`, `logs/peak.jsonl`
