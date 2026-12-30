# V10-TITAN #162 Report — Pure-CPU `car5`-Preserving Surgical Repair of `15/95/27` & `12/111/33`

**License:** Apache-2.0 · **Target:** `FeMoCo76o113e` (`dfthcsos` exclusive, FCIDUMP SHA-256 `e5a48af7...695e1bd`) · **Execution:** 100% CPU-Only (`CUDA_VISIBLE_DEVICES=""`, `*_NUM_THREADS=1`, ZERO `torch`/CUDA, ZERO WSL, ZERO `guarded.npz`, ZERO uploads).

---

## Compliance & Memory Audit

| Requirement | Status | Verified Evidence |
|---|---|---|
| **CPU-Only / Single-Threaded** | **VERIFIED** | `CUDA_VISIBLE_DEVICES=""`, `OMP/OPENBLAS/MKL/NUMEXPR/BLIS_NUM_THREADS=1`, zero `torch`/`cuda` imports (`guard162.py`) |
| **Hard WS Cap (`<= 220 MB` via `Set/GetProcessWorkingSetSizeEx`)** | **VERIFIED** | Effective max WS `219,996,160 B` (`219.996 MB`), flags `6` (`QUOTA_LIMITS_HARDWS_MAX_ENABLE` active) |
| **Peak RSS (`<= 240 MB` hard cap)** | **VERIFIED** | **`220.004 MB` (`220,004,352 B`)** max across all **14** logged processes in `logs/peak.jsonl` |
| **Format & `car5` Parity Contract (`job_04dc_v2`)** | **VERIFIED** | Exact 8 NPZ keys (`U, W, H2_I, H1_I, Hsym_lower, tree_edges, angle_words, brot=7`), **`car5_diff = 0`** across every row `0..A-1`, **`max_U_diff = 0.00e+00 < 1e-13`**, bit-identical `tree_edges`, `H1_I`, `Hsym_lower` |

---

## Before vs. After Unmodified Official Raw FCIDUMP Replay (`dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words`)

| Target & Artifact | Status | `e1` (mHa) | `e2` (mHa) | `e2` Headroom (`400 - e2²`) | `E_gap` (Ha) | `Λ` | `λ_eff` | `car5` Diff | `max_U_diff` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`15/95/27` Input** (`inputs/15_95_27_base_car5.npz`) | **FAIL** | 19.752068 | 20.051777 | `-2.0738 mHa²` | 3.914912 | 285.8775 | 47.149169 | ref | `3.33e-16` |
| **`15/95/27` Repaired** (`outputs/15_95_27_repaired_car5.npz`) | **PASS** | **19.385369** (`-0.3667`) | **19.993577** (`-0.058200`) | **`+0.2569 mHa²`** | **4.059779** | 286.3215 | 48.045005 | **0 / 112,575** | **`0.00e+00`** |
| **`12/111/33` Input** (`inputs/12_111_33_base_car5.npz`) | PASS | 19.513205 | 19.726916 | `10.8488 mHa²` | 3.914912 | 286.0534 | 47.163767 | ref | `3.33e-16` |
| **`12/111/33` Repaired Primary** (`outputs/12_111_33_repaired_car5.npz`) | **PASS** | **19.231035** (`-0.2822`) | **19.662401** (`-0.064515`) | **`13.3900 mHa²` (`+23.42%`)** | **4.058534** | 287.1638 | 48.108801 | **0 / 105,600** | **`0.00e+00`** |
| `12/111/33` Low-`λ` Retracted Alt (`outputs/12_111_33_repaired_lowlam_car5.npz`) | PASS | 19.475748 | 19.724542 | `10.9424 mHa²` | 3.914908 | 286.1972 | 47.175677 | **0 / 105,600** | **`0.00e+00`** |

---

## Verified Output Files & SHA-256 Checksums

- **`outputs/15_95_27_repaired_car5.npz`**
  - SHA-256: `89f691dae22c44d9784049114be4a9504e654987be8e7b291c53dd902797608f`
  - Unmodified raw FCIDUMP replay: **`PASS = True`**, `e1 = 19.385369 mHa`, `e2 = 19.993577 mHa`, `E_gap = 4.059779`, `Lambda = 286.321531`, `lambda_eff = 48.045005`, `gap_in_domain = True`, `car5_diff = 0`, `max_U_diff = 0.00e+00`, `changed_h1 = 911`, `changed_h2 = 746`, `raw_rss = 220.004 MB`.
- **`outputs/12_111_33_repaired_car5.npz`** (Primary max-`e2`-headroom base for `job_04dc_v2`)
  - SHA-256: `e1fa70f6a86106b62eba3cf8a5fea89dcfca6c254cc9ebb66470c4beadbe689e`
  - Unmodified raw FCIDUMP replay: **`PASS = True`**, `e1 = 19.231035 mHa`, `e2 = 19.662401 mHa`, `E_gap = 4.058534`, `Lambda = 287.163816`, `lambda_eff = 48.108801`, `gap_in_domain = True`, `car5_diff = 0`, `max_U_diff = 0.00e+00`, `changed_h1 = 970`, `changed_h2 = 703`, `raw_rss = 220.0 MB`.
- **`outputs/12_111_33_repaired_lowlam_car5.npz`** (Optional `E_gap = 3.914908`-retracted alternative)
  - SHA-256: `24e07caaa238e9bb2a524b013403ce19a0db62c525c56f44861038874c513d11`
  - Unmodified raw FCIDUMP replay: **`PASS = True`**, `e1 = 19.475748 mHa`, `e2 = 19.724542 mHa`, `E_gap = 3.914908`, `Lambda = 286.197153`, `lambda_eff = 47.175677`, `gap_in_domain = True`, `car5_diff = 0`, `max_U_diff = 0.00e+00`, `raw_rss = 220.004 MB`.

---

## Key Technical Findings & `job_04dc_v2` Compatibility Note

1. **Root Cause of Both Gains (and Honest Ceiling of Fixed-Basin CPU Repair):**
   - Both `job_04db` bases (`15/95/27` and `12/111/33`) arrived already locked in deep GPU discrete basins (`moves.dll` already exhausted most single-row gains), so `car5`-preserving rank-2 `±1/±2/±3` single & paired discrete sweeps gained `-0.00255 mHa` on `15/95/27` (747 moves across 9 sweeps, saturating at `0.000 mHa²`) and `-0.00201 mHa` on `12/111/33` (720 moves across 6 sweeps, saturating at `0.001 mHa²`).
   - Removing `job_04db`'s `gap_retract(AIM=3.914912)` tax via exact group PSD + simultaneous global `W` L-BFGS (`exact_psd_refit_cpu + fit_w_global_cpu`) recovered **`-0.05565 mHa`** on `15/95/27` (`20.051777 -> 19.996126 mHa`) and **`-0.06251 mHa`** on `12/111/33` (`19.726916 -> 19.664407 mHa`), flipping `15/95/27` cleanly to **PASS (`19.993577 mHa`)** and widening `12/111/33` `e2` headroom by **`+23.4%`** (`10.85 -> 13.39 mHa²`).
   - Alternating fixed-`W` `o`-optimization (`optimize_o_fixed_W`) with `car5`-preserving `polish_one_car5_cpu` and free orthogonal `rotate_copy_space` shaved `E_gap` (`4.080 -> 4.060` on `15/95/27`, `4.064 -> 4.059` on `12/111/33`) and `lambda_eff` (`-0.12`) at **`0.000000 mHa` cost to `e2`**.
   - Pushing either shape further down to `19.0–19.3 mHa` (at `lambda_eff <= 47.05`) requires GPU A100 multi-stage `v9_lock + StageLM` relocking from continuous factors with `beta = 0.0..3e-7`, consistent with `#159`'s finding on `9/127/48`.
2. **Why Unretracted Max-Headroom Bases Are Ideal for `job_04dc_v2`:**
   - Verified in `#154/job_04dc_v10_a100_bank98_mega_sub240m_v2.py`: `choose(rows)` strictly prefers `passes == True` and ranks passing bases by `(e2_mHa, e1_mHa)`, while every `job_04dc_v2` arm runs its own `co.refit` / `co.fit` (`gap_retract` + `coupled_fit` + `rotate`) after compression.
   - Thus `outputs/15_95_27_repaired_car5.npz` (`19.993577 mHa`, **PASS**) immediately elevates `15/95/27` from `rescue` to an eligible passing base, and `outputs/12_111_33_repaired_car5.npz` (`19.662401 mHa`, **PASS**) maximizes `job_04dc_v2`'s starting `e2` compression headroom (`13.39 mHa²`) with `0` `car5` bit changes!
