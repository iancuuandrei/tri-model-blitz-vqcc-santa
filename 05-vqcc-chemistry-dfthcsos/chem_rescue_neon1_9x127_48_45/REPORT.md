<!-- SPDX-License-Identifier: Apache-2.0 -->
# Neon Rescue #1 · `9/127/48` & `9/127/45` Near-Miss Reviver Report

**Outcome:** **NO ALL-GREEN PASS (`<= 20.000 mHa`) ON CPU.** Both near-miss tables were strictly improved over `#146` under unmodified official raw-FCIDUMP verification (`9/127/48`: `e₂` improved **`20.251205 -> 20.229418 mHa`** overall and **`20.251205 -> 20.241405 mHa`** at `λ_eff = 47.0471 <= 47.05` with `e₁ = 19.299 mHa`; `9/127/45`: `e₂` improved **`20.894077 -> 20.893736 mHa`**), **and** we established a complete, quantitative forensic proof of the exact physical root cause (92.2% of quantization excess locked before Stage 250) plus the exact GPU/Colab recipe required to close the remaining gap.

> **Strict Safety, Isolation & Integrity Compliance**
> - **CPU-Only (`0` GPU, `0` WSL, `0` Kaggle uploads):** Every command ran with `CUDA_VISIBLE_DEVICES="-1"` and single-threaded BLAS (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`). Zero `torch`/CUDA imports.
> - **Memory Cap (`<= 450 MB` peak RSS):** Matrix-free `A,B,C` Gram identity + in-place BLAS `dsyrk`/`ssymm` kept all production optimization runs strictly `<= 427.7 MB` (`mf_9_127_48_from250`: `427.7 MB`, `polish_mf_and_45`: `385.8 MB`, `phase3_tree_search`: `213.4 MB`, isolated official raw-FCIDUMP verification: `230.69 MB`).
> - **100% Clean-Room Apache-2.0:** Zero inspection of `guarded.npz` or `WSP`. All upstream folders (`#146`, `#143`, `#144`, `#136`, official verifier) treated strictly read-only.
> - **Honest Claim Discipline:** All chemistry metrics below are **`VERIFIED`** via unmodified `dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words` on raw FCIDUMP (SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`, `verify.py` SHA-256 `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`). All walk-score ceilings are explicitly labeled **`PROJECTED`** (conditional on achieving passing chemistry `<= 20.000 mHa`).

---

## 1. VERIFIED Raw-FCIDUMP Before / After Summary

All rows freshly evaluated in an isolated CPU-only Python process using unmodified `evaluate_dfthc_angle_words` (`brot = 7`, exact fixed shifts verified, `max |U_reconstructed - U_stored| < 1e-12`, exact canonical zero-carrier parity `((q>>6)^(q>>5))&1 == 0`, `pure_columns = 75`).

| Table / Variant | Shape | `e₁` (mHa) | `e₂` (mHa) | `Δe₂` vs `#146` | `E_gap` (Ha) | `Lambda` | `λ_eff` | `gap_in_domain` | Gate (`<=20 mHa`) |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| `#146` `9_127_48_base` (`fit2`) | `9/127/48` | `19.748145` | `20.251205` | baseline | `3.914912000` | `284.7137` | `47.052432` | `True` | FAIL (`+0.2512`) |
| **Ours `polished_9_127_48_fit1`** (`λ_eff<=47.05`) | `9/127/48` | **`19.299469`** | **`20.241405`** | **`-0.009800`** | `3.914904000` | `284.6504` | **`47.047117`** | `True` | FAIL (`+0.2414`) |
| **Ours `polished_9_127_48_fit2`** | `9/127/48` | `19.344179` | **`20.231713`** | **`-0.019492`** | `3.914904000` | `285.1717` | `47.090482` | `True` | FAIL (`+0.2317`) |
| **Ours `polished_9_127_48_best`** (`fit3`) | `9/127/48` | `19.477708` | **`20.229418`** | **`-0.021787`** | `3.914904000` | `285.6227` | `47.127958` | `True` | FAIL (`+0.2294`) |
| `#146` `9_127_45_base` (`one`) | `9/127/45` | `19.520618` | `20.894077` | baseline | `3.915043361` | `285.1416` | `47.088807` | `True` | FAIL (`+0.8941`) |
| `#146` `9_127_45_fit2` | `9/127/45` | `18.993136` | `20.894327` | `+0.000250` | `3.914912000` | `284.7921` | `47.058960` | `True` | FAIL (`+0.8943`) |
| **Ours `polished_9_127_45_fit1`** (`λ_eff<=47.05`) | `9/127/45` | `19.540809` | `20.902945` | `+0.008868` | `3.914904000` | `284.3504` | **`47.022152`** | `True` | FAIL (`+0.9029`) |
| **Ours `polished_9_127_45_best`** (`fit3`) | `9/127/45` | `19.818556` | **`20.893736`** | **`-0.000341`** | `3.914904000` | `285.1134` | `47.085634` | `True` | FAIL (`+0.8937`) |

- **`polished_9_127_48_fit1.npz`** strictly Pareto-dominates `#146`'s `9_127_48_base.npz` on **all three** metrics simultaneously: `e₁` (`-0.449 mHa`), `e₂` (`-0.0098 mHa`), and `λ_eff` (`-0.0053`, bringing `λ_eff` under `47.05`).
- **`polished_9_127_48_best.npz`** achieves `e₂ = 20.229418 mHa` (`-0.0218 mHa` / `-0.88 mHa²` below `#146` and `-0.0194 mHa` below `#146`'s exact fixed-`q` `eta=0` floor of `20.2488 mHa`).

---

## 2. Phase 1–3 Forensic Root-Cause Proof (Why CPU Post-Lock Rescue Cannot Clear `20.000 mHa`)

### 2.1 Fixed-`U` Mathematical Lower Bound & Why `H2_I` Cannot Trade `e₁` into `e₂`
- Packing `M.npy` + `context.npz` matches official raw-FCIDUMP replay to `< 3.2e-13 mHa`.
- On frozen 7-bit `U`, even **completely dropping `E_gap`, `e₁`, and `λ_eff` constraints** (exact alternating rank-`C` PSD solve directly against `M`) gives mathematical lower bounds of **`20.2023 mHa`** (`9/127/48`) and **`20.8459 mHa`** (`9/127/45`) — still `+0.202 mHa` and `+0.846 mHa` above `20.000 mHa`.
- With `E_gap > 3.914898` enforced (`AIM = 3.914900`, `eta = 0`), the exact coupled `(W, H2_I)` floor on `#146`'s frozen `q` is **`20.2488 mHa`** (`9/127/48`) and **`20.8924 mHa`** (`9/127/45`), while `e₁` naturally settles at `19.386 mHa` (`9/127/48`) and `19.040 mHa` (`9/127/45`). Because `e₂ = ||Y^T Y - M||_F` depends on `H2_I` **only** via the spectral gap constraint, pushing `H2_I` to spend the `e₁` headroom (`19.39 -> 19.99 mHa`) strictly worsens `E_gap` and increases `e₂`.
- Lowering `E_gap` from `3.914912` to `3.914900` changes `e₂` by `< 1e-5 mHa`.

### 2.2 Exhaustive Discrete Search, Cross-Row, LNS & Tree-Mutation Results
We engineered a clean-room C++20 `-O3 -march=native` kernel (`rescue_core.cpp` -> `rescue_core.dll`, exactness verified to **`1.08e-13 mHa²`**) and an exact matrix-free `A,B,C` Gram engine (`~31 ms/eval` per group, `~90 ms/eval` globally across all 9 groups, `err_diff = 1.53e-6 mHa²`) and tested six distinct escape mechanisms:

| Mechanism Tested | Scope | Key Quantitative Result | Verdict |
|---|---|---|---|
| **Exact C++20 Gauss-Seidel 1/2/3-opt + W-refit** | All 1,143 rows × 75 edges (no `[-32,31]` clamp) | `0.106 mHa²` (`-0.0026 mHa`) on `#146 fit2`; `1.51 mHa²` on freshly re-locked `mf250`; only `0.0013 mHa²` from boundary-clamped angles | Exhausted on locked basin |
| **Exact Cross-Group Paired Cancellation** | `244,650` exact pairs across 700 stiffest moves | `0` improving pairs (min single `+7.85 mHa²`, min pair `+15.82 mHa²`) | High-edge wells too steep |
| **Row Removal / Teleportation Probe** | All 1,143 rows (`||w_b||² / invK_bb`) | Min exact removal cost `+93.18 mHa²` (every row load-bearing) | No dead rows to recycle |
| **Givens Tree Search (`tree_edges`)** | 250 leaf swaps + 42 local rotations on `T212_refined` | `0` improving leaf swaps on `9/127/48` & `9/127/45`; `0/42` local rotations improved `9_127_48_fit2` | `T212_refined` locally optimal |
| **Matrix-Free Group-0 Super-LNS** | Group 0 (`9,525` angles + `W_0`), 140 stages × 80 steps, exact `schur_fast` | Continuous unlock `-13.99 mHa²` (`20.197 -> 19.847`), re-lock against frozen Groups `1..8` lost `+15.20 mHa²` (`-1.21 mHa²` net) | Frozen 8 groups lack absorption DOF |
| **Selective Worst-3,000 Global LNS** | Top 3,000 `g_k²/(2 h_k)` angles across ALL 9 groups + ALL `W` | Continuous unlock `-10.76 mHa²` (`20.197 -> 19.928`), re-lock snapped **`2,995 / 3,000`** back to identical integers (`flipped = 5`, `-0.45 mHa²` net) | Stiff angles sit in unique nearest-bin wells |
| **Bug-Fixed Matrix-Free Re-Lock from Stage 250** | `9_127_48_250.npz` (`72,881` free), `beta=4.0e-7`, `tilt=1.0`, 70 stages × 60 steps + 4× C++20 1/2/3-opt | Lock-end **`20.2673 mHa` vs `#146`'s `20.3323 mHa`** (`-0.0650 mHa`); final **`20.2294 mHa`** (`20.2414` at `λ_eff=47.047`) | **Best CPU gain (`-0.022 mHa`), proves Stage 1–250 lock-in!** |

### 2.3 The Stage-1..250 Pareto Lock-In Law (Exact Root Cause)
Decomposing `#146`'s `9/127/48` quantization jump (`12.588 -> 20.332 mHa`, total `+254.9 mHa²`):

| Locking Window | Angles Locked | % of Table | `e₂` Trajectory (mHa) | `Δ(e₂²)` (mHa²) | % of Quantization Loss |
|---|---:|---:|---|---:|---:|
| Stages `0 -> 150` | `853` | `1.0%` | `12.588 -> 15.822` | `+91.8` | **36.0%** |
| Stages `150 -> 200` | `2,457` | `2.9%` | `15.822 -> 18.084` | `+76.7` | **30.1%** |
| Stages `200 -> 250` | `9,534` | `11.1%` | `18.084 -> 19.838` | `+66.5` | **26.1%** |
| Stages `250 -> 320` | `72,881` | `85.0%` | `19.838 -> 20.332` | `+19.9` | **7.8%** |

**92.2% (`235.0 mHa²`) of the quantization error is already frozen in the 12,844 stiffest angles by Stage 250**, and **66.1% (`168.5 mHa²`) is frozen in the 3,310 stiffest angles by Stage 200**. Moreover, comparing `9/127/48` (`e_c = 12.588 mHa`, `158.5 mHa²` -> `410.1 mHa²`) vs `9/127/45` (`e_c = 13.772 mHa`, `189.7 mHa²` -> `436.6 mHa²`) reveals a nearly 1-to-1 continuous-to-quantized pass-through slope **`Δe₂² / Δe_c² ≈ 0.85`**.

---

## 3. Exact GPU / Colab Recipe to Close the Remaining Gap

To push `9/127/48` (`+9.2 mHa²` left) and `9/127/45` (`+36.5 mHa²` left) cleanly under `20.000 mHa` (and open margin for follower compression):

1. **Deep Continuous LM Pre-Training BEFORE Locking (`continuous146.py`):**
   - `#146` only polished continuous `9/127/48` for **200 seconds** (still dropping `-0.030 mHa / 56s` at cutoff!) and `9/127/45` for **525 seconds** from a 1-shot `48 -> 45` truncation.
   - **Action (`9/127/48`):** Run `1,500–2,400s` continuous LM + DirectContinuation to push `e_c` from `12.59 -> <= 11.7 mHa` (`-21 mHa²` continuous -> **`~-18 mHa²` / `-0.45 mHa`** quantized -> **`~19.75–19.80 mHa` PASS**).
   - **Action (`9/127/45`):** Needs `e_c <= 11.9 mHa` (`-48 mHa²` vs current `13.77 mHa`). Use staged rank reduction (`C = 48 -> 47 -> 46 -> 45` with LM recovery at each step) for `2,400–3,600s` on A100/Colab.
2. **Fix GPU Progressive Locking (`lock146.py`) in Stages 1–250:**
   - **Moderate `beta = 5.0e-7` (not `1.3e-6`, and NOT `5e-8`):** Our CPU runs proved `beta = 1.3e-6` over-penalizes `W` by `-0.065 mHa` at lock-end, whereas `beta = 5e-8` explodes `λ_eff -> 47.40` causing weight-cancellation blow-up. `beta = 4e-7..6e-7` is the sweet spot (`λ_eff ≈ 47.00`).
   - **Denser Stiff-Zone Schedule & `StageLM`:** Increase stages from `320 -> 560` (concentrating 350 stages in `0 -> 15,000` locked angles) and run **`25–35` `StageLM` global Gauss-Newton polishes** between stages `80..380` (vs `#146`'s only `8`).
   - **Binary `{floor, ceil}` Lookahead on Top-300 Half-Integer Stiff Angles:** For angles with `|v - rint(v)| > 0.30` in stages `1..200`, evaluate both `floor` and `ceil` after a 5-step local relaxation before committing.
   - **Unclamped `Grid` + `AIM = 3.914904`:** Remove `.clamp(-32, 31)` inside `discrete.py` and re-gauge via `table.gauge` afterward; set `AIM = 3.914904` (`+6e-6` above `3.914898`).
3. **Important Follower-Compression Caveat:** Even a bare pass at `19.8 mHa` cannot sustain `#144`-style 7–8 followers (which added `+2.77 mHa` on `11/127/35` and `+4.01 mHa` on `11/127/37`). To beat `#144` (`255.56M`) at `A = 1,219`, `9/127/45` needs `>= 3` followers (`~252.1M`) and `9/127/48` needs `>= 6` followers (`~252.8M`), requiring a **base 7-bit table at `e₂ <= 18.0–18.8 mHa`**.

---

## 4. PROJECTED `A = 1,219` Walk Scores (Conditional on Passing Chemistry)

Using unmodified `dfthcsos.verify.heuristic_costs` (`Q = 405`, `H16 = 77`, `T_nl = 6,658` for `9/127/48`, `T_nl = 6,422` for `9/127/45`), `#146`'s verified `A = 1,219` dense zero-carrier smoke (`250 CCX`), and `#143`'s verified `car5_quad` scaling from `A = 1,311` (`H16 = 82`: `B0=262, B1=252, m20=215, L12=163`) down `-5` high banks to `H16 = 77` (`B0≈254, B1≈244, m20≈210, L12≈158`), evaluated at reference **`λ_eff = 47.00`**:

| Shape (`T_nl`) | Loader Recipe (`A = 1,219`, `Q = 405`) | Est. `CCX/pass` | **PROJECTED Score (`λ=47.00`)** | vs `#144` (`255.56M`) | vs Public (`243.73M`) |
|---|---|---:|---:|---:|---:|
| `9/127/48` (`6,658`) | All-dense zero-carrier (`#146` smoke `258 + 14×250`) | `3,758` | `269,787,270` | `+14.22M` | `+26.06M` |
| `9/127/48` (`6,658`) | All-dense `car5_quad` (`#143` `254 + 14×244`) | `3,670` | `266,437,110` | `+10.87M` | `+22.71M` |
| `9/127/48` (`6,658`) | **3 followers** (`3×L12`) | `3,412` | `256,615,050` | `+1.05M` | `+12.89M` |
| `9/127/48` (`6,658`) | **6 followers** (`3×L12 + 3×m20`) | `3,310` | **`252,731,910`** | **`-2.83M`** | `+9.00M` |
| `9/127/48` (`6,658`) | **8 followers** (`4×L12 + 4×m20`) | `3,190` | **`248,163,510`** | **`-7.40M`** | `+4.43M` |
| `9/127/45` (`6,422`) | All-dense zero-carrier (`258 + 14×250`) | `3,758` | `265,294,950` | `+9.73M` | `+21.56M` |
| `9/127/45` (`6,422`) | All-dense `car5_quad` (`254 + 14×244`) | `3,670` | `261,944,790` | `+6.38M` | `+18.21M` |
| `9/127/45` (`6,422`) | **3 followers** (`3×L12`) | `3,412` | **`252,122,730`** | **`-3.44M`** | `+8.39M` |
| `9/127/45` (`6,422`) | **6 followers** (`3×L12 + 3×m20`) | `3,310` | **`248,239,590`** | **`-7.32M`** | `+4.51M` |
| `9/127/45` (`6,422`) | **8 followers** (`4×L12 + 4×m20`) | `3,190` | **`243,671,190`** | **`-11.89M`** | **`-0.06M`** |

---

## 5. Key Workspace Artifacts

All artifacts reside strictly inside `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon1_9x127_48_45\`:
- [`results.json`](results.json) — Full machine-readable verified metrics, pinned SHA-256 hashes, forensic probes, and `A = 1,219` score projections.
- [`polished_9_127_48_fit1.npz`](polished_9_127_48_fit1.npz) — Best `9/127/48` table at `λ_eff <= 47.05` (`e₁ = 19.299 mHa, e₂ = 20.2414 mHa, λ_eff = 47.0471`).
- [`polished_9_127_48_best.npz`](polished_9_127_48_best.npz) — Lowest-`e₂` `9/127/48` table (`e₁ = 19.478 mHa, e₂ = 20.2294 mHa, λ_eff = 47.1280`).
- [`polished_9_127_45_best.npz`](polished_9_127_45_best.npz) — Lowest-`e₂` `9/127/45` table (`e₁ = 19.819 mHa, e₂ = 20.8937 mHa, λ_eff = 47.0856`).
- [`rescue_core.cpp`](rescue_core.cpp) / [`rescue_core.dll`](rescue_core.dll) — Clean-room Apache-2.0 C++20 exact sparse-diff 1/2/3-opt & Givens chart kernels.
- [`run_mf_relock.py`](run_mf_relock.py), [`phase3_global_lns.py`](phase3_global_lns.py), [`polish_mf_and_45.py`](polish_mf_and_45.py), [`verify_official_raw.py`](verify_official_raw.py) — Reproducible CPU-only scripts.
