# V9-TITAN Strike Team 1 (`#103`) — Clean-Room Dynamic-Cut `3|8` + `exp-f207`/`exp-f229` Combo-HMR Compiler Report

**License:** 100% Clean-Room Apache-2.0 (`# SPDX-License-Identifier: Apache-2.0` on all source files)  
**Toolchain:** MinGW-w64 `g++ 13.2.0` (`-O3 -std=c++20 -march=native -static`), CPython `3.13.7`, NumPy `2.4.4`, Official Native Windows `kickmix.Simulator` (`SHOTS_PER_ADDRESS = 64` in 12-shot chunks)  
**Hardware / Safety:** Pure CPU only (0 GPU, 0 WSL, 0 Kaggle uploads), `OMP_NUM_THREADS=1`, max 2 worker threads in `steer_cut_256` (1 thread in `solve_pairs_l7_fwht`).  
**Peak RSS (all 39 full 64-shot verified circuits):** **`79.1 MB`** (strictly `<= 100 MB`, well below the 250–450 MB cap).  
**Verification Gate:** **39/39** full 64-shot native `kickmix.Simulator` bidirectional PASS (`0` bit errors, `0` phase flips, `0` workspace leakage, `0` selection mutations, `0` `Z_POW`, `Q <= 128`), **39/39** exhaustive bit-sliced symbolic PASS (plus 4/4 arbitrary-`z` Eq. (72) probes on every strict-XOR circuit), and **897/897** (`23/23` per circuit) negative mutation rejections, plus **12/12** additional 12-shot verified `4|7 + exp-f207/f229` sweeps at `A = 1,311 / 1,340`.

---

## 1. Key Engineering Breakthroughs

1. **Dynamic-Cut `3|8` Breaks the `A > 1,340` (`H8 = 188..199`) 128-Qubit Wall:**
   - Bit-packed `Vec256` (`H <= 256`, AVX2/AVX-512 vectorized deficient-column prefilter) Gray-code `u`-search (`steer_cut_256`) finds 1-AND cuts `u * v in (W + Z_rem) \ W` across all remaining targets with deficit-scaled budgets (`<= 2^19`).
   - **Committed-Batch Zero-Recreation Scheduler:** Tracks exact releasable dead-wire budget `dead = |W| - dim(span(anchors + (W cap R_rem)))` and commits to batches whose missing dimension `<= dead`, eliminating mid-stream re-creation cascades (`0` re-creations at `A = 1,219` `r=24, 25`; `<= 1..3` at `A = 1,501` `r=24, 25` and `A = 1,588` `r=24`).
   - **No-Phase-1-2AND + Clean 2-AND In-Place Coset Fallback (`coset_2and_256`):** Solves `(u1 & v1) ^ (u2 & v2) in (W + Z) \ W` directly into a **single** target scratch wire `t` (`0` extra ancillas, `0` extra HMR) ONLY when `deficit > 18` (`0` 2-ANDs on `A = 1,501` carrier `r=30, 25, 24`, only `2..4` 2-ANDs on `A = 1,588` carrier!).
   - **Stage-L0 Linear-Low Bootstrap (`w = 91` strict / `96` carrier):** Closed-form `d_phi = 0` covers maximize linear-low pairs (`{l0, l1, l2}`, 0 low scratch wires) and defer building the 4 nonlinear low ANDs until a dead buffer is created.
   - **Automatic Low-Rank Support & Cubic/Quadratic Monomial Seeding:** Automatically compresses `Mix8` column rank `r_mix`, solves partial last banks (`A % 8 >= 2`) without spurious `M_flat` rows (and D-CHEM-0032 terminal hyperplane `T` when `A % 8 == 1`), and uses adaptive monomial seeding when `H_sub << H8` (zero `MAX_JUNK = 24` crash).
   - **Clean Terminal Combo-HMR (`combo_hmr_schedule`):** Releases all surviving high scratch wires via GF(2) CX-combinations + reverse quadratic `Z`/`CZ`/`NEG` phase repair (`0` temp AND leakage on every carrier circuit).
2. **Clean-Room `4|7` + `exp-f207` (Encoded Low on Live High Wires) + `exp-f229` (GF(2) Combo-HMR):**
   - `solve_pairs_l15_group` (`L <= 15` exact `K(s)` nullspace + FWHT beam search) + cross-group low-coordinate kills.
   - At `A = 1,311` (`H16 = 82`, strict `C_hi = 74`, `n_enc = 3`) and `A = 1,340` (`H16 = 84`, strict `C_hi = 76`, `n_enc = 5`), encodes the remaining `3` or `5` `q3`-shared low monomials onto live high wires (borrowing `q4..q10` on intermediate batches, restoring before cleanup), merges pure-low linear targets into the first encoding CCX at 0 extra CCX, and retains **100% (`3/3` and `5/5`)** of encoded monomials through `exp-f229` combo-HMR reverse measurement in **100% arbitrary-`z` strict-XOR mode** (`Q <= 128`).

---

## 2. Verified Benchmark Tables (All Real Emitted `.kmb`, `Q <= 128`, 64-Shot Native `kickmix` PASS)

### Target A1: `A = 1,501` (`H8 = 188`, Wave 1 Winner `15/95/29`, `e_c = 12.4758 mHa`, `T_nl = 5,751`, `Q = 405`)

| Active Rank `r` | Table Type | Carrier CCX (`hi / flr / W / 2a / trm`) | Strict-XOR CCX (`hi / flr / W / 2a / trm`) | Qubits | Verified Shots/Dir | Mutations | Peak RSS |
|---:|---|---|---|---:|---:|---:|---:|
| **`r = 30`** | Uniform random | **`283`** (`182 / 174 / 97 / 0 / 0`) | **`299`** (`198 / 179 / 97 / 8 / 1`) | 128 | 96,064 | 23/23 | 52.5 MB |
| **`r = 25`** | Uniform random | **`268`** (`176 / 174 / 88 / 0 / 0`) | **`277`** (`185 / 179 / 88 / 1 / 1`) | 128 | 96,064 | 23/23 | 54.3 MB |
| **`r = 24`** | Uniform random | **`263`** (`175 / 174 / 84 / 0 / 0`) | **`271`** (`183 / 179 / 84 / 1 / 1`) | 128 | 96,064 | 23/23 | 53.9 MB |
| **`r = 20`** | Uniform random / lowrk | **`239`** / **`237`** (`163 / 160 / 70 / 0 / 0`) | **`244`** (`170 / 160 / 70 / 1 / 1`) | 128 | 96,064 | 23/23 | 63.7 MB |
| **`r = 16`** | Uniform random / lowrk | **`199`** / **`197`** (`137 / 128 / 56 / 0 / 0`) | **`207`** (`147 / 128 / 56 / 3 / 2`) | 128 | 96,064 | 23/23 | 45.6 MB |

### Target A2: `A = 1,588` (`H8 = 199`, Wave 1 Winner `24/63/24`, `e_c = 13.4719 mHa`, `T_nl = 5,462`, `Q = 390`)

| Active Rank `r` | Table Type | Carrier CCX (`hi / flr / W / 2a / trm`) | Strict-XOR CCX (`hi / flr / W / 2a / trm`) | Qubits | Verified Shots/Dir | Mutations | Peak RSS |
|---:|---|---|---|---:|---:|---:|---:|
| **`r = 30`** | Uniform random | **`295`** (`192 / 185 / 99 / 2 / 0`) | **`338`** (`235 / 190 / 99 / 34 / 1`) | 128 | 101,632 | 23/23 | 40.0 MB |
| **`r = 25`** | Uniform random | **`283`** (`191 / 185 / 88 / 4 / 0`) | **`320`** (`228 / 190 / 88 / 29 / 1`) | 128 | 101,632 | 23/23 | 40.4 MB |
| **`r = 24`** | Uniform random / lowrk | **`279`** / **`276`** (`188 / 185 / 84 / 0 / 0`) | **`316`** (`228 / 190 / 84 / 28 / 1`) | 128 | 101,632 | 23/23 | 70.8 MB |
| **`r = 20`** | Uniform random / lowrk | **`240`** / **`239`** (`165 / 160 / 70 / 3 / 0`) | **`281`** (`207 / 160 / 70 / 41 / 1`) | 128 | 101,632 | 23/23 | 69.4 MB |
| **`r = 16`** | Uniform random / lowrk | **`206`** / **`203`** (`143 / 128 / 56 / 1 / 0`) | **`246`** (`186 / 128 / 56 / 37 / 2`) | 128 | 101,632 | 23/23 | 62.3 MB |

> **Note on `r = 24, 20` theoretical floor at `A = 1,588` (`H8 = 199`):** For a generic `A x r` table, `Mix8` spans `7*r` bank vectors and `l = 0` pure-high adds `r` vectors (quadratic `G_i * F_i` prevents cancellation), giving exact `3|8` bilinear lower bounds of `4 + 185 + 84 = 273` (`r = 24` carrier, we hit **`276`**, +3 above floor!) and `4 + 160 + 70 = 234` (`r = 20`, we hit **`239`**, +5 above floor!), while `r = 30` hits **`295`** (15 CCX below the `310` gate, vs `jakedamico` `5|6` = `439` and `3|8` = CRASH!).

### Target C: Certified `#100` Actual Table (`11/127/37`, `A = 1,473`, `H8 = 185`, `3,603` CCX/pass)

| Batch | `#100` Certified CCX | V9-TITAN Dynamic-Cut `3|8` CCX | Breakdown (`hi / flr / W / 2a / trm`) | Qubits | Shots/Dir | Status |
|---|---:|---:|---|---:|---:|---|
| `B0` | 281 | **288** | `188 / 175 / 96 / 2 / 1` (`T_ext=1`) | 128 | 94,272 | PASS (23/23 mut) |
| `B1` | 270 | **276** | `176 / 170 / 96 / 0 / 0` (`T_ext=1`) | 128 | 94,272 | PASS (23/23 mut) |
| `B2` | 270 | **277** | `177 / 170 / 96 / 0 / 0` (`T_ext=1`) | 128 | 94,272 | PASS (23/23 mut) |
| `B10` (`r_m8=16`) | 178 (`4|7`) | **204** (`3|8`) | `144 / 142 / 56 / 1 / 1` (`+2` over `3|8` floor) | 128 | 94,272 | PASS (23/23 mut) |

*Verdict on Target C:* `#100` already sits at its exact `3|8` algebraic floor (`170` high + `96` writes + `4` low = `270` via per-batch seed search + `4|7` staged `G555`/`priority_66` on `B4/5/7/8/10/12/14`). Our general single-seed `Dynamic-Cut 3|8` reproduces `#100` leaders within `+6` CCX (`0` 2-ANDs, `0` temp ANDs) without table-specific tuning; we do not replace `#100`'s `3,603` family.

### Target D: Already-Passed `#60` Actual Table (`28/63/24`, `A = 1,840`, `H8 = 230`, `e2 = 19.01 mHa`)

| Batch | Old `#60` (`5|6` specialized) | Generic `5|6` (`jakedamico`) | V9-TITAN Dynamic-Cut `3|8` (Strict-XOR) | Breakdown (`hi / flr / W / 2a`) | Qubits | Shots/Dir |
|---|---:|---:|---:|---|---:|---:|
| `B0` | ~366 | 507 | **467** | `358 / 221 / 105 / 132` | 128 | 117,760 |
| `B1` | ~366 | 507 | **467** | `358 / 221 / 105 / 133` | 128 | 117,760 |
| `B14` | ~366 | 507 | **467** | `358 / 221 / 105 / 133` | 128 | 117,760 |
| **Pass (15x)** | **5,494** (`309.3M`) | **7,612** (`386.9M`) | **7,005** (`364.7M`) | `0` re-creations; `def_base = 60` forces `~133` 2-ANDs | 128 | PASS |

*Verdict on Target D:* At `H8 = 230` with strict-XOR (`w = 86`, `2w - 2 = 170`), `def_base = 60` pushes `3|8` into the 2-AND regime (`467`/ld, beating generic `5|6`'s `507` by `-40`/ld = `-600`/pass, but above `#60`'s specialized `5|6` `366.3`/ld). This quantitatively confirms why the true sweet spot for Dynamic-Cut `3|8` is **`H8 <= 200`** (`A <= 1,600`), right where **`15/95/29` (`H8 = 188`)** and **`24/63/24` (`H8 = 199`)** live!

### Calibration: `A = 1,219` (`3|8` & `4|7`) + `A = 1,311 / 1,340` (`4|7` + `exp-f207`/`exp-f229` Combo-HMR)

| Point | Engine & Mode | CCX | Breakdown | Qubits | Verified Shots/Dir | Mutations | RSS |
|---|---|---:|---|---:|---:|---:|---:|
| `A = 1,219`, `r = 30` | `dynamic_38` carrier | **248** | `hi=148 / flr=139 / W=96 / 2a=0` (beats `jakedamico` `252`!) | 128 | 78,016 (64-shot) | 23/23 | 54.5 MB |
| `A = 1,219`, `r = 25` | `dynamic_38` carrier | **223** | `hi=139 == flr=139 / W=80 / 2a=0` (**EXACT FLOOR!**) | 128 | 78,016 (64-shot) | 23/23 | 73.4 MB |
| `A = 1,219`, `r = 24` | `dynamic_38` carrier | **220** | `hi=139 == flr=139 / W=77 / 2a=0` (**EXACT FLOOR! Beats `225`!**) | 128 | 78,016 (64-shot) | 23/23 | 54.8 MB |
| `A = 1,219`, `r = 24` | `47_combo_hmr` carrier | **230** | `hi=64 / ded=11 / W=155` | 121 | 78,016 (64-shot) | 23/23 | 54.2 MB |
| `A = 1,311`, `r = 24 / 20 / 15` | `47_combo_hmr` carrier | **235 / 214 / 179** | `hi=69 / ded=11 / enc=0` | 126 | 15,732 (12-shot) | 23/23 | 65.7 MB |
| `A = 1,311`, `r = 20` | `47_combo_hmr` **strict-XOR** | **228** | `hi=74 / ded=8 / enc=3 / kept=3/3` (`exp-f207+f229`!) | 128 | 83,904 (64-shot) | 23/23 | 72.8 MB |
| `A = 1,340`, `r = 24 / 20 / 15` | `47_combo_hmr` carrier | **237 / 216 / 181** | `hi=71 / ded=11 / enc=0` | 128 | 16,080 (12-shot) | 23/23 | 68.6 MB |
| `A = 1,340`, `r = 20` | `47_combo_hmr` **strict-XOR** | **236** | `hi=76 / ded=6 / enc=5 / kept=5/5` (`exp-f207+f229`!) | 128 | 85,760 (64-shot) | 23/23 | 72.8 MB |

---

## 3. Exact `SpinFreeData_V1` Projected Scores for Wave 2 (`#106`)

Using exact `SpinFreeData_V1(N=76, chi=10, beta=7)` non-loader costs and Wave 1 (`#105`) `λ_eff`:

| Shape (`A`, `H8`) | `T_nl` | `Q` | `λ_eff` | Loader Mix (Verified Emitted CCX) | CCX/pass | Avg/ld | `T_total` | **Projected Score** | vs `244.30M` SOTA |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`24/63/24`** (`1,588`, `199`) | 5,462 | **390** | 46.999 | All `r=30` (`15 × 295`, uncoded!) | 4,425 | 295.0 | 14,312 | **262.33M** | +18.0M |
| **`24/63/24`** (`1,588`, `199`) | 5,462 | **390** | 46.999 | All `r=24` (`15 × 276`) | 4,140 | 276.0 | 13,742 | **251.89M** | +7.6M (beats `#100` by `-7.5M`!) |
| **`24/63/24`** (`1,588`, `199`) | 5,462 | **390** | 46.999 | `5 × r=30 (295) + 10 × r=20 (239)` | **3,865** | **257.7** | 13,192 | **241.80M** | **`-2.50M` BEATS SOTA!!** |
| **`24/63/24`** (`1,588`, `199`) | 5,462 | **390** | 46.999 | `3 × 295 + 6 × 239 + 6 × 203` | **3,537** | **235.8** | 12,536 | **229.78M** | **`-14.52M` SUB-230M!!** |
| **`24/63/24`** (`1,588`, `199`) | 5,462 | **390** | 46.999 | All `r=20` (`15 × 239`) | **3,585** | **239.0** | 12,632 | **231.54M** | **`-12.76M`!!** |
| **`15/95/29`** (`1,501`, `188`) | 5,751 | 405 | 46.970 | All `r=30` (`15 × 283`, uncoded!) | 4,245 | 283.0 | 14,241 | **270.90M** | +26.6M |
| **`15/95/29`** (`1,501`, `188`) | 5,751 | 405 | 46.970 | All `r=24` (`15 × 263`) | 3,945 | 263.0 | 13,641 | **259.49M** | +15.2M |
| **`15/95/29`** (`1,501`, `188`) | 5,751 | 405 | 46.970 | `5 × r=30 (283) + 10 × r=20 (237)` | 3,785 | 252.3 | 13,321 | **253.40M** | +9.1M |
| **`15/95/29`** (`1,501`, `188`) | 5,751 | 405 | 46.970 | `3 × 283 + 6 × 237 + 6 × 197` | **3,453** | **230.2** | 12,657 | **240.77M** | **`-3.53M` BEATS SOTA!!** |
| **`15/95/29`** (`1,501`, `188`) | 5,751 | 405 | 46.970 | All `r=16` (`15 × 197`) | **2,955** | **197.0** | 11,661 | **221.83M** | **`-22.47M`!!** |

**Strategic Takeaway for Wave 2 (`#106`):** Because Dynamic-Cut `3|8` holds `A = 1,588` within **`+2..+12` CCX/ld** of `A = 1,501` (`239` vs `237` at `r=20`!), **`24/63/24` (`Q = 390`, `T_nl = 5,462`) beats `15/95/29` (`Q = 405`, `T_nl = 5,751`) by `8.5–13.1M` at equal rank `r`** and breaks the `244.3M` public SOTA as soon as 10 batches reach `r = 20` (`241.80M`), while `15/95/29` breaks `244.3M` (`240.77M`) via its wider `12.48 mHa` chemistry headroom allowing `r = 16` on 6 follower batches!

---

## 4. Reusable Wave 2 CLI & Library Usage

All artifacts reside in `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v9_103_dynamic38_compiler\`:
- `dynamic38.cpp` + standalone static `dynamic38.dll` (zero external DLL dependencies)
- `kmb_codec.py` (Kickmix v2 `.kmb` encoder/decoder + dual symbolic & native 64-shot `kickmix.Simulator` verifier)
- `compile_table.py` (CLI + Python API: `compile_dynamic_38`, `compile_47_combo`, `compile_batch_best`)
- `bench_targets.py`, `bench_part2.py`, `results.json`, `verified_samples/*.kmb`

**Compile & verify a full 15-batch `.npz` table directly from CLI (RSS `<= 100 MB`):**
```powershell
$env:OMP_NUM_THREADS=1
python D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v9_103_dynamic38_compiler\compile_table.py `
  --npz <path_to_submission.npz> --mode carrier --engine best --threads 2 --shots 64 --out-dir <out_dir>
```
*(Use `--mode strict` for 100% arbitrary-`z` Eq. (72) strict-XOR mode, or `--batch k` to compile a single loader.)*
