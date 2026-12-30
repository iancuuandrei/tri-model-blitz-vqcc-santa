<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10-TITAN #166 (Neon CPU): 4 Untapped Compiler Breakthroughs

**100% Clean-Room Apache-2.0 · FeMoCo76o113e (`dfthcsos`) Exclusive · 100% CPU-Only (`CUDA_VISIBLE_DEVICES=""`) · Hard Working-Set `<= 220 MB` / Peak RSS `<= 240 MB`**

## Executive Summary & Headline Verified Results

| Deliverable | Result & Status | Key Verified Numbers |
|---|---|---|
| **D1 · Exact `0.000000 mHa` Givens Dead Cells (`w % 64 in {0, 32}`)** | **CERTIFIED NEW BEST OVER `#148`** (`dfthcsos.verify.verify` **PASS**) | **`255,221,641.27`** (`-228,131.08` vs CERTIFIED `#148` `255,449,772.35`), **`3,590.0 CCX/pass`** (`-6.0 CCX`: `B10/B12/B14: 176 -> 174`), `T = 13,425.0`, `Q = 405`, `max_U_diff = 2.295e-16` (`281 / 6,658` dead cells edited, `0.000000 mHa` loss). Also shaves `#161` `L12` followers by `-3.0 CCX` (`176 -> 175`, `max_U_diff = 2.338e-16`). |
| **D2 · Global 3-Slice & Multi-Peel `4+7` Gentle Followers (`m = 24, 23, 22`)** | **VERIFIED 36/36 CELLS (64-shot Kickmix)** | **`A = 1,219` (`9/127/45`):** **`200.0 CCX`** (`m=23`), **`194.0 CCX`** (`m=22`), **`205.0 CCX`** (`m=24`) via new `global3slice_peel3_166` (`-12..-26 CCX` vs `#159/#153`, projected `9/127/45` **`241.59M–243.87M`**!). **`A = 1,024` (`K=1,024`):** **`180–191 CCX`** (`Q <= 114`), projected `K1024_14_95_29` **`213.79M–217.98M`**! **`A = 1,340`:** `205–220 CCX` (`-16..-18 CCX` vs `#159`). **`A = 1,408`:** `221–239 CCX` (`QFold47_166` wins 3/3!). |
| **D3 · Masked GF(2) MinRank + Coupled `H1` Refit (Fixing `D-CHEM-0040`)** | **VERIFIED RAW FCIDUMP PASS (`2.5x` Boundary Fix) + Honest Post-Hoc Limit** | Coupled `fit_w + soften + one_grid + polish_one` fixes `D-CHEM-0040`'s `8%` `e1` crash: **`20% B6..B14` (`75,438` free bits) PASSES raw FCIDUMP at `19.38 / 18.03 mHa`** (vs Frozen `47.32 / 18.36 mHa`). Real masked completion **`B14_m25_fb2`** (`h>=2` exact `m=25`) PASSES raw FCIDUMP at **`19.89 / 19.83 mHa`** (vs Frozen `140.10 / 36.51 mHa`, `fb=0` `23.88 / 19.83 mHa`). Exact bipartite odd-cycle audit proves `>= 92..319` care-bit obstructions per plane in `10–25%` masks on untrained `11/127/37` — multi-batch `m<=20 / L=12` still requires joint gradient training. |
| **D4(a) · Surgical `fb = 2` (`h < 2` Exempt = `92.7%` of `e1` Stiffness)** | **VERIFIED 10/10 CIRCUITS (64-shot Kickmix)** | Exact `I_{h=0} & I_{h=1} == 0` bilinear pairing cuts marginal overhead from `#160`'s `+95 CCX` (`fb=4`) down to **`+13.0 CCX`** (`A=1408 L12 h1-only`), **`+16.0–17.0 CCX`** (`A=1408 L15`), and **`+16.0–19.0 CCX`** (`A=1473 L12/L15`) — **`-76` to `-82 CCX` cheaper per follower** (`Q = 128`, `mut = 11`, `0` errs)! |
| **D4(b) · Non-Separable Multi-Depth XAG / SLP (`Q <= 128`) on `#148 B1`** | **HONEST VERDICT: `KILL`** | Two hard obstructions proved on real `#148 B1` (`270 CCX`): (1) `Q_2(98)` has only `1,441 / 1,473` rank (`32`-dim AND-associativity syzygy deficit; `k_hmr ~ 0.85 A`, not `sqrt(2A)`); (2) 1-step steering requires `k >= 492` live wires (`5.0x` above `Q <= 128` max `k = 99`, `0 / 1,920` hits, ANF degrees `9–10`). |

---

## Certified Official Windows Verifier Receipt (`release/best.zip`)

Verified via **UNMODIFIED** Windows `dfthcsos.verify.verify(..., shots_per_address=64, salt="v166-best-zip-official")` on the extracted deterministic zip `release/best.zip` (identical copy at `best.zip`):

- **Status:** `PASS` (`verified_shots = 94,272`, `0` word/phase/selection/scratch errors, `0 Z_POW`, `11/11` mutation rejections on every loader)
- **Official Walk Score:** **`255,221,641.2722467`** (vs CERTIFIED `#148` `255,449,772.35`: **`-228,131.08`** improvement at `0.000000 mHa` chemistry loss!)
- **Toffoli / Qubit Totals:** `angles_toffoli_per_pass = 3,590.0` (`-6.0 CCX/pass`), `T = 13,425.0`, `Q = 405`, `angles_qubits = 128` (`11` sel + `35` word + `82` scratch)
- **Per-Loader CCX (`B0..B14`):** `[278, 270, 270, 270, 225, 225, 270, 225, 225, 270, 174, 270, 174, 270, 174]`
- **Official Chemistry Metrics (bit-exact match to `#148`):** `error_1 = 19.992571 mHa`, `error_2 = 19.973208 mHa`, `Lambda = 283.371159`, `E_gap = 3.914904000001`, `lambda_eff = 46.940551`
- **Zip SHA-256 (`release/best.zip`):** `40b3185bba9fa406604bd2e413740b66f0e360d35f870de9843de81e210c40e3`
- **Submission NPZ SHA-256:** `101e89f656ed1d35c3ec44edc89ac73234abf929ef24f84d6ff597debc403bd5`
- **Verifier Subprocess Peak RSS:** `220.0 MB` (`<= 240 MB` hard cap)

---

## Deliverable 1 — Exact `0.000000 mHa` Givens Dead Cells (`v10_hybrid_compile_v166.py`)

### Exact Algebraic Condition & Counts
In the binary Givens tree (`u[:, 0] = 1`; for edge `i = (a, b)`: `u_a' = cos(pi w_i/64) u_a`, `u_b' = sin(pi w_i/64) u_a`), propagating liveness flags `live[:, 0] = True`, `dead[:, i] = ~live[:, a]`, `live[:, b] = live[:, a] & (w_i % 64 != 0)`, `live[:, a] &= (w_i % 64 != 32)` identifies every exact `0.000000 mHa` dead rotation cell. Randomizing all 7 bits of every dead cell leaves `deadmask` 100% invariant and `U` invariant to machine epsilon:

| Table (Clean-Room) | `A` | Shape | Total Dead Cells (`H1` / `H2`) | `max_U_diff_raw` | `max_proj_diff` | Deadmask Invariant |
|---|---:|---|---:|---:|---:|:---:|
| `#148` (`best.zip`) | 1,473 | `11/127/35` | **6,658** (`91` / `6,567`) | `3.615e-16` | `3.567e-16` | `True` |
| `#161` (`best.zip`) | 1,473 | `11/127/35` | **6,684** (`77` / `6,607`) | `3.455e-16` | `2.884e-16` | `True` |
| `job04c_11_127_37` | 1,473 | `11/127/37` | **5,906** (`35` / `5,871`) | `3.636e-16` | `3.588e-16` | `True` |
| `stiffpack_150_37` | 1,473 | `11/127/37` | **5,906** (`35` / `5,871`) | `3.176e-16` | `2.658e-16` | `True` |
| `stiffpack_150_35` | 1,473 | `11/127/35` | **6,563** (`126` / `6,437`) | `3.439e-16` | `3.189e-16` | `True` |

### Key Compiler Discovery & Verified Shaves
- Because `#148`'s `bank98` followers enforce cross-lane parity constraints `F_null`, single-lane dead toggles yield `0` DOF; **simultaneous multi-lane dead-cell solving (`F_null @ G = 0` over 5-bit dead patterns)** unlocks **`804–2,030` exact DOF per follower**.
- `#153`'s `priority66_153.py` hardcoded `d_base = 5*m - (H_work - 1)`, ignoring dead-cell rank drops. Our bank-decoupled greedy row-collapse (`deadcell_opt_166.py`) + uncapped-`dt` `deadopt47_p66_deep_166` boosts `#148` `B10, B12, B14` nullity `d_phi: [5, 5] -> [10, 13]`, unlocking `dt = [8, 10]` with **`ev = 0`** (`176.0 -> 174.0 CCX`, **`-2.0 CCX` each = `-6.0 CCX/pass` total** at `max_U_diff = 2.295e-16`).
- On `#161`, the same `0.000000 mHa` pass boosts `B10/B12/B14` `d_phi: [5, 5] -> [9, 11] / [9, 9] / [9, 11]`, shaving `176.0 -> 175.0 CCX` each (`-3.0 CCX`, `max_U_diff = 2.338e-16`).
- On `L15 m20` (`G555`) and dense `3|8` leaders (`d_phi: 27 -> 35..47`), random dual checks remain capped by the 2-plane fiber-nullity threshold (`G555` at `dt=10`, `3|8` at `dt=18`).

---

## Deliverable 2 — Global 3-Slice & Multi-Peel `4+7` Gentle Followers (`global3slice_47_166.py`)

Every cell below was compiled cleanly and **64-shot bidirectional Kickmix verified** (`Q <= 128`, `0` errors, `0 Z_POW`, `mut = 11`, saved in `kmb_d2_gentle/` and `price_table_gentle_m23_m24_v166.json`):

| `A` (`ns`) | `m = 24` (`planted_gentle` / `sep`) | `m = 23` (`planted_gentle` / `sep`) | `m = 22` (`planted_gentle` / `sep`) | Winning `#166` Backend (`planted_gentle`) |
|---:|:---:|:---:|:---:|---|
| **`1,024`** (`10`) | **`191.0`** (`Q=114`) / `197.0` (`Q=120`) | **`187.0`** (`Q=113`) / `194.0` (`Q=120`) | **`180.0`** (`Q=112`) / `188.0` (`Q=120`) | `global3slice_peel3_166` (`L=12`, `W=113–122`) |
| **`1,219`** (`11`) | **`205.0`** (`Q=127`) / `215.0` (`Q=126`) | **`200.0`** (`Q=126`) / `209.0` (`Q=125`) | **`194.0`** (`Q=125`) / `203.0` (`Q=125`) | `global3slice_peel3_166` (`L=12`, `W=115–124`, **`-12..-26 CCX` vs `#159/#153`**) |
| **`1,340`** (`11`) | **`220.0`** (`Q=128`) / `244.0` (`Q=122`) | **`211.0`** (`Q=126`) / `235.0` (`Q=122`) | **`205.0`** (`Q=125`) / `229.0` (`Q=122`) | `global3slice_peel2_166` (`L=13`, **`-16..-18 CCX` vs `#159/#153`**) |
| **`1,408`** (`11`) | **`239.0`** (`Q=126`) / `248.0` (`Q=126`) | **`230.0`** (`Q=125`) / `239.0` (`Q=126`) | **`221.0`** (`Q=124`) / `233.0` (`Q=126`) | `global3slice_peel0_166` (`QFold47_166`, **`-2..-4 CCX` vs `#153/#159`**) |
| **`1,473`** (`11`) | `246.0` (`Q=124`) / `253.0` (`Q=128`) | `236.0` (`Q=123`) / `246.0` (`Q=128`) | **`226.0`** (`Q=128`) / `238.0` (`Q=128`) | `priority66_153` (`m=24,23`), `QFold47_166` (`m=22`, `-3 CCX` vs `#153`) |
| **`1,501`** (`11`) | `248.0` (`Q=126`) / `262.0` (`Q=128`) | `241.0` (`Q=125`) / `256.0` (`Q=128`) | `231.0` (`Q=124`) / `247.0` (`Q=128`) | `priority66_153` |

### PROJECTED Walk Scores (Unmodified `dfthcsos.verify.heuristic_costs`, `lam_eff = 46.94`, `5` Dense Leaders + `10` Gentle Followers)
*(Explicitly labeled **PROJECTED** — unit follower prices are 64-shot verified; full chemistry tables for `K=1,024` / `9/127/45` are being trained on A100 separately.)*

| Target Shape | `A` | Follower Regime | `CCX/pass` | `T_total` | `Q` | PROJECTED Walk Score |
|---|---:|---|---:|---:|---:|---:|
| **`9/127/45`** | 1,219 | `m=23 planted_gentle` (`200 CCX`) | `3,203.0` | `12,828.0` | 405 | **`243,869,259.60`** |
| **`9/127/45`** | 1,219 | `m=22 planted_gentle` (`194 CCX`) | `3,143.0` | `12,708.0` | 405 | **`241,587,975.60`** |
| **`K1024_13_127_32`** | 1,024 | `m=23 / m=22 planted_gentle` (`187 / 180`) | `2,916 / 2,846` | `12,349 / 12,209` | 405 | **`234.76M / 232.10M`** |
| **`K1024_14_95_29`** | 1,024 | `m=24 / m=23 / m=22 planted_gentle` | `2,956 / 2,916 / 2,846` | `11,466 / 11,386 / 11,246` | 405 | **`217.98M / 216.46M / 213.79M`** |

---

## Deliverable 3 — Masked GF(2) MinRank Completion WITH Coupled `H1` Refit (Fixing `D-CHEM-0040`)

### 1. Fixing `D-CHEM-0040`'s `8%` Failure Boundary (`11/127/37`, `topo_car5_37.npz`: `16.915 / 15.962 mHa` Base)
In `D-CHEM-0040`, leaving the 76 `H1` rows frozen against the `H2`-shifted `H1' = h_base - unpack(C @ X)` caused `e1` to explode past `20 mHa` at just **`8%`** free bits (while `e2` still passed at `14%–38%`). Re-solving `H1` via our coupled `fit_w + soften(kappa=0.0025) + gap_retract + one_grid + polish_one` pipeline expands the joint `e1 <= 20, e2 <= 20` raw-FCIDUMP passing boundary on `B6..B14` (`377,190` bits) to **`20%` (`75,438` free bits — `2.5x` `D-CHEM-0040`!)**:

| `B6..B14` Free `%` | Free Bits | Min `bit 0` Bipartite Obstructions (`B6..B14`) | Frozen `e1 / e2` (mHa) | `W`-Only `e1 / e2` (mHa) | Coupled `H1`-Refit `e1 / e2` (mHa) | Raw FCIDUMP |
|---:|---:|---:|---:|---:|---:|:---:|
| `10%` | 37,719 | `311..485` (`0/45` zero-obs) | `19.16 / 16.07` (PASS) | `18.75 / 15.93` (PASS) | **`16.62 / 15.93`** | **PASS** |
| `15%` | 56,578 | `193..356` (`0/45` zero-obs) | `29.92 / 16.71` (FAIL) | `28.67 / 16.53` (FAIL) | **`18.77 / 16.52`** | **PASS** |
| **`20%`** | **75,438** | `122..280` (`0/45` zero-obs) | `47.32 / 18.36` (FAIL) | `43.80 / 18.00` (FAIL) | **`19.38 / 18.03`** (`gap=4.087`) | **PASS!!** |
| `22%` | 82,982 | — | `57.75 / 19.45` (FAIL) | — | `23.32 / 19.07` | FAIL (`e1`) |
| `25%` | 94,298 | `92..205` (`0/45` zero-obs) | `73.37 / 21.57` (FAIL) | `67.97 / 21.03` (FAIL) | `24.42 / 21.03` | FAIL (`e1, e2`) |

### 2. Real Compiler-Targeted Masked Completion + Surgical `fb = 2` Synergy
Testing sequential weighted separability on `B6..B14` (`11/127/37`) proves **both** the power of coupled `H1` refit + `fb = 2` AND the exact quantitative ceiling of post-hoc completion without joint training:
- **`B14_m25` (all 5 `bit 0` planes exact separable -> `m = 25`):**
  - Frozen (no refit): `140.10 / 36.51 mHa` (FAIL)
  - Coupled `H1` refit, global `fb = 0` (no `h < 2` exemption): `23.88 / 19.83 mHa` (`e2` PASS, `e1` FAIL by `+3.88 mHa`)
  - **Coupled `H1` refit + surgical `fb = 2` (`h < 2` exempt):** **`19.89 / 19.83 mHa`**, `E_gap = 4.083115`, `Lambda = 286.68` -> **RAW FCIDUMP PASS!!** (`d3_passing_completions/B14_m25_fb2.npz`)
- **Honest Post-Hoc Limit (`REVISE`):** Exact Schur stiffness + bipartite odd-cycle analysis shows that on an **untrained** `11/127/37` base (`145 mHa^2` raw `e2` margin), even the softest single batches have `5%` stiff outlier rows (`b0_sep = 270.8 mHa^2` on `B6`, `333.0 mHa^2` on `B14`, `L12 DP = 2,660–28,794 mHa^2` per batch; `>= 92–319` odd-cycle care-bit obstructions inside `10–25%` masks). Thus post-hoc completion + `H1` refit can recover `20%` unstructured bit masks or 1–2 gentle `m = 25` batches, whereas compressing `7–10` followers to `m = 16..20, L = 12` still requires joint gradient training (A100).

---

## Deliverable 4(a) — Surgical `fb = 2` (`h < 2` Exempt) 64-Shot Verified Price Table

Using the exact disjoint-bank bilinear pairing identity `(I_{h=0} ^ f_1(l)) & (I_{h=1} ^ f_0(l)) = (I_{h=0} & f_0(l)) ^ (I_{h=1} & f_1(l)) ^ (f_1(l) & f_0(l))` (where `I_{h=0} & I_{h=1} == 0` identically and `f_1 & f_0` is absorbed into `lo0` at `0` CCX), **10/10 circuits** passed unmodified 64-shot bidirectional Kickmix (`Q = 128`, `0` errs, `0 Z_POW`, `mut = 11`, `d4a_fb2_results.json`):

| `A` | Core `(L, m)` | `h < 2` Variant | Base `fb=0` CCX | Surgical `fb=2` CCX | **Marginal Overhead** | vs `#160` `fb=4` (`+95 CCX`) |
|---:|---|---|---:|---:|---:|---:|
| `1,408` | `L12 m16` | `L12_h1only_zero_spill` | `170.0` | **`183.0`** | **`+13.0 CCX`** | **`-82.0 CCX`** |
| `1,408` | `L12 m16` | `L12_m30_prefix` | `170.0` | **`188.0`** | **`+18.0 CCX`** | **`-77.0 CCX`** |
| `1,408` | `L12 m16` | `full_L15_m30_prefix` | `170.0` | `197.0` | `+27.0 CCX` | `-68.0 CCX` |
| `1,408` | `L15 m16` | `h1only_separable_h0` | `195.0` | **`211.0`** | **`+16.0 CCX`** | **`-79.0 CCX`** |
| `1,408` | `L15 m16` | `full_L15_m30_prefix` | `195.0` | **`212.0`** | **`+17.0 CCX`** | **`-78.0 CCX`** |
| `1,473` | `L12 m16` | `L12_h1only_zero_spill` | `176.0` | **`192.0`** | **`+16.0 CCX`** | **`-79.0 CCX`** |
| `1,473` | `L12 m16` | `L12_m30_prefix` | `176.0` | **`198.0`** | **`+22.0 CCX`** | **`-73.0 CCX`** |
| `1,473` | `L12 m16` | `full_L15_m30_prefix` | `176.0` | `205.0` | `+29.0 CCX` | `-66.0 CCX` |
| `1,473` | `L15 m16` | `h1only_separable_h0` | `203.0` | **`221.0`** | **`+18.0 CCX`** | **`-77.0 CCX`** |
| `1,473` | `L15 m16` | `full_L15_m30_prefix` | `203.0` | **`222.0`** | **`+19.0 CCX`** | **`-76.0 CCX`** |

---

## Deliverable 4(b) — Non-Separable Multi-Depth XAG / Boyar-Peralta SLP (`Q <= 128`) on `#148 B1`: **KILL**

Measured directly on real `#148 B1` (`A = 1,473`, `17` base wires, `30` targets, `270 CCX` achieved in `3|8`, `d4b_xag_probe_results.json`):
1. **Cryptographic Target Hardness:** `rk(Q_2(Base)) = 119 / 120`, `0 / 30` targets in `Base + Q_2`, ANF max degrees `{9: 14, 10: 16}` (indistinguishable from random 11-bit functions).
2. **HMR Quadratic Syzygy Deficit:** Despite `C(98, 2) = 4,656 >> 1,473`, `Q_2(98 depth-2..4 mixed wires)` achieves rank only **`1,441 / 1,473`** (`32`-dim deficit from AND associativity `(a&b)&c = a&(b&c)`); empirical `k_hmr` scales as **`~0.85 * A`** (`55/64`, `108/128`), NOT `sqrt(2A)`.
3. **5.0x Steering Barrier:** 1-step quadratic steering `u & v == t mod S` adds `+96.98` dims (`codim = 1,277`, `0 / 1,920` hits); phase transition requires **`k >= 492` live wires** (`5.0x` above `Q <= 128` max `k = 99`, deficit `393` wires).
4. **2-Factor Shannon LBs on Real `#148 B1`:** `1|10: 735`, `2|9: 397`, **`3|8: 268` (achieved `270`!)**, `4|7: 260`, `5|6: 297`. **Verdict: `KILL`** unstructured non-separable XAG/SLP under `Q <= 128`.

---

## Memory, CPU-Only & Clean-Room Compliance Audit
- **CPU-Only:** `CUDA_VISIBLE_DEVICES=""`, `COUPLED_GPU=0`, single-threaded BLAS/OpenMP (`*_NUM_THREADS=1`), zero `torch`/`cuda`/`cupy` imports asserted on every process exit.
- **Working Set & Peak RSS (`logs/peak.jsonl`):** Every process capped at `SetProcessWorkingSetSizeEx(..., 220_000_000, 4)`. Across all logged runs (including the unmodified Windows `dfthcsos.verify.verify` subprocess), **max Peak RSS = `220.144 MB <= 240 MB`**.
- **Clean-Room Apache-2.0:** `guarded.npz` and all third-party files strictly excluded via `guard166.ensure_clean_path`; zero edits outside `#166`; zero WSL/Drive/Kaggle calls.
- **Key Deliverables:** `v10_hybrid_compile_v166.py`, `global3slice_47_166.py`, `deadcell_opt_166.py`, `d4a_fb2_exempt.py`, `d4b_xag_probe.py`, `d3_pass_b6_b14.py`, `price_table_gentle_m23_m24_v166.json`, `results.json`, `REPORT.md`, `release/best.zip` (`best.zip`), `SHA256SUMS.txt`, and `logs/peak.jsonl`.
