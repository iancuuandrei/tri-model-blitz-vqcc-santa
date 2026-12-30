<!-- SPDX-License-Identifier: Apache-2.0 -->
# Chemistry Council 1 · Chair Synthesis (`7/7` Seats Completed)

- **Date:** `2026-12-27`
- **Official 3/3 Certified ALL-GREEN Champion (`#89`):** **`267,477,822.73494348` (`267.48M`)**, `3,817` CCX/pass, `11/127/37`, `Q = 405`, `T_nl = 6,439`, `e₁ = 19.8321`, `e₂ = 19.9274 mHa`, `λ_eff = 46.929515` (`3/3` WSL PASS, `282,816` shots, `0` errors).
- **Execution Discipline:** All `7/7` Council 1 seats ran CPU-only via `guard.py` Windows Mutex (`1` core, `CUDA_VISIBLE_DEVICES='-1'`, peak RSS `260–744 MB < 880 MB`), zero GPU/WSL/KMB/upload/`guarded.npz`. All `22` LEGO discoveries (`D-CHEM-0001..0022`, including `8` stepping stones salvaged from failed runs) passed `SCHEMA.json` validation and were recombined by [recombine.py](../recombine.py) into [RECOMBINATION_REPORT.json](../RECOMBINATION_REPORT.json).

---

## 1. Council 1 Seat-by-Seat Final Ledger (`7/7` Done)

| Seat | Specialist | Track | Verdict | Peak RSS | Discovery ID | Headline Verified Finding (`VERIFIED` unless noted) |
|---|---|---|---|---:|---|---|
| 1 | `astra_quant` | Pista A (`extra_quant` & `R=9/10`) | **GO (`10/127/43`), NO-GO global 8–10 mHa** | `531 MB` | `D-CHEM-0013` | Disproved huge cancelling weights (`<0.000035%`); common leaf swaps cut reduced-wave quant error **`-52.5%` / `-52.3%`**; pinpointed wave `240->320` rise (`138.64 mHa²`). |
| 2 | `astra_b28_smallr` | Pista B (`28/63/24` & Small-`R`) | **NO-GO `28/63/24` sep. `4+7`; NEXT-COUNCIL `9/127/48`** | `744.5 MB` | `D-CHEM-0018` | Proved exact separated `4+7` lower bound on `28/63/24` (`A=1,840, H16=115`) is **`4,875` CCX = `286.16M > 267.48M`** (`1,453` forced evictions; verified `5,791` CCX = `319.69M`, `0/5` follower passes). `9/127/48` reached `17.57 mHa` continuous on CPU. |
| 3 | `astra_compiler` | Pista C (Beyond-Unary `ANGLE_k`) | **GO `B14` `149` CCX `L=7`; NO-GO frozen modular/sparse** | `< 850 MB` | `D-CHEM-0014`, `D-CHEM-0015` | **`B14` `149` CCX `L=7 Q=128` PASS** (`17.394 / 19.729 mHa`), `B13` `331 -> 296` CCX; `82` circuits (`241,572` checks, `492/492` mutations). Closed frozen modular `B+r` (`24/24` FAIL, clique bound `Σ 1/d_i <= 1`) & frozen sparse banks (`18/18` FAIL). |
| 4 | `fable_chem` | Pista D (Physics & Legal DOFs) | **NO-GO sparse/shared/B<=16; Exact Budget Ledger** | `471.2 MB` | `D-CHEM-0021` | **Star-with-tails & Pair-Coverage Theorem:** `>= 2,604/2,926` pairs required for `e₂ <= 20 mHa`; `44%` zero words ⇒ `288 mHa`. Shared dicts `4.3×` worse + `0` CCX saved. New `brot=8` trap (`Q=697`). Discovered `B<=16` `k2=4` cost cliff (`87/16/5`: `Q=354, T_nl=3,711`) but chemistry failed (`285 mHa` CPU; confirmed cold GPU **`126.21 mHa`** wall in `#91`!). |
| 5 | `neon_bitplane` | Pista E1 (LSB Bit-Plane Locking) | **STRONG GO-COMPONENT (`P_LSB` + Decoupled `0..4`); NO-GO Gray** | `399.8 MB` | `D-CHEM-0019` | **Breakthrough Cross-Lane LSB-Only Parity `P_LSB`** (ZERO MSB support `b_3..b_5`): slashes error **`4.03×–8.20×`** vs single-lane LSB & **`2.58×`** vs `#85` at identical CCX (`18.40 mHa` frozen at `L=2`, QR span floor **`22.65 mHa` at `L=12`**!). Fixed 1-body `e₁` wall via **decoupled banks `h = 0..4`**. Proved `0`-CCX Gray LSB strictly worse (`1.67×/1.91×` MSE). `14/14` verified circuits (`254/247/230/218/179` CCX). |
| 6 | `neon_code_audit` | Pista E2 (`#83` `5+5+5`, Entropy, `CCZ_IF`) | **GO `odd_m20` `228` CCX + `k=0 CCZ_IF`; NO-GO passive entropy** | `260.3 MB` | `D-CHEM-0020` | **`m <= 20` algebraic phase transition** (`9m < 182`) hits exact rank floor `W = 137` ⇒ **`228` CCX/follower** (`-4` CCX vs `#83`) + `-8` CCX leaders (`3,870 -> 3,838` CCX = `268.25M` on `#83` f06). Legal `circuits.py:465` `CCZ_IF` (`0.5` mean T in `HMR` only; `+2.5` T at `k=0 n_anc=6`). Closed passive entropy (`29.976/30` b, `0/7` CV) and post-lock `15!`/`127!` (`0` CCX). |
| 7 | `astra_joint_codesign` | Seat 7 (Unified Step-0 Co-Design) | **NO-GO cold step-0; GO `< 2.55 GiB` coupled gradients** | `576.7 MB` | `D-CHEM-0016` | Cold step-0 discrete `L=12` degraded `e₂` by **`+15.53%`** (`1,524` vs `1,319 mHa`) vs continuous-then-project, proving **continuous warmup is mandatory**. Delivered verified `178/173`-CCX `L=12/L=6` circuits & exact `< 2.55 GiB` analytical gradients (`3.32e-10`). |

**Parallel GPU Pilot `#90` (`D-CHEM-0022`, COMPLETED, `0 MiB` GPU):** Replaced `protected` with `refined` tree on `10/127/43` (`-1.956 mHa` first-lock, `-75.3%` wave `240->320` rise), finishing at `16.262 / 20.2556 mHa` (`+0.256 mHa` miss); `9/127/48` reached `14.763 mHa` continuous.

---

## 2. Strategic Synthesis: What Actually Reaches `< 243M` and `< 200M`?

1. **Closed Forever (Do NOT Spend GPU Time Here):**
   - `B <= 16` (`87/16/5` cold GPU flatlined at **`126.21 mHa`** in `#91`, confirming `kappa_16(V_0) = 0.339` and `fable_chem` `D-CHEM-0021`), `28/63/24` under separated `4+7` (`LB = 286.16M > 267.48M`), sparse `u_b` / region-pure / shared dicts (`D-CHEM-0021`), `brot = 8` (`Q = 697`), compact `brot = 6` (`58–61 mHa`), `J = 6` (`#81`), `0`-CCX Gray LSB `k >= 2` (`D-CHEM-0019`), passive cross-batch entropy & `15!/127!` post-lock (`D-CHEM-0020`), cold step-0 discrete without warmup (`D-CHEM-0016`), frozen modular/sparse/CP projections (`D-CHEM-0014`, `#87`).
2. **Three Live High-Synergy Breakthrough Routes (from `recombine.py` on `22` LEGO Bricks):**
   - **Route A (`STACK-2A / 2C` — Uncharted Non-Thrashing Shape Cliffs, LIVE IN `#91` ON RTX 5050):**
     `#88` filtered out `RC > 512`, missing **`22/63/24..30`** (`A = 1,462 < 1,473`, **`H16 = 92 < 93`**, `Q = 390`, `T_nl = 5,245–5,831` → **`235.8M–246.5M` AT `#89`'s EXISTING `3,817` CCX**, **`191M–198M` at `2,600` CCX!!**), **`28/47/28` / `30/47/24`** (`H16 = 87..93`, `Q = 390`, `237–241M` @ `3,817` CCX), and **`14/95/31` / `15/95/29`** (`H16 = 88..94`, `B > 76` full eigenmatrix rank, `254M` @ `3,817` CCX)!
   - **Route B (`STACK-2B` — `V8-OMEGA` Unified Co-Training on `11/127/37` or Winner of `#91`, `13` Verified Synergies):**
     **Continuous warmup → `< 2.55 GiB` coupled analytical gradients (`D-CHEM-0016`) + Cross-Lane `P_LSB` (`D-CHEM-0019`, `2.58×–8.2×` error drop!) + Split-L (`L_MSB = 7..12`, `L_LSB = 6`) + Decoupled 1-body banks `h = 0..4` (`D-CHEM-0011/0019`) + `149`-CCX `L=7` (`D-CHEM-0015`) + `odd_m20` `5+5+5` (`D-CHEM-0020`) + `-0.08 λ_eff` (`D-CHEM-0010`)** → **`207.2M` PROJECTED** on `11/127/37`, **`< 195M` PROJECTED** on `B = 63/47 H16 <= 92`!
   - **Route C (Non-Separated / Beyond-Unary `ANGLE_k` + `J = 4` Assumption-Breaking — Council 2 Core Mandate):**
     On `11/127/37`, `< 200M` requires `<= 2,041` CCX/pass (`<= 136` CCX/loader average). Council 2 deploys **Controlled Information Asymmetry (`40% / 25% / 20% / 15%`)** + **Blind Dual Adversarial Reviewers (`Astra A Scientific` + `Astra B Systems`)** to stress-test `STACK-1A/2A/2B/2C` and invent non-separated / `Split-L P_LSB` / `J = 4` (`Q = 398`, `89` clean scratch!) circuits BEFORE committing the RTX 5050 to `V8-OMEGA`.
