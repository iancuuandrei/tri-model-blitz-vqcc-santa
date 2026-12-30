# VQCC Benchmark I — `invsqrt` (`1/sqrt(x)`, $x \in [1, 3{,}133{,}452]$)

[← Back to Root README](../README.md) · [Master Scoreboard](../00-master-archive/00_INDEX_AND_SCOREBOARD.md) · [`invsqrt` Bible](../00-master-archive/03_INVSQRT_BIBLE.md) · [Complete 370-Experiment Catalog](../EXPERIMENTS_CATALOG.md)

**Total indexed modules:** **120** (72 dated v3 architecture labs + 48 top-level workspaces).

## Score Progression: Current Champion vs. Superseded Milestones (`Q = 36`, Apache-2.0)

| Milestone | Date | Status | Score | Expected T | Verification | Direct Path |
|---|---|---|---:|---:|---|---|
| `#44` Wave 11 | `2026-12-26` | 🗄️ SUPERSEDED | `62,513.68` | `1,736.49` | 3/3 Official PASS | [`invsqrt_astra_wave11_62837_sub58k/`](invsqrt_astra_wave11_62837_sub58k/) |
| `#56` Grand-Fusion | `2026-12-27` | 🗄️ SUPERSEDED | `61,334.68` | `1,703.74` | 3/3 Official PASS (`601.6M` shots) | [`invsqrt_neon_grandfusion56_q36/`](invsqrt_neon_grandfusion56_q36/) |
| `#69` Modular MAIN+HO | `2026-12-27` | 🗄️ SUPERSEDED | `61,050.72` | `1,695.85` | Exhaustive `3.13M` `vqk` PASS | [`invsqrt_astra69_main_ho_cubic_q36/`](invsqrt_astra69_main_ho_cubic_q36/) |
| `key12` → `key13` | `2026-12-28` | 🗄️ SUPERSEDED | `60,741.76` → `59,869.15` | `1,663.03` | 3/3 Official PASS (`601.6M` shots) | [`invsqrt_astra_ultra_research_sub55k/`](invsqrt_astra_ultra_research_sub55k/) |
| `chair/fusion36` | `2026-12-29` | 🗄️ SUPERSEDED (3/3 Control) | `59,791.84` | `1,660.88` | 3/3 Local Unmodified Google PASS | [`invsqrt_v3_architecture_lab/architecture/chair/`](invsqrt_v3_architecture_lab/architecture/chair/) |
| `council58/skip` | `2026-12-29` | 🗄️ SUPERSEDED | `59,755.84` | `1,659.88` | Local Unmodified Google 64-shot PASS | [`invsqrt_v3_architecture_lab/architecture/council58/`](invsqrt_v3_architecture_lab/architecture/council58/) |
| `q36_back_end` (`r160`) | `2026-12-30` | ✅ STACKED | `59,747.53` | `1,659.65` | Exhaustive `3.13M` + 8-branch proof | [`invsqrt_v3_architecture_lab/architecture/q36_back_end/`](invsqrt_v3_architecture_lab/architecture/q36_back_end/) |
| `q36_front_mid` + `r160` | `2026-12-30` | ✅ STACKED | `59,729.53` | `1,659.15` | Exhaustive `3.13M` + 8-branch (`0` `affine_erase`) | [`invsqrt_v3_architecture_lab/architecture/q36_front_mid/`](invsqrt_v3_architecture_lab/architecture/q36_front_mid/) |
| **`q35_m7_div12` Stacked** | **`2026-12-30`** | **🏆 CURRENT CHAMPION** | **`59,693.53`** | **`1,658.15`** | **Exhaustive `3.13M` BitSim + all `8` branches (`0` `affine_erase`)** | [`invsqrt_v3_architecture_lab/architecture/q35_m7_div12/REPORT.md`](invsqrt_v3_architecture_lab/architecture/q35_m7_div12/REPORT.md) |
| `q36_hybrid_div1`, `norm_joint_x123`, `main_end_joint` | `2026-12-30` | 🔥 LATEST / ACTIVE | Target `< 58,000` | — | Active Dec 30 joint redesigns (`DIV1_hyb`, `NORM+FOLD+END`, `MAIN+END`) | See Part A below |

## Root Diagnostic & Lower-Bound Papers (`invsqrt_v3_architecture_lab/`)

- [`diagnostic-invsqrt.md`](invsqrt_v3_architecture_lab/diagnostic-invsqrt.md) (`2026-12-28`) — Stage-by-stage cost anatomy (`key13` vs public) + **4-product lower bound for `q26` wire borrow** (510 witness pairs in `compare_audit/q26_witness.json`, independently verified by `check_witness.py`).
- [`architecture/REPORT.md`](invsqrt_v3_architecture_lab/architecture/REPORT.md) (`2026-12-29`) — 10-pair reciprocal recurrence (`Q=35`) & parallel tracks.
- [`architecture/BELOW58.md`](invsqrt_v3_architecture_lab/architecture/BELOW58.md) (`2026-12-29`) — Sub-58,000 redesign charter (explicitly notes `architecture/astra_*` as superseded).
- [`costuri-invsqrt.html`](invsqrt_v3_architecture_lab/costuri-invsqrt.html) — Interactive cost breakdown chart.

---

## Part A — v3 Mathematical Architecture Lab (`invsqrt_v3_architecture_lab/architecture/`, 72 modules)

### 🏆 Current Champion, Stacked Components & 🔥 Latest Active Tracks (Dec 30) (8 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`main_end_joint/`](invsqrt_v3_architecture_lab/architecture/main_end_joint/) | `2026-12-30 13:29` | 🔥 LATEST / ACTIVE (Dec 30) | — | 5 | — |
| [`norm_joint_x123/`](invsqrt_v3_architecture_lab/architecture/norm_joint_x123/) | `2026-12-30 13:28` | 🔥 LATEST / ACTIVE (Dec 30) | — | 30 | — |
| [`norm_root_opt/`](invsqrt_v3_architecture_lab/architecture/norm_root_opt/) | `2026-12-30 12:16` | ✅ STACKED COMPONENT (in `59,693.53`) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/norm_root_opt/REPORT.md) | 28 | `norm_root_opt`: Deep `NORM + ROOT + CENTRE` Optimization & `Q = 35 / Q = 36` Front-Start Architecture |
| [`q35_m7_div12/`](invsqrt_v3_architecture_lab/architecture/q35_m7_div12/) | `2026-12-30 13:14` | 🏆 CURRENT CHAMPION (`59,693.53`) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q35_m7_div12/REPORT.md) | 14 | Q = 36, `m = 7` (20-Bit `U`) Stacked Zero-`affine_erase` Champion (`59,693.53`), `MAIN`/`END`/`DIV1`/`DIV2` Audit & Tigh |
| [`q36_back_end/`](invsqrt_v3_architecture_lab/architecture/q36_back_end/) | `2026-12-30 06:16` | ✅ STACKED COMPONENT (in `59,693.53`) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q36_back_end/REPORT.md) | 54 | Q36 (`m = 7`) Backend (`BM_HEAD + BM + BM_TAIL + END`) & `NORM + ROOT + CENTRE` Optimization, Tightness Proofs, and Drop |
| [`q36_front_mid/`](invsqrt_v3_architecture_lab/architecture/q36_front_mid/) | `2026-12-30 06:37` | ✅ STACKED COMPONENT (in `59,693.53`) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q36_front_mid/REPORT.md) | 44 | Q36 (`m = 7`) Continued-Root Frontend/Mid (`DIV1 + FOLD_K + DIV2 + FIVE + LIFT + RECOVER`) Optimization, Tightness Proof |
| [`q36_hybrid_div1/`](invsqrt_v3_architecture_lab/architecture/q36_hybrid_div1/) | `2026-12-30 13:29` | 🔥 LATEST / ACTIVE (Dec 30) | — | 36 | — |
| [`router_opt/`](invsqrt_v3_architecture_lab/architecture/router_opt/) | `2026-12-30 10:59` | ✅ STACKED COMPONENT (in `59,693.53`) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/router_opt/REPORT.md) | 11 | `END.router` Architectural Audit, Multi-Radix Lower Bounds, and Verified `100.00 T` (`free=2`) / `94–96 T` (`free=3,4`)  |
### 🗄️ Superseded Champions & Q=36 Baseline Controls (Dec 28–29) (3 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`bm12_opt/`](invsqrt_v3_architecture_lab/architecture/bm12_opt/) | `2026-12-30 10:21` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/bm12_opt/REPORT.md) | 13 | Direct-`R_0(v)` `Centered BM_12` Backend (`m = 7`, `Q = 35` & `Q = 36`) Sub-58k Architectural Audit |
| [`chair/`](invsqrt_v3_architecture_lab/architecture/chair/) | `2026-12-29 03:22` | 🗄️ SUPERSEDED CHAMPION (`59,791` / `59,755`) | — | 310 | — |
| [`council58/`](invsqrt_v3_architecture_lab/architecture/council58/) | `2026-12-30 00:03` | 🗄️ SUPERSEDED CHAMPION (`59,791` / `59,755`) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/council58/REPORT.md) | 237 | InvSqrt sub 58.000 · rezultate din 29 decembrie 2026 |
### ❌ Structural Obstruction Proofs & No-Go Certificates (9 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`o35_coarse_lin/`](invsqrt_v3_architecture_lab/architecture/o35_coarse_lin/) | `2026-12-30 11:17` | ❌ OBSTRUCTION PROOF / NO-GO | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_coarse_lin/REPORT.md) | 13 | Q = 35 (`m = 6` & `m = 5`) Coarse-U + `grid/late.py` + `r150` Taps + `DIV1_lin` Sub-58k Architectural Audit |
| [`o35_lin_sub58/`](invsqrt_v3_architecture_lab/architecture/o35_lin_sub58/) | `2026-12-30 07:36` | ❌ OBSTRUCTION PROOF / NO-GO | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_lin_sub58/REPORT.md) | 20 | Q = 35, `m = 6`, `DIV1_lin + DIV2_dm1` Sub-58k Architectural Audit |
| [`paircost/`](invsqrt_v3_architecture_lab/architecture/paircost/) | `2026-12-29 14:16` | ❌ OBSTRUCTION PROOF / NO-GO | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/paircost/REPORT.md) | 13 | InvSqrt · Costul corecției în două perechi |
| [`q35_q36_u19/`](invsqrt_v3_architecture_lab/architecture/q35_q36_u19/) | `2026-12-30 12:23` | ❌ OBSTRUCTION PROOF / NO-GO | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q35_q36_u19/REPORT.md) | 20 | `18-bit P_18 -> 19-bit U_19` (`U19_B`) & `19-bit P_19 -> 19-bit U_19` Architectural Audit on `Q = 36 / Q = 35, m = 7` (` |
| [`q36_lin_sub58/`](invsqrt_v3_architecture_lab/architecture/q36_lin_sub58/) | `2026-12-30 10:01` | ❌ OBSTRUCTION PROOF / NO-GO | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q36_lin_sub58/REPORT.md) | 40 | Q = 36, `m = 7`, 19-bit `DIV1_lin + DIV2` Sub-58k Architectural Audit |
| [`q36_m8/`](invsqrt_v3_architecture_lab/architecture/q36_m8/) | `2026-12-30 05:59` | ❌ OBSTRUCTION PROOF / NO-GO | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q36_m8/REPORT.md) | 16 | Q36 `m = 8` (and `m = 9`) Feasibility, Exact Gate-Level Ledger, and Obstruction Report (`architecture/q36_m8/`) |
| [`rethink_rate/`](invsqrt_v3_architecture_lab/architecture/rethink_rate/) | `2026-12-29 20:25` | ❌ OBSTRUCTION PROOF / NO-GO | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/rethink_rate/REPORT.md) | 20 | InvSqrt pe 36 de qubiți cu un singur bit de transport |
| [`rethink_readout/`](invsqrt_v3_architecture_lab/architecture/rethink_readout/) | `2026-12-29 19:53` | ❌ OBSTRUCTION PROOF / NO-GO | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/rethink_readout/REPORT.md) | 5 | InvSqrt Readout & Scale Rethink (`architecture/rethink_readout`) |
| [`rethink_width/`](invsqrt_v3_architecture_lab/architecture/rethink_width/) | `2026-12-29 19:50` | ❌ OBSTRUCTION PROOF / NO-GO | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/rethink_width/REPORT.md) | 6 | InvSqrt · Live-Data Representation Redesign for Q34/Q35 (`architecture/rethink_width`) |
### ✅ Q=35 Architectures, Zero-LUT Circuits & Paradigm Prototypes (16 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`measure35/`](invsqrt_v3_architecture_lab/architecture/measure35/) | `2026-12-29 12:58` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/measure35/REPORT.md) | 11 | InvSqrt · Costul celor zece perechi pe circuite reversibile |
| [`o35_curve/`](invsqrt_v3_architecture_lab/architecture/o35_curve/) | `2026-12-30 01:46` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_curve/REPORT.md) | 24 | `o35_curve`: Q35 `j6_1` Optimized Frontend (`761.75 T`), `o35_end` (`500.50 T`) Integration & Verified Zero-LUT Algebrai |
| [`o35_div1/`](invsqrt_v3_architecture_lab/architecture/o35_div1/) | `2026-12-30 00:38` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_div1/REPORT.md) | 15 | Q35 `m=6, F1=5` DIV1 Drop-In Replacement (`architecture/o35_div1`) |
| [`o35_div2/`](invsqrt_v3_architecture_lab/architecture/o35_div2/) | `2026-12-30 00:49` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_div2/REPORT.md) | 5 | `o35_div2`: Optimized `m=6, F2=1, Q=35` `DIV2 + D2_LOW + SCALE` Drop-In Block |
| [`o35_end/`](invsqrt_v3_architecture_lab/architecture/o35_end/) | `2026-12-30 00:54` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_end/REPORT.md) | 9 | `o35_end`: Verified `m=6, F1=5, F2=1, j=0` Q35 END Optimization |
| [`o35_front_v2/`](invsqrt_v3_architecture_lab/architecture/o35_front_v2/) | `2026-12-30 04:50` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_front_v2/REPORT.md) | 35 | Q35 Frontend v2 (`architecture/o35_front_v2/`): Track A / Track B / Track C Final Report |
| [`o35_fused/`](invsqrt_v3_architecture_lab/architecture/o35_fused/) | `2026-12-30 04:14` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_fused/REPORT.md) | 56 | Q35 Zero-LUT Fused `FIVE` (Square + Algebraic Cubic) Report |
| [`o35_l7_mid/`](invsqrt_v3_architecture_lab/architecture/o35_l7_mid/) | `2026-12-30 04:14` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_l7_mid/REPORT.md) | 6 | Q = 35 Zero-LUT `j6_1` `L = 7` (`B = 13`) InvSqrt Circuit — Complete Delivery & Verification Report |
| [`o35_lift/`](invsqrt_v3_architecture_lab/architecture/o35_lift/) | `2026-12-30 02:56` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_lift/REPORT.md) | 47 | Q = 35 Zero-LUT `LIFT + RECOVER` Optimization Report (`architecture/o35_lift/`) |
| [`o35_main/`](invsqrt_v3_architecture_lab/architecture/o35_main/) | `2026-12-30 02:12` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_main/REPORT.md) | 35 | `o35_main`: Q35 (`m = 6, F1 = 5, F2 = 1`) `MAIN` Backend Optimization, Full-Domain Verification & Tightness Audit |
| [`o35_wide/`](invsqrt_v3_architecture_lab/architecture/o35_wide/) | `2026-12-30 02:04` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_wide/REPORT.md) | 87 | `o35_wide`: Complete `m = 7` Inverse Square Root Circuit on `Q = 35` Qubits |
| [`o36_div1/`](invsqrt_v3_architecture_lab/architecture/o36_div1/) | `2026-12-30 00:58` | ✅ VERIFIED RESEARCH / PROTOTYPE | — | 7 | — |
| [`o36_div2/`](invsqrt_v3_architecture_lab/architecture/o36_div2/) | `2026-12-30 00:54` | ✅ VERIFIED RESEARCH / PROTOTYPE | — | 1 | — |
| [`orbit35/`](invsqrt_v3_architecture_lab/architecture/orbit35/) | `2026-12-30 00:58` | ✅ VERIFIED RESEARCH / PROTOTYPE | — | 30 | — |
| [`q35_sub58/`](invsqrt_v3_architecture_lab/architecture/q35_sub58/) | `2026-12-30 01:48` | ✅ VERIFIED RESEARCH / PROTOTYPE | — | 10 | — |
| [`q36_coarse17/`](invsqrt_v3_architecture_lab/architecture/q36_coarse17/) | `2026-12-30 10:50` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q36_coarse17/REPORT.md) | 59 | Q = 36 Coarse-17U & Linear-DIV1 (`DIV1_lin + DIV2 + Mod-3x FIVE`) Architecture Report |
### ✅ Reciprocal, Grid, Boolean & Direct Redesigns (12 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`boolean/`](invsqrt_v3_architecture_lab/architecture/boolean/) | `2026-12-29 17:54` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/boolean/REPORT.md) | 25 | InvSqrt · Sinteza booleană a împărțirii 9 + 10 |
| [`direct/`](invsqrt_v3_architecture_lab/architecture/direct/) | `2026-12-29 15:07` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/direct/REPORT.md) | 20 | InvSqrt · Corecția inclusă în prima împărțire |
| [`div2_bridge/`](invsqrt_v3_architecture_lab/architecture/div2_bridge/) | `2026-12-29 21:00` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/div2_bridge/REPORT.md) | 10 | InvSqrt pe 36 de qubiți. Integrarea celor 12 biți în DIV2 |
| [`grid/`](invsqrt_v3_architecture_lab/architecture/grid/) | `2026-12-29 18:55` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid/REPORT.md) | 24 | InvSqrt pe 36 de qubiți · Curbura în cifrele câtului |
| [`grid_center/`](invsqrt_v3_architecture_lab/architecture/grid_center/) | `2026-12-29 18:28` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid_center/REPORT.md) | 6 | InvSqrt · Quotient Encoding, Grid Partitions & Cell Centers (`grid_center`) |
| [`grid_digits/`](invsqrt_v3_architecture_lab/architecture/grid_digits/) | `2026-12-29 18:28` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid_digits/REPORT.md) | 8 | InvSqrt · Curvature-Absorbing Nonuniform / Redundant Quotient Codes (`grid_digits`) |
| [`grid_pade/`](invsqrt_v3_architecture_lab/architecture/grid_pade/) | `2026-12-29 18:37` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid_pade/REPORT.md) | 6 | InvSqrt · Rational and Padé Denominator Coordinates (`grid_pade`) |
| [`grid_pairs/`](invsqrt_v3_architecture_lab/architecture/grid_pairs/) | `2026-12-29 19:20` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid_pairs/REPORT.md) | 10 | InvSqrt pe 36 de qubiți · Sinteza comună a cifrelor consecutive |
| [`grid_terminal/`](invsqrt_v3_architecture_lab/architecture/grid_terminal/) | `2026-12-29 18:29` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid_terminal/REPORT.md) | 10 | InvSqrt · Terminal Curvature Fusion & Quotient Encoding (`grid_terminal`) |
| [`implicit/`](invsqrt_v3_architecture_lab/architecture/implicit/) | `2026-12-29 16:25` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/implicit/REPORT.md) | 21 | InvSqrt · Împărțirea fără pantă explicită |
| [`joint/`](invsqrt_v3_architecture_lab/architecture/joint/) | `2026-12-29 15:43` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/joint/REPORT.md) | 11 | InvSqrt · Costul corecției pe grupuri de biți |
| [`reciprocal/`](invsqrt_v3_architecture_lab/architecture/reciprocal/) | `2026-12-29 03:25` | ✅ VERIFIED RESEARCH / PROTOTYPE | [`README.md`](invsqrt_v3_architecture_lab/architecture/reciprocal/README.md) | 18 | InvSqrt pe 35 de qubiți · calculul direct al corecției reciproce |
### 🗄️ Exploratory & Superseded Sub-Tracks (Council 58 / Neon 58 / Early Astra) (24 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`astra_adjoint/`](invsqrt_v3_architecture_lab/architecture/astra_adjoint/) | `2026-12-29 01:47` | 🗄️ SUPERSEDED (replaced by `BELOW58`) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/astra_adjoint/REPORT.md) | 2 | Adjoint MAIN row · bounded negative result |
| [`astra_norm/`](invsqrt_v3_architecture_lab/architecture/astra_norm/) | `2026-12-29 01:47` | 🗄️ SUPERSEDED (replaced by `BELOW58`) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/astra_norm/REPORT.md) | 1 | Astra Max · joint normalization and scale |
| [`astra_q26/`](invsqrt_v3_architecture_lab/architecture/astra_q26/) | `2026-12-29 01:45` | 🗄️ SUPERSEDED (replaced by `BELOW58`) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/astra_q26/REPORT.md) | 2 | q26 restore lane |
| [`max_adjoint/`](invsqrt_v3_architecture_lab/architecture/max_adjoint/) | `2026-12-29 02:23` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/max_adjoint/REPORT.md) | 5 | Reverse MAIN · can a later row pay the carry signs? |
| [`max_norm/`](invsqrt_v3_architecture_lab/architecture/max_norm/) | `2026-12-29 02:24` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/max_norm/REPORT.md) | 4 | One product saved by transporting the recoded scale flag |
| [`max_sign/`](invsqrt_v3_architecture_lab/architecture/max_sign/) | `2026-12-29 02:26` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/max_sign/REPORT.md) | 5 | q26 at reverse MAIN t12 |
| [`neon58_div/`](invsqrt_v3_architecture_lab/architecture/neon58_div/) | `2026-12-29 21:58` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_div/REPORT.md) | 61 | DIV1, FOLD_K, and DIV2 Ancilla Mathematics & Verification (`neon58_div`) |
| [`neon58_end/`](invsqrt_v3_architecture_lab/architecture/neon58_end/) | `2026-12-29 22:04` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_end/REPORT.md) | 74 | InvSqrt · END + BM Inverse Boundary Study (`neon58_end`) |
| [`neon58_main/`](invsqrt_v3_architecture_lab/architecture/neon58_main/) | `2026-12-29 22:00` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_main/REPORT.md) | 67 | MAIN Carry-Line Borrowing on `fusion36` (`architecture/neon58_main`) |
| [`neon58_norm/`](invsqrt_v3_architecture_lab/architecture/neon58_norm/) | `2026-12-29 22:45` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_norm/REPORT.md) | 106 | `neon58_norm`: NORM and Transport to `FOLD_K` — Original Math, Attribution Audit, and Verified 36Q Implementation |
| [`neon58_primitive/`](invsqrt_v3_architecture_lab/architecture/neon58_primitive/) | `2026-12-29 21:47` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_primitive/REPORT.md) | 55 | Arithmetic Primitives Audit for VQCC Inverse Square Root (`fusion36`) |
| [`neon58_radix/`](invsqrt_v3_architecture_lab/architecture/neon58_radix/) | `2026-12-29 21:46` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_radix/REPORT.md) | 6 | Short Odd-Divisor Radix-4 Arithmetic for VQCC InvSqrt (`neon58_radix`) |
| [`neon58_short/`](invsqrt_v3_architecture_lab/architecture/neon58_short/) | `2026-12-29 22:07` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_short/REPORT.md) | 30 | Shorter-Divisor ($m = 6$ / $m = 5$) Smooth Algebraic InvSqrt Architectures for $Q = 35 / 34$ |
| [`neon58_skip/`](invsqrt_v3_architecture_lab/architecture/neon58_skip/) | `2026-12-29 21:51` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_skip/REPORT.md) | 58 | Skip-Carry Arithmetic on Q36 `fusion36` — Rigorous Challenge, Original Extensions & Verified Drop-In Implementation |
| [`neon58_width/`](invsqrt_v3_architecture_lab/architecture/neon58_width/) | `2026-12-29 21:52` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_width/REPORT.md) | 60 | InvSqrt · Q35 Data-Line Removal Architecture & Obstruction Proofs (`architecture/neon58_width`) |
| [`neon_approx/`](invsqrt_v3_architecture_lab/architecture/neon_approx/) | `2026-12-29 02:28` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon_approx/REPORT.md) | 7 | InvSqrt Clean-Sheet Numerical Architecture · `neon_approx` |
| [`neon_phase/`](invsqrt_v3_architecture_lab/architecture/neon_phase/) | `2026-12-29 02:10` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon_phase/REPORT.md) | 57 | Quantum Phase Physics Research Report: Fusing `key13` `END` Routing with Temporal Parity-Phase Co-Absorption |
| [`neon_width/`](invsqrt_v3_architecture_lab/architecture/neon_width/) | `2026-12-29 02:11` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon_width/REPORT.md) | 11 | Q35 Global Width & Memory Architecture for InvSqrt |
| [`new_coupled/`](invsqrt_v3_architecture_lab/architecture/new_coupled/) | `2026-12-29 02:46` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/new_coupled/REPORT.md) | 5 | Coupled reciprocal using a shrinking signed residue |
| [`new_interpolation/`](invsqrt_v3_architecture_lab/architecture/new_interpolation/) | `2026-12-29 02:53` | 🗄️ EXPLORATORY / SUPERSEDED | — | 5 | — |
| [`new_linear/`](invsqrt_v3_architecture_lab/architecture/new_linear/) | `2026-12-29 21:45` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/new_linear/REPORT.md) | 7 | Linear residual reduction, m = 7 |
| [`new_m6/`](invsqrt_v3_architecture_lab/architecture/new_m6/) | `2026-12-29 02:50` | 🗄️ EXPLORATORY / SUPERSEDED | — | 6 | — |
| [`new_phase/`](invsqrt_v3_architecture_lab/architecture/new_phase/) | `2026-12-29 02:47` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/new_phase/REPORT.md) | 6 | Shift selectors and a direct signed-remainder phase |
| [`next/`](invsqrt_v3_architecture_lab/architecture/next/) | `2026-12-29 13:20` | 🗄️ EXPLORATORY / SUPERSEDED | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/next/REPORT.md) | 13 | InvSqrt · Cum putem trece sub 58.000 |

---

## Part B — Historical Waves, Theorem Lab & Top-Level Workspaces (48 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`invsqrt_astra69_main_ho_cubic_q36/`](invsqrt_astra69_main_ho_cubic_q36/) | `2026-12-27 10:38` | 🗄️ SUPERSEDED MILESTONE | [`RESULTS.md`](invsqrt_astra69_main_ho_cubic_q36/RESULTS.md) | 0 | Astra #69 · Q36 inverse square root |
| [`invsqrt_astra70_m8_m9_zerodiv2_sub57k/`](invsqrt_astra70_m8_m9_zerodiv2_sub57k/) | `2026-12-27 10:44` | ❌ NEGATIVE PROOF / CLOSED DOOR | [`METHOD.md`](invsqrt_astra70_m8_m9_zerodiv2_sub57k/METHOD.md) | 99 | Astra invsqrt #70 — m=8 and m=9 |
| [`invsqrt_astra_64330_main95_end126/`](invsqrt_astra_64330_main95_end126/) | `2026-12-26 11:31` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_64330_main95_end126/README.md) | 131 | Q36 continued-root inverse square root |
| [`invsqrt_astra_64708_7trow_sub57k/`](invsqrt_astra_64708_7trow_sub57k/) | `2026-12-26 10:58` | 🗄️ HISTORICAL WAVE (Dec 25–28) | — | 56 | — |
| [`invsqrt_astra_64960_to_sub57k/`](invsqrt_astra_64960_to_sub57k/) | `2026-12-26 09:49` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_64960_to_sub57k/README.md) | 138 | A 36-qubit inverse square root circuit |
| [`invsqrt_astra_batshit_bijection/`](invsqrt_astra_batshit_bijection/) | `2026-12-26 08:15` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_batshit_bijection/README.md) | 49 | Inverse-square-root phase research for n_p = 10 |
| [`invsqrt_astra_blitz_competitor_sub54k/`](invsqrt_astra_blitz_competitor_sub54k/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_blitz_competitor_sub54k/README.md) | 175 | Q36 Δ/d inverse square root |
| [`invsqrt_astra_blitz_q33_pebble/`](invsqrt_astra_blitz_q33_pebble/) | `2026-12-26 05:17` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_blitz_q33_pebble/README.md) | 53 | Narrow inverse square root compiler |
| [`invsqrt_astra_blitz_q36_fusion/`](invsqrt_astra_blitz_q36_fusion/) | `2026-12-26 05:31` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_blitz_q36_fusion/README.md) | 53 | VQCC inverse square root, n_p = 10 |
| [`invsqrt_astra_blitz_radical_sub45k/`](invsqrt_astra_blitz_radical_sub45k/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_blitz_radical_sub45k/README.md) | 16 | Inverse square root experiment · n_p = 10 |
| [`invsqrt_astra_d36c18_sub54k/`](invsqrt_astra_d36c18_sub54k/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_d36c18_sub54k/README.md) | 306 | D36-C18 local experiment |
| [`invsqrt_astra_m6_q35_m5_q34/`](invsqrt_astra_m6_q35_m5_q34/) | `2026-12-26 08:51` | ❌ NEGATIVE PROOF / CLOSED DOOR | [`README.md`](invsqrt_astra_m6_q35_m5_q34/README.md) | 58 | Short-divisor inverse square root at 35 and 34 qubits |
| [`invsqrt_astra_m8_m9_zerocube/`](invsqrt_astra_m8_m9_zerocube/) | `2026-12-26 10:19` | ❌ NEGATIVE PROOF / CLOSED DOOR | [`README.md`](invsqrt_astra_m8_m9_zerocube/README.md) | 171 | What happens when the inverse-square-root divisor grows |
| [`invsqrt_astra_modelmd_4lane_sub58k/`](invsqrt_astra_modelmd_4lane_sub58k/) | `2026-12-26 12:26` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`METHOD.md`](invsqrt_astra_modelmd_4lane_sub58k/METHOD.md) | 160 | Local certification |
| [`invsqrt_astra_q35_clean/`](invsqrt_astra_q35_clean/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_q35_clean/README.md) | 365 | InvSqrt at n_p = 10 |
| [`invsqrt_astra_q35_deltadiv/`](invsqrt_astra_q35_deltadiv/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`RESULTS.md`](invsqrt_astra_q35_deltadiv/RESULTS.md) | 27 | Official inverse-square-root results |
| [`invsqrt_astra_q36_68k_to_sub57k/`](invsqrt_astra_q36_68k_to_sub57k/) | `2026-12-26 08:17` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_q36_68k_to_sub57k/README.md) | 62 | VQCC inverse square root at 36 qubits |
| [`invsqrt_astra_q36_cleanroom_sub58k/`](invsqrt_astra_q36_cleanroom_sub58k/) | `2026-12-25 23:52` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_q36_cleanroom_sub58k/README.md) | 39 | VQCC inverse square root, n_p = 10 |
| [`invsqrt_astra_reflection_inplace_sub48k/`](invsqrt_astra_reflection_inplace_sub48k/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_reflection_inplace_sub48k/README.md) | 134 | VQCC inverse square root, n_p = 10 |
| [`invsqrt_astra_ultra_research_sub55k/`](invsqrt_astra_ultra_research_sub55k/) | `2026-12-28 19:59` | 🗄️ SUPERSEDED CHAMPION (`key12`/`key13` `59,869`) | [`RESEARCH_DOSSIER_INVSQRT_SUB55K.md`](invsqrt_astra_ultra_research_sub55k/RESEARCH_DOSSIER_INVSQRT_SUB55K.md) | 3811 | VQCC invsqrt \| Reversible arithmetic below 61,050 |
| [`invsqrt_astra_v30killer57/`](invsqrt_astra_v30killer57/) | `2026-12-27 03:39` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`REPORT.md`](invsqrt_astra_v30killer57/REPORT.md) | 262 | Inverse square root at n_p = 10, Astra 57 |
| [`invsqrt_astra_v30killer_q36/`](invsqrt_astra_v30killer_q36/) | `2026-12-26 09:28` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`METHOD.md`](invsqrt_astra_v30killer_q36/METHOD.md) | 68 | Q36 inverse square root, n_p = 10 |
| [`invsqrt_astra_v3_dd_q36_sub55k/`](invsqrt_astra_v3_dd_q36_sub55k/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`BUDGET.md`](invsqrt_astra_v3_dd_q36_sub55k/BUDGET.md) | 734 | Q36 cost check |
| [`invsqrt_astra_wave10_63258_sub58k/`](invsqrt_astra_wave10_63258_sub58k/) | `2026-12-26 13:30` | 🗄️ SUPERSEDED MILESTONE | [`METHOD.md`](invsqrt_astra_wave10_63258_sub58k/METHOD.md) | 273 | Local certification |
| [`invsqrt_astra_wave10_m6_dd_q35/`](invsqrt_astra_wave10_m6_dd_q35/) | `2026-12-26 20:44` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_astra_wave10_m6_dd_q35/README.md) | 67 | Direct-division compiler for the inverse square root benchmark |
| [`invsqrt_astra_wave11_62837_sub58k/`](invsqrt_astra_wave11_62837_sub58k/) | `2026-12-26 20:44` | 🗄️ SUPERSEDED MILESTONE | [`METHOD.md`](invsqrt_astra_wave11_62837_sub58k/METHOD.md) | 328 | Local official results |
| [`invsqrt_fable52_reinvent_zerodiv/`](invsqrt_fable52_reinvent_zerodiv/) | `2026-12-28 19:59` | ❌ NEGATIVE PROOF / CLOSED DOOR | [`REINVENTION_DOSSIER.md`](invsqrt_fable52_reinvent_zerodiv/REINVENTION_DOSSIER.md) | 14 | Zero-division reinvention of `invsqrt` (n_p = 10): audit and verdict |
| [`invsqrt_fable65_norm_fold_end_q36/`](invsqrt_fable65_norm_fold_end_q36/) | `2026-12-27 13:06` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`REPORT.md`](invsqrt_fable65_norm_fold_end_q36/REPORT.md) | 159 | [Fable invsqrt #65] NORM + FOLD_K + END on certified #56 |
| [`invsqrt_neon64_dd7_f23_q36/`](invsqrt_neon64_dd7_f23_q36/) | `2026-12-27 09:53` | 🗄️ HISTORICAL WAVE (Dec 25–28) | — | 71 | — |
| [`invsqrt_neon_alien_q32/`](invsqrt_neon_alien_q32/) | `2026-12-25 20:00` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`ALIEN_INVSQRT_THEORY.md`](invsqrt_neon_alien_q32/ALIEN_INVSQRT_THEORY.md) | 11 | Mathematical & Alien-Compilation Feasibility Analysis — VQCC `invsqrt` #4 (`n_p = 10`) |
| [`invsqrt_neon_grandfusion56_q36/`](invsqrt_neon_grandfusion56_q36/) | `2026-12-27 06:48` | 🗄️ SUPERSEDED MILESTONE | [`METHOD.md`](invsqrt_neon_grandfusion56_q36/METHOD.md) | 0 | `[Neon invsqrt Grand-Fusion #56]` — 3/3 Official-Salt Certified `Q = 36` `invsqrt` Record (`61,334.68` Mean Official / ` |
| [`invsqrt_neon_m7_u19/`](invsqrt_neon_m7_u19/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | — | 121 | — |
| [`invsqrt_neon_q35_deltadiv/`](invsqrt_neon_q35_deltadiv/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | — | 57 | — |
| [`invsqrt_neon_q36_end_main_sub59k/`](invsqrt_neon_q36_end_main_sub59k/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`METHOD.md`](invsqrt_neon_q36_end_main_sub59k/METHOD.md) | 236 | Lane 1 (`END + MAIN` Deep Surgery) — Continued-Root `invsqrt` (`Q = 36`, `61,442.69` Analytical / `61,442.59` Exhaustive |
| [`invsqrt_neon_q36_front_ho_sub59k/`](invsqrt_neon_q36_front_ho_sub59k/) | `2026-12-27 02:08` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`METHOD.md`](invsqrt_neon_q36_front_ho_sub59k/METHOD.md) | 297 | Lane 2 (`NORM + ROOT + CENTRE + DIV1 + FOLD_K + DIV2 + HO`) — `Q = 36` Front-Half & Higher-Order Deep Surgery (`61,559.6 |
| [`invsqrt_neon_v155_q35_tools/`](invsqrt_neon_v155_q35_tools/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | — | 318 | — |
| [`invsqrt_neon_xhigh_paradigm_sub50k/`](invsqrt_neon_xhigh_paradigm_sub50k/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`DOSSIER_INVSQRT_SUB50K.md`](invsqrt_neon_xhigh_paradigm_sub50k/DOSSIER_INVSQRT_SUB50K.md) | 10 | Pure-Math & Quantum-Circuit Paradigm Breakthrough Investigation: VQCC `invsqrt` (`n_p = 10`) |
| [`invsqrt_neon_xhigh_sub52k_breaker/`](invsqrt_neon_xhigh_sub52k_breaker/) | `2026-12-27 02:08` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`DOSSIER_SUB52K.md`](invsqrt_neon_xhigh_sub52k_breaker/DOSSIER_SUB52K.md) | 142 | Google Quantum VQCC Task 1 (`invsqrt`, $n_p = 10$) — Sub-52k Architectural Investigation & Certified `61,604.69` `Q = 36 |
| [`invsqrt_opus55_newgen_q35/`](invsqrt_opus55_newgen_q35/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_opus55_newgen_q35/README.md) | 32 | invsqrt (n_p = 10): from-scratch m = 6 delta/d generator, Q = 35 lane (Opus 5.5) |
| [`invsqrt_opus55_q35_pebble_lp/`](invsqrt_opus55_q35_pebble_lp/) | `2026-12-25 21:32` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_opus55_q35_pebble_lp/README.md) | 1064 | invsqrt (n_p = 10): Q-width pebbling + rotation-LP strike on the clean-source V155 base (Opus 5.5) |
| [`invsqrt_v3_architecture_lab/`](invsqrt_v3_architecture_lab/) | `2026-12-30 13:20` | 🏆 ACTIVE LAB (72 modules → `59,693.53`) | [`diagnostic-invsqrt.md`](invsqrt_v3_architecture_lab/diagnostic-invsqrt.md) | 2199 | InvSqrt · De unde vin cele 1.346 de puncte |
| [`invsqrt_wave6_opus55_m7_q36/`](invsqrt_wave6_opus55_m7_q36/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_wave6_opus55_m7_q36/README.md) | 58 | invsqrt wave 6: clean-room m = 7 δ/d generator at Q = 36 (outcome report) |
| [`invsqrt_wave6_opus55_q34_q35/`](invsqrt_wave6_opus55_q34_q35/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_wave6_opus55_q34_q35/README.md) | 56 | invsqrt (n_p = 10), wave 6: can Q = 34 or 35 be had cheaply? (Opus 5.5) |
| [`invsqrt_wave6_opus55_q36_fusion/`](invsqrt_wave6_opus55_q36_fusion/) | `2026-12-28 19:59` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_wave6_opus55_q36_fusion/README.md) | 251 | invsqrt (n_p = 10), Q = 36: compressing the clean astra source (wave 6, Opus 5.5) |
| [`invsqrt_wave7_opus55_m6_q35_and_q38/`](invsqrt_wave7_opus55_m6_q35_and_q38/) | `2026-12-26 10:07` | 🗄️ HISTORICAL WAVE (Dec 25–28) | [`README.md`](invsqrt_wave7_opus55_m6_q35_and_q38/README.md) | 21 | invsqrt (n_p = 10), wave 7: Q = 38 scale-bit fold on the certified Q39, and an exact m = 6 / Q = 35 ledger (Opus 5.5) |
| [`moonshot_invsqrt/`](moonshot_invsqrt/) | `2026-12-25 18:12` | 🗄️ HISTORICAL WAVE (Dec 25–28) | — | 10 | — |
| [`research_fable52_invsqrt_math/`](research_fable52_invsqrt_math/) | `2026-12-26 18:34` | ✅ MATHEMATICAL PROOF / LAB | [`DOSSIER_FABLE52_INVSQRT.md`](research_fable52_invsqrt_math/DOSSIER_FABLE52_INVSQRT.md) | 7 | VQCC Benchmark I (`invsqrt`, n_p = 10) — what the triple division is, and two exact identities that remove qubits |
| [`theorem_lab_invsqrt/`](theorem_lab_invsqrt/) | `2026-12-25 16:13` | ✅ MATHEMATICAL PROOF / LAB | [`THEOREM_LAB_A_REPORT.md`](theorem_lab_invsqrt/THEOREM_LAB_A_REPORT.md) | 1 | THEOREM LAB A — `invsqrt` Sub-35,000 Pure-Theorem Report, Sharp Lower Bounds & Self-Contained `kickmix` Generator (Optio |
