# VQCC Benchmark I — `invsqrt` (`1/sqrt(x)`, $x \in [1, 3{,}133{,}452]$)

[← Back to Root README](../README.md) · [Master Scoreboard](../00-master-archive/00_INDEX_AND_SCOREBOARD.md) · [`invsqrt` Bible](../00-master-archive/03_INVSQRT_BIBLE.md) · [Complete 369-Experiment Catalog](../EXPERIMENTS_CATALOG.md)

**Total indexed modules in this track:** **119** (71 v3 mathematical architecture labs + 48 top-level workspaces).

## Score Progression (100% Clean-Room Apache-2.0, `Q = 36`)

| Milestone | Score | Expected T (`arith + direct + phase`) | Verification Status | Direct Path |
|---|---:|---:|---|---|
| `#44` Wave 11 | `62,513.68` | `1,736.49` | 3/3 Official PASS | [`invsqrt_astra_wave11_62837_sub58k/`](invsqrt_astra_wave11_62837_sub58k/) |
| `#56` Grand-Fusion | `61,334.68` | `1,703.74` | 3/3 Official PASS (`601.6M` shots) | [`invsqrt_neon_grandfusion56_q36/`](invsqrt_neon_grandfusion56_q36/) |
| `#69` Modular MAIN+HO | `61,050.72` | `1,695.85` | Exhaustive `3.13M` `vqk` PASS | [`invsqrt_astra69_main_ho_cubic_q36/`](invsqrt_astra69_main_ho_cubic_q36/) |
| `key12` | `60,741.76` | `1,687.27` | 3/3 Official PASS | [`invsqrt_astra_ultra_research_sub55k/`](invsqrt_astra_ultra_research_sub55k/) |
| `key13` | `59,869.15` | `1,663.03` | 3/3 Official PASS (`601.6M` shots) | [`invsqrt_astra_ultra_research_sub55k/`](invsqrt_astra_ultra_research_sub55k/) |
| `chair/fusion36` | **`59,791.84`** | `1,660.88` | 3/3 Local Unmodified Google PASS (`601.6M` shots) | [`invsqrt_v3_architecture_lab/architecture/chair/`](invsqrt_v3_architecture_lab/architecture/chair/) |
| `council58/skip` | **`59,755.84`** | `1,659.88` | Local Unmodified Google 64-shot PASS (`200.5M` shots) | [`invsqrt_v3_architecture_lab/architecture/council58/`](invsqrt_v3_architecture_lab/architecture/council58/) |
| `q36_back_end` (`r160`) | `59,747.53` | `1,659.65` | Exhaustive `3.13M` BitSim + 8-branch proof | [`invsqrt_v3_architecture_lab/architecture/q36_back_end/`](invsqrt_v3_architecture_lab/architecture/q36_back_end/) |
| `q36_front_mid` + `r160` | `59,729.53` | `1,659.15` | Exhaustive `3.13M` BitSim + 8-branch proof (`0` `affine_erase`) | [`invsqrt_v3_architecture_lab/architecture/q36_front_mid/`](invsqrt_v3_architecture_lab/architecture/q36_front_mid/) |
| **`q35_m7_div12` Stacked Champion** | **`59,693.53`** | **`1,658.15`** | **Exhaustive `3.13M` BitSim + all `8` branches (`0` `affine_erase`)** | [`invsqrt_v3_architecture_lab/architecture/q35_m7_div12/REPORT.md`](invsqrt_v3_architecture_lab/architecture/q35_m7_div12/REPORT.md) |

## Key Root Diagnostic & Lower-Bound Papers (`invsqrt_v3_architecture_lab/`)

- [`diagnostic-invsqrt.md`](invsqrt_v3_architecture_lab/diagnostic-invsqrt.md) — Exact stage-by-stage cost anatomy (`key13` vs public benchmark) and the **4-product lower bound for `q26` wire borrow** (proved via 510 witness pairs in `compare_audit/q26_witness.json`, independently verified by `check_witness.py`).
- [`architecture/REPORT.md`](invsqrt_v3_architecture_lab/architecture/REPORT.md) — Synthesis of the 10-pair reciprocal recurrence (`Q=35`) and parallel redesign tracks.
- [`architecture/BELOW58.md`](invsqrt_v3_architecture_lab/architecture/BELOW58.md) — Formal sub-58,000 architectural specification and verification contract.
- [`costuri-invsqrt.html`](invsqrt_v3_architecture_lab/costuri-invsqrt.html) — Interactive cost breakdown visualization.

---

## Part A — v3 Mathematical Architecture Lab (`invsqrt_v3_architecture_lab/architecture/`, 71 modules)

### Certified Champions & Q=36 m=7 Optimization (`59,791 -> 59,693.53`) (9 modules)

| Experiment / Module | Primary Doc | Code Files | Summary / Focus |
|---|---|---:|---|
| [`bm12_opt/`](invsqrt_v3_architecture_lab/architecture/bm12_opt/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/bm12_opt/REPORT.md) | 13 | Direct-`R_0(v)` `Centered BM_12` Backend (`m = 7`, `Q = 35` & `Q = 36`) Sub-58k Architectural Audit |
| [`chair/`](invsqrt_v3_architecture_lab/architecture/chair/) | — | 304 | — |
| [`council58/`](invsqrt_v3_architecture_lab/architecture/council58/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/council58/REPORT.md) | 236 | InvSqrt sub 58.000 · rezultate din 29 decembrie 2026 |
| [`norm_joint_x123/`](invsqrt_v3_architecture_lab/architecture/norm_joint_x123/) | — | 26 | — |
| [`norm_root_opt/`](invsqrt_v3_architecture_lab/architecture/norm_root_opt/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/norm_root_opt/REPORT.md) | 28 | `norm_root_opt`: Deep `NORM + ROOT + CENTRE` Optimization & `Q = 35 / Q = 36` Front-Start Architecture |
| [`q35_m7_div12/`](invsqrt_v3_architecture_lab/architecture/q35_m7_div12/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q35_m7_div12/REPORT.md) | 14 | Q = 36, `m = 7` (20-Bit `U`) Stacked Zero-`affine_erase` Champion (`59,693.53`), `MAIN`/`END`/`DIV1`/`DIV2` Audit & Tightness Proo |
| [`q36_back_end/`](invsqrt_v3_architecture_lab/architecture/q36_back_end/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q36_back_end/REPORT.md) | 54 | Q36 (`m = 7`) Backend (`BM_HEAD + BM + BM_TAIL + END`) & `NORM + ROOT + CENTRE` Optimization, Tightness Proofs, and Drop-In Integr |
| [`q36_front_mid/`](invsqrt_v3_architecture_lab/architecture/q36_front_mid/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q36_front_mid/REPORT.md) | 44 | Q36 (`m = 7`) Continued-Root Frontend/Mid (`DIV1 + FOLD_K + DIV2 + FIVE + LIFT + RECOVER`) Optimization, Tightness Proofs, and Sta |
| [`router_opt/`](invsqrt_v3_architecture_lab/architecture/router_opt/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/router_opt/REPORT.md) | 11 | `END.router` Architectural Audit, Multi-Radix Lower Bounds, and Verified `100.00 T` (`free=2`) / `94–96 T` (`free=3,4`) Routers |
### Q=36 Structural Bounds, Linear DIV1 & Paradigm Tests (10 modules)

| Experiment / Module | Primary Doc | Code Files | Summary / Focus |
|---|---|---:|---|
| [`o36_div1/`](invsqrt_v3_architecture_lab/architecture/o36_div1/) | — | 7 | — |
| [`o36_div2/`](invsqrt_v3_architecture_lab/architecture/o36_div2/) | — | 1 | — |
| [`q35_q36_u19/`](invsqrt_v3_architecture_lab/architecture/q35_q36_u19/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q35_q36_u19/REPORT.md) | 20 | `18-bit P_18 -> 19-bit U_19` (`U19_B`) & `19-bit P_19 -> 19-bit U_19` Architectural Audit on `Q = 36 / Q = 35, m = 7` (`architectu |
| [`q36_coarse17/`](invsqrt_v3_architecture_lab/architecture/q36_coarse17/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q36_coarse17/REPORT.md) | 59 | Q = 36 Coarse-17U & Linear-DIV1 (`DIV1_lin + DIV2 + Mod-3x FIVE`) Architecture Report |
| [`q36_hybrid_div1/`](invsqrt_v3_architecture_lab/architecture/q36_hybrid_div1/) | — | 30 | — |
| [`q36_lin_sub58/`](invsqrt_v3_architecture_lab/architecture/q36_lin_sub58/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q36_lin_sub58/REPORT.md) | 40 | Q = 36, `m = 7`, 19-bit `DIV1_lin + DIV2` Sub-58k Architectural Audit |
| [`q36_m8/`](invsqrt_v3_architecture_lab/architecture/q36_m8/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/q36_m8/REPORT.md) | 16 | Q36 `m = 8` (and `m = 9`) Feasibility, Exact Gate-Level Ledger, and Obstruction Report (`architecture/q36_m8/`) |
| [`rethink_rate/`](invsqrt_v3_architecture_lab/architecture/rethink_rate/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/rethink_rate/REPORT.md) | 20 | InvSqrt pe 36 de qubiți cu un singur bit de transport |
| [`rethink_readout/`](invsqrt_v3_architecture_lab/architecture/rethink_readout/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/rethink_readout/REPORT.md) | 5 | InvSqrt Readout & Scale Rethink (`architecture/rethink_readout`) |
| [`rethink_width/`](invsqrt_v3_architecture_lab/architecture/rethink_width/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/rethink_width/REPORT.md) | 6 | InvSqrt · Live-Data Representation Redesign for Q34/Q35 (`architecture/rethink_width`) |
### Q=35 Architectures, Zero-LUT Circuits & Obstruction Proofs (15 modules)

| Experiment / Module | Primary Doc | Code Files | Summary / Focus |
|---|---|---:|---|
| [`measure35/`](invsqrt_v3_architecture_lab/architecture/measure35/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/measure35/REPORT.md) | 11 | InvSqrt · Costul celor zece perechi pe circuite reversibile |
| [`o35_coarse_lin/`](invsqrt_v3_architecture_lab/architecture/o35_coarse_lin/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_coarse_lin/REPORT.md) | 13 | Q = 35 (`m = 6` & `m = 5`) Coarse-U + `grid/late.py` + `r150` Taps + `DIV1_lin` Sub-58k Architectural Audit |
| [`o35_curve/`](invsqrt_v3_architecture_lab/architecture/o35_curve/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_curve/REPORT.md) | 24 | `o35_curve`: Q35 `j6_1` Optimized Frontend (`761.75 T`), `o35_end` (`500.50 T`) Integration & Verified Zero-LUT Algebraic Curves |
| [`o35_div1/`](invsqrt_v3_architecture_lab/architecture/o35_div1/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_div1/REPORT.md) | 15 | Q35 `m=6, F1=5` DIV1 Drop-In Replacement (`architecture/o35_div1`) |
| [`o35_div2/`](invsqrt_v3_architecture_lab/architecture/o35_div2/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_div2/REPORT.md) | 5 | `o35_div2`: Optimized `m=6, F2=1, Q=35` `DIV2 + D2_LOW + SCALE` Drop-In Block |
| [`o35_end/`](invsqrt_v3_architecture_lab/architecture/o35_end/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_end/REPORT.md) | 9 | `o35_end`: Verified `m=6, F1=5, F2=1, j=0` Q35 END Optimization |
| [`o35_front_v2/`](invsqrt_v3_architecture_lab/architecture/o35_front_v2/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_front_v2/REPORT.md) | 35 | Q35 Frontend v2 (`architecture/o35_front_v2/`): Track A / Track B / Track C Final Report |
| [`o35_fused/`](invsqrt_v3_architecture_lab/architecture/o35_fused/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_fused/REPORT.md) | 56 | Q35 Zero-LUT Fused `FIVE` (Square + Algebraic Cubic) Report |
| [`o35_l7_mid/`](invsqrt_v3_architecture_lab/architecture/o35_l7_mid/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_l7_mid/REPORT.md) | 6 | Q = 35 Zero-LUT `j6_1` `L = 7` (`B = 13`) InvSqrt Circuit — Complete Delivery & Verification Report |
| [`o35_lift/`](invsqrt_v3_architecture_lab/architecture/o35_lift/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_lift/REPORT.md) | 47 | Q = 35 Zero-LUT `LIFT + RECOVER` Optimization Report (`architecture/o35_lift/`) |
| [`o35_lin_sub58/`](invsqrt_v3_architecture_lab/architecture/o35_lin_sub58/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_lin_sub58/REPORT.md) | 20 | Q = 35, `m = 6`, `DIV1_lin + DIV2_dm1` Sub-58k Architectural Audit |
| [`o35_main/`](invsqrt_v3_architecture_lab/architecture/o35_main/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_main/REPORT.md) | 35 | `o35_main`: Q35 (`m = 6, F1 = 5, F2 = 1`) `MAIN` Backend Optimization, Full-Domain Verification & Tightness Audit |
| [`o35_wide/`](invsqrt_v3_architecture_lab/architecture/o35_wide/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/o35_wide/REPORT.md) | 87 | `o35_wide`: Complete `m = 7` Inverse Square Root Circuit on `Q = 35` Qubits |
| [`orbit35/`](invsqrt_v3_architecture_lab/architecture/orbit35/) | — | 29 | — |
| [`q35_sub58/`](invsqrt_v3_architecture_lab/architecture/q35_sub58/) | — | 9 | — |
### Reciprocal, Grid & Boolean/Direct Redesigns (13 modules)

| Experiment / Module | Primary Doc | Code Files | Summary / Focus |
|---|---|---:|---|
| [`boolean/`](invsqrt_v3_architecture_lab/architecture/boolean/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/boolean/REPORT.md) | 25 | InvSqrt · Sinteza booleană a împărțirii 9 + 10 |
| [`direct/`](invsqrt_v3_architecture_lab/architecture/direct/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/direct/REPORT.md) | 20 | InvSqrt · Corecția inclusă în prima împărțire |
| [`div2_bridge/`](invsqrt_v3_architecture_lab/architecture/div2_bridge/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/div2_bridge/REPORT.md) | 9 | InvSqrt pe 36 de qubiți. Integrarea celor 12 biți în DIV2 |
| [`grid/`](invsqrt_v3_architecture_lab/architecture/grid/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid/REPORT.md) | 24 | InvSqrt pe 36 de qubiți · Curbura în cifrele câtului |
| [`grid_center/`](invsqrt_v3_architecture_lab/architecture/grid_center/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid_center/REPORT.md) | 6 | InvSqrt · Quotient Encoding, Grid Partitions & Cell Centers (`grid_center`) |
| [`grid_digits/`](invsqrt_v3_architecture_lab/architecture/grid_digits/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid_digits/REPORT.md) | 8 | InvSqrt · Curvature-Absorbing Nonuniform / Redundant Quotient Codes (`grid_digits`) |
| [`grid_pade/`](invsqrt_v3_architecture_lab/architecture/grid_pade/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid_pade/REPORT.md) | 6 | InvSqrt · Rational and Padé Denominator Coordinates (`grid_pade`) |
| [`grid_pairs/`](invsqrt_v3_architecture_lab/architecture/grid_pairs/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid_pairs/REPORT.md) | 10 | InvSqrt pe 36 de qubiți · Sinteza comună a cifrelor consecutive |
| [`grid_terminal/`](invsqrt_v3_architecture_lab/architecture/grid_terminal/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/grid_terminal/REPORT.md) | 10 | InvSqrt · Terminal Curvature Fusion & Quotient Encoding (`grid_terminal`) |
| [`implicit/`](invsqrt_v3_architecture_lab/architecture/implicit/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/implicit/REPORT.md) | 21 | InvSqrt · Împărțirea fără pantă explicită |
| [`joint/`](invsqrt_v3_architecture_lab/architecture/joint/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/joint/REPORT.md) | 11 | InvSqrt · Costul corecției pe grupuri de biți |
| [`paircost/`](invsqrt_v3_architecture_lab/architecture/paircost/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/paircost/REPORT.md) | 13 | InvSqrt · Costul corecției în două perechi |
| [`reciprocal/`](invsqrt_v3_architecture_lab/architecture/reciprocal/) | [`README.md`](invsqrt_v3_architecture_lab/architecture/reciprocal/README.md) | 18 | InvSqrt pe 35 de qubiți · calculul direct al corecției reciproce |
### Council 58 / Neon 58 / Exploratory Research Tracks (24 modules)

| Experiment / Module | Primary Doc | Code Files | Summary / Focus |
|---|---|---:|---|
| [`astra_adjoint/`](invsqrt_v3_architecture_lab/architecture/astra_adjoint/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/astra_adjoint/REPORT.md) | 2 | Adjoint MAIN row · bounded negative result |
| [`astra_norm/`](invsqrt_v3_architecture_lab/architecture/astra_norm/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/astra_norm/REPORT.md) | 1 | Astra Max · joint normalization and scale |
| [`astra_q26/`](invsqrt_v3_architecture_lab/architecture/astra_q26/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/astra_q26/REPORT.md) | 2 | q26 restore lane |
| [`max_adjoint/`](invsqrt_v3_architecture_lab/architecture/max_adjoint/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/max_adjoint/REPORT.md) | 5 | Reverse MAIN · can a later row pay the carry signs? |
| [`max_norm/`](invsqrt_v3_architecture_lab/architecture/max_norm/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/max_norm/REPORT.md) | 4 | One product saved by transporting the recoded scale flag |
| [`max_sign/`](invsqrt_v3_architecture_lab/architecture/max_sign/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/max_sign/REPORT.md) | 5 | q26 at reverse MAIN t12 |
| [`neon58_div/`](invsqrt_v3_architecture_lab/architecture/neon58_div/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_div/REPORT.md) | 60 | DIV1, FOLD_K, and DIV2 Ancilla Mathematics & Verification (`neon58_div`) |
| [`neon58_end/`](invsqrt_v3_architecture_lab/architecture/neon58_end/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_end/REPORT.md) | 73 | InvSqrt · END + BM Inverse Boundary Study (`neon58_end`) |
| [`neon58_main/`](invsqrt_v3_architecture_lab/architecture/neon58_main/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_main/REPORT.md) | 66 | MAIN Carry-Line Borrowing on `fusion36` (`architecture/neon58_main`) |
| [`neon58_norm/`](invsqrt_v3_architecture_lab/architecture/neon58_norm/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_norm/REPORT.md) | 105 | `neon58_norm`: NORM and Transport to `FOLD_K` — Original Math, Attribution Audit, and Verified 36Q Implementation |
| [`neon58_primitive/`](invsqrt_v3_architecture_lab/architecture/neon58_primitive/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_primitive/REPORT.md) | 54 | Arithmetic Primitives Audit for VQCC Inverse Square Root (`fusion36`) |
| [`neon58_radix/`](invsqrt_v3_architecture_lab/architecture/neon58_radix/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_radix/REPORT.md) | 6 | Short Odd-Divisor Radix-4 Arithmetic for VQCC InvSqrt (`neon58_radix`) |
| [`neon58_short/`](invsqrt_v3_architecture_lab/architecture/neon58_short/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_short/REPORT.md) | 30 | Shorter-Divisor ($m = 6$ / $m = 5$) Smooth Algebraic InvSqrt Architectures for $Q = 35 / 34$ |
| [`neon58_skip/`](invsqrt_v3_architecture_lab/architecture/neon58_skip/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_skip/REPORT.md) | 57 | Skip-Carry Arithmetic on Q36 `fusion36` — Rigorous Challenge, Original Extensions & Verified Drop-In Implementation |
| [`neon58_width/`](invsqrt_v3_architecture_lab/architecture/neon58_width/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon58_width/REPORT.md) | 59 | InvSqrt · Q35 Data-Line Removal Architecture & Obstruction Proofs (`architecture/neon58_width`) |
| [`neon_approx/`](invsqrt_v3_architecture_lab/architecture/neon_approx/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon_approx/REPORT.md) | 7 | InvSqrt Clean-Sheet Numerical Architecture · `neon_approx` |
| [`neon_phase/`](invsqrt_v3_architecture_lab/architecture/neon_phase/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon_phase/REPORT.md) | 56 | Quantum Phase Physics Research Report: Fusing `key13` `END` Routing with Temporal Parity-Phase Co-Absorption |
| [`neon_width/`](invsqrt_v3_architecture_lab/architecture/neon_width/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/neon_width/REPORT.md) | 11 | Q35 Global Width & Memory Architecture for InvSqrt |
| [`new_coupled/`](invsqrt_v3_architecture_lab/architecture/new_coupled/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/new_coupled/REPORT.md) | 5 | Coupled reciprocal using a shrinking signed residue |
| [`new_interpolation/`](invsqrt_v3_architecture_lab/architecture/new_interpolation/) | — | 5 | — |
| [`new_linear/`](invsqrt_v3_architecture_lab/architecture/new_linear/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/new_linear/REPORT.md) | 7 | Linear residual reduction, m = 7 |
| [`new_m6/`](invsqrt_v3_architecture_lab/architecture/new_m6/) | — | 6 | — |
| [`new_phase/`](invsqrt_v3_architecture_lab/architecture/new_phase/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/new_phase/REPORT.md) | 5 | Shift selectors and a direct signed-remainder phase |
| [`next/`](invsqrt_v3_architecture_lab/architecture/next/) | [`REPORT.md`](invsqrt_v3_architecture_lab/architecture/next/REPORT.md) | 13 | InvSqrt · Cum putem trece sub 58.000 |

---

## Part B — Historical Waves, Theorem Lab & Top-Level Workspaces (48 modules)

| Experiment / Module | Primary Doc | Code Files | Summary / Focus |
|---|---|---:|---|
| [`invsqrt_astra69_main_ho_cubic_q36/`](invsqrt_astra69_main_ho_cubic_q36/) | [`RESULTS.md`](invsqrt_astra69_main_ho_cubic_q36/RESULTS.md) | 0 | Astra #69 · Q36 inverse square root |
| [`invsqrt_astra70_m8_m9_zerodiv2_sub57k/`](invsqrt_astra70_m8_m9_zerodiv2_sub57k/) | [`METHOD.md`](invsqrt_astra70_m8_m9_zerodiv2_sub57k/METHOD.md) | 92 | Astra invsqrt #70 — m=8 and m=9 |
| [`invsqrt_astra_64330_main95_end126/`](invsqrt_astra_64330_main95_end126/) | [`README.md`](invsqrt_astra_64330_main95_end126/README.md) | 127 | Q36 continued-root inverse square root |
| [`invsqrt_astra_64708_7trow_sub57k/`](invsqrt_astra_64708_7trow_sub57k/) | — | 55 | — |
| [`invsqrt_astra_64960_to_sub57k/`](invsqrt_astra_64960_to_sub57k/) | [`README.md`](invsqrt_astra_64960_to_sub57k/README.md) | 133 | A 36-qubit inverse square root circuit |
| [`invsqrt_astra_batshit_bijection/`](invsqrt_astra_batshit_bijection/) | [`README.md`](invsqrt_astra_batshit_bijection/README.md) | 46 | Inverse-square-root phase research for n_p = 10 |
| [`invsqrt_astra_blitz_competitor_sub54k/`](invsqrt_astra_blitz_competitor_sub54k/) | [`README.md`](invsqrt_astra_blitz_competitor_sub54k/README.md) | 168 | Q36 Δ/d inverse square root |
| [`invsqrt_astra_blitz_q33_pebble/`](invsqrt_astra_blitz_q33_pebble/) | [`README.md`](invsqrt_astra_blitz_q33_pebble/README.md) | 50 | Narrow inverse square root compiler |
| [`invsqrt_astra_blitz_q36_fusion/`](invsqrt_astra_blitz_q36_fusion/) | [`README.md`](invsqrt_astra_blitz_q36_fusion/README.md) | 51 | VQCC inverse square root, n_p = 10 |
| [`invsqrt_astra_blitz_radical_sub45k/`](invsqrt_astra_blitz_radical_sub45k/) | [`README.md`](invsqrt_astra_blitz_radical_sub45k/README.md) | 14 | Inverse square root experiment · n_p = 10 |
| [`invsqrt_astra_d36c18_sub54k/`](invsqrt_astra_d36c18_sub54k/) | [`README.md`](invsqrt_astra_d36c18_sub54k/README.md) | 295 | D36-C18 local experiment |
| [`invsqrt_astra_m6_q35_m5_q34/`](invsqrt_astra_m6_q35_m5_q34/) | [`README.md`](invsqrt_astra_m6_q35_m5_q34/README.md) | 57 | Short-divisor inverse square root at 35 and 34 qubits |
| [`invsqrt_astra_m8_m9_zerocube/`](invsqrt_astra_m8_m9_zerocube/) | [`README.md`](invsqrt_astra_m8_m9_zerocube/README.md) | 167 | What happens when the inverse-square-root divisor grows |
| [`invsqrt_astra_modelmd_4lane_sub58k/`](invsqrt_astra_modelmd_4lane_sub58k/) | [`METHOD.md`](invsqrt_astra_modelmd_4lane_sub58k/METHOD.md) | 154 | Local certification |
| [`invsqrt_astra_q35_clean/`](invsqrt_astra_q35_clean/) | [`README.md`](invsqrt_astra_q35_clean/README.md) | 339 | InvSqrt at n_p = 10 |
| [`invsqrt_astra_q35_deltadiv/`](invsqrt_astra_q35_deltadiv/) | [`RESULTS.md`](invsqrt_astra_q35_deltadiv/RESULTS.md) | 25 | Official inverse-square-root results |
| [`invsqrt_astra_q36_68k_to_sub57k/`](invsqrt_astra_q36_68k_to_sub57k/) | [`README.md`](invsqrt_astra_q36_68k_to_sub57k/README.md) | 60 | VQCC inverse square root at 36 qubits |
| [`invsqrt_astra_q36_cleanroom_sub58k/`](invsqrt_astra_q36_cleanroom_sub58k/) | [`README.md`](invsqrt_astra_q36_cleanroom_sub58k/README.md) | 37 | VQCC inverse square root, n_p = 10 |
| [`invsqrt_astra_reflection_inplace_sub48k/`](invsqrt_astra_reflection_inplace_sub48k/) | [`README.md`](invsqrt_astra_reflection_inplace_sub48k/README.md) | 116 | VQCC inverse square root, n_p = 10 |
| [`invsqrt_astra_ultra_research_sub55k/`](invsqrt_astra_ultra_research_sub55k/) | [`RESEARCH_DOSSIER_INVSQRT_SUB55K.md`](invsqrt_astra_ultra_research_sub55k/RESEARCH_DOSSIER_INVSQRT_SUB55K.md) | 3728 | VQCC invsqrt \| Reversible arithmetic below 61,050 |
| [`invsqrt_astra_v30killer57/`](invsqrt_astra_v30killer57/) | [`REPORT.md`](invsqrt_astra_v30killer57/REPORT.md) | 256 | Inverse square root at n_p = 10, Astra 57 |
| [`invsqrt_astra_v30killer_q36/`](invsqrt_astra_v30killer_q36/) | [`METHOD.md`](invsqrt_astra_v30killer_q36/METHOD.md) | 68 | Q36 inverse square root, n_p = 10 |
| [`invsqrt_astra_v3_dd_q36_sub55k/`](invsqrt_astra_v3_dd_q36_sub55k/) | [`BUDGET.md`](invsqrt_astra_v3_dd_q36_sub55k/BUDGET.md) | 707 | Q36 cost check |
| [`invsqrt_astra_wave10_63258_sub58k/`](invsqrt_astra_wave10_63258_sub58k/) | [`METHOD.md`](invsqrt_astra_wave10_63258_sub58k/METHOD.md) | 262 | Local certification |
| [`invsqrt_astra_wave10_m6_dd_q35/`](invsqrt_astra_wave10_m6_dd_q35/) | [`README.md`](invsqrt_astra_wave10_m6_dd_q35/README.md) | 64 | Direct-division compiler for the inverse square root benchmark |
| [`invsqrt_astra_wave11_62837_sub58k/`](invsqrt_astra_wave11_62837_sub58k/) | [`METHOD.md`](invsqrt_astra_wave11_62837_sub58k/METHOD.md) | 317 | Local official results |
| [`invsqrt_fable52_reinvent_zerodiv/`](invsqrt_fable52_reinvent_zerodiv/) | [`REINVENTION_DOSSIER.md`](invsqrt_fable52_reinvent_zerodiv/REINVENTION_DOSSIER.md) | 14 | Zero-division reinvention of `invsqrt` (n_p = 10): audit and verdict |
| [`invsqrt_fable65_norm_fold_end_q36/`](invsqrt_fable65_norm_fold_end_q36/) | [`REPORT.md`](invsqrt_fable65_norm_fold_end_q36/REPORT.md) | 148 | [Fable invsqrt #65] NORM + FOLD_K + END on certified #56 |
| [`invsqrt_neon64_dd7_f23_q36/`](invsqrt_neon64_dd7_f23_q36/) | — | 68 | — |
| [`invsqrt_neon_alien_q32/`](invsqrt_neon_alien_q32/) | [`ALIEN_INVSQRT_THEORY.md`](invsqrt_neon_alien_q32/ALIEN_INVSQRT_THEORY.md) | 11 | Mathematical & Alien-Compilation Feasibility Analysis — VQCC `invsqrt` #4 (`n_p = 10`) |
| [`invsqrt_neon_grandfusion56_q36/`](invsqrt_neon_grandfusion56_q36/) | [`METHOD.md`](invsqrt_neon_grandfusion56_q36/METHOD.md) | 0 | `[Neon invsqrt Grand-Fusion #56]` — 3/3 Official-Salt Certified `Q = 36` `invsqrt` Record (`61,334.68` Mean Official / `61,334.69` |
| [`invsqrt_neon_m7_u19/`](invsqrt_neon_m7_u19/) | — | 120 | — |
| [`invsqrt_neon_q35_deltadiv/`](invsqrt_neon_q35_deltadiv/) | — | 57 | — |
| [`invsqrt_neon_q36_end_main_sub59k/`](invsqrt_neon_q36_end_main_sub59k/) | [`METHOD.md`](invsqrt_neon_q36_end_main_sub59k/METHOD.md) | 224 | Lane 1 (`END + MAIN` Deep Surgery) — Continued-Root `invsqrt` (`Q = 36`, `61,442.69` Analytical / `61,442.59` Exhaustive `vqk`) |
| [`invsqrt_neon_q36_front_ho_sub59k/`](invsqrt_neon_q36_front_ho_sub59k/) | [`METHOD.md`](invsqrt_neon_q36_front_ho_sub59k/METHOD.md) | 291 | Lane 2 (`NORM + ROOT + CENTRE + DIV1 + FOLD_K + DIV2 + HO`) — `Q = 36` Front-Half & Higher-Order Deep Surgery (`61,559.68` All-Gre |
| [`invsqrt_neon_v155_q35_tools/`](invsqrt_neon_v155_q35_tools/) | — | 292 | — |
| [`invsqrt_neon_xhigh_paradigm_sub50k/`](invsqrt_neon_xhigh_paradigm_sub50k/) | [`DOSSIER_INVSQRT_SUB50K.md`](invsqrt_neon_xhigh_paradigm_sub50k/DOSSIER_INVSQRT_SUB50K.md) | 10 | Pure-Math & Quantum-Circuit Paradigm Breakthrough Investigation: VQCC `invsqrt` (`n_p = 10`) |
| [`invsqrt_neon_xhigh_sub52k_breaker/`](invsqrt_neon_xhigh_sub52k_breaker/) | [`DOSSIER_SUB52K.md`](invsqrt_neon_xhigh_sub52k_breaker/DOSSIER_SUB52K.md) | 136 | Google Quantum VQCC Task 1 (`invsqrt`, $n_p = 10$) — Sub-52k Architectural Investigation & Certified `61,604.69` `Q = 36` Generato |
| [`invsqrt_opus55_newgen_q35/`](invsqrt_opus55_newgen_q35/) | [`README.md`](invsqrt_opus55_newgen_q35/README.md) | 32 | invsqrt (n_p = 10): from-scratch m = 6 delta/d generator, Q = 35 lane (Opus 5.5) |
| [`invsqrt_opus55_q35_pebble_lp/`](invsqrt_opus55_q35_pebble_lp/) | [`README.md`](invsqrt_opus55_q35_pebble_lp/README.md) | 1015 | invsqrt (n_p = 10): Q-width pebbling + rotation-LP strike on the clean-source V155 base (Opus 5.5) |
| [`invsqrt_v3_architecture_lab/`](invsqrt_v3_architecture_lab/) | [`diagnostic-invsqrt.md`](invsqrt_v3_architecture_lab/diagnostic-invsqrt.md) | 2165 | InvSqrt · De unde vin cele 1.346 de puncte |
| [`invsqrt_wave6_opus55_m7_q36/`](invsqrt_wave6_opus55_m7_q36/) | [`README.md`](invsqrt_wave6_opus55_m7_q36/README.md) | 58 | invsqrt wave 6: clean-room m = 7 δ/d generator at Q = 36 (outcome report) |
| [`invsqrt_wave6_opus55_q34_q35/`](invsqrt_wave6_opus55_q34_q35/) | [`README.md`](invsqrt_wave6_opus55_q34_q35/README.md) | 54 | invsqrt (n_p = 10), wave 6: can Q = 34 or 35 be had cheaply? (Opus 5.5) |
| [`invsqrt_wave6_opus55_q36_fusion/`](invsqrt_wave6_opus55_q36_fusion/) | [`README.md`](invsqrt_wave6_opus55_q36_fusion/README.md) | 238 | invsqrt (n_p = 10), Q = 36: compressing the clean astra source (wave 6, Opus 5.5) |
| [`invsqrt_wave7_opus55_m6_q35_and_q38/`](invsqrt_wave7_opus55_m6_q35_and_q38/) | [`README.md`](invsqrt_wave7_opus55_m6_q35_and_q38/README.md) | 21 | invsqrt (n_p = 10), wave 7: Q = 38 scale-bit fold on the certified Q39, and an exact m = 6 / Q = 35 ledger (Opus 5.5) |
| [`moonshot_invsqrt/`](moonshot_invsqrt/) | — | 10 | — |
| [`research_fable52_invsqrt_math/`](research_fable52_invsqrt_math/) | [`DOSSIER_FABLE52_INVSQRT.md`](research_fable52_invsqrt_math/DOSSIER_FABLE52_INVSQRT.md) | 7 | VQCC Benchmark I (`invsqrt`, n_p = 10) — what the triple division is, and two exact identities that remove qubits |
| [`theorem_lab_invsqrt/`](theorem_lab_invsqrt/) | [`THEOREM_LAB_A_REPORT.md`](theorem_lab_invsqrt/THEOREM_LAB_A_REPORT.md) | 1 | THEOREM LAB A — `invsqrt` Sub-35,000 Pure-Theorem Report, Sharp Lower Bounds & Self-Contained `kickmix` Generator (Option B Delive |
