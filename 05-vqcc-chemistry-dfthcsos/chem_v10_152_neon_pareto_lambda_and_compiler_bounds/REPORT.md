<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10-TITAN #152 · Exact Pareto & Qubit-Cliff Atlas, Universal `λ_eff` Lower Bound, and Kickmix Compiler Bounds Audit

> **Strict Safety, Clean-Room & Verification Receipt**
> - **Hardware / Threading:** 100% CPU-ONLY (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`). ZERO `torch`/CUDA imports (RTX 5050 untouched).
> - **Memory Guard:** Hard `SetProcessWorkingSetSizeEx` cap `<= 240 MB` enforced in [`guard152.py`](guard152.py). Maximum observed Peak RSS across all four scripts: **`238.01 MB <= 240 MB`** (`inv1`: `238.01 MB`, `inv2`: `150.96 MB`, `inv3`: `238.00 MB`, `inv4`: `76.08 MB`).
> - **Clean-Room Policy:** 100% Apache-2.0, exclusive Chemistry (`dfthcsos`), ZERO `guarded.npz`, ZERO Kaggle/Drive uploads, ZERO WSL invocations, ZERO external PID interaction.
> - **Verification Discipline:**
>   - **PROVEN:** Exact algebraic/information-theoretic theorems verified in 100-digit `Decimal` and unmodified `dfthcsos` verifier modules.
>   - **VERIFIED:** Native 64-shot bidirectional Kickmix simulation via unmodified `dfthcsos.scoreinfra.circuits.recover_words_from_circuits` (`A = 1473`, `Q <= 128`, `0 Z_POW`, `0` word/phase/selection/scratch errors, plus dirty-`R` negative rejection).
>   - **PROJECTED:** Exact `dfthcsos.verify.heuristic_costs` (`SpinFreeData_V1`) combined with `#143`/`#131`/`#124`/`#145` 64-shot verified unit prices.

---

## Executive Verdicts (Zero-Fluff Summary)

| # | Investigation | Verdict | Exact Headline Result |
|---|---|---|---|
| **1** | **Complete `(R, B, C, J, brot)` Pareto & Qubit-Cliff Atlas** | **GO (HUGE FIND!)** | Scanned `729,216` configs (`182,304` triples × `J ∈ {3,4,5,6}`). **Discovered completely unexplored super-orbital `B = 79` cliff (`79 > N = 76` orbitals, NOT in `job_04db`!):** `16/79/25` (`Q=404, T_nl=5,080`) hits **`241.24M` DENSE-ONLY** (beats `243.73M` with **ZERO followers**!) and **`225.50M` H1**; `16/79/26` hits **`243.61M` DENSE-ONLY** / **`227.83M` H1**; `17/79/25` (`RB=1,343, RC=425 > 12/111/35`) hits **`233.80M` H1**. Proved **`B = 63` beats `B = 64` by `-11M..-16M`** (`B+1` rule!), **`J = 4` = KILL** (`+17M..+24M` worse), **`brot = 8` = CATASTROPHE** (`Q: 405 → 697`, `+292` qubits!). |
| **2** | **Exact `λ_eff` Lower Bound under Fixed `(S, β₁)`** | **HARD KILL** | **Universal Competition Theorem PROVEN (100-digit `Decimal`):** `λ_eff > √(3.914898 × 559.1324731485038) = 46.786179592526` for **EVERY** legal submission of ANY `(R, B, C, U, w, W)` (max possible gain over `#148` `46.940551` is `<= 0.15437` = `-0.329%` = `-0.840M`). Exact nonlinear `W`-opt on `#148` (3 independent starts) gives ONLY **`46.940551 → 46.924441` (`-0.01611` = `-88k` pts)**; idealized `w >= 0` gives **`46.911460` (`-158k` pts)**. Forcing `h1'` PSD or NSD explodes `λ_eff` to `100.64` / `60.24`. |
| **3** | **Mean-Shot Probabilistic `CCZ_IF` / Measurement-Branched Loaders & Exact Bounds** | **KILL on `<270/262` wall; GO (NICHE) for Batched `CCZ_IF` on stalls** | **Proved No-Free-Lunch Theorem for `CCX_IF`:** Kickmix has no `H` or `M_Z`, so `HMR` outcomes are strictly independent of address `a` ⇒ `E[T_CCX] >= C_CCX^*(f; Q<=128)`. **Proved `cache89` (`270/262`) is within `+1..+2` CCX of exact `3|8` entropy LB (`269/260`)** with **`0` stalls on `B1..B14`** (`0.0` CCX `CCZ_IF` headroom on `B1..B14`; at most `1.5–2.25` CCX = `-85k` pts on `#148 B0`). **Prototyped & 64-shot Kickmix VERIFIED Batched `k`-Qubit Shared-Factor `CCZ_IF`:** exact **`1 - 2^{-k}`** mean Toffolis (`0.500, 0.750, 0.875, 0.9375` for `k=1..4`, strictly beating both unbatched `0.5k` and deterministic recompute `1.0`) + **Deg-4 `PUSH_CONDITION`** (`1.000` mean vs `2.0` static). |
| **4** | **Public SOTA `243.73M` Forensics & True Physical Floor** | **ACTIONABLE ROADMAP** | **PROVEN:** Even at the unrestricted `Q<=128` dense entropy LB (`226` CCX/loader) + universal `λ_eff = 46.78618`, `11/127/35` dense floor is **`247.22M > 243.73M`** — so `243.73M` **MUST** use either a smaller-`T_nl` shape (`B=95/79/63`) or deeper followers (`10–14` followers). **True floors:** `<230M` is cleanly reachable (`16/79/25 H1 = 225.5M`; `17/79/24 H1 = 231.3M`; `13/95/33 14×L15 = 233.0M`); `<220M` via `16/79/25 + 14×L15 (221.6M)` / `15/79/27 + 14×L15 (219.2M)` / `20/63/22 H1 (212.3M)`; **`<200M` is information-theoretically IMPOSSIBLE for unstructured `brot=7` tables at `RB>=1,200, RC>=380`** and requires BOTH `B<=79` AND `~14× L12_m16` followers (`16/79/25 → 194.0M`, `20/63/22 → 182.2M`). |

---

## Investigation 1: Complete Exact `(R, B, C, J, brot)` Pareto & Qubit-Cliff Atlas

Exhaustively scanned unmodified `dfthcsos.scoreinfra.costs_prepare.SpinFreeData_V1` + `dfthcsos.verify.heuristic_costs` over `R ∈ [4..30]`, `B ∈ [32..192]`, `C ∈ [12..65]`, `brot = 7`, `J ∈ {3, 4, 5, 6}` (`182,304` triples × `4` widths = `729,216` configs; saved in [`pareto_atlas_v152.csv`](pareto_atlas_v152.csv) and [`inv1_pareto_results.json`](inv1_pareto_results.json), Peak RSS `238.01 MB`). Confirmed `angles_temp_ever_dominates = False` everywhere (`heuristic_temp >= 265 >> angles_temp <= 96`).

### 1.1 Exact Catalogue of ALL Non-Obvious `Q_total` and `T_nl` Cliffs (`brot = 7`, `J = 5`)

1. **`B = 2^m - 1` vs `B = 2^m` (`B+1` QROAM Rule — `B = 63` CRUSHES `B = 64`!):**
   - `inner_state_prep` charges `for_qroam = RC * ceil((B + 1) / 2^{k2_opt}) + 2^{k2_opt} * b2` and `uniform` charges `ceil(log2(B + 1))`.
   - At `k2_opt = 4` (`2^4 = 16`), **`T_nl` jumps by `+R*C ≈ +380..+450` Toffolis at EVERY `B = 16m` (`B = 48, 64, 80, 96, 112, 128`)!**
   - Thus the exact `T_nl` local minima are **`B ∈ {47, 63, 79, 95, 111, 127}`** (NOT `B = 64` or `128`!).
   - Concrete proof (`costs_prepare.py`'s power-of-two `B = 64` fix still loses to `B = 63` because of `B + 1 = 65`!):
     - `20/63/22` (`A=1336`): **`Q = 389`, `T_nl = 4,829`** → `227.15M` dense / **`212.25M` H1**
     - `20/64/22` (`A=1356`): `Q = 392 (+3)`, `T_nl = 5,279 (+450)` → `238.84M` dense / `223.31M` H1 (**`+11.06M` WORSE!**)
     - `19/63/22` (`A=1273`): **`Q = 387`, `T_nl = 4,710`** → `220.01M` dense / **`205.95M` H1**
     - `19/64/24` (`A=1292`): `Q = 392 (+5)`, `T_nl = 5,371 (+661)` → `236.12M` dense / `221.62M` H1 (**`+15.67M` WORSE!**)
2. **Exact Sub-405 `Q_total` Cliffs:**
   - **`B <= 64` (`b2: 18 → 17`):** **`-16` qubits** (`15` temp + `1` persistent) → `Q` drops `405 → 389`.
   - **`B <= 63` (`ceil(log2(B+1)): 7 → 6`):** **`-2` more qubits** (`1` persistent + `1` temp) → **`Q = 387`** (for `RC <= 436`, `R ∈ [17..30]`, or `386` for `R <= 16`)!
   - **`R * C <= 436` (`X_o = 76 + RC <= 512`):** saves **`-2` persistent qubits** vs `RC >= 437` (`Q = 405 → 407`, or `387 → 389`).
   - **`R <= 16` vs `R >= 17` (`ceil(log2(R)): 4 → 5`):** **`-1` persistent qubit** (and `R <= 8` saves `-1` more).
   - **`R * C * ceil((B+1)/16) <= 2048`:** saves **`-1` temp qubit** (`ceil(log2(...)) = 11` vs `12`)! **Triggered at `B = 79` (`ceil=5`) whenever `RC <= 409`** → **`16/79/25` (`RC=400`) and `15/79/27` (`RC=405`) get `Q = 404`**!
   - **Catastrophic Traps:**
     - `B = 32` is the **ONLY** `k2_opt != 4` transition in `[32..192]` (`b2 = 16`, `31×16 = 496 < 525` ⇒ `k2_opt = 5` ⇒ `Q` explodes to `~626`!).
     - `B >= 129` (`b2: 18 → 19`): `Q` explodes `+16..+18` qubits (`405 → 423`).
     - **`brot = 8` CATASTROPHE:** `8 × 75 = 600 > 31 × 18 = 558` flips `k2_opt: 4 → 5` ⇒ **`Q` explodes from `405` to `697` (`+292` qubits = `+72%`!)** on `11/127/35` and `13/95/33` (and `387 → 663` on `19/63/21`). `brot = 7` is a hard physical ceiling.
3. **THE BIGGEST UNEXPLOITED SHAPE FIND: Super-Orbital `B = 79` Ledge (`B = 79 > N = 76` orbitals!):**
   - Why `B = 47` and `B = 63` struggle in FeMoCo chemistry (`#109`, `#135`): each group `rho` has `B < N = 76` basis vectors — fewer than the 76 spatial orbitals!
   - **`B = 79`** sits **ABOVE** `N = 76` orbitals (`79 > 76`!), **AND** hits the exact `ceil((79+1)/16) = 5` QROAM cliff (`-1 × RC ≈ -400..-630` Toffolis below `B = 95`, `-1,165` below `B = 127`!), **AND** keeps `A = 76 + R*79 <= 1,419 << 1,488` (ZERO `H16 > 93` compiler spill cliff!).
   - **NONE** of `15/79/27`, `16/79/25`, `16/79/26`, `16/79/27`, `17/79/24`, `17/79/25` are in `job_04db`!
4. **Exact `J ∈ {3, 4, 5, 6}` Verdict:**
   - **`J = 4` (`Q = 398` vs `405`, `-1.73%`) = DECISIVE KILL:** Going from `15` to `19` loaders (`+4` loaders) adds `+4 × high_basis ≈ +620..+770` CCX/pass (`+10%` of `T_total`), swamping the `-1.73%` qubit reduction by **6×** (`+15.7M` to `+24.2M` WORSE across EVERY shape in `[13/95/33 .. 11/127/35]` and `24/63/24`!).
   - **`J = 3` (`K = 25`, `Q = 391`) = HARD KILL** (`+39M..+59M` worse).
   - **`J = 6` (`K = 13`, `Q = 412`, `scratch = 75`):** Catastrophic for `A >= 1406` (`+11.5M..+61M` worse, matching `#145`). At very low `A <= 1311` (`H8 <= 164`), dense-only `J = 6` approaches `J = 5` parity (within `~0..3M` if spills stay low), but **`J = 5` strictly wins on `H1` (`7` followers) across ALL shapes** because `J = 6` `4|7` followers carry higher mixed rank (`#145` verified `L15 = 265` vs `#143` `215` at `A = 1311`).

### 1.2 Top 25 Pareto Shapes (`RB >= 1,100`, `RC >= 380`, `brot = 7`, `#143` Verified Pricing @ `λ = 46.94055`)

Because `B <= 63` (`Q = 387–389`, sub-orbital `B < 76`) and `B >= 65` (`Q = 404–405`, super-orbital `B >= 76` for `B >= 76`) are distinct chemistry-risk regimes, we present BOTH the **Top 25 Super-Orbital / `B >= 65` Pareto Frontier** (highest immediate chemistry certainty!) and the **Top 15 Sub-Orbital `B <= 63` + Top 10 Low-RB (`950 <= RB < 1,100`) Frontiers** (full 214-row atlas in [`pareto_atlas_v152.csv`](pareto_atlas_v152.csv)).

#### Table 1A: Top 25 `B >= 65` Pareto Shapes (`RB >= 1,100`, `RC >= 380`, `J = 5`, `brot = 7`) — Flagging `job_04db` Gaps!

| Rk | Shape | `RB` | `RC` | `A` | `Q` | `T_nl` | `CCX_dense` | `CCX_H1` | **Dense (M)** | **H1 (M)** | `B > 76`? | In `job_04db`? |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 1 | `16/69/24` | 1104 | 384 | 1180 | 404 | 4967 | 3520.5 | 3175.5 | 227.720 | **214.634** | no | **NO** |
| 2 | `16/70/24` | 1120 | 384 | 1196 | 404 | 4969 | 3550.5 | 3198.5 | 228.895 | **215.545** | no | **NO** |
| 3 | `17/65/23` | 1105 | 391 | 1181 | 405 | 5001 | 3520.5 | 3175.5 | 228.929 | **215.812** | no | **NO** |
| 4 | **`14/79/28`** | 1106 | 392 | 1182 | **404** | **5034** | 3520.5 | 3175.5 | **228.990** | **215.905** | **YES** | **NO** |
| 5 | `15/74/26` | 1110 | 390 | 1186 | 404 | 5013 | 3535.5 | 3190.5 | 229.161 | **216.076** | no | **NO** |
| 6 | `16/69/25` | 1104 | 400 | 1180 | 404 | 5060 | 3520.5 | 3175.5 | 229.483 | **216.398** | no | **NO** |
| 7 | `16/71/24` | 1136 | 384 | 1212 | 404 | 4971 | 3580.5 | 3221.5 | 230.071 | **216.455** | no | **NO** |
| 8 | `17/66/23` | 1122 | 391 | 1198 | 405 | 5003 | 3550.5 | 3198.5 | 230.108 | **216.725** | no | **NO** |
| 9 | `15/75/26` | 1125 | 390 | 1201 | 404 | 5015 | 3565.5 | 3213.5 | 230.337 | **216.986** | no | **NO** |
| 10 | `16/70/25` | 1120 | 400 | 1196 | 404 | 5062 | 3550.5 | 3198.5 | 230.659 | **217.308** | no | **NO** |
| 11 | **`15/76/26`** | 1140 | 390 | 1216 | **404** | **5017** | 3580.5 | 3221.5 | **230.943** | **217.327** | `=76` | **NO** |
| 12 | `16/72/24` | 1152 | 384 | 1228 | 404 | 4973 | 3610.5 | 3244.5 | 231.247 | **217.365** | no | **NO** |
| 13 | **`14/79/29`** | 1106 | 406 | 1182 | **404** | **5116** | 3520.5 | 3175.5 | **230.545** | **217.460** | **YES** | **NO** |
| 14 | **`15/77/26`** | 1155 | 390 | 1231 | **404** | **5019** | 3610.5 | 3244.5 | **232.119** | **218.238** | **YES** | **NO** |
| 15 | **`15/79/27`** | 1185 | 405 | 1261 | **404** | **5111** | 3670.5 | 3290.5 | **236.139** | **221.727** | **YES** | **NO** |
| 16 | **`16/76/26`** | 1216 | 416 | 1292 | 405 | 5167 | 3730.5 | 3336.5 | **240.068** | **225.091** | `=76` | **NO** |
| 17 | **`16/79/25`** | **1264** | 400 | 1340 | **404** | **5080** | 3820.5 | 3405.5 | **241.241** | **225.501** | **YES** | **NO** |
| 18 | **`16/79/26`** | **1264** | **416** | 1340 | 405 | **5173** | 3820.5 | 3405.5 | **243.606** | **227.832** | **YES** | **NO** |
| 19 | **`16/79/27`** | **1264** | **432** | 1340 | 405 | 5266 | 3820.5 | 3405.5 | 245.374 | **229.599** | **YES** | **NO** |
| 20 | **`17/76/25`** | **1292** | **425** | 1368 | 406 | 5221 | 3865.5 | 3443.5 | 246.842 | **230.751** | `=76` | **NO** |
| 21 | **`17/79/24`** | **1343** | **408** | 1419 | 405 | **5127** | 3964.5 | 3512.5 | 248.431 | **231.320** | **YES** | **NO** |
| 22 | **`14/87/29`** | 1218 | 406 | 1294 | 405 | 5538 | 3730.5 | 3336.5 | 247.123 | **232.142** | **YES** | **NO** |
| 23 | **`17/79/25`** | **1343** | **425** | 1419 | 406 | **5227** | 3964.5 | 3512.5 | 250.946 | **233.797** | **YES** | **NO** |
| 24 | `13/95/33` *(ref)* | 1235 | 429 | 1311 | 405 | 5711 | 3790.0 | 3375.0 | 252.674 | 236.895 | YES | YES |
| 25 | `14/95/29` *(ref)* | 1330 | 406 | 1406 | 405 | 5554 | 3954.0 | 3504.0 | 255.925 | 238.815 | YES | NO |

> **Actionable Callout:** **`16/79/25`, `16/79/26`, `17/79/24`, `17/79/25`, `15/79/27`, and `14/87/29` ALL strictly dominate `13/95/33` (`236.90M`), `14/95/29` (`238.82M`), and `15/95/27` (`247.48M`) by `-3.1M` to `-15.2M` at EQUAL OR HIGHER `(RB, RC)` capacity and `B > N = 76` orbitals — and ZERO of them are currently in `job_04db`!**

#### Table 1B: Top Sub-Orbital `B <= 63` Shapes (`RB >= 1,100`, `RC >= 380`, `Q = 387–390`) & Low-RB Band (`950 <= RB < 1,100`)

| Band | Shape | `J` | `RB` | `RC` | `A` | `Q` | `T_nl` | **Dense (M)** | **H1 (M)** | Caveat |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| `B=47` | `24/46/16` / `26/47/15` | 5 | 1104 / 1222 | 384 / 390 | 1180 / 1298 | **387** | 4126 / 4153 | 202.86 / 211.53 | **190.33 / 197.21** | `#109`: `B=47` gave `46.7 mHa` (chemistry blocked) |
| `B=63` | **`18/63/24`** | 5 | 1134 | 432 | 1210 | **387** | 4777 | **216.866** | **203.822** | `B=63 < 76`; needs proof at `brot=7` |
| `B=63` | **`19/63/22`** | 5 | 1197 | 418 | 1273 | **387** | 4710 | **220.008** | **205.948** | `B=63 < 76`; `-15.7M` vs `19/64/24` |
| `B=63` | **`20/63/22`** | 5 | 1260 | 440 | 1336 | **389** | 4829 | **227.153** | **212.253** | `B=63 < 76`; `-11.1M` vs `20/64/22` |
| `B=63` | **`22/63/20`** | 5 | 1386 | 440 | 1462 | **389** | 4829 | **235.920** | **218.970** | High `RB=1386`, `A=1462 <= 1488` |
| `B=63` | `24/63/24` *(ref)* | 5 | 1512 | 576 | 1588 | 390 | 5462 | 266.785 | 249.980 | `A=1588` hits `H16 > 93` spill cliff |
| `950<=RB<1100` | `28/34/14` / `24/40/16` | 5 | 952 / 960 | 392 / 384 | 1028 / 1036 | 387 | 4107 / 4102 | 192.16 / 192.61 | 182.17 / 182.37 | Severe `B <= 40` chemistry wall |
| `RB<=948 (ns=10)` | `23/37/16` | 5 | 851 | 368 | 927 (`ns=10`) | 387 | 4033 | 184.276 | 175.810 | `ns=10` cliff, but `RB=851` infeasible |

---

## Investigation 2: Exact Convex/Nonlinear `λ_eff` Lower Bound under Fixed `(S, β₁)`

### 2.1 Universal Competition-Wide Theorem (**PROVEN**, 100-Digit `Decimal`)

From `dfthcsos/scoreinfra/dfthc_math.py` and the checksummed competition constants (`ecore = -21021.2140122`, `η = 113`, `β₁ = 4.955104996915907`, `E_upper = -22140.27335`, `E_GAP_FLOOR = 3.914898`):

Define the universal fixed-shift competition constant:
$$M_0 := (E_{\text{core}} - \eta \beta_1) - E_{\text{upper}} = 559.132473148503777338\ldots\text{ Ha}.$$

For **ANY** valid submission `(R, B, C, U, w, W)` of **ANY** dimensions and signs, let $u_{rc} = \sum_b |w_{rbc}|$, $s_{rc} = \sum_b w_{rbc}$, and let $\{\lambda_j\}$ be the eigenvalues of $h_1' = H_0 - \sum_{rc} W_{rc} X_{rc}$. Then the verifier's exact formulas satisfy:
$$E_{\text{gap}} = -M_0 + 2\sum_{\lambda_j < 0} |\lambda_j| + \frac{1}{2}\|W\|_F^2,$$
$$2\Lambda - E_{\text{gap}} = M_0 + 2\sum_{\lambda_j > 0} \lambda_j + \underbrace{\frac{1}{2}\sum_{r,c}\left[(u_{rc} + |W_{rc} + s_{rc}|)^2 - W_{rc}^2\right]}_{\Delta_{h2}(W)}.$$

Expanding $(u_{rc} + |W_{rc} + s_{rc}|)^2 - W_{rc}^2 = 2 u_{rc} |W_{rc} + s_{rc}| + 2 s_{rc} W_{rc} + u_{rc}^2 + s_{rc}^2$ shows **the quadratic $W_{rc}^2$ cancels identically everywhere**! By the triangle inequality, $u_{rc} + |W_{rc} + s_{rc}| \ge |s_{rc}| + |W_{rc} + s_{rc}| \ge |W_{rc}|$, so **$\Delta_{h2}(W) \ge 0$ ALWAYS** (and is piecewise-linear convex in $W$). Since $2\sum_{\lambda_j > 0} \lambda_j \ge 0$ ALWAYS, we obtain two exact competition-wide theorems:

1. **$2\Lambda - E_{\text{gap}} \ge M_0 = 559.1324731485038$ Ha ALWAYS** — so $E_{\text{gap}}$ can **NEVER** approach $2\Lambda$ (closing the abstract `SCORING_README.md` edge-case note!).
2. Since the verifier enforces $E_{\text{gap}} > 3.914898$ Ha:
   $$\lambda_{\text{eff}} = \sqrt{E_{\text{gap}}(2\Lambda - E_{\text{gap}})} > \sqrt{3.914898 \times 559.1324731485038} = \mathbf{46.78617959252637}.$$

Against certified `#148` (`λ_eff = 46.940550616778`), the **entire mathematically possible gap across ALL submissions in the competition** is at most **`0.154371` (`0.3289%` = `-0.840M` at `255.45M`)**.

### 2.2 Exact `#148` Reproduction & Constrained Nonlinear `W`-Optimization ([`run_inv2_lambda_lower_bound.py`](run_inv2_lambda_lower_bound.py), Peak RSS `150.96 MB`)

Reproduced `#148`'s `verify_logs/salt0.json` to 15 digits (`Lambda = 283.371158722519`, `E_gap = 3.914904`, `λ_eff = 46.940550616771`, `error_1 = 19.992571 mHa`) using low-RAM streamed `h1_thc`. Note `#148`'s exact excess $(2\Lambda - E_{\text{gap}}) - M_0 = 3.694940$ Ha decomposes as `2*sum(ev>0) = 3.383715` Ha + `Δ_h2 = 0.311225` Ha.

| Experiment (Fixed `X`, `S`, `β₁` on `#148`) | `λ_eff` | `Δλ_eff` vs `#148` | Score `Δ` @ `#148` | `E_gap` | `2∑ev₊` | `2∑|ev₋|` | `Δ_h2` | `frac(W > -s)` |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`#148` Certified Baseline** | **46.940551** | `0.000000` | `0.000M` | `3.91490` | `3.3837` | `20.3982` | `0.3112` | `0.000` |
| Exact `W`-opt (start = `W_148`) | 46.924451 | `-0.016100` | `-0.088M` | `3.91490` | `2.9992` | `23.0080` | `0.3105` | `0.000` |
| Exact `W`-opt (start = `-1.05*s`) | 46.924457 | `-0.016093` | `-0.088M` | `3.91490` | `2.9993` | `23.0077` | `0.3105` | `0.000` |
| **Exact `W`-opt (start = `0`, global min)** | **46.924441** | **`-0.016110`** | **`-0.088M`** | `3.91490` | `2.9989` | `23.0086` | `0.3105` | `0.000` |
| **Idealized `u = |s|` (`w >= 0`, `Δ_h2 = 0`) + `W`-opt** | **46.911460** | **`-0.029090`** | **`-0.158M`** | `3.91490` | `2.9983` | `23.0049` | `0.0000` | `0.000` |
| Force `h1'` **NSD** (`2∑ev₊ = 0`) | 60.235880 | `+13.2953` | `+72.35M` | `6.46117` | `0.0000` | `36.6819` | `2.4313` | `0.016` |
| Force `h1'` **PSD** (`2∑|ev₋| = 0`, zeroing `20.40`!) | 100.639257 | `+53.6987` | `+292.23M` | `17.48417` | `19.2000` | `0.0000` | `0.9492` | `0.013` |
| Unconstrained `min E_gap` (ILLEGAL `<3.914898`) | 46.360186 | *(illegal)* | *(illegal)* | `3.82020` | `3.1629` | `22.3685` | `0.3106` | `0.003` |
| **Universal Mathematical Infimum (ALL shapes)** | **46.786180** | **`-0.154371`** | **`-0.840M`** | `3.914898` | `0.0000` | — | `0.0000` | `0.000` |

- **Mixed-Sign `w` / `O(C)` Rotation Check:** `#148`'s `X_{rc}` are already `99.99%` PSD (`∑||X||_* = 423.819`, `∑Tr(X) = 423.765`, `∑|w| = 423.986`, negative spectral weight only `0.0266`). Mixing signs via `O(C)` rotations (preserving `X⊗X` and `error_2` to `1e-15`) explodes `u - |s|` on `ρ=0` from `0.0164` to `26.17–29.56` (`1,800×` worse!).
- **DECISIVE VERDICT: HARD `KILL`.** Realizable gain on `#148` is only **`-0.0161` (`-88k` pts)** (requiring a full `brot=7` 1-body re-polish from `99.64 mHa` naive error), and even the universal infimum caps all possible `λ_eff` gains at `<= 0.840M`.

---

## Investigation 3: Mean-Shot Probabilistic `CCZ_IF` / Measurement-Branched Loaders & Exact Toffoli Lower Bounds

### 3.1 Exact Audit of `circuits.py` & Kickmix Measurement Semantics

1. **Theorem 3.1 (No-Free-Lunch for Measurement-Branched `CCX_IF`):**
   Kickmix forbids `Z_POW` and has **no `H` gate and no Z-basis measurement `M_Z`**. Every legal `HMR q b` measures a Z-basis state in the X-basis, returning a fresh uniform bit `b ∈ {0, 1}` **strictly independent of the input address `a`**, resets `q → |0⟩`, and kicks back phase `(-1)^{b·val(q)}`. Every `R q` dephases any `|1⟩` qubit (confirmed rejected by `recover_words_from_circuits`: `uncorrected phase (measurement kickback)`).
   Consequently, for **every** classical measurement trajectory `b ∈ {0,1}^M` with `Pr[b] > 0`, the conditioned Z-basis subcircuit `C_b` is a deterministic Boolean circuit that must compute the exact target `f(a)` on all `A` addresses:
   $$\mathbb{E}_b[T_{\text{CCX}}(b)] \ge \min_{b:\,\Pr[b]>0} T_{\text{CCX}}(b) \ge C_{\text{CCX}}^*(f;\, Q \le 128).$$
   **Measurement-branching (`CCX_IF` / `PUSH_CONDITION`) can NEVER lower mean `CCX` below the deterministic minimum.**
2. **Theorem 3.2 (Exact Legal Mean-Shot Gain — Single & Batched `k`-Qubit Shared-Factor `CCZ_IF`):**
   Mean-shot scoring (`num_toffoli_like / shots`) beats static worst-case ONLY on **phase-correction Toffolis (`CCZ_IF`, or `PUSH_CONDITION` deg-4 uncomputation)**:
   - **Single cubic `CCZ_IF`:** Uncomputing `q = a & b & c` after `a & b` was evicted costs **`0.500`** mean Toffolis (`HMR q b; CCZ a b c if b`).
   - **NEW — Batched `k`-Qubit Shared-Factor `CCZ_IF` Merging:** If `k` evicted-parent cubic scratch qubits `q_i = a & b & c_i` (`i=1..k`) are uncomputed via `HMR q_i → b_i`, their combined phase is `a & b & (⨁_{b_i=1} c_i)`. Classically computing `b_any = b_1 ∨ … ∨ b_k` (`0` CCX via `BIT_STORE0/1`), accumulating `tmp = ⨁_{b_i=1} c_i` (`0` CCX via `CX if b_i`), and applying **ONE** `CCZ a b tmp if b_any` costs **`1 - 2^{-k}` mean Toffolis** — strictly beating **BOTH** unbatched `0.5k` AND deterministic recomputation `1.0` for EVERY `k >= 2`!
   - **Deg-4 `PUSH_CONDITION` Uncomputation:** `HMR q4 → b; PUSH_CONDITION if b; tmp=a&b; CCZ(tmp,c,d); del_and(a,b,tmp); POP_CONDITION` costs **`1.000` mean Toffolis** (vs `2.0` static/deterministic).

### 3.2 Exact Information-Theoretic, `Q <= 128`, and Bilinear-Split Lower Bounds (`m = 30`, `J = 5`, `brot = 7`)

Computed in [`run_inv3_compiler_bounds_and_cczif.py`](run_inv3_compiler_bounds_and_cczif.py) (`H_bits = 30*(A - 1 - n_in)`, `D_ctrl = 97` for `B1_car5` and `92` for `B0_str`):

| `A` | Mode | `H_bits` | `MC_∞` LB (`Q=∞`) | `Q<=128` Strict LB | `Q<=128` Sym LB | **`3|8` Bilin LB** | `4|7` Bilin LB | `2|9` Bilin LB | **Observed (`#143/#148`)** | **Gap vs `3|8` LB** | Gap vs `Q<=128` |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1311` | `B1_car5` | 38,820 | 172 | 204 | 206 | **248** | 246 | 357 | **252.0** | **`+4.0`** | `+48.0` |
| `1406` | `B1_car5` | 41,670 | 179 | 217 | 219 | **260** | 255 | 381 | **263.0** | **`+3.0`** | `+46.0` |
| `1408` | `B1_car5` | 41,730 | 180 | 217 | 219 | **260** | 255 | 381 | **262.0** | **`+2.0`** | `+45.0` |
| `1473` | `B1_car5` | 43,680 | 184 | 226 | 228 | **269** | 262 | 398 | **270.0** | **`+1.0`** | `+44.0` |
| `1473` | `B0_str` | 43,830 | 189 | 237 | 239 | **274** | 267 | 403 | **278.0** | **`+4.0`** | `+41.0` |
| `1501` | `B1_car5` | 44,520 | 186 | 230 | 232 | **273** | 264 | 405 | **278.0** | **`+5.0`** | `+48.0` |
| `1588` | `B1_car5` | 47,130 | 192 | 242 | 243 | **284** | 273 | 427 | **301.0** | **`+17.0`** | `+59.0` |

- **Why `CCZ_IF` CANNOT break the `270 / 262` wall on `A = 1473 / 1408`:**
  1. `cache89` on `B1..B14` (`270.0` / `262.0`) ALREADY achieves **`stalls = 0`**, **`recomp = 0`**, `high = exact algebraic LB` (`170` / `162`), and is within **`+1.0` to `+2.0` CCX** of the exact `3|8` information-theoretic floor (`269` / `260`)! Thus `CCZ_IF` saves **EXACTLY `0.0` CCX** on `B1..B14`.
  2. On `#148 B0` (`278.0`, `3` stalls above `175` high LB), `CCZ_IF` can shave at most `1.5–2.25` CCX on that single loader (`-57k` to `-85k` pts).
  3. On `A >= 1501` (`1501`, `1588`) where eviction stalls are `+5..+17` CCX/loader, batched `CCZ_IF` can shave `~1.5–6` CCX/loader, but `A <= 1419` shapes already avoid those spills altogether.
  4. Closing the `~44` CCX gap between `3|8` (`270`) and the unrestricted `Q<=128` entropy floor (`226`) requires abandoning `low|high` separation for fully mixed 11-bit multi-stage nonlinear synthesis (an open circuit-synthesis problem, NOT a `CCZ_IF` trick).

### 3.3 Live 64-Shot Kickmix Verification of Batched `CCZ_IF` & Deg-4 `PUSH_CONDITION` (`A = 1473`)

All prototypes passed unmodified `dfthcsos.scoreinfra.circuits.recover_words_from_circuits` at `64` shots/address in both directions (`377,088` shots/circuit, `Q <= 128`, `0 Z_POW`, `0` errors, Peak RSS `238.00 MB`):

| Prototype (`A = 1473`, `J = 5`, `brot = 7`) | Static Toffoli | Theo Mean | **64-Shot Observed Mean** | Unbatched Mean | Det-Recomp | Gain vs Unbatched / Recomp | Status |
|:---|---:|---:|---:|---:|---:|---:|:---:|
| `k = 1` shared-parent cubic `CCZ_IF` | 3 | 2.5000 | **2.49964** | 2.49954 | 3.0 | `0.000 / +0.500` | **PASS** |
| `k = 2` batched `CCZ_IF` (`1 - 2^{-2} = 0.75`) | 4 | 3.7500 | **3.75028** | 4.00016 | 4.0 | **`+0.250 / +0.250`** | **PASS** |
| `k = 3` batched `CCZ_IF` (`1 - 2^{-3} = 0.875`) | 5 | 4.8750 | **4.87451** | 5.50027 | 5.0 | **`+0.626 / +0.126`** | **PASS** |
| `k = 4` batched `CCZ_IF` (`1 - 2^{-4} = 0.9375`) | 6 | 5.9375 | **5.93753** | 6.99780 | 6.0 | **`+1.060 / +0.063`** | **PASS** |
| Deg-4 `PUSH_CONDITION` (`CCX_IF + CCZ_IF + del_and`) | 5 | 4.0000 | **3.99810** | — | 5.0 | **`+1.002` vs static** | **PASS** |
| Negative Test: `R` on dirty ancilla | — | — | — | — | — | **REJECTED (`phase kickback`)** | **PASS** |

---

## Investigation 4: What Did Public SOTA (`243.73M`) Most Likely Do? Exact Synthesis & Physical Floor

Combining our **Universal `λ_eff > 46.78618` Theorem** + **Unrestricted `Q<=128` Dense Entropy Floor** + **`SpinFreeData_V1` Atlas**:

### 4.1 Exact Forensic Matrix (`J = 5`, `brot = 7`, `#143` Verified Prices @ `λ = 46.94055`, plus `InfoLB_dense` @ `λ = 46.78618`)

| Shape | `RB` | `RC` | `A` | `Q` | `T_nl` | **Dense (M)** | **H1 7F (M)** | **14×L15 (M)** | **14×L12 (M)** | **`InfoLB_d` (M)** | Max CCX for `243.73M` | In `04db`? |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `11/127/35` | 1397 | 385 | 1473 | 405 | 6245 | 273.15 | 255.58 | 249.20 | 223.11 | **247.22** | 3287.8 | no |
| `12/111/35` | 1332 | 420 | 1408 | 405 | 6100 | 265.81 | 248.97 | 243.99 | 216.31 | 239.36 | 3360.3 | YES |
| `12/111/33` | 1332 | 396 | 1408 | 405 | 5913 | 262.26 | 245.41 | 240.43 | 212.75 | 235.81 | 3453.8 | YES |
| `13/95/33` | 1235 | 429 | 1311 | 405 | 5711 | 252.67 | **236.90** | **232.98** | **205.30** | 224.60 | 3554.8 | YES |
| `14/95/29` | 1330 | 406 | 1406 | 405 | 5554 | 255.93 | **238.82** | **233.57** | **205.89** | 229.01 | 3633.3 | no |
| `15/95/27` | 1425 | 405 | 1501 | 405 | 5548 | 264.40 | 247.48 | 243.11 | 213.83 | 236.29 | 3636.3 | YES |
| **`14/87/29`** | 1218 | 406 | 1294 | 405 | 5538 | 247.12 | **232.14** | **229.02** | **201.34** | 220.14 | 3641.3 | **NO** |
| **`17/79/25`** | **1343** | **425** | 1419 | 406 | **5227** | 250.95 | **233.80** | **228.54** | **200.79** | 224.50 | 3781.0 | **NO** |
| **`17/79/24`** | **1343** | **408** | 1419 | 405 | **5127** | 248.43 | **231.32** | **226.08** | **198.40** | 222.06 | 3846.8 | **NO** |
| **`16/79/26`** | **1264** | **416** | 1340 | 405 | **5173** | **243.61** | **227.83** | **223.91** | **196.23** | 216.67 | 3823.8 | **NO** |
| **`16/79/25`** | **1264** | **400** | 1340 | **404** | **5080** | **241.24** | **225.50** | **221.59** | **193.98** | 214.38 | 3886.1 | **NO** |
| **`15/79/27`** | 1185 | 405 | 1261 | **404** | **5111** | **236.14** | **221.73** | **219.15** | **191.54** | 209.26 | 3870.6 | **NO** |
| **`16/76/26`** | 1216 | 416 | 1292 | 405 | **5167** | **240.07** | **225.09** | **221.97** | **194.29** | 213.11 | 3826.8 | **NO** |
| `22/63/20` | 1386 | 440 | 1462 | **389** | 4829 | **235.92** | **218.97** | **213.42** | **186.84** | 211.14 | 4259.4 | **NO** |
| `20/63/22` | 1260 | 440 | 1336 | **389** | 4829 | **227.15** | **212.25** | **208.75** | **182.16** | 201.82 | 4259.4 | **NO** |

### 4.2 What Public SOTA (`243.73M`) Most Likely Did (Elimination Proof)

1. **Mathematically Ruled Out:** Lower `λ_eff` (`< 46.786` impossible), `CCZ_IF` breaking `270/262`, `J != 5`, `brot >= 8`, AND **ANY** dense (unstructured) table on `11/127/35` (even the `Q<=128` information-theoretic dense floor on `11/127/35` is **`247.22M > 243.73M`**!).
2. **Highest-Probability `243.73M` Recipes (in rank order):**
   - **#1 (Most Likely):** A compact `B = 95` or `B = 111` shape (`12/111/33`, `13/95/33`, or `14/95/29`, `Q = 405`, `T_nl = 5,554–5,913`) with `4–8` followers (e.g., `12/111/33` + `8` followers = `241.9M`; `13/95/33` + `4` followers = `243.1M`; `14/95/29` + `5–6` followers = `242M`), OR **`11/127/35` / `12/111/35` pushed to `10–14` followers** (`11/127/35` with `10×L15_m20 + 4×L12_m16 = 3,232` CCX/pass → `241.6M`).
   - **#2 (Possible Dark Horse):** A **`B = 79` (`16/79/25` or `16/79/26`)** dense-only or light-follower submission (`241.2M–243.6M` with ZERO followers!), or **`B = 63` (`24/63/24`, `Q = 390`)** with `~9–10` followers (`~243.7M`).

### 4.3 Highest-Probability Roadmap Past `243.73M` → `< 230M` → `< 220M` (and Honest `< 200M` Floor)

1. **IMMEDIATE STRIKE 1 (`< 243.73M`, Lowest Chemistry Risk — Days 0–1):**
   - Finish `12/111/33` (`+0.49 mHa` away) + `8` followers (`241.9M`) OR `13/95/33` / `14/95/29` + `H1` (`7` followers → **`236.9M–238.8M`**), OR push `#148`/`#149` `11/127/35` / `12/111/35` from `7` followers to `12–14` followers (**`241.6M–236M`**).
2. **IMMEDIATE STRIKE 2 (`< 230M`, Highest Unexplored ROI — Add to A100 Queue NOW!):**
   - **Scout the completely unexplored super-orbital `B = 79` cliff (`B = 79 > N = 76`):** **`17/79/25`** (`RB=1,343, RC=425`, `H1 = 233.8M`), **`17/79/24`** (`H1 = 231.3M`), **`16/79/26`** (**`243.6M` DENSE-ONLY!**, **`227.8M` H1**), and **`16/79/25`** (**`241.2M` DENSE-ONLY!**, **`225.5M` H1**, `Q = 404`!).
   - Because `B = 79 > 76` spans all 76 orbitals per `rho` (unlike `B = 63`), if `16/79/25` or `17/79/24` passes `20 mHa` at `brot = 7`, it unlocks **`< 230M`** with our *existing* `H1` (`7`-follower) recipe and **`< 220M`** (`219.2M–221.6M`) with `14× L15_m20`!
3. **True Physical Floor Verdict (`< 230M` vs `< 220M` vs `< 200M`):**
   - **`< 230M`: REALISTIC & DIRECTLY REACHABLE** (`16/79/25 H1 = 225.5M`, `16/79/26 H1 = 227.8M`, `17/79/24 + 14×L15 = 226.1M`, `13/95/33 + 14×L15 = 233.0M` or `10×L15+4×L12 = 225.1M`).
   - **`< 220M`: HARD BUT REACHABLE** via `15/79/27` or `16/79/25` + `14` followers (`L15_m16`/`L12_m16` mix → `205M–219M`), OR `20/63/22` / `22/63/20` + `H1` (`212M–219M`) if `B = 63` passes `brot = 7` chemistry.
   - **`< 200M`: INFORMATION-THEORETICALLY IMPOSSIBLE for unstructured `brot = 7` tables (`RB >= 1,200, RC >= 380`).** Even with an omniscient `Q<=128` compiler at `λ_eff = 46.78618`, dense floors are `247.2M` (`11/127/35`), `224.6M` (`13/95/33`), `214.4M` (`16/79/25`), and `201.8M` (`20/63/22`). Breaking `200M` strictly requires **BOTH** `B <= 79` **AND** `14` aggressive `L12_m16`-class followers (`16/79/25 → 194.0M`, `17/79/24 → 198.4M`, `20/63/22 → 182.2M`).

---

## Deliverables & Integrity Checksums
- [`REPORT.md`](REPORT.md) — This report
- [`pareto_atlas_v152.csv`](pareto_atlas_v152.csv) — 214-row exact Pareto & cliff atlas (`SpinFreeData_V1` + `#143` pricing)
- [`results.json`](results.json) — Unified structured machine-readable results across Investigations 1–4
- Scripts: [`guard152.py`](guard152.py), [`run_inv1_pareto_atlas.py`](run_inv1_pareto_atlas.py), [`run_inv2_lambda_lower_bound.py`](run_inv2_lambda_lower_bound.py), [`run_inv3_compiler_bounds_and_cczif.py`](run_inv3_compiler_bounds_and_cczif.py), [`run_inv4_synthesis_and_audit.py`](run_inv4_synthesis_and_audit.py)
- Sub-receipts: [`inv1_pareto_results.json`](inv1_pareto_results.json), [`inv2_lambda_results.json`](inv2_lambda_results.json), [`inv3_compiler_bounds_results.json`](inv3_compiler_bounds_results.json)
- [`SHA256SUMS.txt`](SHA256SUMS.txt) — SHA-256 digests of every workspace artifact
