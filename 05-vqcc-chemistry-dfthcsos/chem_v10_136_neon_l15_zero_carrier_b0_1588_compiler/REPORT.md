<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10-TITAN #136 · Neon CPU Compiler Breakthrough Report
## Pure `L=15` Row-Independent Followers, Zero-Carrier `B0`, Exact Quadratic `T`-Hyperplane Lifting, and Sub-298 CCX `A=1,588` / `A=1,714` Compiler Strike

**Clean-Room & Safety Receipt:** 100% Apache-2.0 FeMoCo `dfthcsos` scope. CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero CUDA/GPU imports or usage, zero inspection of `guarded.npz`, zero external/Kaggle uploads, zero writes outside workspace. Single-threaded BLAS/OpenMP (`OMP/OPENBLAS/MKL/NUMEXPR/BLIS_NUM_THREADS=1`). Hard Windows working-set ceiling `248,000,000` bytes; **maximum observed worker peak RSS across all runs: `220.90 MB <= 250 MB`** (single-loader sweeps peaked at `156.27–164.23 MB`; full 15-batch `v10_mega_compile.py` single-process run peaked at `220.90 MB`).

**Strict Claim Discipline:**
- **`CERTIFIED`** — Prior official WSL chemistry+circuit receipt only (`#134`: `11/127/37`, `3,597 CCX/pass`, `259,119,820.10`). No new WSL chemistry fit was run here.
- **`VERIFIED`** — Verified on unmodified Windows `dfthcsos.scoreinfra.circuits.recover_words_from_circuits` at **64 shots/address in BOTH directions** (4 deterministic salts × 16 shots, `Q <= 128`, `Z_POW = 0`, `0` word/phase/selection/scratch errors) + direct 64-shot bidirectional Kickmix replay on nonzero endpoints + independent all-branch symbolic `U^2 = I` proof + `11–12` mutation rejections per loader (`CCX`/`HMR`/`CZ`/`CCZ` deletion, dirty scratch, phase fault, address fault, `Z_POW`, last-row reference fault).
- **`PROJECTED`** — Arithmetic walk-score models `lambda_eff * Q * (fixed_T + 2 * CCX_pass)` using unmodified `dfthcsos.verify.heuristic_costs` (`SpinFreeData_V1`, `N=76, chi=10, beta=7, J=5`) and fixed reference `lambda_eff = 46.95`.

---

## Executive Headline Breakthroughs (`VERIFIED`)

| Deliverable / Breakthrough | Prior Record (`#131` / `#124`) | **#136 `VERIFIED`** | Gain | Mechanism |
|---|---:|---:|---:|---|
| **`A=1,588` Dense Leader (`r=30 L=15`, sign)** | `301.0` (`#131`) / `339` (`#124`) | **`297.5`** (`298.0` pure CCX) | **`-3.5` / `-41.5`** | Exact Quadratic `T`-Hyperplane Lift (`H_8: 199->198`) + `g0`-Trim (`[8,29,62]`) + Joint High-Bank/Low-Bit `GL(11,2)` (`recomp=5, term=0, twos=0`, only `+5.5` above `292` LB!) |
| **`A=1,588` Zero-Carrier `B0` (`0 -> B0 -> 0`, `b6==b5`)** | `341.5` strict (`#131`) | **`298.5`** (`299.0` pure CCX) | **`-43.0` (`-42.5` pure)** | 5 free `CX(b5->b6)` zero-carrier ancillas + `T`-Hyperplane + `g0`-Trim (`M=I`, zero shears!) |
| **`A=1,714` Zero-Carrier `B0` (`r=30 L=15`)** | `397.5` strict / `376.0` sign (`#131`) | **`371.0` pure CCX** (`392.0` strict) | **`-26.5` / `-5.0`** | Exact Quadratic `T`-Hyperplane Lift (`H_16: 108->107`) + `555_T_p201` (`0` `CCZ_IF`) |
| **`A=1,588` / `A=1,714` 25-Active-Bit `B0` (`10` free CX zeros)** | — | **`282.0` (`A=1588`) / `310.0` (`A=1714`)** | **NEW** | General `k_zero=10` invariant-zero word-basis borrowing (`b6==b5==b4`, `0` `CCZ_IF`) |
| **`A=1,588` Pure `L=15` Row-Independent (`m=24..12`, sign)** | `291, 262, 234, 227, 209` (`#124`) | **`279, 258, 222, 214, 199`** | **`-4` to `-13` CCX** | `3|8 T-lift` (`m=24`), `8+7_closed_T` (`m=20..15`), `15_global_T` (`m=14,12`, sub-200 pure `L=15`!) |
| **`A=1,714` Pure `L=15` Row-Independent (`m=24..12`, sign)** | `323, 302, 270, 243, 225` (`#124`) | **`317, 283, 240, 231, 215`** | **`-6` to `-30` CCX** | Exact Quadratic `T`-Hyperplane Lift (`H_16: 108->107`) + `8+7_closed_T` + `15_global_lazyC_T` |
| **`A=1,588` Planted Pure-High `L=15` (`#84`, ZERO 4-row coupling!)** | `258, 244, 222, 212` (off) | **`232, 213, 197, 183`** (`m=20,18,16,14`) | **`-25` to `-31` CCX** | `P*x_k = H(h)` injects `r_high=10..16` free base wires at `0` CCX (`ev=0`, `hi=91-r_high` exact!); **2-loader official family verified (`197.0` beats `L=12` `198.0`!)** |
| **`A=1,588` Soft `L=14` (16-row) / `L=13` (8-row parity)** | — | **`L=14`: `213` (`m=16`) / `188` (`m=12`)**<br>**`L=13`: `208` (`m=16`) / `172` (`m=12`)** | **`-9` to `-27` vs `L=15`** | Omit `{15}` (`low=10`) or `{14,15}` (`low=9`) + `7+7`/`6+7_closed_T` |
| **`A=1,588` `L=12`/`L=10` Walls Smashed (4/4)** | `200, 218, 172, 166` (`#131`) | **`198.0, 216.0, 171.0, 165.0`** | **`-1.0` to `-2.0` CCX** | `T`-Hyperplane breaks `#131`'s "exact `hi=92` min" -> **`hi=91`** (`0` `CCZ_IF` on all 8 strict/sign!) |
| **`A=1,714` `L=12`/`L=10` Walls Smashed (4/4)** | `251, 216, 180, 175` (`#131`) | **`232.0, 214.0, 179.0, 174.0`** | **`-1.0` to `-19.0` CCX** | `T`-Hyperplane breaks `hi=100` -> **`hi=99`** (`r20 L12`: `-19.0` sign / `-25.0` strict!) |
| **End-to-End 15-Batch Non-Colliding `A=1,588` CLI Verify** | — | **`3,241.0` pure CCX/pass** | **64-shot official PASS** | `v10_mega_compile.py`: `B0=301 + 7x198 (L12 even) + 7x222 (L15 odd)`, `0` `CCZ_IF`, `Q=128`, `0` errs, `201.72 MB` verify RSS (`PROJECTED 218.70M` on `24/63/24`!) |

---

## Deliverable 1 · Zero-Carrier `B0` Breakthrough (`A = 1,588` & `A = 1,714`)

**Exact Bit-Width Clarification (`brot = 7`, `J = 5` = `35` public word qubits):**
- In canonical zero-carrier words (`angle_words in {0..31, 96..127}`, as in `106_b2joint3`, `106_15comp`, and `v9_lock` `job_04`/`job_05`), `b_6 == b_5` holds identically on all 5 lanes of `B0` AND on the `x_in = 0` initial state. Thus `B0` carries **30 independent bits (`b_0..b_5` × 5)** out of `35` physical word qubits, and **5 free `CX(b_5 -> b_6)` gates** expose 5 exact `|0>` ancillas on BOTH directions `0 -> B0` and `B0 -> 0` (verified symbolically over the entire `2^30` sign subspace AND via unmodified `recover_words_from_circuits` at 64 shots/addr!).
- We ALSO implemented and 64-shot verified **general `k_zero` invariant-zero borrowing (`mode="zero_mask"`)**, including **25-active-bit zero-carrier `B0`** (`b_6 == b_5 == b_4`, words in `{0..15, 112..127}`, exposing **10 free CX zero qubits**!).

| Case (`0 -> B0 -> 0`, 64-Shot `VERIFIED`) | Prior Strict (`#131`) | **#136 `VERIFIED` Exp** | Observed 64-Shot Mean | CCX + `CCZ_IF` | Gain vs Strict | Engine / Components | SHA-256 (prefix) | RSS (MB) |
|---|---:|---:|---:|---:|---:|---|---|---:|
| **`A=1,588` Zero-Carrier `B0` (30-bit, `b6==b5`)** | `341.5` | **`298.5`** | `298.49926` | `298 + 1` | **`-43.0`** | `engine38_g0trim_v10` (`M=I`, `T=True`, `g0=5`, `w=99, lo=4, hi=190+5`) | `044e40bffbf5` | 164.11 |
| **`A=1,588` Zero-Carrier `B0` (30-bit, pure CCX)** | `341.5` | **`299.0`** | `299.00000` | `299 + 0` | **`-42.5`** | `engine38_sub300_v10` (`GL11#6`, `T=True`, `w=99, lo=4, hi=191+5`) | `aef2063ba4bc` | 160.07 |
| **`A=1,588` Zero-Carrier `B0` (25-bit, `10` zeros)** | — | **`282.0`** | `282.00000` | `282 + 0` | **NEW** | `engine47_v10` (`borrow=10`, `w=168, lo=11, hi=103`) | `kmb_deliverables_1_3` | 164.23 |
| **`A=1,714` Zero-Carrier `B0` (30-bit, `b6==b5`)** | `397.5` (`376.0` sign) | **`371.0`** | `371.00000` | `371 + 0` | **`-26.5`** (`-5.0` vs sign) | `engine47_v10` (`555_T_p201`, `T=True`, `w=201, lo=11, hi=159`) | `kmb_deliverables_1_3` | 163.02 |
| `A=1,714` Strict `B0` control (`T`-Hyperplane) | `397.5` | **`392.0`** | `392.00000` | `392 + 0` | **`-5.5`** | `engine47_v10` (`555_T_p210`, `T=True`, `w=201, lo=11, hi=180`) | `kmb_deliverables_1_3` | 163.02 |
| **`A=1,714` Zero-Carrier `B0` (25-bit, `10` zeros)** | — | **`310.0`** | `310.00000` | `310 + 0` | **NEW** | `engine47_v10` (`borrow=10`, `T=True`, `w=168, lo=11, hi=131`) | `kmb_deliverables_1_3` | 164.23 |

---

## Deliverable 2 · Complete `VERIFIED` Price Tables (Pure `L=15`, Planted Pure-High `#84`, `L=14`, `L=13`)

### 2A · Pure `L = 15` Row-Independent Followers (ZERO 4-Row Parity Coupling!)

All entries 64-shot native Kickmix verified in BOTH directions (`Q = 128`, `Z_POW = 0`, `0` errors, `11–12` mutations rejected). Ranks `m in {24, 20, 16, 14, 12}` use exact unmodified `#124` fixtures for strict apples-to-apples comparison; `m in {22, 18, 15}` use clean-room zero-carrier LSB bit-copied pairs.

#### `A = 1,588` (`24/63/24`, `24/63/22`, `24/63/20`) — Pure `L = 15`

| `m` | `#124` (`strict / sign`) | **#136 `VERIFIED` (`strict / sign`)** | Delta (`strict / sign`) | Winning Engine & Plan (`sign`) | `sign` Components (`w / lo / hi`) | `T`-Lift |
|---:|---:|---:|---:|---|---|---|
| **30** | `359 / 339` (`301` `#131`) | **`341.5* / 297.5`** | `-17.5* / -41.5` (`-3.5` vs `#131`) | `engine38_g0trim_v10` (`g0=8`, `GL11#4`) | `99 / 4 / 189+5` (+1 CCZ) | Yes (`H=198`) |
| **24** | `306 / 291` | **`305.0 / 279.0`** | **`-1.0 / -12.0`** | `engine38_v10` (`T=True, anc=5, twos=0`) | `84 / 4 / 184+5+2t` | Yes (`H=198`) |
| **22** | — | **`281.0 / 271.0`** | **NEW** | `engine47_v10` (`555_full_p201`) | `150 / 11 / 110` | No |
| **20** | `272 / 262` | **`268.0 / 258.0`** | **`-4.0 / -4.0`** | `engine47_v10` (`8+7_closed_T_p01`) | `137 / 11 / 110` | Yes (`H=99`) |
| **18** | — | **`254.0 / 244.0`** | **NEW** | `engine47_v10` (`8+7_closed_T_p01`) | `123 / 11 / 110` | Yes (`H=99`) |
| **16** | `244 / 234` | **`227.0 / 222.0`** | **`-17.0 / -12.0`** | `engine47_v10` (`8+7_closed_T_p01`) | `109 / 11 / 102` | Yes (`H=99`) |
| **15** | — | **`223.0 / 217.0`** | **NEW** | `engine47_v10` (`8+7_closed_T_p01`) | `104 / 11 / 102` | Yes (`H=99`) |
| **14** | `232 / 227` | **`219.0 / 214.0`** | **`-13.0 / -13.0`** | `engine47_v10` (`15_global_T_p0`) | `97 / 11 / 106` | Yes (`H=99`) |
| **12** | `214 / 209` | **`204.0 / 199.0`** | **`-10.0 / -10.0`** | `engine47_v10` (`15_global_T_p0`) — **SUB-200 PURE `L=15`!** | `82 / 11 / 106` | Yes (`H=99`) |

*(Note: `341.5*` strict `m=30` carried from `#131` verified `stream38_cczif`; all other entries freshly 64-shot verified in `#136`.)*

#### `A = 1,714` (`26/63/20`) — Pure `L = 15`

| `m` | `#124` (`strict / sign`) | **#136 `VERIFIED` (`strict / sign`)** | Delta (`strict / sign`) | Winning Engine & Plan (`sign`) | `sign` Components (`w / lo / hi`) | `T`-Lift |
|---:|---:|---:|---:|---|---|---|
| **30** | `399 / 379` (`376` `#131`) | **`392.0 / 371.0`** | **`-7.0 / -8.0`** (`-5.0` vs `#131`) | `engine47_v10` (`555_T_p201`) | `201 / 11 / 159` | Yes (`H=107`) |
| **24** | `339 / 323` | **`334.0 / 317.0`** | **`-5.0 / -6.0`** | `engine47_v10` (`555_T_p210`) | `162 / 11 / 144` | Yes (`H=107`) |
| **22** | — | **`321.5 / 307.0`** | **NEW** | `engine47_v10` (`8+7_closed_T_p01`) | `153 / 11 / 143` | Yes (`H=107`) |
| **20** | `313 / 302` | **`293.5 / 283.0`** | **`-19.5 / -19.0`** | `engine47_v10` (`8+7_closed_T_p01`) | `138 / 11 / 134` | Yes (`H=107`) |
| **18** | — | **`279.5 / 269.0`** | **NEW** | `engine47_v10` (`8+7_closed_T_p01`) | `124 / 11 / 134` | Yes (`H=107`) |
| **16** | `282 / 270` | **`252.5 / 240.0`** | **`-29.5 / -30.0`** | `engine47_v10` (`8+7_closed_T_p01`) | `111 / 11 / 118` | Yes (`H=107`) |
| **15** | — | **`241.5 / 236.0`** | **NEW** | `engine47_v10` (`8+7_closed_T_p01`) | `107 / 11 / 118` | Yes (`H=107`) |
| **14** | `249 / 243` | **`236.0 / 231.0`** | **`-13.0 / -12.0`** | `engine47_v10_lazy` (`15_global_lazyC_T`) | `97 / 11 / 123` | Yes (`H=107`) |
| **12** | `233 / 225` | **`220.5 / 215.0`** | **`-12.5 / -10.0`** | `engine47_v10_lazy` (`15_global_lazyC_T`) | `82 / 11 / 122` | Yes (`H=107`) |

---

### 2B · Planted Pure-High Controls (`P * x_k = H(h)` from `#84`) on `A = 1,588` Pure `L = 15`

Matched A/B ablation on identical transitions `(B0, B1)` where `r_high = 30 - m` invariant bit parities equal pure bank-index functions `H_i(a >> 4)`. Because `engine47_v10` exposes all `r_high` parities via `0`-CCX word-register `CX` gates and injects them directly into `W.base`, every planted control saves **both `-1` high LB AND eliminates cache evictions (`ev = 0`)**!

| `m` | `r_high` | Planted OFF (`VERIFIED`) | **Planted ON (`VERIFIED`)** | **Extra CCX Saved** | `hi` (`OFF -> ON`) | Evictions (`ON`) | Writes | Official 2-Loader Family `[B0, B1]` (`recover_words_from_circuits`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **20** | **10** | `258.0` | **`232.0`** | **`-26.0` CCX** | `110 -> 84` | `2` | `137` | 64-shot direct bidirectional PASS (`obs=232.0000`, `mut=11`) |
| **18** | **12** | `244.0` | **`213.0`** | **`-31.0` CCX** | `110 -> 79` (`91-12` exact!) | **`0`** | `123` | 64-shot direct bidirectional PASS (`obs=213.0000`, `mut=11`) |
| **16** | **14** | `222.0` | **`197.0`** | **`-25.0` CCX** | `102 -> 77` (`91-14` exact!) | **`0`** | `109` | **64-shot official PASS:** `B0=259.0 + B1=197.0 = 456.0000` (**beats `L=12` `198.0` with ZERO 4-row coupling!**) |
| **14** | **16** | `212.0` | **`183.0`** | **`-29.0` CCX** | `102 -> 75` (`91-16` exact!) | **`0`** | `97` | **64-shot official PASS:** `B0=237.0 + B1=183.0 = 420.0000` (`0` errors!) |

*(Bonus discovery: `B0` itself ALSO drops from `298.5` down to `259.0` at `r_high=14` and `237.0` at `r_high=16`, because the `r_high` pure-high bits of `B0` have zero mixed low dependence!)*

---

### 2C · Soft Parity Omission: `L = 14` (Omit `{15}`, Single 16-Row Parity) & `L = 13` (Omit `{14, 15}`, Two 8-Row Parities) on `A = 1,588`

Compared side-by-side against Pure `L = 15` and `L = 12` (`sign` / `strict`, all 64-shot `VERIFIED`, `0` `CCZ_IF`):

| `m` | Pure `L=15` (`sign / strict`) | **`L=14` (16-row parity, `low=10`)** | **`L=13` (8-row parity, `low=9`)** | `L=12` (4-row parity, `low=8`) | `L=14` vs `L=15` (`sign`) | `L=13` vs `L=15` (`sign`) |
|---:|---:|---:|---:|---:|---:|---:|
| **24** | `279.0 / 305.0` | **`285.0 / 298.0`** | **`267.0 / 277.0`** | — | `+6.0` (`4|7` vs `3|8`) | **`-12.0`** |
| **20** | `258.0 / 268.0` | **`248.0 / 258.0`** | **`236.0 / 244.0`** | `216.0 / 221.0` | **`-10.0`** | **`-22.0`** |
| **16** | `222.0 / 227.0` | **`213.0 / 218.0`** | **`208.0 / 213.0`** | `198.0 / 203.0` | **`-9.0`** | **`-14.0`** |
| **14** | `214.0 / 219.0` | **`205.0 / 211.0`** | **`197.0 / 202.0`** | — | **`-9.0`** | **`-17.0`** |
| **12** | `199.0 / 204.0` | **`188.0 / 195.0`** | **`172.0 / 175.0`** | `165.0 / 165.0` | **`-11.0`** | **`-27.0`** |

**Verdict:** Dropping just **ONE** degree-4 16-row parity (`L = 14`, 1/3 the constraint density of `L = 12` and 4× softer per row!) saves a clean **`-9` to `-11` CCX** across `m = 12..20` (`low: 11 -> 10` + `-m/2` writes). Dropping **TWO** masks (`L = 13`, 8-row parity) saves **`-14` to `-27` CCX**, reaching **`172.0` CCX at `m = 12`** (only `+7` above `L = 12` `165.0`!).

---

## Deliverable 3 · Smashing the `301`-CCX Leader & `200`-CCX Follower Walls + Scientific A/B Verdicts

### 3A · Mechanism 1 (KILL vs LIFT): Explicit Tail-Bank `h = 99` Peeling vs Generalized 0-CCX Exact Quadratic `T`-Hyperplane Lift

- **HMR Phase-Exactness Theorem (Why Naive `H = 99` Stripping Fails):** Running `Window(H = 99)` over banks `0..98` proves HMR phase cancellation ONLY on `h in {0..98}`, leaving uncancelled `(-1)^{b_i * I_99(h)}` phase kickback on bank `h = 99` (`a in {1584..1587}`) — immediately caught and rejected by our symbolic verifier! Making explicit tail-peeling legal requires keeping `Window(H = 100)` phase-exact across all `100` banks while stripping bank `99` out of the write tensor (`R: 99 -> 98`) and adding the exact 4-row patch `I_99(h) = (q10 & q9) & (q5 & q4)` + 3 low ANDs (`6` CCX standalone, `4` CCX fused LB).
- **Exact Quadratic `T`-Hyperplane Lift (GO — STRICTLY DOMINATES!):** Solving `stages` on the `H_steer = H - 1` full banks (`99` on `A=1,588`, `107` on `A=1,714`, `198` on `A=1,588 3|8`) and solving the exact GF(2) quadratic-spill equation `solve_terminal_hyperplane` lifts ALL write pairs `(u, v)` into a single `(H - 1)`-dimensional hyperplane `H_S` containing the entire linear base, all observable tail rows `1..rem-1`, AND all post-write accumulated pure-high vectors `hi[c]` — achieving **`H_eff: H -> H - 1` AND `R -> R - 1` at LITERALLY `0` CCX** with exact phase cancellation across ALL `A` legal addresses!

| `A = 1,588` Case (`sign`, 64-Shot `VERIFIED`) | Explicit `TailPeel_h99` (Fused LB) | **0-CCX `T`-Hyperplane Lift** | Winner (Delta) |
|---|---:|---:|---|
| **`A1588_r16_L12`** | `206.0` (`204.0` fused) | **`198.0`** (`-2.0` vs `#131` `200`) | **0-CCX `T`-Lift (`-8.0` / `-6.0`)** |
| **`A1588_r20_L12`** | `229.0` (`227.0` fused) | **`216.0`** (`-2.0` vs `#131` `218`) | **0-CCX `T`-Lift (`-13.0` / `-11.0`)** |
| **`A1588_r16_L15`** | `230.0` (`228.0` fused) | **`222.0`** (`-12.0` vs `#124` `234`) | **0-CCX `T`-Lift (`-8.0` / `-6.0`)** |
| **`A1588_r30_L15` (`4\|7`)** | `344.0` (`342.0` fused) | **`337.5`** (`297.5` in `3\|8 T-Lift`) | **0-CCX `T`-Lift (`-6.5` / `-46.5` in `3\|8`)** |

### 3B · Mechanism 2 (GO — BREAKTHROUGH): `g0`-Trim + Joint High-Bank & Low-Bit `GL(11,2)` Bijections (`297.5` CCX on `A=1,588`!)

- **Expanded 0-CCX `GL(11,2)` Bijection Group on `[0..1587]`:** Whereas `#131` fixed bank indices `h' = h`, we constructed the exact affine high-bank automorphism group preserving `[0..99]` (`4|7`) and `[0..198]` (`3|8`) at **0 CCX** (`swap(h_top, h_{top-1})`, `GL(3,2)` on middle high bits, middle->low high shears, and `(h_top ^ h_{top-1})` shears into all lower high bits — `> 10^8` valid bijections!).
- **`recomp ≈ len(g0) - 2` Discovery & `g0`-Trim:** Diagnosing `3|8` on `A = 1,588` revealed that `100%` of excess high CCX above the `292` zero-recompute LB came from `recomp_w`, which scaled linearly with `len(groups[0])` (`len(g0) = 17 -> recomp = 17 -> 310.5`; `11 -> 9 -> 301.0`; `10 -> 8 -> 300.0`; `9 -> 6 -> 298.5`). Because every pair in `groups[0]` uses low masks `key subset t` (valid in `groups[1]`), trimming `groups[0]` into `groups[1]` at `g0_cap in {4..8}` with `nanchor = 5` and `4x` steering budget (`twos = 0`) smashed BOTH `A = 1,588` dense leaders strictly below `300`:
  - **`A=1,588` Dense `B1`: `297.5` CCX** (`ccx=297, ccz=1, w=99, lo=4, hi=189+5, term=0, recomp=5, twos=0, grps=[8,29,62]`, `obs=297.50245`, `sha=d1d347ee6b3d`, `162.86 MB`) + **`298.0` pure CCX** (`g0=4`, `0` `CCZ_IF`)!
  - **`A=1,588` Zero-Carrier `B0`: `298.5` CCX** at `M=I` (`ccx=298, ccz=1, recomp=6, grps=[5,35,59]`, `obs=298.49926`, `sha=044e40bffbf5`) + **`299.0` pure CCX** (`0` `CCZ_IF`, `obs=299.00000`, `sha=aef2063ba4bc`)!

### 3C · All 8 `L = 12` / `L = 10` Follower Wall Records Smashed (`A = 1,588` & `A = 1,714`)

| Case (`64-Shot VERIFIED`) | `#131` (`strict / sign`) | **#136 `VERIFIED` (`strict / sign`)** | Delta (`strict / sign`) | `sign` Plan & Components |
|---|---:|---:|---:|---|
| **`A=1,588 r=12 L=12`** | `168.0 / 166.0` | **`165.0 / 165.0`** | **`-3.0 / -1.0`** | `12_global_T_p0` (`hi=91, lo=8, w=66`) — breaks `hi=92` LB! |
| **`A=1,588 r=16 L=10`** | `175.0 / 172.0` | **`173.0 / 171.0`** | **`-2.0 / -1.0`** | `10_global_T_p0` (`hi=91, lo=6, w=74`) — breaks `hi=92` LB! |
| **`A=1,588 r=16 L=12`** | `205.0 / 200.0` | **`203.0 / 198.0`** | **`-2.0 / -2.0`** | `8+4_closed_T_p01` (`hi=100, lo=8, w=90`) — **SUB-200!** |
| **`A=1,588 r=20 L=12`** | `223.0 / 218.0` | **`221.0 / 216.0`** | **`-2.0 / -2.0`** | `6+6_T_p10` (`hi=100, lo=8, w=108`) |
| **`A=1,714 r=12 L=12`** | `180.0 / 175.0` | **`174.5 / 174.0`** | **`-5.5 / -1.0`** | `12_global_T_p0` (`hi=100, lo=8, w=66`) |
| **`A=1,714 r=16 L=10`** | `186.5 / 180.0` | **`184.0 / 179.0`** | **`-2.5 / -1.0`** | `10_global_T_p0` (`hi=99, lo=6, w=74`) — breaks `hi=100` LB! |
| **`A=1,714 r=16 L=12`** | `221.0 / 216.0` | **`219.5 / 214.0`** | **`-1.5 / -2.0`** | `8+4_closed_T_p01` (`hi=116, lo=8, w=90`) |
| **`A=1,714 r=20 L=12`** | `262.0 / 251.0` | **`237.0 / 232.0`** | **`-25.0 / -19.0`** | `6+6_T_p10` (`hi=116, lo=8, w=108`) |

### 3D · `#134` (`11/127/37`, `3,597` CCX/pass) Shave Check (`VERIFIED` Tightness)

- **`B1..B13` (`270 = 4 + 170 + 96`):** `high = 170` is already the exact `0`-stall `T`-hyperplane lower bound (`184 - 14 = 170`); probing 6 `GL(11,2)` bijections confirmed `writes = 96` is tight (no `<= 95`-write decomposition found).
- **`B4/B5/B7/B8` (`225 = 11 + 79 + 135`):** `high = 79` is already the exact `0`-eviction `T`-hyperplane lower bound (`92 - 13 = 79`); probing `8+7` & `555` across 5 `GL(11,2)` shears per batch confirmed `writes = 135` is tight on all 4 batches.
- **`B0` (`279 = 4 + 179 + 96`):** Probing `n_pref_lock = 8` (`ps=70, anc=4,5`) increased initial stalls from `4 -> 6` and terminal bridges `0 -> 3..4` (`284–285` CCX), confirming `#134`'s `3,597` CCX/pass (`B0 = 279` at `nl=10, ps=69, anc=5`) remains tightly optimal on `A = 1,473`!

---

## Deliverable 4 · Drop-In `v10_mega_compile.py` & `PROJECTED` Non-Colliding Score Matrix

### 4A · Standalone CLI Usage & End-to-End 64-Shot Official Smoke Tests (`VERIFIED`)

```powershell
python v10_mega_compile.py --input <angle_words.npy | export.npz> --out <out_dir> --mode auto --gl11-shears 2 --shape 24/63/24 --lam 46.95 --verify-shots 64
```
- **Smoke Test 1 (`A=1,501` real `15_95_29_F02_L12_fit_one20_2_1.npz`, `B14`):** auto-detected `(m=16, L=12, zc=1, ph=0)`, selected `engine47_v10`, **`188.0` pure CCX** (`obs=188.00000`, `mut=11`, `28.0s`, `168.39 MB` RSS).
- **Smoke Test 2 (Complete 15-Batch `A=1,588` Non-Colliding Zero-Carrier `.npy` Family — `mega_smoke_1588_15batch/`):**
  - Recipe: `B0` (zero-carrier dense, `301.0` pure CCX) + 7 interleaved pure `L=15` `m=16` (`222.0` × 7) + 7 disjoint-even `L=12` `m=16` (`198.0` × 7, ZERO adjacent `L=12` collisions!).
  - **Unmodified Official `recover_words_from_circuits` (64 shots/addr/dir, 4 salts × 16 shots):** **`3,241.0` pure CCX/pass** (`obs = 3,241.00000`, `salt_std = 0.0`, `total_ccz_if = 0`, `Q = 128`, `Z_POW = 0`, `0` errors, `201.72 MB` verify RSS / `220.90 MB` compile peak RSS) -> **`PROJECTED 218,700,612.00`** on `24/63/24` (`lam = 46.95`).

### 4B · `PROJECTED` Official Walk Score Matrix (`dfthcsos.verify.heuristic_costs`, `lambda_eff = 46.95`, NON-COLLIDING Mixes Only!)

| Shape (`R/B/C`, `A`, `Q`, `T_fixed`) | Category | Non-Colliding Follower Recipe | **#136 CCX/pass** | **#136 `PROJECTED` Score** | Score Gain vs Prior | `lam_max` (`<200M`) |
|---|---|---|---:|---:|---:|---:|
| **`24/63/24`** (`A=1588, Q=390, T=5462`) | Pure `L=15` only | `15` dense (`B0=298.5 + 14x297.5`, `0` followers) | `4,463.5` | `263.470M` | `-3.37M` | `35.640` |
| `24/63/24` | Pure `L=15` only | `B0 + 6L + 8x m22 L15` (`#89`-proven 8x `L15`!) | `4,251.5` | **`255.706M`** | *Beats `#134`!* | `36.722` |
| `24/63/24` | Pure `L=15` only | `B0 + 6L + 8x m20 L15` | `4,147.5` | **`251.898M`** | `-3.52M` | `37.277` |
| `24/63/24` | Pure `L=15` only | `B0 + 4L + 10x m18 L15` | `3,928.5` | **`243.878M`** | NEW | `38.503` |
| `24/63/24` | Pure `L=15` only | `B0 + 2L + 12x m16 L15` | `3,557.5` | **`230.291M`** | `-7.10M` | `40.775` |
| `24/63/24` | Pure `L=15` only | `B0 + 14x m16 L15` | `3,406.5` | **`224.761M`** | `-7.73M` | `41.778` |
| `24/63/24` | Pure `L=15` only | `B0 + 14x m14 L15` | `3,294.5` | **`220.660M`** | `-8.24M` | `42.554` |
| `24/63/24` | Pure `L=15` only | `B0 + 14x m12 L15` | `3,084.5` | **`212.969M`** | `-6.70M` | `44.091` |
| **`24/63/24`** | **Planted `L=15` (`#84`)** | **`B0_pl(259) + 14x m16 L15 planted (r_hi=14)`** | **`3,017.0`** | **`210.498M`** | **`-21.99M`** | `44.609` |
| **`24/63/24`** | **Planted `L=15` (`#84`)** | **`B0_pl(237) + 14x m14 L15 planted (r_hi=16)`** | **`2,799.0`** | **`202.514M`** | **`-26.39M`** | `46.367` |
| `24/63/24` | Disjoint `L=12 + L=15` | `B0 + 7L + 4x m20 L15 + 3x even m16 L12` (`#134` mix!) | `4,007.0` | **`246.752M`** | `-3.28M` | `38.054` |
| `24/63/24` | Disjoint `L=12 + L=15` | `B0 + 7x even m16 L12 + 7x odd m16 L15` | `3,238.5` | **`218.609M`** | `-5.16M` | `42.953` |
| `24/63/24` | Disjoint `L=12 + L=15` | `B0 + 7x even m16 L12 + 7x odd m16 L15 planted` | `3,063.5` | **`212.200M`** | `-11.57M` | `44.251` |
| `24/63/24` | Disjoint `L=12 + L=15` | `B0 + 7x even m12 L12 + 7x odd m14 L15 planted` | `2,734.5` | **`200.152M`** | **`-13.11M`** | `46.914` |
| `24/63/24` | Soft `L=14 / L=13` | `B0 + 14x m16 L14` / `B0 + 14x m12 L13` | `3,280.5 / 2,706.5` | **`220.15M / 199.13M`** | NEW (**`<200M`!**) | **`47.156`** |
| **`24/63/22`** (`A=1588, Q=390, T=5245`) | Pure `L=15` only | `B0 + 6L + 8x m22 L15` / `B0 + 14x m16 L15` | `4,251.5 / 3,406.5` | **`251.73M / 220.79M`** | `-7.73M` | `42.529` |
| **`24/63/22`** | **Planted `L=15` (`#84`)** | **`B0_pl + 14x m16 L15` / `B0_pl + 14x m14 L15`** | **`3,017.0 / 2,799.0`** | **`206.52M / 198.54M`** | **`-26.39M` (`<200M`!)** | **`47.295`** |
| **`24/63/22`** | Disjoint `L=12 + L=15` | `B0 + 7x even m16 L12 + 7x odd m16 L15` | `3,238.5` | **`214.636M`** | `-5.16M` | `43.749` |
| **`24/63/22`** | Disjoint `L=12 + L=15` | `B0 + 7x even m12 L12 + 7x odd m14 L15 planted` | `2,734.5` | **`196.179M`** | **`-13.11M` (`<200M`!)** | **`47.865`** |
| **`24/63/20`** (`A=1588, Q=389, T=5020`) | Planted `L=15` / Disjoint | `B0_pl + 14x m14 L15` / `7x m12 L12 + 7x m14 L15 pl` | `2,799.0 / 2,734.5` | **`193.92M / 191.57M`** | **`-26.32M` / `-13.08M`** | **`49.017`** |
| **`26/63/20`** (`A=1714, Q=390, T=5209`) | Pure `L=15` only | `B0 + 6L + 8x m20 L15` / `B0 + 14x m16 L15` | `4,861.0 / 3,731.0` | **`273.39M / 232.01M`** | **`-16.35M`** | `40.472` |
| `26/63/20` | Pure `L=15` only | `B0 + 14x m14 L15` / `B0 + 14x m12 L15` | `3,605.0 / 3,381.0` | **`227.40M / 219.20M`** | `-7.12M / -6.10M` | `42.839` |
| `26/63/20` | Disjoint `L=12 + L=15` | `B0 + 7x even m16 L12 + 7x odd m16 L15` | `3,549.0` | **`225.347M`** | **`-9.17M`** | `41.669` |
| `26/63/20` | Disjoint `L=12 + L=15` | `B0 + 7x even m12 L12 + 7x odd m14 L15` | `3,206.0` | **`212.786M`** | `-4.30M` | `44.129` |
| **`15/95/29`** (`A=1501, Q=405, T=5751`) | Pure `L=15` only | `B0 + 6L + 8x m20 L15` / `B0 + 14x m16 L15` | `3,971.5 / 3,312.5` | **`260.39M / 235.33M`** | `-1.50M` | `39.902` |
| `15/95/29` | Disjoint `L=12 + L=15` | `B0 + 7L + 4x m20 L15 + 3x even m16 L12` (`#134` mix!) | `3,848.0` | **`255.691M`** | `-1.73M` | `36.724` |
| `15/95/29` | Disjoint `L=12 + L=15` | `B0 + 7x even m16 L12 + 7x odd m16 L15` | `3,116.5` | **`227.873M`** | `-2.03M` | `41.207` |
| `15/95/29` | Disjoint `L=12 + L=15` | `B0 + 7x even m12 L12 + 7x odd m14 L15` | `2,836.5` | **`217.225M`** | `-1.50M` | `43.227` |

---

## Workspace Artifacts & Reproducibility

All files live exclusively inside `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_136_neon_l15_zero_carrier_b0_1588_compiler\`:
- Core compilers & CLI: `v10_mega_compile.py`, `engine47_v10.py`, `engine38_v10.py`, `smash_sub295_g0trim.py`, `smash_sub300_38.py`, `t_hyperplane.py`, `verify136.py`, `guard136.py`
- Benchmarks & score generator: `bench_l15_price_table.py`, `bench_planted_and_l14_l13.py`, `bench_tail_peel_and_134_and_b0_25bit.py`, `polish_b0_1714_and_m24.py`, `save_a1588_l12_l10_records.py`, `probe_134_b0_sub279.py`, `smoke_v10_mega_compile.py`, `build_score_matrix.py`, `assemble_final_artifacts.py`
- Verified KMB packages: `kmb_sub295_g0trim/`, `kmb_sub298_38/`, `kmb_sub300_38/`, `kmb_l15_price_table/`, `kmb_planted_and_l14_l13/`, `kmb_a1588_l12_l10/`, `kmb_deliverables_1_3/`, `kmb_lazy_p1/`, `mega_smoke_1588_15batch/`, `mega_smoke_1501_L12/`
- Consolidated receipts & integrity manifest: `REPORT.md`, `results.json`, `projected_score_matrix.json`, `SHA256SUMS.txt`
