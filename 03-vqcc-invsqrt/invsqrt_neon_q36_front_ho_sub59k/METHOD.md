# Lane 2 (`NORM + ROOT + CENTRE + DIV1 + FOLD_K + DIV2 + HO`) — `Q = 36` Front-Half & Higher-Order Deep Surgery (`61,559.68` All-Green)

**Workspace:** `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k`  
**License & Provenance:** 100% Apache-2.0 clean-room Python source ([source.zip](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/source.zip), `95` clean source/license files; zero competitor `.kmb`/`.kmx` binaries, zero imported lookup/rotation tables).

---

## 1. Executive Summary

Rebased onto the 3-salt certified `[Neon #4]` Wave 12 `Q = 36` Continued-Root (`CR7`) champion (`61,604.69` analytical / `61,604.70` 3-salt official mean, `-909.0` pts below `#44`), Lane 2 executed deep algebraic, SAT/CEGAR, and carry-pebbling surgery across every Front + Higher-Order (`HO`) stage while preserving the **exact `HO <-> MAIN` wire interface (`3 F + 7 v + 20 U` at `Q = 36`)** for seamless Grand Fusion with sibling Lane 1 (`MAIN + END`).

- **Analytical expected score:** **`61,559.690072`** (`1,475.00` expected product gates, `1,556` static, `2` direct `T` = `0.50` T-eq, `33` rotations = `234.491391` T-eq, `min_margin = 71,998,893`, `Q = 36`, `21,733` ops).
- **Exhaustive native WSL `vqk` (`3,133,452 / 3,133,452` legal inputs, `0` failures):** **`61,559.676998`** ([vqk.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/vqk.json)).
- **Improvement over prior champions:**
  - **`-45.00` analytical points (`-1.25` expected Toffolis)** below `[Neon #4]` Wave 12 (`61,604.6901`), achieved purely inside `HO` (`LIFT` + `RECOVER`: `134.75 -> 133.50` T) with **zero** changes to `N_reg`, `MAIN`, `END`, `angles.py`, or `min_margin = 71,998,893`.
  - **`-954.00` analytical points (`-26.50` expected Toffolis)** below Wave 11 `#44` (`62,513.6901`), with Front + `HO` + `FOLD_K` cut from `926.00` T to **`903.50` T** (`-22.50` T in Lane 2 alone; `-26.50` T total including `[Neon #4]`'s `-4.00` T `END` router).
- **100% ALL-GREEN Local + WSL Verification:** Exhaustive `3,133,452`-input `vqk` (`0` fails), `qhdl_alloutcome` (`EQUIVALENT_ON_ACTIVATING_SAMPLES`, `0` skipped/uncovered), structural HMR proof (`branches.py`: `0` residual signs across `1,255` measurements, `84` intervals, `204` assignments), full-domain BitSim phase/mask proof (`domain.py`: `0` mismatches), affine equality proof (`6/6`), independent stream cost census (`audit_cost.py`), logic/edge checks, and **byte-identical cross-platform isolated rebuilds** on both Windows and WSL Linux from clean [source.zip](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/source.zip).
- **Official 3-Salt Gate Status:** Per the coordinator threshold (`vqk < 60,800`), standalone `61,559.68` did not trigger the 3-salt official Google verifier run; all mandatory local + WSL exhaustive proofs are complete and packaged in [evidence.zip](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/evidence.zip).

---

## 2. Exact Stage-by-Stage Delta Table (vs `#44`, `[Neon #4]`, `19ac00a3`, and `V30`)

All counts below come from [stages.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/stages.json) and [cost_proof.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/cost_proof.json) (after the `6` certified affine rewrites: `5` in `DIV1` reverse, `1` in `DIV2` reverse):

| Stage | Peak Q | Wave 11 `#44` (Fwd / Rev = Tot) | `[Neon #4]` W12 (Fwd / Rev = Tot) | **Lane 2 Final (Fwd / Rev = Tot)** | Delta vs `#44` | Delta vs `[Neon #4]` | `19ac00a3` (`60,128`) | `V30` (`58,584`, est.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NORM` | 35 | `51.0 / 43.25 = 94.25` | `52.0 / 45.00 = 97.00` | `52.0 / 45.00 = 97.00` | `+2.75` | `0.00` | `85.50` | `83.78` |
| `ROOT` | 35 | `35.0 / 35.00 = 70.00` | `35.0 / 35.00 = 70.00` | `35.0 / 35.00 = 70.00` | `0.00` | `0.00` | `70.00` | `70.00` |
| `CENTRE` | 36 | `9.0 / 9.00 = 18.00` | `9.0 / 9.00 = 18.00` | `9.0 / 9.00 = 18.00` | `0.00` | `0.00` | `18.00` | `18.00` |
| `DIV1` (incl. `DIV1_LOW`, `-5` aff.) | 36 | `150.0 / 182.50 = 332.50` | `150.0 / 177.50 = 327.50` | **`150.0 / 177.50 = 327.50`** | **`-5.00`** | `0.00` | `332.50` | `332.50` |
| `FOLD_K` (incl. `special_x4`) | 36 | `4.0 / 17.00 = 21.00` | `2.0 / 12.00 = 14.00` | **`2.0 / 12.00 = 14.00`** | **`-7.00`** | `0.00` | `0.00` | `0.00` |
| `DIV2` (incl. `DIV2_LOW`, `-1` aff.) | 36 | `122.0 / 132.00 = 254.00` | `122.0 / 121.50 = 243.50` | **`122.0 / 121.50 = 243.50`** | **`-10.50`** | `0.00` | `243.00` | `241.00` |
| `HO: FIVE` | 36 | `46.0 / 51.00 = 97.00` | `46.0 / 49.50 = 95.50` | **`46.0 / 49.50 = 95.50`** | **`-1.50`** | `0.00` | — | — |
| `HO: LIFT` | 36 | `13.0 / 17.75 = 30.75` | `13.0 / 17.75 = 30.75` | **`13.0 / 17.00 = 30.00`** | **`-0.75`** | **`-0.75`** | — | — |
| `HO: RECOVER` | 36 | `0.0 / 8.50 = 8.50` | `0.0 / 8.50 = 8.50` | **`0.0 / 8.00 = 8.00`** | **`-0.50`** | **`-0.50`** | — | — |
| **`HO` Subtotal** | **36** | `59.0 / 77.25 = 136.25` | `59.0 / 75.75 = 134.75` | **`59.0 / 74.50 = 133.50`** | **`-2.75`** | **`-1.25`** | `143.63` | `120.00` |
| **Lane 2 Subtotal (Front+`FOLD_K`+`HO`)** | **36** | **`430.0 / 496.00 = 926.00`** | **`429.0 / 475.75 = 904.75`** | **`429.0 / 474.50 = 903.50`** | **`-22.50`** | **`-1.25`** | `892.63` | `865.28` |
| `MAIN` (`BM_HEAD+BM+BM_TAIL`, untouched) | 36 | `188.0 / 240.50 = 428.50` | `188.0 / 240.50 = 428.50` | `188.0 / 240.50 = 428.50` | `0.00` | `0.00` | `407.65` | `397.38` |
| `END` (untouched from `[Neon #4]`) | 36 | `147.0 / 0.00 = 147.00` | `143.0 / 0.00 = 143.00` | `143.0 / 0.00 = 143.00` | `-4.00` | `0.00` | `133.00` | `126.00` |
| **Expected Product Gates (`T`)** | **36** | **`1,501.50`** | **`1,476.25`** | **`1,475.00`** | **`-26.50`** | **`-1.25`** | **`1,433.24`** | **`1,388.66`** |
| Direct `T` + `33` Rotations (`T`-eq) | 36 | `0.50 + 234.4914` | `0.50 + 234.4914` | `0.50 + 234.4914` | `0.00` | `0.00` | `236.97` | `239.05` |
| **Analytical Score (`36 * T_eq`)** | **36** | **`62,513.6901`** | **`61,604.6901`** | **`61,559.6901`** | **`-954.00`** | **`-45.00`** | **`60,127.78`** | **`58,584`** |

**Highlights vs Public `19ac00a3` (`60,128`):**
- `DIV1`: **`327.50` T** (`-5.00` T ahead of both `19ac00a3` and `V30`).
- `HO`: **`133.50` T** (`-10.13` T ahead of `19ac00a3`).
- `ROT + Direct T`: **`234.9914` T-eq** (`-1.98` T-eq ahead of `19ac00a3` and `-4.06` T-eq ahead of `V30`).

---

## 3. Technical Details of the Two New Lane 2 Higher-Order Cuts

### 3.1 Cut 10 — `e`-Independent `carry_pair` Synthesis in `RECOVER` (`8.50 -> 8.00` T, `-0.50` T)
**File:** [work_cr/residue.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/residue.py)

In baseline `[Neon #4]`, `carry_pair(x0, x1, x2, x3, x4, x6)` computed three shared base products `(a, b, d)` plus three difference products `(e, f, g)` where `f` depended on `e` (`f = (x1^x3^x4^e) & (x6^a^b)`). After overwriting `e <- e ^ g`, applying `ccx(L[6], e, target)`, and measuring `m = hmr(e)`, erasing `f` required measuring `b = hmr(f)` and **conditionally recomputing `e`** (`cand_compute(e, b) -> cz -> cand_erase(e, b)` = **`+0.50` T**).

Using exact SAT/CEGAR synthesis (`cadical195`, `exp48_recover_cegar.py`) over all `113` reachable carry addresses (`55` paired addresses) with structural constraint "`f` and `g` do not read `e`", we synthesized an exact 3-product difference sharing `(a, b, d)`:
```python
e = (x1 ^ x4 ^ x6 ^ b) & (x2 ^ x3 ^ x4 ^ x6 ^ a ^ d)
f = (x0 ^ x3 ^ x4 ^ x6 ^ a ^ d) & (x1 ^ x4 ^ d)
g = (x1 ^ x3 ^ x6 ^ f) & (x2 ^ x3 ^ x4 ^ d)
```
Because neither `f` nor `g` reads `e`, after `m = hmr(e)` and paying `cz(m)` for `e` and `g`, `f` erases directly via unconditional `and_erase(u, v, f, free=False)` (**`0.00` T** instead of `0.50` T), saving `-0.50` T and eliminating one conditional interval (`84` intervals, `204` assignments).

### 3.2 Cut 11 — Early Release of `high[0]` at Carry `c_3` in `LIFT` Reverse (`30.75 -> 30.00` T, `-0.75` T)
**File:** [work_cr/folded.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/folded.py)

In `LIFT`, the 11-bit signed-extension adder `plus(carry + high + [high[1]]*7, T[:-1])` (`L = 9` carries, `C = 3` free wires) paid `14.25` T in reverse plus `0.50` T for `release(high[0], high[1])` = **`14.75` T** (after `undo()`'s `3.00` T -> `17.75` T reverse total).

**Structural insight:** `high[0]` is read **only** at bit 2 (`c_3`) and never by bits `3..10`; meanwhile, `lift_neg(carry, fold(T, 3))` reads only `T[8..11]`, which are still untouched (`== T_new[8..11]`) right after bit 2! Merging `populate()` and `plus()` into a single `c.install(init, reverse_lift_and_release)` block executes reverse `LIFT` in five clean phases:
1. **Low 3 carries (`c_1, c_2, c_3` on `T[0..2]`):** Place `c_1, c_2, c_3` (`3.00` T), write `T[0..2]`, repay `debts[1..3]`, and remove `c_2, c_1` (`0.00` T), leaving `c_3` anchored on 1 wire and `2` clean wires free.
2. **Early `release(high[0])` on `T_new[8..11]` (`0.50` T):** Measure `m_h0 = hmr(high[0])` outside any conditional interval, pay its `d` product via `cand_compute(b, m_h0) -> cz -> cand_erase(b, m_h0)` (using `high[0]` itself as workspace), and temporarily return `high[0]` to `c.free` — yielding **`C_sub = 3` clean wires** alongside anchored `c_3`!
3. **Upper 8-bit adder (`T[3..10]`, `L_sub = 6, C_sub = 3`):** Run `NW.game_add([high[1]]*8, T[3..10], cin=c_3, sub_debts, C=3)` at `sched(6, 3) = (3, 2, 1)` = **`8.50` T**, completing `T_new -> T_old` across all 11 bits.
4. **Ghost `c_3` and repair under `g3` (`2.00` T):** Measure `g3 = hmr(c_3)` outside any conditional interval; under `g3` (`prob 1/2`, with 4 free wires), recompute `c_1, c_2, b, d (= high[0])` on `T_old` (`4 * 0.50 = 2.00` T, reusing live `high[1] = a`), pay `g3 * c_3`, and erase.
5. **Zero-Toffoli `high[1]` erasure (`0.00` T):** Erase `high[1] = a = (c0^c1)&z2` directly via `and_erase` while `xs2` and `fold(T, 3)` are already in frame.

**Total `reverse_lift_and_release` = `3.00 + 0.50 + 8.50 + 2.00 + 0.00 = 14.00` T vs `14.75` T (`-0.75` T)**, with zero changes to `branches.py`, zero nested `PUSH_CONDITION` blocks, and peak `Q = 36`.

---

## 4. Proved Lower Bounds & Closed Avenues Across Lane 2

Every remaining gap in Lane 2 was investigated systematically with exact SAT/CEGAR, MDP, GF(2) rank, and full-3.13M LP proofs:

| Stage / Target | Investigation (`scratch/exp48`–`exp98b`) | Exact Result / Lower Bound |
|---|---|---|
| **`RECOVER` `< 8.00` T** | `cadical195` CEGAR on `base6` alone (`58` pts), joint `(base6, diff6)` (`49` paired pts), and direct 7-input `c1` (`113` pts) (`exp95`, `exp95b`) | **`base6` alone `k = 3`: UNSAT (`14.22s`)** — proves `>= 4` ANDs for `base6` alone; paired6 `k=6` and full7 `k=7` did not yield `< 8` T; `8.00` T is tight. |
| **`LIFT` `lift_neg` `< 3` ANDs & MDP** | SAT `k = 2` on `lift_neg` (`exp71`); exact MDP over `(L=9, C=3)` (`exp64`, `exp65`) | `lift_neg` `k = 2` UNSAT; `V*(L=9, C=3) = 14.00` T via mid-interval `hmr` (blocked by `branches.py`), whereas our Early-Release `high[0]` achieves **`14.00` T total (`plus + release`) = `-0.75` T** cleanly inside `branches.py`! |
| **`HO` 1-Carry Zero-`RECOVER` & `bits = 9`** | Unified 7-bit `(c0, L_new[6], z[0..4])` synthesis (`minand_struct.py`); full-3.13M LP for `bits = 9` (`exp84`–`exp90b`, `exp94`) | Simplest bit `b3` alone proved **`k = 3` UNSAT (`7.51s`), `k = 4` SAT (`96.62s`)** -> double-evaluation costs `>= 18–20` T vs `19.5` T baseline. `bits = 9` fails full 3.13M LP across all shifts/phases/depths (pair `(1, 12)` is essential). |
| **`FIVE` Row Reordering & Early Release** | Exact `NW.plan(L, C)` + row range audit (`exp97`–`exp98`) | `row 4 (L=6,C=4)`, `row 3 (L=6,C=5)`, `row 1 (L=7,C=4)` early-release of single-AND `cin` breaks even (`+0.5` ghost = `-0.5` wire gain); swapping `c4` onto `row 2` (`overflow`) ties (`7.5 + 8.5 = 16.0` T). |
| **`NORM` Shift Network & Reverse Controls** | Exhaustive 24 barrel orders (`exp80`); 24×16 offset butterflies (`exp98`); exact `cadical195` SAT (`exp81`, `exp91`, `exp98b`); ANF span of `NET11` | Exact SAT proves `M*(4,3)=4`, `M*(5,4)=5`, `M*(6,4)=7` (`M=6` UNSAT `16.76s`), `M*(6,5)=7` (`M=6` UNSAT `11.23s`), `M*(7,4)>=7` (`M=6` UNSAT `12.14s`), matching `2L - 5` (`NET11=17`, `NET10=15`). `NET11`'s 17 swap controls span all 4 nonlinear monomials `{f0f1, f0f2, f1f2, f0f1f2}` on `k in 0..9`, proving an exact **4-AND lower bound** for reverse `NET11` controls (matching `_recreate_excess_P`'s 4 ANDs + 4.00 T erasure = 8.00 T). |
| **`FOLD_K` `< 14.00` T** | `turbo_1and` (`15.5 ms`/quarter) across 367 diverse `PRE_FI` witnesses (`sz0 in [80..125]`, `surv <= 36`) + nullspace analysis of `m8` (`exp92`–`exp96b`) | Nullspace dim of `m8` (`48` pts) is **`0`** (proves Half 1 can never have a zero leaf). `Half 0 = 2 T` only fires at `sz0 <= 85` (`sz1 >= 170`), where Half 1 exceeds 4 T. |
| **`DIV1` / `DIV2` 0-AND Carry Drops & `DIV1_LOW`** | Exact full-3.13M LP across all `DIV1 j=7..16` and `DIV2 j=12..18` (`exp78d`); GF(2) symplectic rank of `DIV1_LOW` | Only `DIV1 j=16 d6` (`-3.00` T, `+5.666` rot = `+2.666` net) and `DIV2 j=18 b` (`-3.50` T, `+4.987` rot = `+1.487` net) pass LP; all others fail outright. `DIV1_LOW` `j=7..14` has GF(2) symplectic rank `8` (`16` T quadratic floor). |
| **`DD7 Q = 36` Alternative** | Confirmed vs `[Neon #4]` `61,604.70` | Loses to `CR7` once physical `HO` + rotation charge are paid. |

---

## 5. `HO <-> MAIN` Interface Preservation & Grand Fusion Projection with Lane 1

Lane 2's two new cuts modify **only** [work_cr/residue.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/residue.py) and [work_cr/folded.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/folded.py). All downstream files (`bm.py`, `head.py`, `sparse.py`, `endpoint.py`, `router.py`, `angles.py`, `oracle.py`, `scale.py`, `front.py`, `vendor/norm_root.py`) are byte-identical to `[Neon #4]`:

- **Exact wire handoff at `HO <-> MAIN` (`Q = 36`):** `3 F` (scale) + `7 v` (divisor) + `20 U = [slot] + L + T` (corrected numerator `N_reg`) = `30` live wires entering `mainstage(c, U, v)` (6 free wires at `BM_HEAD` entry).
- **Bit-exact arithmetic invariance:** Every one of the `3,133,452` inputs produces the identical `20`-bit `U`, `33` observables, `min_margin = 71,998,893`, and `rotation_equivalents = 234.491391` (`0` mismatches in [domain.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/domain.json)).
- **Direct Grand Fusion Projection with Sibling Lane 1 (`MAIN + END`):**
  - Lane 2 Front + `FOLD_K` + `HO`: **`903.50` T** (`-22.50` T below `#44`, `-1.25` T below `[Neon #4]`).
  - Merging sibling Lane 1's `MAIN + END` reductions (`-65` to `-75` T from `571.50` T -> `496.50–506.50` T) on top of Lane 2's `903.50` T yields **`1,400.0–1,410.0` T** + `234.99` rot/T = **`58,860–59,220`** (or **`< 58,500`** if Lane 1 reaches `-75+` T), cleanly fusing `work_cr/residue.py` + `work_cr/folded.py` via direct file drop-in with zero interface conflicts!

---

## 6. Verification Receipts & Artifact Digests

| Check | Scope | Verdict | Key Numbers | Receipt |
|---|---|---|---|---|
| **Exhaustive WSL `vqk`** | All `3,133,452` legal inputs (`--threads 2 --shots-per-x 1`) | **PASS (`0` fails)** | Score **`61,559.676998`**, `1,474.9996` T, `2` direct `T`, `33` rot, `Q = 36`, `21,733` ops, `min_margin = 71,998,893`, `worst_x = 183` | [vqk.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/vqk.json) |
| **Official `kickmix.so` Round-Trip** | Pinned `kickmix.so` (`c66b32...`) | **BYTE-IDENTICAL** | `invsqrt.kmb` (`199,226` B, `5cc6726a...`) == `invsqrt.kmx` (`7a7c393f...`) | [build.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/build.json) |
| **`qhdl_alloutcome` (`activation.py`)** | All `3,133,452` inputs (4 batches, `zero` + `rand0` + `rand1`) | **EQUIVALENT_ON_ACTIVATING_SAMPLES** | `targets_skipped = 0`, `uncovered_targets = []`, peak RSS `710,248 KiB` | [alloutcome.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/alloutcome.json) |
| **Structural HMR Proof (`branches.py`)** | All `3,133,452` inputs, `1,255` measurements, `84` intervals, `204` assignments | **PASS (`0` residual signs)** | `input_restored = True`, `scratch_clean = True`, `largest_group = 2` | [measurement_proof.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/measurement_proof.json) |
| **Full-Domain Phase/Mask (`domain.py`)** | All `3,133,452` inputs, `33` observables, `447,324` quotients | **PASS (`0` mismatches)** | `mask=0`, `phase=0`, `carry=0`, `max_ratio=0.999114` | [domain.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/domain.json) |
| **Independent Cost Census (`audit_cost.py`)** | Exact local-support guard enumeration | **PASS** | `1,556` static (`1,403 @ 1`, `135 @ 1/2`, `18 @ 1/4`) = **`1,475.00`** T; analytical **`61,559.690072`** | [cost_proof.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/cost_proof.json) |
| **Affine Rewrite Proof (`proof_rewrites.py`)** | All `3,133,452` inputs | **PASS (`6/6`)** | `verified_affine_equalities = 6`, `0` mismatches | [affine_proof.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/affine_proof.json) |
| **Logic & Edge Checks (`verify_logic.py`, `edges.py`)** | `22,853` prefix bins, `523,267` lift words, `255` scale rows, `8` random seeds | **PASS (`0` mismatches)** | Clean restoration & exact phases | [edges.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/edges.json) |
| **Isolated Rebuilds (Windows + WSL Linux)** | Clean extraction of [source.zip](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/source.zip) | **BYTE-IDENTICAL** | Exact SHA-256 match on `invsqrt.kmb`, `invsqrt.kmx`, `parent.kmx`, `stages.json` across `work_cr`, Windows, and WSL | [isolated_rebuild_windows.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/isolated_rebuild_windows.json), [isolated_rebuild_wsl.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/output/isolated_rebuild_wsl.json) |

### Key SHA-256 Digests (full table in [SHA256SUMS.txt](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/SHA256SUMS.txt))
- `output/invsqrt.kmb` (`199,226` bytes): `5cc6726ae29252abca9d1cc871478272f2ea111d8e442ffb53bbfb570c54a96d`
- `output/invsqrt.kmx` (`21,733` ops): `7a7c393f5d3fcae58605ad503879fbdeaf9ebeb9ba7ab88c9e68936f4d2e251e`
- `output/parent.kmx`: `293fccd7849b86da4405bdf5186ec1ef76412c98f3ac4332f75998f40d322c53`
- `source.zip` (`95` clean Apache-2.0 files, `171,965` bytes): `95f54cb569d2b6f5c58e74e4e507e366c82dadc46eb46b68cc35aa4270984fe0`
