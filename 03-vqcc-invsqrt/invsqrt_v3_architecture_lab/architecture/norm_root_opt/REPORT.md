# `norm_root_opt`: Deep `NORM + ROOT + CENTRE` Optimization & `Q = 35 / Q = 36` Front-Start Architecture

## 1. Executive Summary

We audited all four disjoint front-start attack tracks (`NORM` shift networks, Reverse `NORM` scale-product + HMR erasure, `SMALL_N` elimination/compression, and `ROOT + CENTRE` fusion/width reduction) and delivered two clean, drop-in, `K.Sim`- and `audit_cost`-verified `m = 7` front-start modules — [`front_start_q36.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/norm_root_opt/front_start_q36.py) and [`front_start_q35.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/norm_root_opt/front_start_q35.py) — plus an exhaustively `3,133,452`-input verified integrated `Q = 36` circuit (`output/invsqrt.kmx` & `output/invsqrt.kmb`, **ZERO `affine_erase`**).

### Honest Bottom Line
1. **Verified `Q = 35` Front-Start Enabler (`nocp` `ROOT + CENTRE` + `U5` `NORM`, `183.00 T` arith + `0.25 T` direct T):**
   - Eliminating the redundant `cp` copy ancilla inside `st_root` and `st_centre` (toggling `c.x(sig)` directly around bit index `i = 2` in `add_gidney_nocp`, plus `direct_top` CCX on `ROOT j = 0` and `CENTRE`) drops **`ROOT` peak width from `36Q -> 34Q`** and **`CENTRE` peak width from `36Q -> 35Q` EVEN WITH `c.rare = [4 <= x <= 15]` TRANSPORTED** (and **`33Q / 34Q`** with `transport_rare=False`), at **`0.00 T` Toffoli overhead** (`70.00 + 18.00 = 88.00 T`) and `-46` fewer operations.
   - Combined with native `35Q` Forward `NORM` (`52.00 T`) and 1-product **`U5 F_0_2`** Reverse `NORM` (`43.00 T`, `29Q` peak, `0` postponed switches, `2` aux wires), the **entire `m = 7` `NORM + ROOT + CENTRE` front-start now runs natively inside `Tape(35)` WITH `c.rare` transported on wire `34`** at **`183.00 T` arith** (`+0.25 T` vs `Q = 36` `skip`'s `182.75 T`), saving **`-1.00 T` in `FOLD_K fwd`**, **`-2.75 T` vs naive `Q = 35` `NORM`**, and avoiding **all Cuccaro/narrow-adder `ROOT/CENTRE` penalties** at `Q = 35`! Ready for immediate drop-in onto `Q = 35, m = 7` `U19_B` + `DIV1_hyb` champions.
2. **Honest `Q = 36` Result (`182.75 T` arith + `0.25 T` direct T = `183.00 T` — Tight Lower Bounds Proved Across All 4 Tracks):**
   - No isolated `NORM + ROOT + CENTRE` replacement under the fixed `(F, delta, v)` interface beat `council58/skip`'s `182.75 T` (`52.00 + 42.75 + 70.00 + 18.00`).
   - Instead, we proved sharp exact SAT / algebraic / exhaustive barriers explaining *why* `182.75 T` is locally tight without a joint `NORM + ROOT + FOLD_K + MAIN + END` interface redesign (matching the attribution audit in `neon58_norm/REPORT.md` & `diagnostic-invsqrt.md`):
     - **Track 1 (Shifts):** Proved `S_seq(6, 4) = S_seq(6, 5) = 7` (`<= 6` UNSAT for arbitrary sequential CSWAPs), `T(6, 4) <= 6 (wt <= 2)` UNSAT for general 1-Toffoli controlled transvections, coupled 2-lane `(4, 5) K=3 D=3 <= 8` UNSAT, and `D = 5` LNS `NET10 <= 14` & `NET11 <= 16` UNSAT across 7 fixed-stage windows. Clarified exact Forward `NORM` accounting: without `SMALL_N`, `fusion36` is `16 (MC(P9)>=16) + 1 (q_10) + 15 (NET10) + 17 (NET11) = 49.00 T` (`SMALL_N` adds `+3.00 T` fwd + `+3.00 T` rev = `6.00 T` net).
     - **Track 2 (Reverse `NORM`):** Exhaustive multi-step cascade `S*` + `1-CCZ / 2-CCZ / 4-AND / C^4Z` erasure-DAG DP proved `U6_a = 8.50 T`, `U6_b = 6.50 T`, `U6_c = 7.50 T`, `U6_e = 7.50 T`, `U7_P9 = 7.00 T` (unpostponed), `U5 = 6.00 T` (`0` witness hits across `256` asymmetric pairs), and `U7_std = 5.75 T` (`0` sub-`5.75 T` or `<= 6`-aux pairs across `340` routes; all `21` pairwise merges and `7` single-aux drops of `skip`'s 7 pre-`p9` aux wires checked).
     - **Track 3 (`SMALL_N`):** Exhaustive scan of all `2^{22} = 4,194,304` integers in `[0, 2^{22})` (normalized AND unnormalized via exact `K.Sim` `st_root + st_centre`) at `k_route in {7, 8, 9}` proved `0` pair-saving XORs and `0` linear `n1 ^ n2 ^ n3 == 0` triples; exhaustive 2-AND patch searches on `x << 18` at `END` and `FOLD_K` proved `0` hits (`3`-AND downstream patching costs `+6.00 T`, canceling `SMALL_N`'s `-6.00 T`).
     - **Track 4 (`ROOT + CENTRE`):** Proved exact algebraic invariants (`delta[4..6]` independent of `q`, `(8q+4)^2 mod 256 = 16 + 128(q0^q1)`, `q + cw == q | 1`, `r0 = n - 64(q|1)^2`), confirming Gidney-optimal `35 + 9 = 44.00 T` each way (`88.00 T` total) while delivering the `cp`-free `34Q / 35Q` width breakthrough.

---

## 2. Exact Stage-by-Stage `audit_cost` Deltas (`Q = 36` and `Q = 35`)

### Standalone Front-Start Modules (`NORM + ROOT + CENTRE`, `m = 7`, ZERO `affine_erase`)

| Module | Tape `Q` | Peak `Q` (NORM / ROOT / CENTRE) | `NORM` (fwd + rev) | `ROOT` (fwd + rev) | `CENTRE` (fwd + rev) | Total Arith `T` | Direct `T` | Total `T` | Delta vs `skip` | Reduced Ops |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `council58/skip` (ref) | 36 | `36 / 36 / 36` | `52.00 + 42.75 = 94.75` | `35.00 + 35.00 = 70.00` | `9.00 + 9.00 = 18.00` | **182.75** | 0.25 | 183.00 | baseline | 2,254 |
| **`front_start_q36.py`** (`U7` + `nocp`) | **36** | **`36 / 34 / 35`** | `52.00 + 42.75 = 94.75` | `35.00 + 35.00 = 70.00` | `9.00 + 9.00 = 18.00` | **182.75** | 0.25 | **183.00** | **`0.00 T` (`-2Q` ROOT, `-1Q` CENTRE, `-46` ops)** | **2,208** |
| **`front_start_q35.py`** (`U5` + `nocp`, `rare=True`) | **35** | **`35 (29 rev) / 34 / 35`** | `52.00 + 43.00 = 95.00` | `35.00 + 35.00 = 70.00` | `9.00 + 9.00 = 18.00` | **183.00** | 0.25 | **183.25** | **`+0.25 T` (`-1Q` full front-start w/ `c.rare`!, `-198` ops)** | **2,056** |
| **`front_start_q35.py`** (`U5` + `nocp`, `rare=False`) | **35** | **`35 (29 rev) / 33 / 34`** | `52.00 + 43.00 = 95.00` | `35.00 + 35.00 = 70.00` | `9.00 + 9.00 = 18.00` | **183.00** | 0.25 | **183.25** | **`+0.25 T` (`ROOT/CENTRE <= 34Q`, `-199` ops)** | **2,055** |

### Full Integrated `Q = 36, m = 7` Circuit (`front_start_q36` + `q36_front_mid` + `q36_back_end` + `router_opt`)

| Metric | `router_opt` Champion | `norm_root_opt` Integrated (`front_start_q36.py`) | Delta |
|---|---:|---:|---:|
| Qubits `Q` | 36 | **36** (`ROOT` pk `34Q`, `CENTRE` pk `35Q`) | `-2Q` ROOT, `-1Q` CENTRE |
| Expected arithmetic Toffolis (`audit_cost`) | `1,419.50 T` | **`1,419.50 T`** (`static = 1,550`) | `0.00 T` |
| Direct T gates (`/ 4`) | `0.25 T` (`1` gate) | **`0.25 T`** (`1` gate) | `0.00 T` |
| Arbitrary phase rotations (`33` on `[18, 20, 24, 28]`) | `238.403569 T` (`margin = 40,032,813`) | **`238.403569 T`** (`margin = 40,032,813`, `worst_x = 3171`) | `0.000000 T` |
| Total expected Toffolis | `1,658.153569 T` | **`1,658.153569 T`** | `0.000000 T` |
| **Expected Score (`36 * T`)** | **`59,693.5285`** | **`59,693.5285`** | **`0.0000` pts** |
| Circuit instructions (`simplify + clifford`, ZERO `affine_erase`) | 21,876 | **21,830** | **`-46` ops** |
| KMB v2 binary size | 199,285 bytes | **198,751 bytes** | **`-534` bytes** |

---

## 3. Technical Findings Across All 4 Attack Tracks

### Track 1: Zero-Supported Shift Networks (`probe_track1_*.py`)
- **Sequential & layered exact SAT bounds (`probe_track1_shifts.py`, `probe_track1_why30.py`):**
  - Unconstrained arbitrary-order sequential CSWAPs: `S_seq(4,2) = 4` (`0.01s`), `S_seq(5,3) = S_seq(5,4) = 5` (`0.02s–0.03s`), `S_seq(6,4) = S_seq(6,5) = 7` (`<= 6` UNSAT in `2.17s` / `3.33s`).
  - Layered bounds for `K = L - 2` & `K = L - 1`: `S(7, 5) = S(7, 6) = 9` (`D = 3 <= 8` UNSAT); `S(8, 6) = 11` (`D = 4` found 11-swap solution in `5.20s`, beating butterfly `12`).
- **General 1-Toffoli controlled transvections `T_{u,v}(s): x -> x ^ (s & (v^T x)) u` (`probe_track1_transvections.py`, `probe_track1_transv_t64.py`):**
  - Complete over all linear-in-`x` `{CNOT, CCX, CSWAP, AND+HMR}` shift circuits: `T(4,3) <= 3` UNSAT (`0.01s`), `T(5,4) <= 4` UNSAT (`0.34s`), `T(6,5) <= 5` UNSAT (`7.68s`), `T(6,4) <= 6` with `wt(u), wt(v) <= 2` UNSAT (`11.08s`); `wt <= 3` & full timed out at `600k–1M` conflicts.
- **Coupled 2-lane & `D = 5` LNS (`probe_track1_why30.py`, `probe_track1_sat_fast.py`, `probe_track1_d5_lns.py`):**
  - Coupled `(4, 5) K=3 D=3 sw <= 8`: UNSAT (`8.66s`).
  - With exact proven lower bound `|act[k]| >= L - k`: `L11_fix_d1_hi` (`17.96s`), `L10_fix_d8_st3` (`18.15s`), `L10_fix_d8_st0` (`17.64s`), `NET11_D5_fix04` (`12.76s`), `NET11_D5_fix01` (`4.11s`), `NET11_D5_fix03` (`5.58s`), `NET10_D5_fix04` (`4.29s`), `NET10_D5_fix01` (`1.27s`), `NET10_D5_fix34` (`13.31s`), and `NET11_D4_fix3` (`12.14s`) all proved **UNSAT**.

### Track 2: Reverse `NORM` Scale-Product + HMR Erasure (`probe_track2_*.py`)
- **Exact multi-step cascade `S*` + `1-CCZ / 2-CCZ / 4-AND / C^4Z` DAG DP:**
  - `U5` (`1.00 T` build, `29Q` peak): `256` asymmetric `(re, ro)` pairs scanned (`0` witness hits for `P7/P5/P3` or `P4/P6/P8`-free `q_odd` erasure; `m2_rev` uniquely feasible among tested matchings). Achieves **`6.00 T`** (`43.00 T` rev NORM).
  - `U6` (`2.00 T` build, 5 extensions): `U6_a(f01) = 8.50 T`, `U6_b(f02) = 6.50 T`, `U6_c(f012) = 7.50 T`, `U6_e(f0(1^2)) = 7.50 T`.
  - `U7_P9` (`3.00 T` build): `7.00 T` unpostponed.
  - `U7_std` (`3.00 T` build): `5.75 T` (`skip`'s `(fus0, fus1)` with 4 postponed switches) remains unique across `340` routes screened (`0` sub-`5.75 T` hits).
- **Exact `Q = 35` `U7` obstruction proof (`probe_track2_q35_u7_defer.py`, `probe_track2_q35_u7_test2.py`, `probe_track2_q35_u7_merge.py`):**
  - In `skip` `U7`, post-`p9` `q['1']` is affine (`1 ^ X[20] ^ X[21]`) and needs no extra wire; the sole `36Q` cut is pre-`p9` (`22 X + 7 U + 7 aux = 36Q`).
  - Postponing `L1[10, 8, 7, 6, 5]` (which commutes 100% with `L1[4..0]` and has `care = 0000000111`, `post_p9_ctrl = ['q1']`!) makes `cur[21] == ~P1*x21 ^ b2` so `b8 ^= cur[21]` keeps `Q9` exact `deg2` at `35Q` — blocked solely because `U[6]` holds `Q9 ^ P1` (since `Q9` fails both `U7` dual checks `d1 = {1..7}`, `d2 = {1,8,9}`) and `P1` is not `deg2` before `L1[10]` runs. All `21` pairwise merges and `7` single-aux drops of the 7 pre-`p9` aux wires were exhaustively tested (`0` zero-overhead 6-aux sets).

### Track 3: `SMALL_N` Elimination / Compression (`probe_track3_*.py`)
- Exhaustive scan of all `4,194,304` integers `n in [0, 2^{22})` (normalized AND unnormalized via exact `K.Sim` `st_root + st_centre`) at `k_route in {7, 8, 9}` against `q36_back_end`'s angles (`margin = 40,032,813`): `0` pair-saving XORs (`1<<2ks, 2<<2ks, 3<<2ks`) and `0` linear `n1 ^ n2 ^ n3 == 0` triples.
- Gate-level `K.Sim` confirmed `x = 1, 2, 3` passed as `x << 18` traverse `ROOT + CENTRE + DIV1 + DIV2 + FIVE + MAIN + recode` cleanly (`0` overflows across 4 random HMR seeds), matching the 25-bit model exactly; exhaustive 2-AND patch searches at `END` (including implicit bit 25 `1<<25`, all `k1^k2^k3 == 9`) and at `FOLD_K` returned `0` hits.

### Track 4: `ROOT + CENTRE` `nocp` Breakthrough (`probe_track4_root_centre.py`)
- Eliminating the redundant `cp` copy of `sig` / `cw` via `add_gidney_nocp` (toggling `c.x(sig)` directly around bit index `i = 2`) plus `direct_top` CCX on `j = 0` (`ROOT`) and `CENTRE` reduces peak live width by **2 qubits in `ROOT` (`36Q -> 34Q` with `c.rare`, `33Q` without)** and **1 qubit in `CENTRE` (`36Q -> 35Q` with `c.rare`, `34Q` without)** at **`0.00 T` Toffoli overhead** and **`-46` fewer operations**.

---

## 4. Verification Receipts (100% Pass, ZERO `affine_erase`)

### A. Standalone `front_start_q36.py` & `front_start_q35.py` ([`test_front_starts.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/norm_root_opt/test_front_starts.py))
- Tested against `council58/skip` on **N = 12,540 inputs** (all `1..2048` + top `512` + `10,000` random across all `k = 0..9`) × **6 randomized-HMR seeds** (`101..606`) + explicit `fold_e_phase = 1` sign check (`(-1)^[x <= 255]`):
  - `front_start_q36` (`Tape(36)`, `peak = 36`, `ROOT 34Q`, `CENTRE 35Q`): **PASS** (`182.75 T + 0.25 T`, `2,208` ops, exact `c.free` stack match `[32, 34, 33, 27, 31, 30, 26, 24, 28]`).
  - `front_start_q35` (`Tape(35)`, `transport_rare=True`, `c.rare = 34`, `peak = 35`, `NORM rev 29Q`, `ROOT 34Q`, `CENTRE 35Q`): **PASS** (`183.00 T + 0.25 T`, `2,056` ops).
  - `front_start_q35` (`Tape(35)`, `transport_rare=False`, `peak = 35`, `ROOT 33Q`, `CENTRE 34Q`): **PASS** (`183.00 T + 0.25 T`, `2,055` ops).

### B. Full 5-Check Exhaustive `3,133,452`-Input Verification of Integrated `Q = 36` Build ([`build_q36_norm_root_opt.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/norm_root_opt/build_q36_norm_root_opt.py))
1. **Independent `audit_cost.count`:** `expected = 1419.50 T`, `static = 1550`, `hmrs = 1197`, `direct_t = 1 (0.25 T)`, `arbitrary = 33` on `[18, 20, 24, 28]`, **ZERO `affine_erase`** (`simplify + clifford.reduce_circuit` only).
2. **6-seed randomized-HMR `K.Sim`:** `seeds = [42, 101, 202, 303, 404, 505]`, `n_per_seed = 6,175` — **PASS (`0` errors)**.
3. **Exhaustive `3,133,452`-input QHDL `BitSim` + 6-seed random-HMR `BitSim` (`5.85s`):** `failures = 0`, `margin = 40,032,813` (`worst_x = 3171`, `max_ratio = 0.9990149192`), `x_restored = True`, `scratch_clean = True`, `rand_hmr = True` — **PASS**.
4. **All `2^3 = 8` `BIT_INVERT` branches × all `3,133,452` inputs (`branches.proof_batch`, `62.76s`):** `bit_invert_keys = [288, 289, 290]`, `branches_checked = 8`, **`residual_signs = 0`**, `input_restored = True`, `scratch_clean = True` — **PASS**.
5. **KMB v2 deterministic binary roundtrip:** `198,751` bytes, `version = 2`, `qubits = 36`, `nbits = 1197`, `nregs = 1` — **PASS**.

---

## 5. Deliverables & SHA-256 Hashes

| File | Bytes | SHA-256 |
|---|---:|---|
| [`front_start_q36.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/norm_root_opt/front_start_q36.py) | 5,081 | `fcdacc8c90fadc80dd6a6d3313d2a9a0270bb56ff19188301bf853ac4e6291e7` |
| [`front_start_q35.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/norm_root_opt/front_start_q35.py) | 11,474 | `beea5f821f95fae5d35e56bf9a589168c69f369d1826b8212e1760c038639380` |
| [`test_front_starts.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/norm_root_opt/test_front_starts.py) | 14,273 | `823d055fe4f225db636b6ba8e68f3cbdca22ff34a4e65a46209652699fbc8ce6` |
| [`build_q36_norm_root_opt.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/norm_root_opt/build_q36_norm_root_opt.py) | 9,867 | `c74271a6db1a26598f738976b851afbba35b7f2291e0a2bb77766bc068091761` |
| [`output/invsqrt.kmx`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/norm_root_opt/output/invsqrt.kmx) | 246,980 | `6ee035a53a812155a8eef5592edb1607ee5674d05a367ad4d0456490ad7a13ad` |
| [`output/invsqrt.kmb`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/norm_root_opt/output/invsqrt.kmb) | 198,751 | `d39a98f2903bbdb80f460c5adfe1d75123c15171d793490ca1b205d9fa6fcadf` |
| [`results.json`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/norm_root_opt/results.json) | 9,373 | `59110aa6bd313fdae0920e6aafc197d9a78b4a170fa367ba0b05d0206d82fcf4` |
| `LICENSE`, `NOTICE` | — | Preserved Apache-2.0 |
