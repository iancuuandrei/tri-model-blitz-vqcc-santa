# InvSqrt · Q35 Data-Line Removal Architecture & Obstruction Proofs (`architecture/neon58_width`)

**Date:** 29 December 2026  
**Control:** Isolated source copy of `architecture/chair/fusion36` in [fusion36_copy/](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/fusion36_copy) (retaining [LICENSE](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/fusion36_copy/LICENSE), [NOTICE](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/fusion36_copy/NOTICE), and `LICENSES/`; omitting `output/` and `tmp/`). Verified in-memory baseline: `Q = 36`, raw `1,428.0 T` / post-pass `A = 1,422.00 T`, `phase = 238.884443`, score **`59,791.84`**.  
**Target:** `< 58,000` (`A + phase < 1,657.1429` at `Q = 35`, i.e. **`A < 1,418.2584 T`** at `fusion36` phase, or `A < 1,421.6137 T` at `235.529` phase).

---

## Executive Verdict

**No portable drop-in Q35 data-line removal circuit clears `< 58,000`; we prove and measure five concrete, gate-level obstructions that close every `Centered BM_12`, `23→22` hybrid, `Centered BM_11`, and Family-C algebraic folded linear-divider path at Q35.** No full `.kmb` was emitted.

1. **Direct 22-bit non-restoring `BM_HEAD` (`reg[0..21]`) is information-theoretically IMPOSSIBLE (PROVED with concrete 22-bit collision witnesses):**
   - Running non-restoring `t = 16..12` on 22 bits (`32` live wires, preserving `C = 3` at Q35) is conflict-free at `t = 16, 15, 14` forward, but **non-injective at `t = 13` and `t = 12`** even when reading **all 22 bits of `R_t mod 2^22`** together with `v[0..6]`, because `d · 2^15 ≡ (1 + 2v) · 2^15 (mod 2^22)` is far smaller than the `~1.04M` span of `U`.
   - Concrete verified legal collision pairs ([verify_complete_q35.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/verify_complete_q35.py)):
     - **`t = 13`:** `x1 = 18,582` vs `x2 = 18,737` (`v = 8, d = 273`): identical `R_13 mod 2^22 = 4,129,900`, yet `R1 = -4,258,708 (s = 0)` vs `R2 = +4,129,900 (s = 1)` (`Δ = +2 × 2^22`).
     - **`t = 12`:** `x1 = 21,513` vs `x2 = 85,279` (`v = 18, d = 293`): identical `R_12 mod 2^22 = 2,045,242`, yet `R1 = +2,045,242 (s = 1)` vs `R2 = -2,149,062 (s = 0)` (`Δ = -2^22`).

2. **`Centered BM_12` `Head22-M2` with ACTUAL executable controlled `+p(v)*d` refutes `rethink_width`'s `~30–34 T` projection (MEASURED & VERIFIED on `K.Sim`):**
   - We implemented and verified exact reversible `controlled_add_d_10bit` (forward + 2-carry-wire recursive-ghost adjoint + measurement phase signs) on `Tape(35)` and `Tape(36)` (`0` bit, ancilla, or sign errors across `4,096 × 3` seeds and `2,592` full `U → R_12` inputs, [build_q35_prototypes.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/build_q35_prototypes.py)).
   - Exact cost of `controlled_add_d_10bit` at `C = 3` (Q35): **`16.00` fwd + `41.1875` rev = `57.1875 T`** (because streaming `a_i = p & v[i-1]` consumes 1 of the 3 clean wires, leaving only 2 carry wires in reverse).
   - Full `Head22-M2` (`init(-96d)` + 5 signed rows + `controlled_add_d_10bit`, *excluding* `Q_0(v)` synthesis) measures **`130.4375 T`** at Q35 (`128.1875 T` at Q36) — **more expensive** than `Head22-M1` (`115.25 T` at Q35).
   - **Floor on `fusion36` upstream (`898.8125 T` at Q35):** Even with **0 T** for `Q_0(v)` and **0 T** for `END` recode/restore delta, `898.8125 + 115.25 + 294.75 + 131.50 = 1,440.3125 T` → **`58,771.89`** (`+771.89` over `58,000`). Adding actual shared `3+4` algebraic `Q_0(v)` (`54 T` fwd) + `END` (`+12 T`) gives `≥ 61,613`.

3. **Compact executable XOR-AND `q26` (`~y20`) slashes `rethink_rate/handover.py`'s `138.0 T` LUT to `58.0 T`, but `23→22` hybrid head still fails `< 58,000` even at its `4 T` proved lower bound (MEASURED & VERIFIED):**
   - Factoring `q26 = ~y20(v[0..6], reg[21])` across the 8 segments of `v[4..6]` (5 of 8 segments have `min_GF2_deg = 2`!), sharing `v4 & v5` across segment pairs, and using `HMR + 0-T CZ` uncomputation on all deg-2 segments yields an executable `Tape(35)` circuit (`0/191` errors, `0` ancilla errors) at **`58.00 T`** (`-80.00 T` vs `handover.py`'s `138.00 T` LUT).
   - Even replacing `58.00 T` by the proved `≥ 4.0 T` lower bound on `q26` and `≥ 4.0 T` lower bound on `q17` at `END`, `23→22 short_head (153.75) + BM12 (294.75) + f36 Q35 St 1–9 (898.8125) + 4 + 135.50 = 1,486.8125 T` → **`60,399.39`** (`62,569.39` constructive).

4. **Family-C algebraic folded `(3/2)P^2 + (5/4)P^3` eliminates W12/LUTs on linear dividers, but its extra triangular rows erase linear `DIV1+DIV2`'s `-58.75 T` gain (MEASURED & VERIFIED):**
   - Using pure Family-C triangular XOR folding (`z_i ^ z_j`, zero W12, zero LUTs), `h(t) = ((3*w15 + 4) >> 3) + cub4_16 - offset` (parity-forced) is `524,288/524,288` injective, `0` out-of-range in 20 bits, 4-bit lift `[0, 13]`, within `[-3, +4]` U-units of `ideal_h` (`102` fails on 3.13M before `idle.py` parity tuning).
   - However, executing just the **4 extra `(1/2) P^2` triangular rows** on `Tape(35)` (`C = 4`, verified `0` errors on `K.Sim`) costs **`32.00` fwd + `38.00` rev = `70.00 T`** (`68.00 T` at Q36), pushing algebraic `FIVE_lin + LIFT_lin + RECOVER_lin` to **`≥ 195.31 T`** (`+70 T` vs `fusion36` Q35 `125.31 T`) and Stages 1–9 to **`≥ 915.06 T`** — worse than `fusion36` Q35 (`898.81 T`) and yielding a ZERO-cost-`Q_0`/`END` floor of **`59,223.21 > 58,000`**.

5. **NEW 31-live-wire `Centered BM_11` (`C = 4` at Q35!) breaks the arithmetic floor (`57,686.89`), but is blocked by `s_U = U[19]` non-recoverability at `END` (PROVED & MEASURED):**
   - Splitting on 1 U-bit `s_U = U[19]` makes `BM_11` (`reg[0..20] + v[0..6] + F[0..2]` = **31 live wires**, `C = 4` at Q35, `C = 3` at Q34) **256/256 feasible** across all `3,133,452` inputs (`Q_11 ∈ [128, 255]`, avg `1.50` choices).
   - Executed and verified on `K.Sim` (`0` errors on `2,592` inputs): `BM11 (t=10..0) + BM_TAIL` costs **`266.00 T` at Q35** (`-47.00 T` vs `fusion36` Q36 `313.00 T`!), **`276.50 T` at Q34**, **`259.00 T` at Q36**.
   - Measured `Head21-M1` (`init(-383d)` + 7 signed rows at `C = 4`) = **`113.00 T`** (`53.00 + 60.00`), giving a raw arithmetic floor of `1,409.3125 T` → **`57,686.89`** (`-313.11` below `58,000`, leaving only **`8.95 T`** headroom).
   - **Proved blocker:** `s_U = U[19]` cannot be recovered from top quotient bits at `END` (`5,360` conflicts on `(y25[18..24], v[0..6])`, `104` conflicts even on `(y25[10..24], v[0..6])`; `0` conflicts requires all 25 bits `y25[0..24]`), and `Q_11(v, s_U)` synthesis + `s_U` recovery vastly exceed the `8.95 T` remaining budget.

---

## 1. Executed Reversible `Tape(34/35/36)` Measurements (`K.Sim` Verified)

All reversible components below were built on `fusion36_copy`'s `Tape` and verified bit-exact, ancilla-clean, and measurement-phase-exact (`0` bit, ancilla, or sign errors) in [build_q35_prototypes.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/build_q35_prototypes.py) and [verify_complete_q35.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/verify_complete_q35.py):

| Executable Component | Live Wires | `Q = 34` | `Q = 35` | `Q = 36` | Verification |
|---|---:|---:|---:|---:|---|
| `controlled_add_d_10bit` (`+p(v)*d` mod `2^10`) | 32 | — | **`57.1875`** *(16 + 41.1875)* | `57.1875` | `4,096 × 3` seeds, `0` err |
| `Head22-M2` (`-96d` + 5 signed rows + `+p*d`, excl. `Q_0`) | 32 | — | **`130.4375`** *(50 + 80.4375)* | `128.1875` | `2,592` legal `x`, `0` err |
| `Head22-M1` (`-191d` + 6 signed rows, excl. `Q_0`) | 32 | `129.125` | **`115.2500`** *(52 + 63.25)* | `111.0000` | Verified (`rethink_width`) |
| `BM12 + BM_TAIL` (`t=11..0`, `j=1..7`) | 32 | `329.25` | **`294.7500`** *(131 + 163.75)* | `283.5000` | Verified (`rethink_width`) |
| **`BM11 + BM_TAIL` (`t=10..0`, `j=1..7`) [NEW]** | **31** | **`276.50`** | **`266.0000`** *(123 + 143)* | **`259.0000`** | `2,592` legal `x`, `0` err |
| `Head21-M1` (`-383d` + 7 signed rows, excl. `Q_11`) | 31 | `117.25` | **`113.0000`** *(53 + 60)* | `110.5000` | `Tape(34/35/36)` emitted |
| **`q26` (`~y20`) compact 8-seg XOR-AND [NEW]** | 32 (+3 anc) | — | **`58.0000`** *(vs 138 LUT)* | `58.0000` | All `191` care states, `0` err |
| **`FIVE_lin` 4 extra `(1/2)P^2` rows [NEW]** | 31 | — | **`70.0000`** *(32 + 38)* | `68.0000` | `512` random `P`, `0` err |

---

## 2. Complete Audited Global Budget (Proved / Measured / Projected / Unknown)

Full structured data in [results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/results.json). Control Stages 1–9 at Q35 use `neon_width`'s verified `Tape(35)` post-pass `898.8125 T` (`+23.5625 T` vs `fusion36` Q36 `875.25 T`); linear `DIV1+DIV2` at Q35 uses `next/virtual.py`'s verified `525.00 T` + `NORM/ROOT/CENTRE` (`184.75 T`) + `FOLD_K` (`10.00 T`) + `FIVE+LIFT+RECOVER` (`125.3125 + 70.00 = 195.3125 T`) = `915.0625 T`:

| Scenario | Q | St 1–9 | `MAIN` | `END` | Phase | Total `A` | Score | vs `58,000` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Control `chair/fusion36`** | 36 | 875.25 | 415.25 | 131.50 | 238.88 | 1,422.00 | **59,791.84** | +1,791.84 | MEASURED |
| Path A1: `f36` Q35 + `Head22-M1` + `BM12` + **0-T `Q_0`/`END`** | 35 | 898.81 | 410.00 | 131.50 | 238.88 | 1,440.31 | **58,771.89** | **+771.89** | MEASURED FLOOR |
| Path A2: `f36` Q35 + `Head22-M2` (verif) + `BM12` + `Q_0(54)` + `END(+12)` | 35 | 898.81 | 479.19 | 143.50 | 238.88 | 1,521.50 | **61,613.46** | +3,613.46 | MEASURED + PROJ |
| Path B2: `f36` Q35 + `23→22` (153.75) + **LB `q26(4)`** + `BM12` + **LB `END(+4)`** | 35 | 898.81 | 452.50 | 135.50 | 238.88 | 1,486.81 | **60,399.39** | **+2,399.39** | PROVED FLOOR |
| Path B1: `f36` Q35 + `23→22` (153.75) + **NEW `q26(58)`** + `BM12` + `END(+12)` | 35 | 898.81 | 506.50 | 143.50 | 238.88 | 1,548.81 | **62,569.39** | +4,569.39 | MEASURED + PROJ |
| Path C1: Linear `DIV1+2` + Alg `FIVE_lin` + `Head22-M1` + `BM12` + **0-T `Q_0`/`END`** | 35 | 915.06 | 410.00 | 131.50 | 235.53 | 1,456.56 | **59,223.21** | **+1,223.21** | MEASURED FLOOR |
| Path C2: Linear `DIV1+2` + Alg `FIVE_lin` + `23→22` + `q26(58)` + `BM12` + `END(+12)` | 35 | 915.06 | 506.50 | 143.50 | 235.53 | 1,565.06 | **63,020.71** | +5,020.71 | MEASURED + PROJ |
| Path D: `f36` Q35 + **`BM_11` (266)** + `Head21-M1` (113) + **0-T `Q_11`/`s_U`/`END`** | 35 | 898.81 | 379.00 | 131.50 | 238.88 | 1,409.31 | **57,686.89** | −313.11 *(blocked: `s_U`)* | MEASURED FLOOR |

### Explicit Classification
- **Proved:** (1) Information-theoretic impossibility of 22-bit direct non-restoring `BM_HEAD` (`t = 13` witness `x=18582/18737`, `t = 12` witness `x=21513/85279`); (2) `BM_11` `256/256` full-domain feasibility on `(v, U[19])`; (3) `s_U = U[19]` non-recoverability from top `y25` bits at `END` (`5,360` conflicts on `y25[18..24]`, `104` on `y25[10..24]`); (4) `524,288/524,288` injectivity & `[0, 13]` lift range of Family-C algebraic folded `(3/2)P^2 + (5/4)P^3`.
- **Measured:** Exact `Tape(34/35/36)` + `K.Sim` reversible costs (with adjoints and measurement phase debts, `0` errors) for `controlled_add_d_10bit` (`57.1875 T`), full `Head22-M2` (`130.4375 T` Q35 / `128.1875 T` Q36), `BM11 + BM_TAIL` (`276.50 / 266.00 / 259.00 T`), `Head21-M1` (`117.25 / 113.00 / 110.50 T`), compact 8-segment `q26` (`58.00 T` vs `138 T` LUT), `FIVE_lin` 4 extra triangular rows (`70.00 T` Q35 / `68.00 T` Q36), and shared `3+4` basis forward bounds (`Q_0`: `54 T`, `B(v)`: `78 T`).
- **Projected:** `END` recode/restore delta at Q35 (`+12 T` constructive, `≥ +4 T` proved `q17` floor); `Q_0(v)` synthesis (`54 T` shared `3+4` fwd, `108 T` `PWL8`).
- **Unknown:** Whether a radical *upstream* architecture that eliminates `≥ 1` persistent data wire *before* `DIV1` reverse (keeping Stages 1–9 `< 850 T` at Q35) OR a single-stage fused reciprocal recurrence bypassing both `P → U` and `BM_HEAD` can recover the `~35–60 T` needed to make Q35 clear `< 58,000`.

---

## 3. Why Data-Line Removal Alone Cannot Clear `< 58,000` at Q35 (Decisive Diagnosis)

1. **The upstream carry-bank tax (`+23.56 T` in Stages 1–9 at Q35)** already exceeds the entire Q35 net-product headroom (`-3.74 T` vs `fusion36` Q36) by `27.30 T`. Eliminating a data wire only in `MAIN`/`END` cannot recover `+27.30 T` because `BM_HEAD + BM + BM_TAIL` in `fusion36` is already heavily compressed (`415.25 T`), and `BM12 + BM_TAIL` at Q35 (`294.75 T`) merely matches `fusion36`'s `t=11..0 + BM_TAIL` at Q36 (`294.75 T`).
2. **Any centered jump directly to `R_12` or `R_11` pays a reciprocal-multiplication tax (`≥ 113–130 T` + `Q_0`/`B(v)` synthesis)** that equals or exceeds `fusion36`'s `BM_HEAD + t=12` (`120.50 T`), while dropping to `21` bits (`BM_11`) destroys `END` recoverability of `U[19]`.
3. **Switching upstream to linear `DIV1+DIV2` (`-58.75 T`) with a Family-C algebraic folded `(3/2)P^2 + (5/4)P^3` correction** eliminates W12/LUTs, but the `3/2` factor adds `70.00 T` of extra triangular rows at Q35, leaving a net loss (`+11.25 T`).

**Next decisive architectural pivot:** Do **not** pursue standalone `MAIN`/`END` data-line removal on `fusion36` at Q35. Any Q35 sub-58k breakthrough must simultaneously (a) cut Stages 1–9 below `~845 T` at Q35 without a W12 LUT or 8-row `FIVE_lin` (e.g., an upstream representation with `≤ 25` live wires across `DIV1`–`DIV2` whose residual has unit quadratic coefficient `1·P^2` or direct reciprocal digits), and (b) avoid separate `Q_0(v)` multiplication in `BM_HEAD`.

---

## 4. Reproducibility (Isolated in `architecture/neon58_width/`)

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
$PY = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
& $PY -B architecture/neon58_width/explore_math.py
& $PY -B architecture/neon58_width/build_q35_prototypes.py
& $PY -B architecture/neon58_width/verify_complete_q35.py
```

Key artifacts under `architecture/neon58_width/`:
- [REPORT.md](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/REPORT.md)
- [results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/results.json)
- [prototypes_part1.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/prototypes_part1.json) · [alg_lin_verified.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/alg_lin_verified.json)
- [build_q35_prototypes.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/build_q35_prototypes.py) · [verify_complete_q35.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/verify_complete_q35.py) · [explore_math.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/explore_math.py)
- [fusion36_copy/](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/neon58_width/fusion36_copy) (isolated Apache-2.0 source copy with `LICENSE`, `NOTICE`, `LICENSES/` retained, `output/` and `tmp/` omitted)
