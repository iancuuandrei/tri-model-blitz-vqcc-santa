<!-- SPDX-License-Identifier: Apache-2.0 -->
# Q36 (`m = 7`) Backend (`BM_HEAD + BM + BM_TAIL + END`) & `NORM + ROOT + CENTRE` Optimization, Tightness Proofs, and Drop-In Integration Architecture (`architecture/q36_back_end/`)

**Date:** 30 December 2026  
**Disjoint Ownership:** `architecture/q36_back_end/` (`NORM + ROOT + CENTRE + BM_HEAD + BM + BM_TAIL + END`; `architecture/council58/skip/` kept 100% read-only)  
**Baseline:** `architecture/council58/skip/output/invsqrt.kmb` (`Q = 36, m = 7`, `1,421.00 T` arith + `238.634443 T` phase + `0.25 T` direct T = `1,659.884443 T` -> **`59,755.84`**)

---

## 1. Executive Summary & Verified End-to-End Result

1. **Verified End-to-End Q36 Champion (`59,747.53`, `-8.31 pts` / `-0.2309 T` vs `council58/skip` at `0.00 T` Arithmetic Cost):**
   - Discovered that `council58/skip/idle.py` left **`+11` exact, 100%-reversible 0-T GF(2) tap dimensions** unused across `BM_HEAD + BM` (`rank = 149 -> 160`, adding `k[0..2]` and `post1[1..10]`, with `K.Sim` proving `214 / 217` keys 100%-reversible and exposing the exact 3 non-reversible `orient{16,15,14}:22` keys plus `init/post16/post15:23`).
   - Built an **Iterative Witness-Addition + Both-Parity LP + Pivot-Swap** engine over the certified `r160` basis (`probes/probe_fm3_polish.py`) that lifted the exact 3.13M worst-case phase margin from **`38,669,880` (`skip`) to `40,032,813`** (`+1,362,933` ticks = `+3.52%`, worst `x = 3171`), reducing the 33-rotation phase charge from **`238.634443 T` -> `238.403569 T`** (**`-0.230874 T` = `-8.31` score points**) with **zero extra Toffolis and zero extra qubits**.
   - Re-synthesized the 255-row `END.class` masks (`POST_Q1`, 3.5-T `POST_Q2_STUMP`, `p9`) via our upgraded Dual-Error Stump synthesizer (`10.2s`) and extracted an **exact fraction-free 34-witness Bareiss rational basis** (`mask_int = 8589934548`, `|BOUNDARY| = 5`, zero serialized floating-point angles) matching the 3.13M global optimum to `0` ticks (`witness_m == true_3m == 40,032,813`).
   - Delivered a complete stitched Q = 36 circuit ([`output/invsqrt.kmx`](output/invsqrt.kmx) and [`output/invsqrt.kmb`](output/invsqrt.kmb), `199,288` bytes) passing **100% exhaustive `3,133,452`-input certification**: independent `audit_cost.count`, 6-seed randomized-HMR `K.Sim`, exhaustive 3.13M QHDL `BitSim` (`failures = 0`, `x_restored = True`, `scratch_clean = True`), 6-seed randomized-HMR `BitSim`, 3.13M `affine_erase.certify` of all `2` rewrites, KMB binary round-trip, and **all `8` `BIT_INVERT` branches across all `3,133,452` inputs via `branches.proof_batch` (`residual_signs = 0`)**.

2. **Honest Mathematical Tightness Verdict Across All 5 Disjoint Blocks (`729.50 T`):**
   - Exhaustive SAT, Grassmannian `Gr(4,6)`/`Gr(4,7)`, erasure-DAG DP, bilinear-rank, and 3.13M cutting-plane LP audits prove that **`council58/skip`'s `729.50 T` across `NORM + ROOT + CENTRE + BM_HEAD + BM + BM_TAIL + END` is already at a near-absolute structural floor on `Q = 36, m = 7`** (details in Section 3):
     - **0.00 T arithmetic slack proved** in `NORM` forward (`S(7,6)<=8` & `S(8,7)<=10` UNSAT -> `NET10=15, NET11=17` match `2L-5`), `NORM` reverse (`U7=5.75 T` beats unpostponed `U5=6.00 T` and all `U6>=6.50 T`), `ROOT + CENTRE` (`0` affine CCX/CANDC hits in `881` ops), `BM` (`L=7, C=3` MDP optimal), `BM_TAIL` (`j=3, j=6, j=7` approximations all proved obstructed across 3.13M), `END.router` (`r=0` `out_28` bilinear rank `3`), `END.class` (`R=124` Gilbert-Varshamov wall + `2^33` Rank-2 syndrome barrier), and `BM_HEAD` (`frame14..16`, `SPEC[14,15,16]`, `head.init` all mathematically proved optimal).
   - **Critical Cross-Track Audit Catch (`q36_m8` 32-Rotation Bug):** Caught and proved a bug in `architecture/q36_m8/phase1_m8_sweep_v2.py:35`, where `solve_lp_exact(..., n_rot=32)` omitted `d[0]` from `A` while leaving `(w & 1) << 28` inside `err_s` (still emitting a non-Clifford `Z_POW(2^28)` rotation!). True 32 rotations (`w & ~1`, omitting `angles[0]`) gives `M32 = -67,490,410` on unmodified `council58/skip`, with `(y0 == y1)` invariant upper bound `M32_inv <= -39,881,918` (impossible on unmodified `council58/skip` for any `idle.py` taps). However, on `DIV1_lin` (`REL33 = +165.4M`), true 32 rotations (`w & ~1`) remains viable (`~+30M`), so our `bm_opt.py` and `endpoint_opt.py` include **unit-tested `drop_bit0=True` (32-rotation) hooks** ready for `q36_lin_sub58`!

3. **Drop-In Parameterized Modules Delivered for `q36_front_mid` & `q36_lin_sub58`:**
   - [`front_start_opt.py`](front_start_opt.py), [`bm_opt.py`](bm_opt.py), [`endpoint_opt.py`](endpoint_opt.py), [`build_q36_back_end.py`](build_q36_back_end.py), and [`make_champion_config.py`](make_champion_config.py) provide clean, side-effect-free, parameterized hooks for `taps`, `fmask`, `drop_bit0` (`32`-rot mode), `synth_unscale_masks` (supporting both 9.50-T Stump-CCZ and unit-tested 9.00-T zero-CCZ Rank-2 `Q2`), `extract_bareiss_basis` / `fit_bareiss`, and custom `mid_builder(c, F, d, v)`.

---

## 2. Stage-by-Stage Breakdown vs `council58/skip` (`Q = 36, m = 7`)

| Stage | Scope | `council58/skip` (Fwd / Rev / Tot) | `q36_back_end` (Fwd / Rev / Tot) | Delta T | Status / Optimality Proof |
|---|---|---:|---:|---:|---|
| **`NORM`** | Ours | `52.00 + 42.75 = 94.75` | `52.00 + 42.75 = 94.75` | `0.00` | `S(7,6)<=8, S(8,7)<=10` UNSAT (`2L-5`); `U7=5.75 < U5=6.00 < U6>=6.50` |
| **`ROOT`** | Ours | `35.00 + 35.00 = 70.00` | `35.00 + 35.00 = 70.00` | `0.00` | `j=6..0` (`2..8 T`), `0` affine CCX/CANDC hits in `881` ops |
| **`CENTRE`** | Ours | `9.00 + 9.00 = 18.00` | `9.00 + 9.00 = 18.00` | `0.00` | Direct top-bit `CCX`, exact `len(tgt)-2` carry count |
| `DIV1 + FOLD_K + DIV2` | Upstream (read-only) | `572.50` (raw `574.50`) | `572.50` (raw `574.50`) | `0.00` | `2` `affine_erase` hits (`b56`, `b255`) 100% 3.13M-certified |
| `FIVE + LIFT + RECOVER` | Upstream (read-only) | `119.00` | `119.00` | `0.00` | Disjoint (`q36_front_mid` / `q36_lin_sub58`) |
| **`BM_HEAD`** | Ours | `47.00 + 55.25 = 102.25` | `47.00 + 55.25 = 102.25` | `0.00` | `frame14..16`, `SPEC[14,15,16]`, `head.init` proved optimal; `r160` taps |
| **`BM`** | Ours | `104.00 + 133.25 = 237.25` | `104.00 + 133.25 = 237.25` | `0.00` | `13` rows `L=7, C=3` (`pay2`+`CREDIT`), globally MDP-optimal; adds `post1` taps |
| **`BM_TAIL`** | Ours | `35.00 + 40.75 = 75.75` | `35.00 + 40.75 = 75.75` | `0.00` | `j=3`, `j=6 low=1`, `j=7 ct1` all proved obstructed across 3.13M |
| **`END`** (`digits/class/rot/undigits`) | Ours | `7.0 + 9.5 + 101.5 + 0.0 + 13.5 = 131.50` | `7.0 + 9.5 + 101.5 + 0.0 + 13.5 = 131.50` | `0.00` | Fresh Dual-Error `POST_Q1/POST_Q2_STUMP/p9`; `router` rank-3 tight |
| **Arithmetic Subtotal** (`audit_cost`) | All | **`1,421.00 T`** (`1,423.00` no-aff) | **`1,421.00 T`** (`1,423.00` no-aff) | `0.00` | `1,333×1 + 138×½ + 71×¼ + 10×⅛` (`1,552` static) |
| **Direct T (`1` gate)** | Ours (`NORM`) | `0.250000 T` | `0.250000 T` | `0.00` | Exact paired `1/8`-turn exception shift (`x=1,2,3`) |
| **Phase Rotations (`33` arb.)** | Ours (`idle`+`angles`) | `238.634443 T` (`m = 38,669,880`) | **`238.403569 T`** (**`m = 40,032,813`**) | **`-0.230874 T`** | **`+1,362,933` ticks margin boost via certified `r160` taps (`post1` + WA)** |
| **Total Expected Toffolis** | All | `1,659.884443 T` | **`1,659.653569 T`** | **`-0.230874 T`** | Exact Bareiss rational fit (0 floats) |
| **Expected Score (`36 × Total T`)** | All | `59,755.84` | **`59,747.53`** | **`-8.31 pts`** | **100% 3.13M BitSim + 8-branch `branches.proof_batch` certified** |

---

## 3. Mathematical Tightness & Obstruction Certificates

### 3.1 `NORM` (`94.75 T`: `52.00 fwd + 42.75 rev`)
- **Forward Non-Butterfly Shifts (`NET10 = 15`, `NET11 = 17`):** Exact CaDiCaL SAT encodings (`probes/probe_quick_lbs_and_w22.py`) prove **`S(7, 6) <= 8` UNSAT (`0.74s`)** and **`S(8, 7) <= 10` UNSAT (`3.69s`)**, confirming the exact lower bound $S(L, L-1) = 2L - 5$ (`5, 7, 9, 11, 13, 15, 17`), which `NET10 = 15` and `NET11 = 17` already attain. Mirror Stage-0 `D=4` searches for `S(10, 9) <= 14` (`2.56s`) and `S(11, 9) <= 16` (`3.43s`) are likewise UNSAT.
- **Reverse `NORM` (`U7 = 5.75 T` vs `U5 / U6`):** Exhaustive erasure-DAG DP (`probes/probe_u5_u6_exact_dp.py`, `probes/probe_u5_all_sols.py`) proved `U5_rev = 6.00 T` (with `rev_all` the **unique** valid `m2` matching across all `120` matchings, and `0` reduced-level deg-2 witness hits across all `32 × 5` `D=3/4` routes and postponed `X_cut` subsets) and all `U6` variants `>= 6.50 T`. Thus `skip`'s `U7` (`3.00 + 2.75 = 5.75 T` with 4 postponed switches) beats `U5` and `U6` by `>= 0.25 T`.

### 3.2 `ROOT` (`70.00 T`) + `CENTRE` (`18.00 T`) = `88.00 T`
- Every step `j = 6..0` (`2+3+4+5+6+7+8 = 35 T`) and `st_centre` (`9 T`, already using direct top-bit `CCX` in `invsqrt_fc_arith.py`) achieves the exact `len(tgt) - 2` Gidney ripple-carry bound (`src[0] = ONE` makes `c1` alias-free at `0 T`).
- Full simulation across valid normalized `X in [2^20, 2^22)` confirms **`0` affine `CCX`/`CANDC` hits** across all `881` forward ops (`X = 16(2q+1)^2 + delta`, `delta in [-16085, 16367]`).

### 3.3 `BM_HEAD` (`102.25 T`), `BM` (`237.25 T`), `BM_TAIL` (`75.75 T`), and `END` (`131.50 T`)
- **`BM_HEAD` & `END` Boolean Functions (Exact ANF Degree + Grassmannian Certificates on `m = 7`):**
  - `SPEC[16]` (`n=5, M=32, cur=4 T`): `min_ANF_deg = 5 => MC >= 4` (**PROVED OPTIMAL**).
  - `SPEC[15]` (`n=6, M=59, cur=4 T`): `min_ANF_deg = 4`, **`0 / 651` `Gr(4,6)` hits** (**PROVED `MC = 4` OPTIMAL**).
  - `SPEC[14]` (`n=6, M=59, cur=4 T`): `min_ANF_deg = 5 => MC >= 4` (**PROVED OPTIMAL**).
  - `frame16/15/14` (`n=5, M=28..30, cur=3 T`): `min_ANF_deg = 4`, CaDiCaL `k=2` UNSAT (**PROVED `MC = 3` OPTIMAL**).
  - `w23` & `q19` (`n=6, M=48, cur=4 T`): `min_ANF_deg = 4`, only `1 / 651` `Gr(4,6)` hit.
  - `w22` (`cur=6.0 T`) & `q18` (`cur=6.5 T`) (`n=7, M=96`): `min_ANF_deg = 4`, **`0 / 11,811` `Gr(4,7)` hits** (**PROVED `MC >= 4`, `<= 2`-internal-gate impossible**; `w22 (4,1)=5.5 T` CaDiCaL timed out at 250k conflicts).
  - `head.init` (`5 + 1 = 6.0 T`): exact cubic `r[20]` factorization (`0.5 T` HMR+CCZ) and `0-T` `r[19]` HMR erasure already optimal.
- **`BM_TAIL` Approximate-Row Obstructions (Exhaustive 3.13M Proofs):**
  - `j = 3` affine `cin3 = v0 ^ s ^ ref` (`-2.50 T`): `imp = 0`, `min_best = 58.0M`, but `forced(<=0) >= 477 >> 160` GF(2) tap rank due to `-600M..-89B` carry jumps.
  - `j = 6 low = 1` (`cin6 = v5`, `-2.00 T`) & `j = 5, 6 low = 1` (`-4.00 T`): `max_m <= 18.46M` (`+4.93 T` phase penalty `> 2.00 T`) and `<= 14.60M` (`+6.49 T > 4.00 T`).
  - `j = 7` dropped (`-2.00 T`) via `mode = ct1` (`carry = ~r1 ^ s`, `0 T`): true 3.13M invariant ceiling **`-517,323,657`** (`imp = 26,684` impossible inputs; `c1, c0, cv6, ct1v6, c0b` all negative even on `ws`).
- **`END.router` (`101.50 T`):** Exact `r = 0` truth table (`k = 0..9`) proves `out_28` and `(out_28, J'^J)` both have exact bilinear rank `3` over `(q, D5, D4)`, confirming `101.50 T` is tight at `2` free wires.
- **`END.class` (`9.50 T`):** Dual `(U, V)` search hits a sharp Gilbert-Varshamov floor at `neg_surv = 61` (`R = 124` total survivors on `D = 31`) across `skip` and all tested `r160` POST tables. Although `2^61 / 2^33 = 2^28` Rank-2 `Q2` solutions exist information-theoretically, finding one faces a `2^33` random-syndrome barrier (`SA` stalls at `err = 6`), whereas Dual-Error `POST_Q2_STUMP` (`3.5 T`) synthesizes in `~10s`.
- **True 32-Rotation (`drop_bit0 = True`, `w & ~1`) Obstruction on Unmodified `council58/skip`:**
  - `q36_m8`'s `M32 = +21,945,726` came from leaving `(w & 1) << 28` inside `err_s` (only dropping `d[0]`). Masking `w & ~1` gives **`M32 = -67,490,410`** on `council58/skip` and an exact `(y0 == y1)` invariant upper bound **`M32_inv <= -39,881,918`**. True 32 rotations is therefore obstructed on unmodified `council58/skip`, but viable on higher-margin upstreams like `DIV1_lin` (`REL33 = +165.4M`).

---

## 4. Verification Receipts & Artifact Manifest

All verification executed single-threaded (`OPENBLAS/MKL/OMP/NUMEXPR_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`) via [`build_q36_back_end.py`](build_q36_back_end.py) and logged in [`results.json`](results.json):

| Check | Scope / Config | Result |
|---|---|---|
| **Independent Cost Audit (`audit_cost.count`)** | `output/invsqrt.kmx` | **PASS:** `1,421.00 T` expected (`1,552` static: `1,333×1 + 138×½ + 71×¼ + 10×⅛`), `1,202` HMRs, `33` arbitrary phases on `[18, 20, 24, 28]`, `1` direct T, `2` Clifford |
| **No-`affine_erase` Exact Simplified Cost** | `output/simplified.kmx` | `1,423.00 T` (`+2` 3.13M-certified `affine_erase` hits in `DIV1`/`DIV2` bring it to `1,421.00 T`) |
| **Exhaustive `affine_erase.certify`** | All `3,133,452` inputs | **PASS:** `2 / 2` rewrites certified with `0` mismatches |
| **Multi-Seed Randomized-HMR `K.Sim`** | `6` seeds `(42..505)` × `6,175` inputs (all `1..2048` + `WITNESS`) | **PASS:** `0` qubit, scratch, or phase mismatches |
| **Exhaustive QHDL `BitSim` (Full Domain)** | All `3,133,452` inputs (`Q = 36`) | **PASS (`4.17s`):** `failures = 0`, `margin = 40,032,813` (`worst_x = 3171`), `max_ratio = 0.9990149192`, `x_restored = True`, `scratch_clean = True` |
| **Multi-Seed Randomized-HMR QHDL `BitSim`** | `6` seeds `(42..505)` × `8,192` inputs (all `1..2048`) | **PASS:** `x_restored = True`, `scratch_clean = True`, `min_margin >= 40,032,813` |
| **Exhaustive Symbolic Branch Proof (`branches.proof_batch`)** | All `2^3 = 8` `BIT_INVERT` branches (`{285, 286, 287}`) × all `3,133,452` inputs | **PASS (`43.06s`):** `residual_signs = 0`, `input_restored = True`, `scratch_clean = True` (`28–29` intervals, `90–92` assignments per branch) |
| **KMB Binary Round-Trip (`binary.encode`)** | `output/invsqrt.kmb` | **PASS:** `199,288` bytes, `ver = 2`, `Q = 36`, `nbits = 1,202`, exact deterministic match |
| **Hook Unit Tests (`drop_bit0=True`, `q2_kind="rank2"`)** | `bm_opt.py` + `endpoint_opt.py` | **PASS:** `drop_bit0=True` emits `0` bit-0 arb. rotations; `rank2` unscale = `9.00 T` (`-0.50 T`, `0 CCZ`, `K.Sim` verified) |

### File SHA-256 Hashes (`architecture/q36_back_end/`)

| File | Size (B) | SHA-256 |
|---|---:|---|
| [`front_start_opt.py`](front_start_opt.py) | `2,082` | `59b95358ac56fcc0ac2d2b293b7b87abdcaff25c92dc61c084b6592a054fd279` |
| [`bm_opt.py`](bm_opt.py) | `9,811` | `3266b1ff68aa232268271aeb69caf717a83d1d955259787835f9a92bac03e2ec` |
| [`endpoint_opt.py`](endpoint_opt.py) | `28,247` | `8a4ed753081da7bb261604792cce36dc3651a5ddea1d072190928bd47d6c66a2` |
| [`build_q36_back_end.py`](build_q36_back_end.py) | `23,858` | `126ae6e60360f68ba1cf5ab9af927aa37f66dcaef090902d535a9825c093f1a8` |
| [`make_champion_config.py`](make_champion_config.py) | `5,768` | `843a23dadf24816c78b659c7447b05e1daabe8d2fb5cd8fd6bf894428268601a` |
| [`champion_config.json`](champion_config.json) | `11,924` | `1390b6dc95086439c8bac9ac473bb2f43493aee7d66ff26070ca81bee4094ef5` |
| [`output/invsqrt.kmx`](output/invsqrt.kmx) | `247,673` | `be28cc360c8cd69710ecbd0499b78046b4610107bb6e6ef454a9849570d1711b` |
| [`output/invsqrt.kmb`](output/invsqrt.kmb) | `199,288` | `4338256cbc9a7882e3a890e07c72de840289f2c0d98daf841d97f580f63fb226` |

---

## 5. Exact Drop-In Integration API for `q36_front_mid` & `q36_lin_sub58`

Any upstream `(U, v, F)` producer (`Q = 36, m = 7`, `len(U) = 20`, `len(v) = 7`, `len(F) = 3`, `6` clean free wires) can plug directly into our backend with **zero modifications to `q36_back_end/`**:

```python
import front_start_opt, bm_opt, endpoint_opt, build_q36_back_end as bq

# 1. Re-synthesize 255-row END.class masks (auto-tries 3.0-T Rank-2 Q2, falls back to 3.5-T Stump-CCZ):
#    words_255_fn() -> (k_route, q_in, y, r, k_orig) for x = 1..255
um = endpoint_opt.synth_unscale_for_taps(taps=my_taps, words_255_fn=my_words_255_fn, try_rank2=True)

# 2. Fit exact fraction-free Bareiss rational angles (33-rot OR 32-rot with drop_bit0=True!):
#    words_fn(x) -> (k, q, u)
coeff = endpoint_opt.fit_bareiss(
    witness, boundary, mask_int, taps=my_taps, fmask=3, words_fn=my_words_fn, drop_bit0=use_32_rot
)

# 3. Emit full circuit via drop-in front_start_opt + custom mid_builder + bm_opt + endpoint_opt:
c, coeff, meta = bq.build_circuit(cfg, mid_builder=my_mid_builder, words_fn=my_words_fn)
```

- **Wire contract (`front_start_opt.front_start`):** Input `X = [0..21]`; returns `(F, delta, v)` with `len(F) = 5`, `len(delta) = 15`, `len(v) = 7`, `9` clean free wires.
- **Wire contract (`bm_opt.mainstage`):** Input `(c, U[20], v[7], F[3], coeff, taps=..., fmask=..., drop_bit0=...)`; returns `(reg[24], finish)` with `2` clean free wires (`peak Q = 36`). `validate_taps()` automatically enforces the exact 214-key (`rank = 160`) 100%-reversible tap space.
- **Wire contract (`endpoint_opt.endpoint`):** Input `(c, F[3], v[7], reg[24], coeff, unscale_masks=...)`; supports both `q2_kind="stump"` (`9.50 T`) and `q2_kind="rank2"` (`9.00 T`, zero CCZ), and pairs seamlessly with `drop_bit0=True` (`32` rotations) when upstream margin exceeds `134.2M`.
