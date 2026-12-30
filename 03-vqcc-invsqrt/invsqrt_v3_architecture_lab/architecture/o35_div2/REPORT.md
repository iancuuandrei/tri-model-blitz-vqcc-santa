# `o35_div2`: Optimized `m=6, F2=1, Q=35` `DIV2 + D2_LOW + SCALE` Drop-In Block

## 1. Executive Summary

We deliver a concrete, wire-agnostic, gate-level drop-in replacement for the `m=6, F2=1, Q=35` `DIV2 + D2_LOW + SCALE` tail of the `council58` frontend ([div2_scale_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/div2_scale_opt.py)), saving **12.50 expected Toffoli-equivalent products (`-437.50` score points at `Q = 35`)** while preserving the exact signed 20-bit encoded word `P`, divisor `v`, saturated scale `min(k, 7)`, and **6 clean `|0>` free wires** at `peak = 35` qubits.

| Metric | Baseline (`council58/m6_0/u5_front.json`) | Delivered (`o35_div2`) | Delta |
|---|---:|---:|---:|
| `DIV2` (fwd + rev) | `117.0 + 124.5 = 241.50` | `117.0 + 123.5 = 240.50` *(incl. bundled `D2_LOW`)* | `-1.00` (vs `D2`) |
| `D2_LOW` (fwd + rev) | `0.0 + 5.0 = 5.00` | *(bundled into `DIV2`)* | `-5.00` (net **`-6.00`** for `DIV2+D2_LOW`) |
| `SCALE` (fwd + rev) | `1.0 + 16.0 = 17.00` | `1.0 + 9.5 = 10.50` | **`-6.50`** |
| **`DIV2 + D2_LOW + SCALE` subtotal** | **`263.50`** | **`251.00`** | **`-12.50`** (`-437.50` pts at `Q=35`) |
| **Full `u5_front` (`NORM+ROOT+CENTRE+D1+DIV2+SCALE`)** | **`809.50`** | **`797.00`** | **`-12.50`** |
| Full `u5_front` static products | `835` | **`822`** | **`-13`** |
| Full `u5_front` `HMR` measurements | `622` | **`610`** | **`-12`** |
| Full `u5_front` conditional repair intervals | `36` (`72` branch checks) | **`21`** (`42` branch checks) | **`-15`** |
| Peak qubits / Free clean wires after `SCALE` | `35` / `6` | **`35` / `6`** | `0` / `0` |
| Strict remaining budget for `P -> U` middle (`< 58,000` at `Q=35`) | `95.330817` | **`107.830817`** | **`+12.500000`** |

All results are verified directly on the real emitted KMX circuits via independent rational gate auditing (`audit_cost.count`), multi-seed random-HMR simulation (`K.Sim`) across multiple random wire allocations, and **exhaustive 3,133,452-input QHDL `BitSim` symbolic HMR measurement proofs (`branches.proof_batch`) and end-to-end backend bridge checks** (`margin = 28,958,391` at `x = 1,075,946`, `residual_signs = 0`).

---

## 2. Exact Breakdown of the `-12.50 T` Savings

### 2.1 `DIV2 + D2_LOW` (`246.50 -> 240.50 T`, **`-6.00 T`**)

An exhaustive affine-invariant scan over all 19 rows of `m=6, F2=1` `DIV2` confirmed that exactly two rows possess affine pre-addition target bits: `j = 1` (`u[18] == u[19]`) and `j = 14` (`u[-1] == u[7] ^ v[0]`). We exploit both to their exact single-row/cross-row limits and bundle `D2_LOW`:

| Sub-block | Baseline (Fwd + Rev) | Delivered (Fwd + Rev) | Saving | Mechanism |
|---|---:|---:|---:|---|
| `DIV2 j = 1` | `7.0 + 7.5 = 14.50` | `7.0 + 6.0 = 13.00` | **`-1.50`** | `undo_first`: HMR-measure & free constant framed top bit `u[18]` (`C: 5 -> 6` fits all `L = 6` carries with 0 ghosts); repay top carry via 0-T `CZ`. |
| `DIV2 j = 2..11` (10 rows) | `70.0 + 75.0 = 145.00` | `70.0 + 75.0 = 145.00` | `0.00` | `L = 6, C = 5` (single-row lower bound `7.50 T`); tag `'DIV2'` enables `pay2` (`CCZ` instead of `CANDC+CANDE`, saving `10` HMRs & `10` conditional intervals). |
| `DIV2 j = 12` | `7.0 + 7.5 = 14.50` | `7.0 + 7.5 = 14.50` | `0.00` | `L = 6, C = 5`; `pay2` enabled (`-1` HMR). |
| `DIV2 j = 13` | `6.0 + 6.0 = 12.00` | `6.0 + 6.0 = 12.00` | `0.00` | `L = 5 <= C = 5` (already zero overhead). |
| `DIV2 j = 14` | `7.0 + 8.0 = 15.00` | `7.0 + 6.5 = 13.50` | **`-1.50`** | **In-place `c_1` on `u[-1]` + generalized live-wire `HMR+CCZ(c_2)`:** At entry to `j = 14` reverse, `u[-1] = v_1 ^ u_7 ^ v_0 ^ c_1`. Recovering `c_1 = 1 ^ (~v_0 & s_{14})` in-place on `u[-1]` costs `0 T` and `0` ancillas; compute `c_2 = MAJ(v_1, b_1, c_1)` (`1.0 T`); `and_erase` & permanently free `u[-1]` (`0 T -> C = 4` for `L = 4` upper carries -> `5.0 T`, 0 ghosts); erase `c_2` via exact cubic ANF `c_2 = 1 ^ s_{14} ^ u_7 ^ v_0 ^ v_1 u_7 ^ v_1 v_0 ^ u_7 s_{14} ^ v_0 s_{14}(v_1 ^ u_7)` using 1 conditioned `CCZ` (`0.50 T`). |
| `DIV2 j = 15` | `6.0 + 6.5 = 12.50` | `6.0 + 6.5 = 12.50` | `0.00` | `L = 5, C = 4`; `pay2` enabled (`-1` HMR). *(At `Q >= 36`, automatically bundled into `D2_LOW` for `-1.50 T` more.)* |
| `DIV2 j = 16, 17, 18` + `D2_LOW` | `12.0 + 12.0 + 5.0 = 29.00` | `12.0 + 9.0 + 5.0 = 26.00` | **`-3.00`** | Adaptive bundle (`keep_count = min(len(c.free) - 1, 4)`): at `Q = 35` keeps `w_{18}, w_{17}, w_{16}` live from `D2_LOW` (`5.0 T`), consuming & `and_erase`-ing them in reverse `j = 18, 17, 16` (`2.0 + 3.0 + 4.0 = 9.0 T`, `-1.0 T` each). |
| `DIV2 j = 19` | `2.0 + 2.0 = 4.00` | `2.0 + 2.0 = 4.00` | `0.00` | Self-inverse 2-bit step on remaining 1 clean wire. |
| **Subtotal `DIV2 + D2_LOW`** | **`246.50`** | **`240.50`** | **`-6.00`** | Peak `35` qubits, `0` conditional repair intervals. |

**Why `j = 2..12` remain at `7.50 T` at `Q = 35`:** During `j = 2..12`, all 30 wires `u[0..19]` (20) + `v[0..5]` (6) + `k[0..3]` (4) are live (`C = 5`). Single-row carry pebbling has lower bound `ovh(L=6, C=5) >= 0.50 T` (`7.50 T`). Dropping `h = k[3]` before `DIV2` reverse is blocked by exact collisions (`x in {4, 16, 64}` share `(D, v)` and `(P_raw, v)`), and parking/un-parking `k - 7` in `(u[19], u[18])` before `j = 2` saves at most `7.0 T` while incurring a second `9.5 T` classifier (`+2.5 T` net loss). When an extra clean wire is available (`Q = 36`), our routine automatically drops `DIV2 + D2_LOW` by a further `-7.00 T` to `233.50 T` (`244.00 T` total with `SCALE`).

### 2.2 Algebraic Compression of `SCALE` (`17.00 -> 10.50 T`, **`-6.50 T`**)

Baseline `short_clean.py` computed `e = and3(flags)` (`2.0 T`), a rank-10 quadratic `hi` (`10.0 + 1.0 = 11.0 T`), `unand3(flags, e)` (`1.0 T`), and rank-1 `lo` (`1.0 + 1.0 = 2.0 T`) = `16.00 T` reverse (`17.00 T` total).

We compress `SCALE_rev` from `16.00 T` down to **`9.50 T`** on the pure 26-bit signal vector `sigs = p[0..19] + v[0..5]` using all 6 free clean wires (zero extra `D2_LOW` wires, peak `35` qubits):

1. **Zero-cost `e` uncomputation (`-1.00 T`):** Retain `t_ab = a & b` (`1.0 T`) while `e = t_ab & l` (`1.0 T`) is live; erase both via `and_erase` (`0.0 T`) instead of `unand3`.
2. **Factored `Q1(rank-1) & Q2_STUMP(2.5 T)` for `h = [k >= 8]` (`5.50 T` given `e`, vs `11.00 T` baseline, `-5.50 T`):**
   - Synthesized via [find_scale_killer.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/find_scale_killer.py) exploiting the 11 linear dependencies `P_enc(x) ^ P_enc(4x) = 3` (`x = 4..15`) and seeded low-error affine descent.
   - `Q1 = L0_1 ^ (A_1 & B_1)` (`SCALE_Q1 = (6990390, 58496208, 73743776)`) equals `1` on all 63 `k >= 8` inputs and kills 139/192 `k = 7` inputs, leaving `sub = 63 + 53 = 116` inputs.
   - `Q2 = L0 ^ (w & (L1 ^ (La & Lb)))` (`SCALE_Q2_STUMP = (29185985, 17778535, 41941102, 123140382, 6679943)`, `rank(w, La, Lb) = 3`) matches `[k >= 8]` identically on all 116 retained inputs.
   - **Exact 6-wire schedule (zero swaps, zero `e1` CCZ):** Reordering LIFO `c.free` so pop #5 (`t1`) lands directly on wire `h = k[3]` gives peak live `35` (`{t_ab, e, z1, e1, t1, t0}`), frees `h` via `hmr(t1)` (`0 T` Z/CZ), reclaims `h` directly for `h = e1 & t0` (`1.0 T`), erases `t0` via `hmr(t0)` + `Z/CZ` + 1 `_ccz_affine_triple` (`0.50 T`), and erases `e1, z1, e, t_ab` at `0.00 T` each.
3. **2-hyperplane intersection `t = h & L1 & L2` (`2.00 T`, `0 T` erase):** On the 63 `k >= 8` inputs, `SCALE_LO_PAIR = (97099699, 68316420)` separates the 12 `k = 9` inputs via `wt = h & L1` (`1.0 T`), `t = wt & L2` (`1.0 T`), `_and_erase_wire_affine(h, L1, wt)` (`0.0 T`).

Total `SCALE_rev`: `2.0 (t_ab, e) + 2.0 (Q1, e1) + 3.5 (Q2_STUMP + h) + 2.0 (t) = 9.50 T` (`10.50 T` with `1.0 T` forward).

---

## 3. Drop-In Interface & Integration Instructions

The drop-in entry point is `div2_scale_clean(c, d, v, k)` in [div2_scale_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/div2_scale_opt.py):

```python
from div2_scale_opt import div2_scale_clean

# Directly after NORM + ROOT + CENTRE + short_div1.build(c, retire=True):
#   d: 19 wires (signed 19-bit DIV2 dividend D, LSB first)
#   v: 6 wires  (q - 64, LSB first)
#   k: 4 wires  ([a, b, l, h] = 4-bit scale k in 0..9, LSB first)
#   len(c.free) >= 6 (6 clean |0> wires at Q=35, arbitrary indices)
p, flags = div2_scale_clean(c, d, v, k)
# Output state:
#   p     : 20 wires holding signed 20-bit scale-encoded P (exact match to council58/p0.npy)
#   v     : unchanged (same 6 wires & values)
#   flags : list(k[:3]) holding min(k, 7); k[3] freed into c.free
#   c.free: 6 clean |0> wires (disjoint from p + v + flags), peak = 35
# Inverse:
#   rev = c.rev(c.ops)  # restores (d, v, k) and all scratch to |0> with 0 net HMR phase error
```

To replace `pair(c, retire=True)` + `D2_LOW` + `SCALE` in `architecture/council58/short_clean.py`:
1. Call `c, d, left = short_div1.build(c, retire=True)` after `CENTRE` (with `assert left == []`).
2. Call `p, flags = div2_scale_clean(c, d, list(range(16, 22)), list(range(22, 26)))` (or pass any dynamic wire lists `(d, v, k)`).
3. No changes to `NORM`, `ROOT`, `CENTRE`, `D1`, `P -> U`, or `back_without_t.kmx` are required; `P`, `v`, `flags`, `free`, and `split_op = 5226` match `council58/m6_0/u5_front.json` verbatim.

---

## 4. Optional 1-Residual Alternative (`div2_scale_carry1`) & Realistic Backend Costs

We also implemented, simulated, and audited `div2_scale_carry1(c, d, v, k)` in [div2_scale_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/div2_scale_opt.py), which keeps the single `DIV2` fractional residue `u[-1]` live past `SCALE` (outputting `P(20) + v(6) + min(k,7)(3) + u[-1](1) = 30` live wires, **5 free wires**).

| Variant | `DIV2 + D2_LOW` | `SCALE` | Subtotal | Free wires | Realistic Q=35 End-to-End Cost |
|---|---:|---:|---:|---:|---|
| **Primary `div2_scale_clean`** | `240.50` | `10.50` | **`251.00`** | **6** | **Composes directly with `back_without_t.kmx` (`511.5 T`, peak 35); `+12.50 T` middle budget.** |
| Optional `div2_scale_carry1` | `238.50` | `11.00` | `249.50` (`-1.50` local) | 5 (+1 residue) | **Infeasible at `Q = 35` into backend (`C: 2 -> 1`); strictly dominated.** |

**Why `div2_scale_carry1` only saves `1.50 T` locally and loses globally:**
1. **Small local saving (`-1.50 T`):** Eliminating `D2_LOW` saves `-5.00 T`, but unbundling `j = 16, 17, 18` gives back `+3.00 T`, and running `SCALE_rev` with 5 free wires forces dropping `z1` early (`+0.50 T` for `_ccz_affine_triple` on `hmr(e1)` -> `10.00 T` rev), leaving only **`-1.50 T`** net (`249.50` vs `251.00 T`).
2. **Hard `Q = 35` backend obstruction (`council58/m6_0/backend.json`):** `HEAD`, `BM`, `BM_TAIL`, and `END` (`short_router.route`) all run at **33 live / 2 free wires** (`peak = 35`). Carrying `u[-1]` drops backend free wires to `C = 1`, which violates the hard `C >= 2` requirement of `NW.fwd`, `core.partial_bank` (`C == 2`), and `short_router.route` (`len(c.free) == 2`).
3. **Retiring `u[-1]` after `P -> U` (before `HEAD`) loses net:** The `P -> U` middle loses 1 clean wire (`6 -> 5`, adding `+2` to `+4 T` pebbling overhead), AND `u[-1]` ceases to be a low-rank quadratic after the nonlinear `P -> U` map. Enlarging to `Q = 36` adds `> +1,600` score points vs `52.5` pts saved.

---

## 5. Verification Summary & Artifacts

Executed via `D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe -B architecture/o35_div2/verify_all.py` with `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1` (`37.04s` total wall time, modest RAM):

1. **Standalone wire-independence (`clean_q35`, `clean_q36`, `carry1_q35`):**
   - `clean_q35`: 5 wire permutations × 5 random HMR seeds × 5,116 reachable inputs (all `x = 1..1024` + 4,092 random) -> 0 state/phase errors; `audit_cost.count = 251.00 T` (`208` HMRs, `258` static = `244` CCX + `14` prob-1/2 CCZ); QHDL `BitSim` symbolic proof `residual_signs = 0`, `conditional_intervals = 0`.
   - `clean_q36`: 2 wire permutations × 5 seeds -> `244.00 T` (`-7.00 T` automatic adaptation when a 7th free wire is present); symbolic proof `residual_signs = 0`.
   - `carry1_q35`: 3 wire permutations × 5 seeds -> `249.50 T` (`207` HMRs); symbolic proof `residual_signs = 0`.
2. **Full 3,133,452-input drop-in `u5_front` integration & backend bridge:**
   - [o35_u5_front.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/o35_u5_front.kmx) (`SHA-256: a8b658d7a81be4507ed73a37f126c044d1a5cf906f9bab560353b5986aaaea70`): `audit_cost.count` confirms **`797.00 T`** (`822` static, `610` HMRs, `direct_t = 1`, `CCX = 722.0, CSWAP = 66.0, CCZ = 9.0`).
   - Verified across **all 3,133,452 legal inputs** via QHDL `BitSim` against read-only `council58/p0.npy`, `council58/base.npy`, and `council58/m6_0/back_without_t.kmx`: exact `P`, `v`, `min(k, 7)`, all 6 clean free wires `== 0`, exact restoration, exact phase margin `28,958,391` at `x = 1,075,946` (`max_error_ratio = 0.9999543821`).
   - Exhaustive **3,133,452-input QHDL `BitSim` symbolic HMR measurement proof** (`branches.proof_batch`): `residual_signs = 0`, `input_restored = True`, `scratch_clean = True`, all `610` measurements and all `21` conditional intervals (`42` branch assignments) verified.
   - Multi-seed random-HMR `K.Sim` round-trip check: 5 seeds × 16,384 stratified inputs (all `x = 1..4096` + 12,288 random) -> `0` state or phase mismatches.

### Files in `architecture/o35_div2/`
- [div2_scale_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/div2_scale_opt.py) — Drop-in `div2_scale_clean(c, d, v, k)` and optional `div2_scale_carry1(c, d, v, k)` implementations.
- [verify_all.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/verify_all.py) — Complete standalone + full 3,133,452-input verification, KMX emission, `audit_cost`, QHDL symbolic proof, and `results.json` generator.
- [results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/results.json) — Exact machine-readable costs, hashes, row ledgers, symbolic proof summaries, and 1-residual analysis.
- [o35_u5_front.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/o35_u5_front.kmx), [standalone_clean_q35.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/standalone_clean_q35.kmx), [standalone_clean_q36.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/standalone_clean_q36.kmx), [standalone_carry1_q35.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/standalone_carry1_q35.kmx) — Audited KMX outputs.
- [find_scale_killer.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/find_scale_killer.py), [search_scale_v2.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/search_scale_v2.py), [synth_scale_fast.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/synth_scale_fast.py), [scale_best.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div2/scale_best.json) — Reproducible `SCALE_rev` classifier synthesizer and verified mask export.
