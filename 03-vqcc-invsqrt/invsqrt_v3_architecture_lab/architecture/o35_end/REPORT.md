# `o35_end`: Verified `m=6, F1=5, F2=1, j=0` Q35 END Optimization

## 1. Executive Summary

`architecture/o35_end/` implements a clean-room, drop-in replacement for [`council58/short_end.make`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/council58/short_end.py) targeting the `m=6, F1=5, F2=1, j=0` 35-qubit (`Q = 35`) inverse-square-root backend, preserving:
- the exact 35-qubit input interface (signed 21-bit parity-encoded `U`, 6-bit `v = q - 64`, 3-bit saturated `min(k, 7)`),
- bit-for-bit identical `MAIN` (`HEAD 91.0 + BM 217.0 + BM_TAIL 57.5 = 365.50 T`),
- unchanged 33 arbitrary phase angles, zero bias/mask, and exact `T.obs_standard(y, k)` phase observable,
- peak qubit count strictly **`Q = 35`**.

All circuits were emitted to Kickmix (`.kmx`) and verified over **all 3,133,452 legal inputs** via `K.Sim` (including 5-seed HMR randomization), independent [`audit_cost.count`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/council58/engine/audit_cost.py), independent QHDL `BitSim` + exact symbolic all-outcome HMR sign proof ([`branches.proof_batch`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/council58/engine/branches.py), **`residual_signs = 0`**), and the full two-block Q35 bridge against the read-only [`u5_front.kmx`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/council58/m6_0/u5_front.kmx).

| Mode | Baseline (`short_end`) | Optimized (`o35_end`) | END (`short_end` -> `o35_end`) | Net Saved | Peak `Q` | Q35 Score Impact (`35 * Delta`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`high_t=False`** (primary) | `511.50 T` | **`500.50 T`** | `146.00 T` -> **`135.00 T`** | **`-11.00 T`** | `35` | **`-385.00 pts`** |
| **`high_t=True`** | `512.50 T` | **`502.00 T`** | `147.00 T` -> **`136.50 T`** | **`-10.50 T`** | `35` | **`-367.50 pts`** |

On the full Q35 two-block bridge (`u5_front.kmx` `809.50 T` + `o35_backend_without_t.kmx` `500.50 T` = `1,310.00 T`, `phase_charge = 240.812040 T`, `margin = 28,958,391` at `x = 1,075,946`, `max_error_ratio = 0.9999543821`), the strict remaining arithmetic budget for the `P -> U` map to stay strictly below `58,000` increases from **`95.330817 T`** to **`106.330817 T`** (**`+11.00 T`**).

---

## 2. Stage-by-Stage Gate-Level Breakdown

### 2.1 Backend & END Ledger (`high_t=False` and `high_t=True`)

| Stage | `short_end` (`high_t=False`) | `o35_end` (`high_t=False`) | Delta | `short_end` (`high_t=True`) | `o35_end` (`high_t=True`) | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `HEAD` (`MAIN`, unchanged) | `91.00` | `91.00` | `0.00` | `91.00` | `91.00` | `0.00` |
| `BM` (`MAIN`, unchanged) | `217.00` | `217.00` | `0.00` | `217.00` | `217.00` | `0.00` |
| `BM_TAIL` (`MAIN`, unchanged) | `57.50` | `57.50` | `0.00` | `57.50` | `57.50` | `0.00` |
| `END.digits` (`endpoint.recode`) | `7.00` | `7.00` | `0.00` | `7.00` | `7.00` | `0.00` |
| `END.unscale` | `15.00` | **`9.50`** | **`-5.50`** | `15.00` | **`9.50`** | **`-5.50`** |
| `END.router` | `101.00` | `101.50` | `+0.50` | `101.00` | `101.50` | `+0.50` |
| `END.close` | `9.50` | **`3.50`** | **`-6.00`** | `10.50` | **`5.00`** | **`-5.50`** |
| `END.restore` (`endpoint.recode`) | `13.50` | `13.50` | `0.00` | `13.50` | `13.50` | `0.00` |
| **Total `END`** | **`146.00`** | **`135.00`** | **`-11.00`** | **`147.00`** | **`136.50`** | **`-10.50`** |
| **Total Backend** | **`511.50`** | **`500.50`** | **`-11.00`** | **`512.50`** | **`502.00`** | **`-10.50`** |

Combined scale-classifier + restoration (`unscale + settle_seven + close`) dropped from **`24.50 T`** to **`13.50 T`** (`high_t=False`, **-44.9%**, saving **`11.00 T`**) and from **`25.50 T`** to **`15.00 T`** (`high_t=True`, saving **`10.50 T`**).

### 2.2 Exact Gate-Level Accounting of `unscale + settle_seven + close` (`high_t=False`)

1. **`END.unscale` (`9.50 T`, down from `15.00 T`, `-5.50 T`):**
   - `e = and3(a, b, l)` -> **`2.00 T`** (`t = a & b`, `e = t & l`, `and_erase(a, b, t)`).
   - `t0 = Q1(signals)` (`1.00 T`), `e1 = and_compute(e, t0)` (`1.00 T`), Clifford `HMR(t0)` (`0.00 T`) -> **`2.00 T`**.
   - `c.sat_phase = HMR(e)` -> **`0.00 T`** (deferred across router; eliminates `unand3`, saving **`1.00 T`**).
   - 2-product Stump `Q2_stump`: `t1 = l0 ^ (la & lb)` (`1.00 T`), `t0 = l0_base ^ (w2 & t1)` (`1.00 T`), Clifford `HMR(t1)` (`0.00 T`), `g = and_compute(e1, t0)` (`1.00 T`), `HMR(t0)` with `1 CCZ(w2, la, lb, m_t0)` (`0.50 T`) -> **`3.50 T`**.
   - `m_e1 = HMR(e1)`: repay `g` branch immediately via `Z(g, m_e1)` (`0.00 T`); defer `[k == 7] & Q1` to `router`'s `term_exit(3)`.
   - Low-bit scale update `a ^= g & P8`: `t = P8(signals)` (`1.00 T`), `CCX(g, t, a)` (`1.00 T`), Clifford `HMR(t)` (`0.00 T`) -> **`2.00 T`**.
2. **`END.router` (`101.50 T`, vs `101.00 T`, `+0.50 T`):**
   - Exact 4-residue router (`101.00 T`: `first 18 + lane3 7 + term3 7 + term2_hi 4 + lane2 7 + term2 2 + term1_hi 10 + lane1 7 + term1 2 + term0 18 + restore 19`).
   - Inside `term_exit(3)` on wire `tl = a & b & l = [k == 7]` (already materialized for the router's `h` update): `settle_seven(c, tl)` pulls `Q1`'s single product back through the `k = 7` `first()` permutation `(u, v, x, y) -> (y, u, x ^ u, y ^ v)` and applies one `CCZ(tl, A', B', m_e1)` -> **`+0.50 T`**.
   - At the end of `term_exit(3)` (after `tl` flips `h` from `[k >= 8]` to `[k >= 7]`): `c.z(h, c.sat_phase)` repays `HMR(e)` at **`0.00 T`**.
   - At `term_exit(0)` (when `high_t=False`): instead of erasing `t = ~a_post & ~b_post`, convert it in-place to `t_ab = a_post & b_post` via `c.xor(t, a, b, ONE)` (`0.00 T`) and carry `t_ab` across `unfirst()` (which uses 0 free wires) into `close(k9, t_ab)`.
3. **`END.close` (`3.50 T` for `high_t=False`, down from `9.50 T`, `-6.00 T`):**
   - Quarter-turn `S(k9)` (`0.00 T` Clifford).
   - Convert carried `t_ab = a_post & b_post` into `a_in & b_in` via `c.cx(g, t_ab)` (`0.00 T`, since on `g = 1`, `a_in & b_in = 1` and `a_post & b_post = 0`).
   - `k9`-assisted restoration of `a`: `c.xor(a, g, k9)` (`0.00 T`, since `a_in = a_post ^ [k == 8] = a_post ^ g ^ k9`), then `m_k9 = HMR(k9)` repaid via `CZ(g, p9_l0, m_k9)` + `CCZ(g, p8_la, p8_lb, m_k9)` -> **`0.50 T`** (replaces `2.00 T` recomputed `low()`, saving **`-1.50 T`**).
   - Restore `b, l` (`CX(g, b)`, `CX(g, l)`) and `m_g = HMR(g)` (`0.00 T`), freeing all 3 scratch wires (1 currently holding `t_ab`, 2 free).
   - `m_g`-guarded repayment of `(-1)^(m_g * e * Q1 * Q2_stump)`:
     - `e_w = cand_compute(t_ab, l, m_g)` (**`0.50 T`**) + unconditional `and_erase(a, b, t_ab)` (**`0.00 T`**) (saves **`-0.50 T`** vs recomputing `cand_compute(a, b, m_g)`).
     - `t0_w = cand(Q1, m_g)` (**`0.50 T`**) -> `e1_w = cand_compute(e_w, t0_w, m_g)` (**`0.50 T`**) -> guarded Clifford `HMR(t0_w)` (**`0.00 T`**).
     - Linear `Q2_stump` term `CZ(e1_w, l0_base, m_g)` (**`0.00 T`**).
     - Cubic `Q2_stump` term: `t1_w = cand(l0 ^ (la & lb), m_g)` (**`0.50 T`**) -> `CCZ(e1_w, w2, t1_w, m_g)` (**`0.50 T`**) -> guarded Clifford `HMR(t1_w)` (**`0.00 T`**).
     - Doubly-guarded `HMR(e1_w)` (`PUSH m_g; CCZ(e_w, q1_la, q1_lb, m_e1_c); POP`) -> **`0.25 T`**.
     - Doubly-guarded `HMR(e_w)` (`PUSH m_g; CCZ(a, b, l, m_e_c); POP`) -> **`0.25 T`**.
   - Note on `high_t=True`: keeping `one_direct_t=True` (`direct_t = 1`) requires 1 free wire for `top = and_compute(k9, y24)` (`+1.00 T`) while `g` and `k9` are live, so `keep_tab=False` and `close` pays `+0.50 T` for `cand_compute(a, b, m_g)` -> `close = 5.00 T` (still **`-5.50 T`** vs baseline `10.50 T`).

---

## 3. Synthesized Low-Rank Classifier Recipe (`m=6, F1=5, F2=1, j=0`)

On `x = 1..255` (the entire `k >= 7` domain: `192` rows with `k = 7`, `51` rows with `k = 8`, `12` rows with `k = 9`), the 29 post-recode signals are `signals = word[0..24] + v[0..1] + reg[0..1]`. Each 30-bit integer mask encodes constant `1` at bit `0` and `signals[i]` at bit `i + 1`.

1. **Dual `(U, V) -> La` rank-1 filter `Q1`** ([`synth_classifiers_v2.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/synth_classifiers_v2.py)):
   - Picking disjoint low-positive-weight affine forms `(U, V)` (`|S_U| + |S_V| <= 29`) and solving `La = 1` on `S_U`, `La = 0` on `S_V` reduces `k = 7` survivors from `113/192` (naive `La`-first) down to `60–64/192`.
   - Selected `M6_J0_Q1 = (L0, La, Lb) = (527343393, 111688726, 985829718)` evaluates to `1` on all `63/63` `k >= 8` rows and survives on `64/192` `k = 7` rows (`127` total survivors).
2. **ISD 2-product Stump `Q2_stump`** ([`synth_q2_isd.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/synth_q2_isd.py)):
   - On the `127` survivors, Information Set Decoding finds an affine base `L0_base` with error weight `|E| = 26`, then finds a sparse linear gate `w` equal to `1` on all `26` rows of `E` with total support `|w = 1| = 63`, and fits an exact rank-1 inner quadratic `L0 ^ (La & Lb)` on those `63` rows (`15.6 s` single-threaded).
   - Selected `M6_J0_Q2_STUMP = (L0_base, w, L0, La, Lb) = (967839904, 969036311, 53959536, 634884454, 53652587)`.
   - Exactness: `(Q1 & Q2_stump) == [k >= 8]` on all `255` `k >= 7` rows.
3. **Rank-1 `k = 8` vs `k = 9` classifier `P8`**:
   - Selected `M6_J0_P8 = (L0, La, Lb) = (249185794, 453352586, 743573412)` matches `[k == 8]` on all `63` `k >= 8` rows (and `P9 = (L0 ^ 1, La, Lb)` matches `[k == 9]`).

All masks are embedded as verified constants in [`o35_end.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/o35_end.py) and re-checked dynamically against `short_end.data(cfg, slice(0, 255))` on every call (with automatic dynamic synthesis fallback for other `j` configs).

---

## 4. Full-Domain Verification Summary (`results.json`)

Executed single-threaded (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`) via [`test_o35_end.py --full`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/test_o35_end.py) in `100 s` total wall time; full output recorded in [`results.json`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/results.json).

| Check | `high_t=False` (`o35_backend_without_t.kmx`) | `high_t=True` (`o35_backend_with_t.kmx`) |
| --- | --- | --- |
| Emitted KMX SHA-256 | `77dbb16af9cdf15dc45bffd2366db8a642192bf28305fbf09afdd366ee619d00` | `f1b1aa97b564689b9ea8cd6f8f70dcf8296c5544e1321742eb9ae462fdf1ee60` |
| `audit_cost.count` expected | **`500.50 T`** (`static=534`, `meas=371`) | **`502.00 T`** (`static=536`, `meas=373`) |
| Product probability buckets | `{'1': 468, '1/2': 64, '1/4': 2}` | `{'1': 469, '1/2': 65, '1/4': 2}` |
| Products by kind | `CCX: 464.0, CCZ: 19.5, CSWAP: 17.0` | `CCX: 465.5, CCZ: 19.5, CSWAP: 17.0` |
| Phases & arbitrary wires | `33` arbitrary on `[2, 3, 25, 27]`, `1` Clifford, `0` direct T | `33` arbitrary on `[2, 3, 25, 27]`, `1` Clifford, `1` direct T |
| Multi-seed `K.Sim` HMR (5 seeds × 4,096) | **PASS** (0 errors) | **PASS** (0 errors) |
| Full `K.Sim` (`3,133,452` inputs) | **PASS** (0 qubit/scratch/phase errors) | **PASS** (`margin = 28,958,391` at `x = 1,075,946`, `max_ratio = 0.9999543821`) |
| QHDL `BitSim` + symbolic `branches.proof_batch` (`3,133,452` inputs) | **PASS** (`residual_signs = 0`, `cond_intervals = 22`, `assignments = 44`, `largest_group = 1`, `input_restored = true`, `scratch_clean = true`) | **PASS** (`residual_signs = 0`, `cond_intervals = 22`, `assignments = 44`, `largest_group = 1`, `input_restored = true`, `scratch_clean = true`) |
| Full Q35 `u5_front` bridge (`3,133,452` inputs) | **PASS** (`809.50 + 500.50 = 1,310.00 T`, `margin = 28,958,391`, `phase_charge = 240.812040 T`, remaining `P -> U` budget **`106.330817 T`**) | N/A (`u5_front` supplies the `high_t` eighth-turn) |

Note on `branches.py` compatibility: every `HMR` executes with an empty `PUSH` stack, and every `PUSH`/`POP` block wraps only diagonal phase operations (`NEG`, `Z`, `CZ`, `CCZ`), keeping unconditional self-cancelling `X`/`CX` basis transforms outside `PUSH`/`POP`. This guarantees `largest_group = 1` and exact algebraic cancellation across all `2^371` / `2^373` measurement outcomes.

---

## 5. Analysis vs. 15–25 T Target & Proved/Measured Structural Walls at `Q = 35`

We saved **`11.00 T`** (`146.00 -> 135.00 T`) under the strict constraints (`Q = 35`, unchanged `MAIN`, clean saturated `min(k, 7)` interface, unchanged 33 angles/mask). Our probes and algebraic bounds explain precisely why pushing from `-11.00 T` to `-15..-25 T` hits hard walls unless `MAIN` or the `min(k, 7)` interface changes:

1. **Scale Classifier (`unscale + settle_seven + close = 13.50 T`, down from `24.50 T`):**
   - For `x in 16..63` (`k = 8`) vs `4x in 64..255` (`k = 7`), the normalized dividend `n = 4^k x` is identical and inputs differ only by parity `p ^= 1` hashed through `MAIN`'s division. On `k >= 7` (255 rows in `GF(2)^29`), both `[k >= 8]` and `[k == 9]` have full affine rank `30/30` and behave pseudorandomly with Shannon entropy `log2(C(255, 63)) = 205.2 bits`.
   - A 2-product `Q1(r1) & Q2(r1)` has `~180 < 205.2` bits (below Shannon limit). Our 3-product `Q1(r1) & Q2_stump` sits directly at the Shannon boundary (`~210 bits`).
   - Replacing `Q2_stump` with an exact Rank-2 `Q2` (`Q1(r1) & Q2(r2)`) would save an additional **`0.75 T`** (`END = 134.25 T`, backend **`499.75 T`**). Extensive ISD, greedy-polished low-`wp`/high-`wn` pools, and reverse `Q2 -> Q1` searches all stalled at `|A1 | A2 = 1| >= 65` vs `59` linear degrees of freedom because of the random-code GV minimum weight (`~27 > 16`) without coupled overlap cancellation.
2. **Router (`101.00 T` excl. `settle_seven`):**
   - At `Q = 35`, exactly **2 free wires** are available during `router`.
   - `first + switch + unfirst = 42.0 T` (exact for 4-residue parity routing), `r = 3, 2, 1` lanes match the bilinear lower bound (`3 * 7 = 21.0 T`), `r = 3, 2, 1` terminals match the 2-wire carry chain (`7 + 6 + 6 = 19.0 T`), and `r = 0` (`18.0 T` + `1.0 T` `k9`) is within `~1 T` of the bilinear+cubic bound (`cswap(l, d5, d4)` is forced with 2 free wires).
   - Continuous `eq(r)` carry across `r = 3, 2, 1, 0` saves **`-5.0 T`** (reaching `fusion36`-class router cost), **but requires a 3rd free wire during `router`** (as confirmed in `architecture/neon58_end/exp_end126_3free.py`). Freeing an idle wire during `END` is blocked because `q17` has 191 care states (`>= 4 T` lower bound, realistically `~12–15 T` to free and restore), while `q16`, `r0`, `r1` are entangled with active division/carrier lines.
3. **High Digits & Restore (`digits 7.00 T + restore 13.50 T = 20.50 T`):**
   - Full-domain care-set extraction ([`probe_w23_q19_exact.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/probe_w23_q19_exact.py), [`probe_restore18_and_digits.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/probe_restore18_and_digits.py)) confirmed `w23` (`47`), `w24b` (`23`), `w25` (`7`), `q18` (`95`), `q19` (`47`), `q20` (`23`).
   - All five non-trivial digits are strictly non-quadratic (`w24b`, `q20` at `2.0 T` and `w25` at `1.0 T` are strictly optimal).
   - **Exhaustively proved** zero 1-internal quadratic circuits exist for `w23` (`0/1,953`), `q19` (`0/1,953`), and `q18` (`0/8,001`). Targeted probes of `q18` (currently `6.5 T` via `shear.restore18`) across 8,000 2-depth1 pairs, 12,000 2-depth2 pairs, and 12,000 3-depth1 zero-HMR shear triples returned `0` hits; `w23` and `q19` (`4.0 T` each) returned `0/10,000` hits for 2-depth1 rank-1 (`3.0 T`).

**Path to the remaining 4–14 T (cross-stage co-design outside `o35_end`):**
- Passing a 1-bit `g` / `k >= 8` wire or dirty-interface scale encoding across `MAIN` eliminates re-discovering `[k >= 8]` from hashed post-`MAIN` bits (`~8–11 T`), and freeing a 3rd wire during `router` unlocks continuous `eq(r)` carry (`-5.0 T`), together giving `13–16 T` beyond the clean-interface Q35 wall.

---

## 6. Usage & Reproducibility

### Drop-in Import

```python
import sys, json
sys.path.insert(0, "architecture/o35_end")
import o35_end

cfg = json.loads(open("architecture/council58/body_select0.json").read())
c, doc = o35_end.make(cfg, high_t=False)  # 500.50 T (END = 135.00 T, peak Q = 35)
# c, doc = o35_end.make(cfg, high_t=True)  # 502.00 T (END = 136.50 T, peak Q = 35)
```

### Full-Domain Verification Command (Single-Threaded, Modest RAM)

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:CUDA_VISIBLE_DEVICES=''
& "D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe" -B architecture/o35_end/test_o35_end.py --full
```

### Deliverables in `architecture/o35_end/`

- [`o35_end.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/o35_end.py) — Drop-in module exporting `make(cfg, high_t=False)` and verified `M6_J0_Q1`, `M6_J0_Q2_STUMP`, `M6_J0_P8` masks.
- [`o35_router.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/o35_router.py) — Extended 4-residue router with `sat_phase` repayment, `settle_seven(tl)` `k=7` reuse, and `t_ab` carry export across `unfirst()`.
- [`__init__.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/__init__.py) — Package exports (`make`, masks).
- [`test_o35_end.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/test_o35_end.py) — Full-domain & quick verification suite (`K.Sim`, multi-seed HMR, `audit_cost.count`, QHDL `BitSim` + `branches.proof_batch`, `u5_front` bridge).
- [`results.json`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/results.json) — Complete verified 3,133,452-input metrics and SHA-256 hashes.
- [`o35_backend_without_t.kmx`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/o35_backend_without_t.kmx) / [`o35_backend_with_t.kmx`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/o35_backend_with_t.kmx) — Emitted verified KMX artifacts.
- [`synth_classifiers_v2.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/synth_classifiers_v2.py), [`synth_q2_isd.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/synth_q2_isd.py), [`probe_m6.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/probe_m6.py), [`probe_w23_q19_exact.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/probe_w23_q19_exact.py), [`probe_restore18_and_digits.py`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/probe_restore18_and_digits.py) — Reproducible synthesis and lower-bound probe scripts.
- [`LICENSE`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/LICENSE) and [`NOTICE`](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_end/NOTICE) — Retained Apache-2.0 license and complete upstream attribution chain.
