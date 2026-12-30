# VQCC `invsqrt` (`cube3`) Follow-Up: `END` Stage Optimization Report

- **Workspace (exclusive):** `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\`
- **Baseline:** `cube3` clean extraction of `source.zip` (SHA-256 `005a29b318bf9780bb79b08c41bb7f31cd36131426a1d26397eaeb2160367658`, preserved pristine in `base\`).
- **Scope:** Exclusively `END` (`endpoint.py`, `router.py`, `scale.py`, `shear.py`). Zero changes to `NORM`, `ROOT`, `CENTRE`, `DIV1`, `FOLD_K`, `DIV2`, `FIVE`, `LIFT`, `RECOVER`, `BM`, `observable(y, k)`, or `angles.py`.
- **Headline Result:** **`-4.0000 T` real product savings** on `END` (`138.5 T -> 134.5 T`), dropping full-circuit expected products from **`1451.5 T -> 1447.5 T`** (`Q = 36` unchanged, identical 33 arbitrary angles, 1 direct T, 4 arbitrary wires `[18, 20, 24, 28]`, identical `margin = 61,689,477`), reducing exact analytical score by **`-144.0000` points** (**`60,741.771168 -> 60,597.771168`**).

---

## 1. Scoreboard & Stage-by-Stage Comparison

| Metric | `cube3` Baseline | **`END`-Opt Winner** | **Delta** |
|---|---:|---:|---:|
| `END` `digits` (`w23, w24b, w25`) | `8.0 T` | `8.0 T` | `0.0 T` |
| `END` `class` (`unscale`) | `10.0 T` | **`9.5 T`** | **`-0.5 T`** |
| `END` `rotations` (`router.py`) | `104.5 T` | **`102.5 T`** | **`-2.0 T`** |
| `END` `unclass` (`close`) | `1.0 T` | **`0.0 T`** | **`-1.0 T`** |
| `END` `undigits` (`q18..q20, w25`) | `15.0 T` | **`14.5 T`** | **`-0.5 T`** |
| **Total `END`** | **`138.5 T`** | **`134.5 T`** | **`-4.0000 T`** |
| **Full Circuit `audit_cost` expected** | **`1451.5 T`** | **`1447.5 T`** | **`-4.0000 T`** |
| `products_by_kind` (`CCX / CSWAP / CCZ`) | `1336.0 / 88.0 / 27.5` | `1335.5 / 84.0 / 28.0` | `-0.5 / -4.0 / +0.5` |
| `qubits (Q)` | `36` | `36` | `0` |
| `phases` (`direct_t / clifford / arbitrary`) | `1 / 1 / 33` | `1 / 1 / 33` | `0` |
| `arbitrary_wires` | `[18, 19, 24, 28]` | `[18, 20, 24, 28]` | `4 wires` |
| `min_margin_units` (all `3,133,452` inputs) | `61,689,477` | `61,689,477` | `0` (exact) |
| **Analytical Score (`Q * (expected + charge + T/4)`)** | **`60,741.771168`** | **`60,597.771168`** | **`-144.0000`** |
| Official 3-salt mean (`cube3` reference) | `60,741.756564` | *(not run; no official salt)* | *(est. `~60,597.76`)* |
| **Independent local `vqk` 3-salt mean** *(NOT official Google verification)* | — | **`60,597.809449`** (`1447.5011 T`, `0` fails) | — |

---

## 2. Detailed Breakdown of the Three Stacked Wins (`-4.0000 T`)

### Win #1 (`-3.0000 T`): `r = 0` Streaming `M_g` Backwards-Even + Odd Chain, Zero-`CCZ` `m_end` Repayment, & Free Fused `unclass`
- **Files:** `work/router.py`, `work/endpoint.py`, `work/scale.py` (`rotations: 104.5 -> 102.5 T`, `unclass: 1.0 -> 0.0 T`).
- **Mechanism:**
  1. **Eliminate the 5-wire `CSWAP` chain (`10.0 T -> 2.0 T`):** Baseline `r = 0` executed five forward `cswap(l, d[i], d[i-1])` (`5 T`) and five reverse `cswap`s (`5 T`) to accommodate `p = 3` (`k = 9`, only 12 inputs). Instead, we execute a single `cswap(l, d[5], d[4])` (`1 T` forward, `1 T` back), placing `M_5 = d5 ^ l&(d5 ^ d4)` on `d[5]` and `d4_sw = (d4 if l=0 else d5)` on `d[4]`.
  2. **Terminal & Backwards Even Chain (`j = 28, 32, 24, 16, 8`):**
     - `J = term_enter(0)` (`1 T`, reusing `carry = eq(1)`), `mux(28, [(l, [J]), (h, [d[5]])])` (`2 T`), `s = l & (J ^ d[4]); J ^= s; HMR(s)` (`1 T`, `J` becomes `J'`), `mux(32, [(h, [J])])` (`1 T`).
     - Stream `M_4 -> cswap(h, J, s)` (`2 T`, emit `j = 24`; `HMR(J)` has **0 `CCZ`** because `J = s ^ J' ^ M_4`), `M_2 -> cswap(h, s, t0)` (`2 T`, emit `j = 16`), `M_0 -> cswap(h, t0, s)` (`2 T`, emit `j = 8`), `m_end = HMR(s)`.
  3. **Odd Chain (`j = 4, 12, 20`):**
     - `t0 = M_1` (`1 T`, emit `j = 4`), `t1 = M_3`, `cswap(~h, t0, t1)` (`2 T`, emit `j = 12`; `HMR(t0)` has **0 `CCZ`** because `t0 = t1 ^ M_1 ^ M_3`), `mux(20, [(None, [d[5]]), (h, [d[5], t1])])` (`1 T`, reusing `d[5] = M_5`), `m_odd = HMR(t1)`.
     - Un-CSWAP `cswap(l, d[5], d[4])` (`1 T`) restores `d[0..5]`.
  4. **Free `k9` Fusion with `unclass` + Zero-`CCZ` `m_end` Repayment (`-1.5 T` combined!):**
     - After `term_exit(0)` (`2 T`, **0 `CCZ`**) and `c.x(l); c.cx(l, h)`, wire `h` holds `g = [k >= 8]` and `h & a == [k == 9] == l_pre & h_pre`.
     - Computing `k9 = c.and_compute(h, a)` (`1 T`) *before* `undo`:
       - Pays all deferred `k9`-cubic HMR debts (`m16, m8, m_end, m_odd`) via pure Clifford `CZ(k9, w, bit)` (`0 T`).
       - Pays `m_end`'s residual `[k == 8] & ~q` term (`t_pre & h_pre & ~q`, which would otherwise cost a `0.5 T` `CCZ(t, h, ~q)` inside `term_exit(0)`) via the exact identity `[k == 8] == g ^ [k == 9] == h ^ k9` using four pure Cliffords `Z(h), Z(k9), CZ(h, q), CZ(k9, q)` (`0.0 T`, since `word[24] = q` is untouched before `undo`!).
       - Passes untouched through `undo` (which allocates 0 free wires) directly into `scale.unscale`'s `close(k9)`, reducing `unclass` from **`1.0 T -> 0.0 T`**.

### Win #2 (`-0.5000 T`): `q18` Inverse Digit `restore18` HMR + `CANDC` Schedule (`6.5 T` vs `7.0 T`)
- **File:** `work/shear.py` (`undigits: 15.0 -> 14.5 T`).
- **Mechanism:**
  - Across all `3,133,452` inputs, `(q17..q21, w20..w25)` takes exactly `95` reachable states (`q18` care set: `95/128` rows on 7 inputs `[q17, w20..w25]`).
  - Replacing `shear.py`'s reversible toggle (`7.0 T`) with a `restore_top`-style 2-clean-temp HMR + `CANDC` schedule:
    1. `a = m0 = (0^1^3^5) & 4` (`1 T`), `b = m1(x, a) = (0^1^2^4^6^a) & (5^6)` (`1 T`), `b ^= a` (`b = m0 ^ m1`).
    2. Overwrite `a ^= m2'(x, b)` where `m2' = (0^1^3^4^5^b) & (2^3^4)` (`1 T`) — eliminating `m0` from `m2'`!
    3. On all `95` care states, `q18` has exact symplectic rank 3 in `(x, b, a)`:
       `q18 = (0^1^2^4^6) ^ ((0^4^5^b)&(1^4^5^b)) ^ ((3^4^6)&(5^6)) ^ (6 & a)` (`3 T`).
    4. Uncompute `a` via `HMR(a)` (`0 T`: `CZ(m0)` + `CZ(m2'(x, b))`), and uncompute `b` via `HMR(b)` + `CANDC(m0)` (`0.5 T` expected).
  - Total: **`6.5 T`** (`-0.5000 T` vs `7.0 T`).

### Win #3 (`-0.5000 T`): `scale.py` `unscale` `3.5 T` Stump-CCZ `q2` (`9.5 T` vs `10.0 T`)
- **File:** `work/scale.py` (`class: 10.0 -> 9.5 T`).
- **Mechanism:**
  - Keeping `POST_Q1 = (906192070, 2115152606, 270732088)` (`128` surviving rows: `63 pos + 65 neg`) and its `0.5 T` `settle_seven` debt unchanged, we replace the `4.0 T` rank-3 quadratic `q2 + g` with an exact `3.5 T` cubic Stump-CCZ representation found via fast quotient-space GF(2) search (`s1n_stump_ccz_killshot.py`):
    $$q_2(x) = L_{0,\text{base}}(x) \oplus \bigl(w_2(x) \wedge (L_0(x) \oplus (L_a(x) \wedge L_b(x)))\bigr)$$
    with `POST_Q2_STUMP = (1832556271, 1933901273, 920518416, 1197534199, 496780098)` (`|D(L0_base)| = 28`, `|{w2 == 1}| = 73`, and `(w2, La, Lb)` linearly independent over `GF(2)^{30}`).
  - Fits in the exact **`2` free wires** `(t1, t0)` available after `HMR(e)`:
    1. `t1 = L0 ^ (La & Lb)` (`1.0 T`), `t0 = L0_base ^ (w2 & t1)` (`1.0 T`).
    2. `HMR(t1)` (`0.0 T`: Clifford `Z(L0)` + `CZ(La, Lb)`, **freeing `t1`**!).
    3. `g = c.and_compute(e1, t0)` (`1.0 T`, reusing freed `t1`).
    4. `HMR(t0)` (`0.5 T`: Clifford `Z(L0_base)` + `CZ(w2, L0)` + **one ancilla-free conditioned `CCZ(w2, La, Lb, cond=m_t0)`** via in-place pivot reduction `_ccz_affine_triple`).
  - Total for `q2 + g`: **`3.5 T`** (`-0.5000 T` vs `4.0 T`).

---

## 3. Scoped Proofs & Exhaustive Negative Results

Every remaining `END` substage was audited with exact algebraic bounds or exhaustive search (scripts retained in `follow_end/`):

1. **`router.py` `first(True) + switch() + undo` (`42.0 T` tight under 2+2 pairing, `s3_router_search.py`):** All 6 pairwise `GF(2)` ranks `rank(T(a,b) ^ T(a',b')) == 2` on `(u_hi, v_hi)`, proving `>= 3 T` per 4-tuple (`18 T`) for `first(True)` and `undo` even with unlimited ancillas and free `a & b`, and `>= 1 T` (`6 T`) for `switch()`.
2. **`router.py` `r = 1, 2, 3` `run_lane + emit_term_pair` (`30.0 T` tight):** Exact bilinear lower bound (`a+c >= 7`, `b+c >= 6`, `a+b >= 6` => `a+b+c >= 10 T` per residue). Keeping `t = a&b` live at `r = 3` leaves 1 free wire, forcing `g = 6, 7 >= 4 T` (`7.5 T` break-even).
3. **`digits` / `undigits` `w23` & `q19` (`5.0 T` tight in `small`/`CANDC` class, `s2f`, `s2k`):** Exhaustively scanned all `126` affine hyperplanes `L_t` (3 each have `deg <= 2` on `{L_t == 0}`) and all `63 * 1,953 = 123,039` triples `(S, L0, R0)` covering both 1-factor and 2-factor `b = (L^a)&(R^a)`: **0 hits** for `4.5 T`. Also **0 / 621** rank-1 nonlinear measured-wire shears drop degree to `<= 3` (`s2c`).
4. **`undigits` `q18` (`6.5 T` tight over tested families, `s2j`, `s2k`):** Exhaustively tested all `254` hyperplanes `R1`, all `8,001` rank-1 `a`, and all `256` `L1(x, a)` for 2-gate `(a, b) -> quad(x, a, b)` (`5.0/6.0 T`): **0 hits**. Exhaustively tested all `32,385` `m2'(x, b)` pairs given `(m0, m1)`: `16` quadratic hits, minimum symplectic rank **`3`** (`6.5 T`, achieved by our `restore18`).
5. **`digits` / `undigits` reorderings & joint intermediates (`s2g`, `s2h`, `s2i`):** No variable can be dropped from `q18/q19/w23`; `q20(q19, w22..25)` has `MC = 2`; no shared intermediates make adjacent digits quadratic.
6. **`scale.py` `unscale` bounds (`s1p`, `s1i`):** `GF(2)` rank of the 31 affine columns on `P(63)` (`k >= 8`) is **`31/31`** (proving linear `q1` is impossible); min Hamming distance of `p2 = [k == 9]` on `P(63)` to any affine form is **`15/63`** (proving `deg(g & p2) >= 3 => >= 2.0 T`); `9,703` valid non-trivial rank-1 `q1` hits did not beat `|S| = 128`.

---

## 4. Exhaustive Verification Receipts

All checks ran single-threaded (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`), under Windows `guard.py` hard `424 MiB` working-set limit and WSL `ulimit -v 983040`.

| Check | Scope / Command | Result | Key Receipt Numbers |
|---|---|---|---|
| **Build + `K.Sim` sample** | `build.py --folder output` (`run_guarded.py`) | **PASS** | `0` qubit/ancilla/phase errors on 25,000 inputs; `6` affine rewrites, `0` quadratic; `22,320` ops; `kmb` `203,469` B |
| **Stage Ledger** | `ledger.py output` (`run_guarded.py`) | **PASS** | `END = 134.5 T`, total `expected_toffolis = 1447.5`, `arbitrary_phase_wires = [18, 20, 24, 28]` |
| **Symbolic Logic** | `verify_logic.py` (`run_guarded.py`) | **PASS** | All prefix bins, carry exceptions, signed lifts, and 255-row scale decoding passed |
| **Affine Proof** | `proof_rewrites.py output` (`run_guarded.py`) | **PASS** | `verified_affine_equalities = 6` across all `3,133,452` inputs |
| **All-Domain `BitSim`** | `domain.py output` (`run_guarded.py`) | **PASS** | **`3,133,452 / 3,133,452`** inputs: `0` mask mismatches, `0` phase mismatches, `margin = 61,689,477`, `input_restored = True`, `scratch_clean = True` (`22.7s`) |
| **Independent Cost Audit** | `audit_cost.py output` (`run_guarded.py`) | **PASS** | `expected = 1447.5` (`-4.0000 T`), `static = 1590`, `measurements = 1239`, **`analytical_score = 60597.771168`** (`-144.0000`) |
| **All-Outcome Sign Proof** | `branches.py output/invsqrt.kmx` (`run_guarded.py`) | **PASS** | **`3,133,452` inputs × `8/8` forced scenarios × all local HMR branches**: `residual_signs = 0`, `input_restored = True`, `scratch_clean = True` (`77.4s`) |
| **Kickmix Roundtrip (WSL)** | `kickmix.Circuit` `kmx == kmb` + binary roundtrip | **PASS** | Bit-exact match (`kmb_sha256 = e856f077e9b475bc9993899cb71c1ea45962e98c07e9a5ded47f06fe689f8a34`) |
| **Local `vqk` Verify (WSL)** *(independent local verifier, NOT official Google verification)* | `vqk verify invsqrt --threads 1 --shots-per-x 1` (`ulimit -v 983040`, local salts `20261227..20261229`) | **3/3 PASS** | `3,133,452 / 3,133,452` shots per salt (`9,400,356` total), **`0` failed shots**, `min_margin_units = 61,689,477`, scores `60597.8317 / 60597.6950 / 60597.9016` (mean **`60,597.809449`**) |

---

## 5. Deliverables & Reproducibility

- **Unified Source Patch:** `follow_end/end_opt.patch` (`14,446` bytes, SHA-256 `6f50c1b9d6b0e73d8ce5ceea548646c81dd426f4d0c0fef8887eab9dae128a34`) — clean unified diff against pristine `follow_end/base/` touching ONLY `endpoint.py`, `router.py`, `scale.py`, `shear.py`.
- **Machine-Readable Receipt:** `follow_end/RECEIPT.json` (plus raw verifier JSONs in `follow_end/work/output/*.json`).
- **Patched Working Tree:** `follow_end/work/` (all temporary `.kmx` and `.kmb` files removed after verification; rebuild deterministically via `run_guarded.py build.py --folder output`).
- **Reproducible Search & Verification Scripts:** `s3b_r0_verify.py`, `s3c_r0_20T_verify.py`, `s2d_q18_dag_search.py`, `s2e_q18_65T_verify.py`, `s1n_stump_ccz_killshot.py`, `s1o_verify_4T.py`, `s2k_digits_complete_45T_60T.py`, `s1p_unscale_deeper.py`, `run_guarded.py`, `run_wsl_vqk.sh`, `make_patch.py`, `build_receipt.py`.
