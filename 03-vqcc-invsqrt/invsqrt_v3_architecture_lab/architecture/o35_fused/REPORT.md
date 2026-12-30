# Q35 Zero-LUT Fused `FIVE` (Square + Algebraic Cubic) Report

**Scope**: `architecture/o35_fused/` — production zero-LUT `FIVE` module (`five_opt.py`), exact `H(T)` tables, audited `.kmx` circuits, end-to-end `FIVE + o35_lift` (`P -> U`) integration circuits, and honest structural lower-bound analysis on **Q = 35 qubits** (`m = 6, F1 = 5, F2 = 1`).

---

## 1. Executive Summary & Audited Champions

All circuits below are **peak = 35 qubits**, **zero LUTs**, **wire-agnostic** (verified under random wire permutations), independently audited by `council58/engine/audit_cost.py`, exhaustively verified forward + reverse on **all `2^20 = 1,048,576` inputs `P` x 3 random HMR seeds** in `core.K.Sim` (`0` mismatches, `0` residual signs), and symbolically proved across **all `2^k` overflow-bit assignments** via `qhdl_bitsim` + `branches.proof_batch` (`residual_signs = 0`).

### 1.1 Standalone `FIVE` Champions (6 Clean Entry Wires -> 3 or 4 Clean Exit Wires)

| Champion `.kmx` | Curve (`o35_curve` / new) | Split | Fwd T | Rev T | **Total T** | Rows T | Bitgen+Tail T | Static | Meas | `2^20 x 3` | `proof_batch` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| [five_l7_7_2_oct8_13and_Hge0_cap60.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/five_l7_7_2_oct8_13and_Hge0_cap60.kmx) | `j61_L7_h5_oct8_13and_Hge0_cap60` (**zero-cap, `H >= 0`**) | `7+2` | 93.00 | 95.75 | **188.750** | 112.75 | 76.00 | 350 | 273 | PASS (0) | 8x PASS (0) |
| [five_l7_7_3_oct8_13and_Hge0_cap60.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/five_l7_7_3_oct8_13and_Hge0_cap60.kmx) | `j61_L7_h5_oct8_13and_Hge0_cap60` (**zero-cap, `H >= 0`**) | `7+3` | 96.00 | 101.25 | **197.250** | 119.25 | 78.00 | 545 | 419 | PASS (0) | 32x PASS (0) |
| [five_l7_7_2_4q2and_nocap_ubm1.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/five_l7_7_2_4q2and_nocap_ubm1.kmx) | `j61_L7_h5_4q2and_nocap_ubm1` (`o35_curve` exact) | `7+2` | 94.00 | 97.50 | **191.500** | 108.50 | 83.00 | 349 | 266 | PASS (0) | 8x PASS (0) |
| [five_l7_7_3_4q2and_nocap_ubm1.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/five_l7_7_3_4q2and_nocap_ubm1.kmx) | `j61_L7_h5_4q2and_nocap_ubm1` (`o35_curve` exact) | `7+3` | 97.00 | 103.00 | **200.000** | 115.00 | 85.00 | 538 | 408 | PASS (0) | 32x PASS (0) |
| [five_l7_7_2_4q2and_Hge0_cap60.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/five_l7_7_2_4q2and_Hge0_cap60.kmx) | `j61_L7_h5_4q2and_Hge0_cap60` (**PRIMARY `o35_curve` exact**) | `7+2` | 103.75 | 108.50 | **212.250** | 110.75 | 101.50 | 389 | 294 | PASS (0) | 8x PASS (0) |
| [five_l7_7_3_4q2and_Hge0_cap60.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/five_l7_7_3_4q2and_Hge0_cap60.kmx) | `j61_L7_h5_4q2and_Hge0_cap60` (**PRIMARY `o35_curve` exact**) | `7+3` | 106.75 | 114.00 | **220.750** | 117.25 | 103.50 | 584 | 440 | PASS (0) | 32x PASS (0) |
| [five_l6_6_2_4qP2_nocap_ubm1.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/five_l6_6_2_4qP2_nocap_ubm1.kmx) | `j61_L6_h5_4qP2_nocap_ubm1` (`L=6` EVEN-U reference) | `6+2` | 79.00 | 75.25 | **154.250** | 96.25 | 58.00 | 253 | 195 | PASS (0) | 8x PASS (0) |

Compared to `neon58_short`'s unfused zero-LUT `FIVE + BINOM_CUBIC` (`95.75 + 250.38 = 346.13 T` for `FIVE` alone), our fused zero-LUT `FIVE` saves **-125.38 T to -157.38 T** on Q = 35.

### 1.2 End-to-End Chained `P -> U` (`five_opt` + `o35_lift`) & Full Q35 VQCC Totals

All four `H >= 0` (`C in [0, 32]`) `L = 7` chains were built directly on `core.Tape(35)` (`6 -> 3/4 -> 5` clean wires, `peak = 35`), audited as combined `.kmx` files, and verified forward + reverse `P -> U -> P` on **all `799,352` unique legal `P`** from `o35_curve/p_j6_1.npy` (2 seeds, `0` mismatches, `0` signs) plus all `2^k` `proof_batch` scenarios (`residual_signs = 0`):

| Chained `P -> U` `.kmx` | `FIVE` T | `o35_lift` T | **`P -> U` T** | Front + End T | Phase T | **Full Q35 T** | **Q35 Score (`35*T`)** | `P -> U` Budget (`<58k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [p_to_u_l7_7_2_oct8_13and_Hge0_cap60.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/p_to_u_l7_7_2_oct8_13and_Hge0_cap60.kmx) | 188.750 | 88.3750 | **277.1250** | 1262.25 | 239.8566 | **1779.2316** | **62,273.11** | 155.0363 (+122.09 T) |
| [p_to_u_l7_7_3_oct8_13and_Hge0_cap60.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/p_to_u_l7_7_3_oct8_13and_Hge0_cap60.kmx) | 197.250 | 80.0625 | **277.3125** | 1262.25 | 239.8566 | **1779.4191** | **62,279.67** | 155.0363 (+122.28 T) |
| [p_to_u_l7_7_2_4q2and_Hge0_cap60.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/p_to_u_l7_7_2_4q2and_Hge0_cap60.kmx) | 212.250 | 88.3750 | **300.6250** | 1262.25 | 238.9323 | **1801.8073** | **63,063.26** | 155.9605 (+144.66 T) |
| [p_to_u_l7_7_3_4q2and_Hge0_cap60.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/p_to_u_l7_7_3_4q2and_Hge0_cap60.kmx) | 220.750 | 80.0625 | **300.8125** | 1262.25 | 238.9323 | **1801.9948** | **63,069.82** | 155.9605 (+144.85 T) |

**Key findings**:
1. **`oct8_13and_Hge0_cap60` dominates `4q2and_Hge0_cap60` by `-22.58 T` (`-790.2` score) end-to-end** (`FIVE + LIFT + Phase`), while remaining 100% drop-in compatible with `o35_lift`'s unchanged `build_lift_7_3` and `build_lift_7_2` (`H in [0, 4064]`, `C in [0, 32]` on all 799,352 legal `P`; verified 0 mismatches and 0 signs across all 799,352 legal `P`), because `max(mag) = 44 + 15 = 59 <= 60` eliminates the `cap60` circuit (`~21 T`) completely.
2. **`7+2` beats `7+3` by `-0.1875 T` end-to-end** (with `-203` fewer static gates and `-140` fewer measurements!) because the extra 3rd carry bit `c2` adds `+8.50 T` in `FIVE` (even with `Astra3Opt`), slightly exceeding the `-8.3125 T` saved by `lift_7_3` over `lift_7_2`.

---

## 2. Honest Structural Lower-Bound Diagnosis (Why Zero-LUT `L = 7` Cannot Fit `< 156 T`)

A central scientific conclusion of this investigation is a **hard mathematical floor** on zero-LUT `P -> U` at `Q = 35` (`L = 7, B = 13`):

1. **Bare-square floor alone exceeds the remaining `< 58k` `FIVE` budget (`75.90 T` for `7+3`, `67.59 T` for `7+2`)**:
   - Using our new 3-row collapse `row(4+5+6)` (`max(r4 + r5 + r6) = 63`, 6 bits on `z[10..5]`), even a **4-row bare square** with **ZERO cubic and ZERO `h`-carries** costs **`74.750 T` (`7+2`) / `82.000 T` (`7+3`)** (audited, `proof_batch` clean).
2. **EVEN-U (`4qP`) and linear (`4q_lin`) cubics cannot pass `L = 7` taps**:
   - Exhaustive 3.13M-input screening proved ALL EVEN-U cubics (`4qP_2and`, `4qP_1and`, `4qP_lin`, `oct8P_even`) and `4q_lin` fail `short_parity.lp` taps on `L = 7` (`fin < 0`), because `L = 7` gives up 1 bit of folded-square precision vs `L = 6`, leaving no margin for `±1 U` even-rounding error.
3. **Odd-in-U cubic + `h(5)` requires 8 adder rows + cubic bit-generation + tail**:
   - The 9 col-0 carry-in items (`r6_0`, `s`, `B0`, `B1`, `c_sq1`, `c_sq2`, `t_c`, plus 2 cubic rows) prevent the 4-row collapse and force 8 adder rows totaling **`108.50–119.25 T`** for the adder rows alone.
   - Cubic + `h`-compression + `B`-majority + `TAIL_64_128` bit-generation adds **`76.00 T`** (`oct8`, zero-cap) to **`103.50 T`** (`4q2and_Hge0_cap60`, with `cap60`), yielding **`188.75–220.75 T`** for `FIVE` and **`277.125–300.8125 T`** for zero-LUT `P -> U` vs the `155.04–155.96 T` `< 58,000` budget (`+122.09 T` gap).
4. **Implication for beating 58,000 on `Q = 35`**:
   - Pure zero-LUT arithmetic `P -> U` cannot close a `122 T` structural gap on `Q = 35` (`6` clean wires -> `C = 2..3` narrow adders). Breaking `< 58,000` on `Q = 35` requires either:
     - a **compact QROM / hybrid LUT** for `H(T)` or the 7-bit cubic `c3(m1..m7)` (replacing the `76–103 T` cubic bitgen + 3 cubic adder rows with a single 64-entry / 128-entry dirty-ancilla QROM), or
     - a **direct phase-space / front-end curve** that absorbs the cubic error into the outer `o35_div2` / `o35_end` taps without computing `c3` inside `FIVE`.

---

## 3. Key Technical Innovations in `five_opt.py`

1. **`Astra3Opt` (5-key 3-carry Astra #69 manager, `-0.75 T` on all `7+3` circuits)**:
   - Generalized Astra #69 to 3 carry wires `(c0, c1, c2)` with unconditional `HMR`/`CREDIT` hoisting outside `PUSH_CONDITION` (`audit_cost.py` & `branches.proof_batch` clean across all `32` scenarios).
   - Frees BOTH `c1` and `c0` on `m1_eff == 0` inside 9-bit `row(3)`, cutting `row(3)` reverse from `8.25 T` to `7.50 T` (`-0.75 T`).
2. **Exact `0.00 T` `<= 255` Early-Row Overflow Elimination Across All `2^20` Inputs `P`**:
   - Exhaustive bound verification over all `8,192` `T` at `L = 0` (`L_bar = 127`) discovered that `max(early)` hit `256` on 8/11 inputs (`T in {2561..3590}`) when `c_sq1` (`first | second`, prob 3/4) was placed before `c1`.
   - Swapping `B1` (`row(1)`) <-> `c_sq1` (`row(5+6)`) drops `max(early)` to **exactly `255 <= 255`** across all `2^20` `P` for **`0.00 T`** on both `4q2and_Hge0_cap60` and `oct8_13and_Hge0_cap60` (and moving `32*~s` into `TAIL` via 1 extra AND drops `4q2and_nocap_ubm1` to `225 <= 255`).
3. **Zero-Cap `oct8_13and_Hge0_cap60` + In-Place `w_p23 -> w_B0c` Sharing (`-23.50 T` vs `4q2and_Hge0_cap60`)**:
   - `base8 = [0, 0, 1, 4, 8, 16, 27, 44]`, `R = q3*(8*m4+4*m5+2*m6+m7) + q2*(4*m4+2*m5+m6) + k2*(2*m4+m5)` satisfies `max(mag) = 59 <= 60` (zero cap circuit) and passes all `3,133,452` legal inputs (`M = 33.42M`, `phase = 239.857 T`, `sc = rk9(True)`).
   - Stashes `row_R` @5 (`5.00 T` fwd), absorbs `h_R` @5 in `row_b8_hi` (`y[1:8]`), keeps `w_p23 = (m2&m3)^~s` live from `row_b8_lo` and transforms it in-place to `w_B0c = (m2&~m3)^~s` via a single `apply_lin(m2)` (**`0.00 T`**), and keeps `q3` live directly into `w_R0`.
4. **Clean 2-Word `4q2and_Hge0_cap60` Fusion + `BIT_STORE0` Joint Cap60 Erase**:
   - Exact zero-`E_col0` 2-word split `A, B in [0, 31]` where `cap60` ONLY flips `A[0] ^= cap_flag & m7` and `B[0] ^= cap_flag` at col `-1`.
   - Keeps `q3, q33` live from `row_B` straight into `cap60 + A0 + B0` (`-5.00 T`), keeps `(w_A0, w_B0)` live through `row(4)` (`-30+ T`), and erases them jointly in all 5 free wires via `BIT_STORE0(mB, mA)` (`4.25 T`, zero nested local HMRs).

---

## 4. Exact `H(T)` Tables & Production API

### Saved Exact Tables (`architecture/o35_fused/`)
- [h_table.npy](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/h_table.npy): bit-exact copy of `o35_curve/H_j61_L7_h5_4q2and_Hge0_cap60.npy` (`len=8192`, legal range `[0, 4064]`, full `[-4096, 4095]` range `[0, 4125]`).
- [h_table_oct8_13and_Hge0_cap60.npy](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/h_table_oct8_13and_Hge0_cap60.npy): `len=8192`, legal range `[0, 4064]`, full range `[0, 4124]`.
- [h_table_4q2and_nocap_ubm1.npy](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/h_table_4q2and_nocap_ubm1.npy): bit-exact copy of `o35_curve/H_j61_L7_h5_4q2and_nocap_ubm1.npy` (`len=8192`, full range `[-1, 4125]`).
- [h_table_l6_h5_4qP2_nocap_ubm1.npy](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/h_table_l6_h5_4qP2_nocap_ubm1.npy): `len=16384`, full range `[-1, 4125]`.

### Integration API ([five_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/five_opt.py))

```python
import sys
sys.path.insert(0, "architecture/o35_fused")
sys.path.insert(0, "architecture/o35_lift")
import five_opt, lift_opt

# Wire-agnostic Q35 P -> U chain (6 clean wires -> 3 or 4 -> 5 clean wires, peak = 35):
# L: 7 wires P[0..6], T: 13 wires P[7..19], c.free: >= 6 clean wires
carry = five_opt.build_five(
    c, L, T,
    variant="j61_L7_h5_oct8_13and_Hge0_cap60",  # or "j61_L7_h5_4q2and_Hge0_cap60"
    carry_bits=2,                               # 2 -> build_lift_7_2; 3 -> build_lift_7_3
)
U = lift_opt.build_lift_7_2(c, L, carry, T)     # returns 21-wire U = [carry[0]] + L + T
H = five_opt.get_h_table("j61_L7_h5_oct8_13and_Hge0_cap60")
```

Reproduce all emissions, audits, `2^20 x 3` simulations, `2^k` symbolic proofs, and end-to-end `FIVE + LIFT` checks via:
```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe -B architecture/o35_fused/verify_five_all.py
```
Full structured audit data is stored in [results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_fused/results.json).
