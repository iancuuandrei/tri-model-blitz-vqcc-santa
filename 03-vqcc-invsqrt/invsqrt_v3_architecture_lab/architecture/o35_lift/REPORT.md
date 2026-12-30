# Q = 35 Zero-LUT `LIFT + RECOVER` Optimization Report (`architecture/o35_lift/`)

## 1. Executive Summary & Audited Scoreboard

All circuits below are **zero-LUT**, **wire-agnostic** `core.Tape` emitters operating strictly within **peak = 35 qubits**, paying **all** HMR signs with **0 residual sign errors**, and exhaustively verified across **all legal `P` inputs** (`799,352` for `j6_1`; `799,753` for `council58/p0.npy`) in both `K.Sim` (3 random HMR seeds each) and QHDL `BitSim` + `branches.proof_batch` symbolic HMR proof.

| Circuit (`lift_opt.py`) | Curve(s) Verified (Full Legal Domain) | Interface (`L+carry`) | Clean In / Out | Peak Q | Forward Exp (Static) | Reverse Exp (Static) | **Total Exp (Static)** | Meas. | `proof_batch` Residual Signs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`build_lift_7_3`** (`lift_7_3.kmx`) | `j61_L7_h5_4q2and_Hge0_cap60` (`799,352` `P`) | `7+3` (`C mod 8`) | `3 -> 5` | **35** | `21.00000 T` (`21`) | `59.06250 T` (`103`) | **`80.06250 T`** (`124`) | `72` | **0** (`1.0s`) |
| **`build_lift_7_2`** (`lift_7_2.kmx`) | `j61_L7_h5_4q2and_Hge0_cap60` (`799,352` `P`) | `7+2` (`C mod 4`) | `4 -> 5` | **35** | `23.50000 T` (`24`) | `64.87500 T` (`92`) | **`88.37500 T`** (`116`) | `78` | **0** (`0.9s`) |
| **`build_lift_6_2`** (`lift_6_2.kmx`) | `council58/p0.npy` (`799,753` `P`) **&** `j61_L6_h6_4q2and_Hge0_cap60` (`799,352` `P`) | `6+2` (`q mod 4`) | `4 -> 5` | **35** | `34.50000 T` (`41`) | `118.65625 T` (`202`) | **`153.15625 T`** (`243`) | `135` | **0** (`1.9s` each) |

### Key Strategic Takeaway for `< 58,000` Integration
- **`L = 7` crushes `L = 6` in `LIFT + RECOVER` by `64.78 - 73.09 T`** (`80.0625 T` / `88.3750 T` vs `153.15625 T`) because `q = C in [0, 32]` has half the carry width of `L = 6` (`q in [0, 64]`), reducing both the reverse recovery compressor (`13` vs `17` ANDs) and the `R7` carry-ghost depth.
- **Honest Gap Analysis against the `< 58,000` `P -> U` Budget**:
  - For `j61_L7_h5_4q2and_Hge0_cap60` (outer `1,262.25 T`, phase `238.93 T`, remaining `P -> U` budget **`155.96 T`**):
    - With **`lift_7_3` (`80.0625 T`)**, `FIVE` (`7+3`) has **`75.90 T`** remaining budget to beat `58,000`.
    - With **`lift_7_2` (`88.3750 T`)**, `FIVE` (`7+2`) has **`67.58 T`** remaining budget to beat `58,000`.
  - For `j61_L6_h6_4q2and_Hge0_cap60` (`P -> U` budget **`158.83 T`**) and `council58/p0.npy` (`P -> U` budget **`146.08 T`**):
    - Zero-LUT `lift_6_2` alone is `153.15625 T` (`34.50 T` fwd + `118.66 T` rev), leaving only `5.67 T` on `j61_L6_h6` (and exceeding `146.08 T` on `p0.npy`). Thus **zero-LUT `L = 6` cannot beat `58,000` at Q = 35**; any `< 58,000` zero-LUT Q35 architecture must use **`L = 7` (`7+3` or `7+2`)** paired with an ultra-compact `FIVE` (or curve/phase/outer savings).
- **Why Zero-LUT Q35 `LIFT + RECOVER` Cannot Drop Below ~`75 - 80 T` Structurally**:
  1. On `Q = 35`, `T_new -> T_old` reverse recovery (`R1`) must recover `C[1]` from `T_new, L_out, C[0]`; exhaustive bipolar/cubic search (`probe_cubic_rec.py`, `probe_k7_and_champions.py`) proved `A7_new` (`lbits = 2`, `+32*s`, `rem256 = 144`, `13` compressor ANDs -> `18.2500 T` audited) is minimal (`lbits = 1` has `0` hits; `7+1` has `0` hits on `A6_old` / `BOTH-SIDES A7`).
  2. Unlike `council58`'s `folded.py` (`Q = 36`, `6` free wires on exit, `2`-bit `high`), `Q = 35` has only `5` free wires on reverse entry while `C` spans `6` bits (`0..32`). After holding `(r0, q0)` (plus `q1/q2` and carries), `NW.game_add` cannot run across `T[3..11]` (`L = 7` requires `C >= 3` clean wires), so `gc3, gc4, gc5, gc6` must be settled on `T_old` in `R7`. Our `BIT_STORE0` highest-active-ghost switch + cubic `CCZ` two-step carry repayment (`pay_carry2`) already compresses `R7` to **`13.5625 T`** on `7+3` (`21.6250 T` on `7+2`).

---

## 2. Stage-by-Stage Audited Breakdown (`audit_cost.count`)

### A. `build_lift_7_3` (`lift_7_3.kmx`) — **80.06250 T** (`peak = 35`, `static = 124`)
| Stage | Expected Toffolis | Notes |
| :--- | ---: | :--- |
| `FWD_T02` | `3.00000 T` | Bits `0..2` (`k1, k2, c3`), `carry[0] -> U[0]`, `mk1` paid for `0.00 T` |
| `FWD_q1T3` | `5.00000 T` | `q1` via exact BOTH-SIDES degree-3 `A4` (`4.00 T`) + Bit 3 (`c4`) |
| `FWD_q2T45` | `8.00000 T` | `q2` via `A4` (`4.00 T`), free `carry[1..2]`, Bit 4 (`c5`), `p43`, `q3 = p43 & ~q2`, `c6` |
| `FWD_T611` | `5.00000 T` | `clean_inc(T[6:12], c6)` (6-bit incrementer, `0` internal debts) |
| **Forward Subtotal** | **`21.00000 T`** | `static = 21` |
| `REV_R1_c256` | `18.25000 T` | 5-wire `A7_new` (`+32*s`, `lbits=2`) + `BIT_STORE0(mk5d, mk6c)`, `BIT_STORE0(mk7b, mk7c)`, `BIT_STORE0(mk6b, mw128)`, unconditional HMR of `t5a` |
| `REV_R2_c1q0` | `3.00000 T` | Extracts `r0 = C[1]`, `q0w = C[2]` (both stay alive to restore `carry[1..2]`) |
| `REV_R3_T02` | `3.00000 T` | `folded.py`-style Bits `0..2` -> `c3w`, clean `and_erase(c2w, c1w)` (`0` ghosts!) |
| `REV_R5a_q1T3` | `5.50000 T` | `q1w` (`4.00 T`) + Bit 3 (`1.00 T`) + inline `pay_a4_q1(mr1)` (`0.50 T`) |
| `REV_R5b_q2T45` | `9.50000 T` | `q2w` (`4.00 T`) + Bit 4 (`1.00 T`) + inline `pay_a4_q2(mr2)` (`1.00 T`) + `q3 = h2` + Bit 5 (`3.50 T`) |
| `REV_R6_T611` | `6.25000 T` | `NW.game_add(T[6:12], c6w, C=2)` -> restores `T_old` completely |
| `REV_R7_ghosts` | `13.56250 T` | 4-branch `BIT_STORE0` switch (`gc6 -> gc5 -> gc4 -> gc3`) with shared-`P` `(q1, q2, q3&T[5])` + `k1/Cuccaro` + `pay_carry2` (ZERO `mr0/mr1/mr2`, ZERO `A5`!) |
| **Reverse Subtotal** | **`59.06250 T`** | `static = 103` |
| **TOTAL (`7+3`)** | **`80.06250 T`** | `static = 124`, `measurements = 72`, `1: 58, 1/2: 30, 1/4: 22, 1/8: 11, 1/16: 3` |

### B. `build_lift_7_2` (`lift_7_2.kmx`) — **88.37500 T** (`peak = 35`, `static = 116`)
| Stage | Expected Toffolis | Notes |
| :--- | ---: | :--- |
| `FWD_c128` | `8.50000 T` | `A5` (`M>>7`) bipolar compressor -> `(u0, u1)` in 4 clean wires |
| `FWD_T01` | `2.00000 T` | Bits `0..1`, `carry[0] -> U[0]`, `mk1` (`0.00 T`), free `carry[1]` |
| `FWD_hiA5` | `2.00000 T` | Exact `(hi_A5 - 3) mod 8 == (a2 + (a3^a4)) + 2*(~a4) + 4*(~a4 ^ (a3&a4))` |
| `FWD_T25` | `6.00000 T` | Bits `2..5` sharing `p43 = a4 & a3` between `q2` and `q3 = p43 & ~q2` |
| `FWD_T611` | `5.00000 T` | `clean_inc(T[6:12], c6)` |
| **Forward Subtotal** | **`23.50000 T`** | `static = 24` |
| `REV_R1_c256` | `18.25000 T` | Same `_build_l7_c256_rec_v4` (`BIT_STORE0` savings) |
| `REV_R2_c1q0` | `3.00000 T` | Extracts `r0 = C[1]`, `q0w = C[2]` |
| `REV_R3_T02` | `3.00000 T` | Bits `0..2` -> `c3w`, clean `and_erase(c2w, c1w)` |
| `REV_R5a_q1T3` | `5.00000 T` | `q1w` (`4.00 T`) + Bit 3 (`1.00 T`), `mr1` deferred to `R7` (`0.00 T`) |
| `REV_R5b_q2T45` | `8.50000 T` | `q2w` (`4.00 T`), free `q0w`, Bit 4 (`1.00 T`) + `p43/q3/c6` (`3.50 T`) |
| `REV_R6_T611` | `5.50000 T` | `NW.game_add(T[6:12], c6w, C=3)` |
| `REV_R7_ghosts` | `21.62500 T` | `A5 + hiA5 + shared p43` (`11.50 T`) + `mr0..mr2` (`0.00 T`) + `q3&T[5]` (`0.50 T`) + `gc6..gc3` switch (`6.125 T`) + `A4 + u0` erase (`3.50 T`) |
| **Reverse Subtotal** | **`64.87500 T`** | `static = 92` |
| **TOTAL (`7+2`)** | **`88.37500 T`** | `static = 116`, `measurements = 78` |

### C. `build_lift_6_2` (`lift_6_2.kmx`) — **153.15625 T** (`peak = 35`, `static = 243`)
- **Forward (`34.50000 T`)**: `FWD_c512` (BOTH-SIDES `A7 [NO s]`, `13.00 T`) + `FWD_T01` (`2.00 T`) + `FWD_u2` (`3.50 T`) + `FWD_hiT26` (recursive `hi_A7 - 6`, exact `u2 & u1 == 0`, exact `c7 == c6 & T_old[6]`, `11.00 T`) + `FWD_T712` (`5.00 T`).
- **Reverse (`118.65625 T`)**: `REV_R1_c128` (`31.00 T`, 5-wire `X_rec`) + `REV_R2_q123` (`6.00 T`, recursive `hi_A8 - 11`) + `REV_R3_T03` (`4.00 T`) + `REV_R5a_q2T4` (`11.00 T`, Cuccaro MAJ Bit 4 + combined `gc4` ghost) + `REV_R5b_q3T56` (`12.00 T`, `A4` `q3w` + `q4 -> T[6]`) + `REV_R6_T612` (`7.00 T`, `NW.game_add` `C=3`, eliminates `gc7`) + `REV_R7_ghosts` (`47.65625 T`, `gc6..gc2` switch + dirty-`L[0]` degree-3 phase oracle for `(c5^T[5]) & q3`).

---

## 3. Mathematical Breakthroughs Discovered

1. **Universal Exact BOTH-SIDES Degree-3 `A4` Identities** (0 errors on BOTH `T_old` and `T_new`, ZERO `s`, ZERO `c0`, exact on BOTH `L = 7` AND `L = 6` (`p0.npy` + `j61_L6_h6`)):
   - With `a[0..3] = T_sub[8..11] ^ T_sub[12]`, `(c1, c2) = (C[1], C[2])` for `L = 7` (or `(q[2], q[3])` for `L = 6` with `T_sub = T[1:]`):
     - `h2 (= q_top) = a0 & (c2 ^ a2) & (1 ^ c1 ^ a1 ^ a3)` (single 3-way product!)
     - `q_a = (c2 ^ a3) ^ (a2 & (c2 ^ a3)) ^ (a1 & a3) ^ (a0 & (c2 ^ a2) & (~c1))` (`4.00 T` compute, `0.50 T` HMR!)
     - `q_b = g1 ^ (a2 & (a3 ^ g1)) ^ h2`, `g1 = a1 & (c2 ^ a3)` (`4.00 T` compute, `1.00 T` HMR!)
     - Joint `(q_a, q_b)` compute shares `P = a0 & (c2 ^ a2)` -> **`7.00 T`** (and shares `P` with `q_top & T[5]`!).
2. **Recursive `hi_A` Identities**:
   - `L = 7` `(hi_A5 - 3) mod 8 == (a2 + (a3 ^ a4)) + 2*(~a4) + 4*(~a4 ^ (a3 & a4))`.
   - `L = 6` `(hi_A7 - 6) mod 16` and `(hi_A8 - 11) mod 32` recursively reduce to the exact same `hi_A5 - 3` kernel!
3. **Exact `L = 6` Top-Carry Invariants** (both `p0.npy` and `j61_L6_h6`):
   - `0` sign flips (`(T_old < 0) == (T_new < 0)` everywhere), `q4 == 1` occurs on exactly 1 legal `P` (`520191`, `T_old = 8127`, `T_old[6] = 0`), hence **`c7 == c6 & T_old[6]` identically** (`q4` never carries into `T[7..12]`).
4. **Cubic-CCZ Two-Step Carry Repayment (`pay_carry2`) + `BIT_STORE0` Highest-Active-Ghost Switch**:
   - `c_{j+1} = maj(a_j, b_j, c_{j-1}) ^ ((a_{j-1} ^ c_{j-1}) & (b_{j-1} ^ c_{j-1}) & (a_j ^ b_j))` pays `c_{j+1}` from `c_{j-1}` in 1 `CCZ` (`0` ancillas), slashing `R7` carry-ghost repayment to `6.125 T` (`7+2`) / `13.5625 T` total (`7+3`).

---

## 4. Wire-Agnostic Integration Contract (`architecture/o35_lift/lift_opt.py`)

All three exported functions follow `council58/engine/folded.py` and `o35_fused/low_square_opt.py`'s native `carry = C mod 2^k` convention (where `c.cx(T[0], carry[0])` sets `carry[0] = U[0] = T_old[0]` for `0.00 T` and `carry[1..]` are freed to `|0>`):

```python
from lift_opt import build_lift_7_3, build_lift_7_2, build_lift_6_2

# L=7 (7+3): len(L)==7, len(carry)==3 (C mod 8), len(T)==13, len(c.free)>=3 -> exit len(c.free)==5
U = build_lift_7_3(c, L, carry, T)   # U == [carry[0]] + list(L) + list(T) (21 bits)

# L=7 (7+2): len(L)==7, len(carry)==2 (C mod 4), len(T)==13, len(c.free)>=4 -> exit len(c.free)==5
U = build_lift_7_2(c, L, carry, T)   # U == [carry[0]] + list(L) + list(T) (21 bits)

# L=6 (6+2): len(L)==6, len(carry)==2 (q mod 4), len(T)==14, len(c.free)>=4 -> exit len(c.free)==5
U = build_lift_6_2(c, L, carry, T)   # U == [carry[0]] + list(L) + list(T) (21 bits)
```

- **Precondition**: `T` holds signed `T_old` (two's complement), `L` holds `L_out = (L_in + H(T_old)) mod 2^L`, `carry` holds `C mod 2^k` (`C = (L_in + H(T_old)) >> L`), all remaining live wires (`v[0..5], k[0..2]`) are untouched, and `c.free` has `>= 3` (`7+3`) or `>= 4` (`7+2`, `6+2`) clean `|0>` wires.
- **Postcondition**: `T` holds `T_new = T_old + C`, `carry[0]` holds `T_old[0] = U[0]`, `carry[1..]` are measured/freed into `c.free` (5 clean `|0>` wires total), `L` and `vk` are untouched, and `c.rev(ops)` installs the exact custom zero-LUT adjoint restoring `T_old`, `carry`, and all `c.free` wires with `0` residual signs.

---

## 5. Verification Artifacts & Reproducibility

- Production module: `architecture/o35_lift/lift_opt.py` (with shared primitives in `architecture/o35_lift/tape_primitives.py`)
- Full-domain verification harness: `architecture/o35_lift/verify_all_full_domain.py`
- Audited KMX circuits:
  - `architecture/o35_lift/lift_7_3.kmx` (`80.06250 T`)
  - `architecture/o35_lift/lift_7_2.kmx` (`88.37500 T`)
  - `architecture/o35_lift/lift_6_2.kmx` (`153.15625 T`)
- Structured audit & proof metrics: `architecture/o35_lift/results.json`
