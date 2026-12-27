# InvSqrt Benchmark I — 59,357.14 pts (Q = 36) Clean-Room World Record & Open Research Package (v2)

## 1. Certified Official World Record (`R24-1`)

- **Benchmark**: `invsqrt` Benchmark I (`|x>|0> -> exp(2*pi*i / sqrt(x)) |x>|0>`, `x in [1, 3,133,452]`, `tol(x) = 2^-24 / sqrt(x)` turns, `Score = Q * T_eq`)
- **Circuit file**: `circuit/cleanroom_r24_slot1_r23_7_ch0x3cc3_q36.kmb`
- **Circuit SHA-256**: `bb1ada0be6aba3b8a9d0e46f0378a7fd3b7a08632ccd810533e140f3e5f9f61c`
- **Official Dual-Salt Score**: **`59,357.135405 ± 0.020888 pts`**
  - Default salt: `59,357.156292 pts` (`verify_default_32x.json`)
  - Salt 1 (`--salt 1`): `59,357.114517 pts` (`verify_s1_32x.json`)
- **Qubits (`Q`)**: `36` (`registers = ["x"]`)
- **Total `T_eq`**: `1,648.809317 ± 0.000580`
  - Dynamic Toffoli count: `1,410.1246`
  - T count: `1.0`
  - Rotation cost (`C_rot`, `N_rot = 33 + 1T`): `238.434710 T_eq`
- **Worst-case margin**: `min_margin_u64 = 39,846,209` (at `worst_x = 27`), `0 / 3,133,452` failures
- **Hygiene**: `SWAP = 0`, `R = 0`, `sci = 0`, `dup = 0` (100% clean-room from-source)

### Quick Verification
Run the official benchmark verifier (`verify_submission_invsqrt.py`) on `circuit/cleanroom_r24_slot1_r23_7_ch0x3cc3_q36.kmb` with default salt and `--salt 1`. Full verification outputs are included in `verification/`.

---

## 2. Architecture & Cost Breakdown of `R24-1` (`m = 6`, `u20`, `W26`, `Q = 36`)

`R24-1` computes `1/sqrt(x)` in four reversible stages at strict `Q_peak = 36`:
1. **`FE_1x` (~754.90 T_dyn)**: `NORM` (22-bit normalization to `[1, 2)` + exponent `s4`) -> `ROOT_K9` (exact 9-bit initial root) -> `DIV1` + `DIV2` (two-stage restoring/sliced division with Gidney HMR uncompute), outputting `s4 + v6 + u20` (30 live wires, 6 clean ancillas).
2. **`H1` (~130.73 T_dyn)**: Piecewise-linear / carry-save 2nd-order correction `R13-5` on `u20`'s top 10 bits (`m in [0..1023]`).
3. **`BM + END_W26` (~537.88 T_dyn)**: Exact odd-multiplier `BM` + `W26` phase-kickback emitter (`END_W26`, `33` `Z_POW` rotations + `1` T gate).
4. **`C_rot` (238.43 T_eq)**: HiGHS LP-optimized 33-rotation angles (`angles_r24_slot1_33rot_norm.json`).

---

## 3. Proven Lower Bounds & Closed Dead-Ends (Save Community Time!)

Extensive formal lower-bound audits and real-silicon tests have closed the following directions within this architecture family:
- **`Q = 35` width reduction**: Closed — removing 1 qubit reduces `C_work` across `DIV1_UNDO`, `H1_UNDO`, and `BM_UNDO`, incurring a width tax that exceeds the `1/36` (~45.8 T) break-even threshold.
- **`W25` / `W24` phase-width reduction**: Closed — fails `3,133,452`-input LP tolerance (`rho* > 1.09`) on real frontend outputs.
- **`m = 8` BM & `NR24` (Newton-Raphson) & Division-Free QROM**: Closed — higher Toffoli/qubit cost at `Q <= 36`.
- **`ROOT_K8` for `m = 7` / `ROOT_K10..K15`**: Closed — `ROOT_K9` (`88.0 T_dyn`) is uniquely matched to `m = 7` (`v7` requires 7 mantissa bits); `ROOT_K8` forces extra division rows (`Q >= 37`).
- **Lossless (`du == 0`) `DIV1_UNDO` / `DIV2_UNDO` / `BM_UNDO (r12..r1)` at `Q = 36`**:
  - `DIV1_UNDO` (`171.562 T_dyn`) and `DIV2` (`+5.996 T` vs `6.000 T` bound) are within `0–1 T` of their Gidney-pebble lower bounds at `C_out = 6`.
  - `BM_UNDO` rows `r12..r1` (`10.2565 T_dyn/row`) are within `+0.0065 T/row` of the exact `C_work = 3` carry-pebbling DP lower bound (`10.2500 T/row`).
- **Half-range (`m < 512`) `H1` & extra-ancilla `H1_UNDO` compression at `Q = 36`**:
  - Real `FE_1x` outputs span full-range `m in [0..1020]` (`862,729 / 3,133,449 = 27.53%` have `m >= 512`), disqualifying half-range `H1` designs.
  - Full-range wrap-free `H1` (`b44_nofc_nofb_c21_c3x_c41 = 133.5547 T_dyn`) already occupies all `6` clean ancillas (`30` live wires `s4+v7+sgn+u18` + `6` ancillas = `Q_peak = 36`); there is **no unused 6th ancilla** in `UNDO` (even expanding to `C_in = 7, Q = 37` only reaches `126.11 T_dyn`, still above the `<= 122–125 T_dyn` target).
- **3-Stage `m = 7 U19` Live `BM` LP & `DROP7` (`32` rot) Audit**:
  - Full `3,133,449`-input exact 3-stage LP (`FE + H1 + live BM`) failed on all `t12_r16..t14_r16` configs (`74..273` fails, `lp_ratio = 1.080..1.170`) due to live `BM`'s `+0.355 LSB_26` mean rounding bias (`max = +2 LSB_26`).
  - `DROP7` (`32` rotations) failed `1,096` inputs (`lp_ratio = 1.275`).
  - The only passing 3.13M LP point found (`t13_r17 | delta_d=-1 | floor | DROP6`, `0` fails, `margin = +4,520,352`) inflated `C_rot` to **`253.1912 T_eq`** (`+14.76 T_eq` worse than `R24-1`).

---

## 4. Open Frontier Included in `frontier_m7_u19_wip/` (`m = 7 Centered y_mid U19 @ Q = 36`)

To help the community push below `59,357 pts` (or leap to `< 58,000 pts` with a new paradigm), we include our latest real-silicon-verified `m = 7 Centered y_mid U19` prototype modules (each verified `0/256` standalone on Kickmix at strict `Q = 36`, `SWAP = R = sci = dup = 0`, **not** dual-salt certified end-to-end):
- **`fe_m7_ymid_u19_q36_c6_r29_km.py`**: `FE_1x` supporting `u19_t12_r14` (`740.20 T_dyn`), `u19_t11_r14` (`736.57 T_dyn`), `u19_t10_r14` (`732.89 T_dyn`), plus newly certified **`u19_t12_r13` (`737.395 T_dyn`, `-17.500 T` vs `R24-1`, unwrapped `w26_err_max = 5`)** and **`u19_t09_r14` (`729.656 T_dyn`, `-25.239 T` vs `R24-1`, unwrapped `w26_err_max = 6`)** — all `0/256` standalone & inside `M1`'s contract.
- **`h1_m7_u19_r13_5_c6_fullrange_nowrap_km.py`**: Full-range (`m in [0..1020]`), wrap-free (`0 / 3,133,449` wraps & `0` underflows verified against `M4-R23` and all `M4-R28` `r_tap2 = 14` configs), strict `C_in = 6, Q_peak = 36` `H1` at `133.5547 T_dyn` (`F = 56.0000`, `U = 77.5547`; all `6` clean ancillas already in use).
- **`bm_end_m7_ymid_u19_odd257_q36_r25_km.py`**: Truncated `BM + END_W26` variants from `522.75 T_dyn` (`no_t5_dyn01234_DROP7`) down to `510.79 T_dyn` (`no_t5_dyn_empty_DROP7`). Note: `defer_s4eq9=True` saves `-1.00 T_dyn` in `END_W26`, but recomputing `c0 = (s4 == 9)` to discharge deferred bits costs `+1.00 T_dyn` (net `~0.00 T_dyn`) unless `c0` is already live.
- **`assemble_m7_ymid_u19_q36_r34.py`**: Full 4-stage `Q = 36` assembler with `register x` compliance, `defer_s4eq9=True`, and `SMALLX3` (`+10.05 T_dyn`, `0/3` fail on `x = 1, 2, 3`). Best `0/256` phase & `0/3` `SMALLX3` build (`r13_t12_r16_m23_sx3_d1`, still using old `H1` with `x = 4^k` failing `236/256`) measures **`1,401.6758 T_dyn`**, which at `C_rot = 253.1912 T_eq` scores **`59,575.21 pts`** (`+218.08 pts` worse than `R24-1`).

### Known Hard Blockers in the `m = 7 U19` Prototype (Must Solve Before Certification)
1. **`H1` Ancilla Ceiling (`Q = 36`)**: All `6` clean ancillas are already occupied in `b44_nofc_nofb_c21_c3x_c41` (`133.5547 T_dyn`); no free `UNDO` compression exists without widening to `Q = 37` (which still only reaches `126.11 T_dyn`).
2. **`H1 -> BM` Dirty-Ancilla Seam Conflict & `SMALLX3` Floor**: When wiring the wrap-free `H1` (`h1_m7_u19_r13_5_c6_fullrange_nowrap_km.py`) into `assemble_m7_ymid_u19_q36_r34.py`, `H1_FWD` leaves `c8910` carry ancillas dirty on `33/64` shots across `BM_FWD -> END -> BM_UNDO`, conflicting with `BM_FWD`'s `|0>^6` assumption (`err_x = 117–118/256`). In addition, `SMALLX3` cannot lock `b23 = 0` (`+7.72 T_dyn`) under `M2-R17` angles without failing `x = 2`, keeping `SMALLX3` at `+10.05 T_dyn`.
3. **`v7 = 127` Bit-25 Wrap (`5,425 / 3,133,449` Inputs) & Uncertified LP Headroom**: Full `3,133,449`-input 3-stage audit (`FE -> XOR(1<<18) -> H1 -> BM`) confirms `0` `H1` wraps/underflows across all 6 `FE` variants, **but `5,425 / 3,133,449` inputs** (strictly at `v7 = 127, d_odd = 511, sgn = 0`) yield `w26_flr < 2^25`, causing a bit-25 wrap in `BM` that requires explicit handling before `END_W26`. Unwrapped `w26_err_max = 5..6 LSB_26` on aggressive `FE` truncations also lacks a passing `3.13M` LP angle set.

### Open Challenges for the Community
1. **Short-term (`~58,500–59,200 pts`)**: Resolve the `H1 -> BM` carry-ancilla seam, fix the `5,425` `v7 = 127` `< 2^25` wraps, and co-design unbiased `BM` rounding + `C_rot` LP angles below `238 T_eq`.
2. **Paradigm leap (`< 57,000–58,000 pts`)**: Break out of the two-division + `BM + END_W26` template altogether (e.g., novel piecewise rational/Chebyshev/LUT-free approximations, fused phase-polynomial synthesis, or sub-30-rotation non-linear phase-kickback encodings).
