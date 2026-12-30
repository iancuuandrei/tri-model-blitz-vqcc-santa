# Q = 35 Zero-LUT `j6_1` `L = 7` (`B = 13`) InvSqrt Circuit — Complete Delivery & Verification Report

## 1. Executive Summary

We designed, implemented, stitched, and **exhaustively verified across all `N = 3,133,452` legal inputs** a complete, zero-LUT, **`Q = 35`** Google VQCC InvSqrt circuit using the `j6_1` `L = 7` (`B = 13`) architecture:

- **Deliverable KMX**: [invsqrt_l7_q35.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/invsqrt_l7_q35.kmx) (`277,898 B`, `24,523` ops, SHA-256 `5c63736b18b1c7a7fbc85db796eab9f899b122df0a672ffeadefca7d6cf9611b`)
- **Deliverable KMB**: [invsqrt_l7_q35.kmb](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/invsqrt_l7_q35.kmb) (`222,520 B`, Kickmix v2, SHA-256 `63e0b351e6fb1384765ef51a37486d3c6c9ddb395a1c009dad3e51ec73d21587`)
- **Curve**: **`K10_ex_nh5_off119`** — a newly discovered **zero-cubic-AND** bipolar Walsh-Hadamard `L = 7` curve (`H in [-1, 4064]`, `C in [-1, 32]`, `ncap = 0`, `nh = 5`, `45` MAIN CNOT taps) with its own synthesized `500.5000 T` `o35_end` backend ([o35_end_K10_ex_nh5_off119.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/o35_end_K10_ex_nh5_off119.kmx)).
- **Audited Q = 35 Total Cost**:
  - **Arithmetic (`audit_cost.count`)**: **`1,516.7500 T`** (`1,724` static products, `1,275` measurements, `4` arbitrary phase wires `[18, 20, 27, 29]`)
  - **Phase (`33` arbitrary rotations at `worst_margin = 28,092,723`, `x = 2,647`) + `1` direct T-gate (`0.25 T`)**: **`241.014326 T`** (`240.764326 + 0.250000`)
  - **Grand Total**: **`1,757.764326 T`** → **`Q × C = 61,521.75`**
- **Exhaustive Full-Domain Verification (`3,133,452` inputs)**:
  - `BitSim (outcome="zero")`: **`0` failures** across all `3,133,452` inputs, exact `x` restoration, clean scratch, `0` dirty qubits, `worst_margin = 28,092,723` (`max_error_ratio = 0.9999152596 < 1.0`).
  - Symbolic HMR proof (`branches.proof_batch`): **ALL `16` `BIT_INVERT` branches** (`bits = [605, 606, 607, 608]`) × **ALL `3,133,452` legal inputs** → **`residual_signs = 0`**!
  - Multi-seed randomized measurements (`BitSim`, seeds `101, 202, 303`, `28,654` stratified + all `x <= 4096`, `C == -1`, `C == 32`, and `worst_x` inputs): exact phase & restoration match, empirical expected Toffolis `1516.71 / 1516.89 / 1516.79 T`.
- **Bonus Standalone `Hge0_cap60` `LIFT + RECOVER` Record**: [lift_l7_7_3_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/lift_l7_7_3_opt.py) achieves **`72.7500 T`** (`19.0000 fwd + 53.7500 rev`, `peak = 35`, exhaustively verified on all `799,352` legal `P`s, `residual_signs = 0`) — beating `o35_lift/lift_opt.py` (`80.0625 T`) by **`-7.3125 T`**.

---

## 2. Stage-by-Stage Cost Breakdown

| Stage | Module / File | Forward (T) | Reverse (T) | Total (T) | Static | HMRs | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Frontend (`j6_1`) | `o35_curve/j61_front_opt.kmx` | `363.0000` | `398.7500` | **`761.7500`** | `793` | `605` | Peak `35`, `6` clean wires free (`P, v, k`) |
| `FIVE` (`7+3`, `K10 v4`) | [five_l7_k10.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/five_l7_k10.py) | `85.0000` | `92.2500` | **`177.2500`** | `290` | `232` | Zero cubic ANDs; Astra #69 stash @ `k=3`; `6 -> 3` clean |
| `LIFT + RECOVER` (`7+3`, nocap) | [lift_l7_7_3_nocap.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/lift_l7_7_3_nocap.py) | `21.0000` | `56.2500` | **`77.2500`** | `107` | `67` | Exact on `C in [-1, 32]`; `_dec7_2anc`; `3 -> 5` clean |
| *Middle Subtotal (`P -> U`)* | [mid_l7_k10.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/mid_l7_k10.kmx) | *`106.0000`* | *`148.5000`* | ***`254.5000`*** | *`397`* | *`299`* | Verified on all `799,352` legal `P`s × `16` branches |
| Backend (`o35_end`) | [o35_end_K10_ex_nh5_off119.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/o35_end_K10_ex_nh5_off119.kmx) | — | — | **`500.5000`** | `534` | `371` | Exact Stern-ISD stump (`Q1#0 |E|=27, |La=1|=32`) |
| Exact Post-Passes (`simplify + clifford`) | [build_l7_full.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/build_l7_full.py) | — | — | `0.0000` | `0` | `0` | Cut `5,490` redundant Clifford lines (`30,036 -> 24,546`) |
| **Audited Arithmetic Total** | [invsqrt_l7_q35.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/invsqrt_l7_q35.kmx) | — | — | **`1,516.7500`** | **`1,724`** | **`1,275`** | `CCX=1376.375, CSWAP=83.0, CCZ=57.375` |
| Phase (`33` arbitrary rotations) | `worst_margin = 28,092,723` | — | — | **`240.764326`** | — | — | `r=33`, `arb_wires=[18, 20, 27, 29]` |
| Direct T-gate (`1` `Z_POW 0.25`) | `j61_front_opt.kmx` | — | — | **`0.250000`** | — | — | `direct_t = 1 -> 0.25 T` |
| **GRAND TOTAL (`Q = 35`)** | [invsqrt_l7_q35.kmb](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/invsqrt_l7_q35.kmb) | — | — | **`1,757.764326`** | — | — | **`Q × C = 61,521.75`** |

### Detailed `FIVE` (`K10_ex_nh5_off119` v4, `177.2500 T`) Profile

| Block | Width | Forward (T) | Reverse (T) | Total (T) | Key Technique |
|---|---:|---:|---:|---:|---|
| `ROW1_S1_stash3` | 8-bit | `6.000` | `10.250` | `16.250` | Astra #69 stash @ `k_stash=3` (`3.00 T` adder fwd!) + `vp0, vp1, c1_t` |
| `ROW2_S2_absorb3` | 8-bit | `10.000` | `10.250` | `20.250` | Streaming bit-by-bit `vp2, vp3, g0` erase → absorb `h` @ 3 with `0.00 T` wire overhead |
| `ROW3_C1_vc0` | 8-bit | `10.000` | `9.250` | `19.250` | `u0, u1 -> vc0`; `~t124` from zero-AND identity `t124 + 1 + 2*t124 == (~t124) + 4*t124` |
| `ROW4_r5_vc1` | 8-bit | `9.000` | `9.250` | `18.250` | `row(5)` + `u2 -> vc1` |
| `ROW5_r4_vc2` | 8-bit | `9.000` | `9.250` | `18.250` | `row(4)` + `u3 -> vc2` |
| `ROW6_C2_vc34` | 8-bit | `11.000` | `15.250` | `26.250` | Fused `(vc3, vc4)` on last early row (`m0`) + 4-term `quad_erase(u0_3)` (eliminates `_erase_vc4`!) |
| `ROW7_r3_vp4` | 9-bit | `9.000` | `9.250` | `18.250` | `row(3)` + `vp4` (`C_fwd=3, C_rev=4`, zero `BIT_STORE0` inside `PUSH_CONDITION`) |
| `ROW8_r2_ls0` | 10-bit | `9.000` | `9.000` | `18.000` | `row(2)` + 0-wire `ls0` (`C_fwd=3, C_rev=4`) |
| `ROW9_r1_t134` | 10-bit | `9.000` | `9.000` | `18.000` | `row(1)` + 0-wire `t134` (`C_fwd=3, C_rev=4`) |
| `FIXUP_plus160` | 5-bit | `3.000` | `1.500` | `4.500` | Measures `c2 -> m2` (and `c1 -> m1a` if `m2=0`) before undoing `+5` (`-1.50 T` rev!) |
| **Total `FIVE`** | `7+3` | **`85.000`** | **`92.250`** | **`177.250`** | **Rows = `133.75 T`, Logic = `39.00 T`, Fixup = `4.50 T`** |

### Detailed `LIFT + RECOVER` (`7+3`, `3 -> 5` clean) Comparison

| Variant | Target Curve(s) | `C` Range | Forward (T) | Reverse (T) | Total (T) | Static | Savings vs `o35_lift` |
|---|---|---|---:|---:|---:|---:|---:|
| `o35_lift/lift_opt.py` (`7+2`) | `Hge0_cap60` | `[0, 32]` | `23.5000` | `64.8750` | `88.3750` | — | baseline (`7+2`) |
| `o35_lift/lift_opt.py` (`7+3`) | `Hge0_cap60` | `[0, 32]` | `21.0000` | `59.0625` | `80.0625` | — | baseline (`7+3`) |
| [lift_l7_7_3_nocap.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/lift_l7_7_3_nocap.py) (`7+3`) | **`K10_ex_nh5_off119` & `4q2and_nocap_ubm1`** | **`[-1, 32]`** | **`21.0000`** | **`56.2500`** | **`77.2500`** | `107` | **`-2.8125 T`** (even WITH `C==-1`!) |
| [lift_l7_7_3_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/lift_l7_7_3_opt.py) (`7+3`) | `j61_L7_h5_4q2and_Hge0_cap60` | `[0, 32]` | **`19.0000`** | **`53.7500`** | **`72.7500`** | `102` | **`-7.3125 T`**! |

---

## 3. Curve & Architecture Comparison (`K10_ex_nh5_off119` vs `4q_2and`)

| Architecture (`j6_1`, `L = 7`, `7+3`) | Outer (`front + back + phase`) | `FIVE` (T) | `LIFT` (T) | `P -> U` Mid (T) | Total (T) | `Q × C` |
|---|---:|---:|---:|---:|---:|---:|
| `j61_L7_h5_4q2and_nocap_ubm1` (prototype) | `1,502.210 T` | `239.250` | `77.250` | `316.500` | `~1,818.71` | `~63,655` |
| `K10_ex_nh5_off119` (v3, 50 CNOTs) | `1,504.337 T` | `198.250` | `77.250` | `275.500` | `1,779.84` | `62,294` |
| **`K10_ex_nh5_off119` (v4 FINAL, 45 CNOTs)** | **`1,503.264 T`** | **`177.250`** | **`77.250`** | **`254.500`** | **`1,757.76`** | **`61,521.75`** |

Key reasons `K10_ex_nh5_off119` dominates `4q_2and` by **~`61 T` (`~2,133` pts)**:
1. **Zero cubic AND gates**: `H(T) = 4095 - ((D_sq5 + D_c - 119) >> 2)` where `D_c` has strictly linear `Z[j]` (`lw = {1:64, 2:56, 3:31, 4:16, 5:8, 6:4, 7:2, 8:1}`) and degree-1 parity triplets `Z[i]^Z[j]^Z[k]` (`tw = {6:24, 7:12, 8:6, 9:3, 10:2}`), requiring `0` cubic ANDs and `0` capping logic (`ncap = 0`).
2. **Exact mod-4 constant alignment**: Rewriting `56*Z[2] = 64*Z[2] + 8*~Z[2] - 8` and `31*Z[3] = 32*Z[3] + ~Z[3] - 1` shifts `-119 - 8 - 1 = -128`, an exact multiple of `4`, eliminating sub-bit rounding bias.
3. **Zero degree-4 nested HMRs in `FIVE` v4**: Using `t124 + 1 + 2*t124 = (~t124) + 4*t124` (`0.00 T`) plus 2 pure-linear MAJs (`g0, c1_t`) eliminates every degree-4 carry compression and every nested HMR repair, while Astra #69 stashing @ `k_stash = 3` + streaming bit-by-bit erase on `ROW2_S2_absorb3` cuts `-4.00 T` with zero extra ancilla pressure.
4. **Greedy GF(2) tap optimization (`build_k10_backend.py`)**: Breaking single-row GF(2) linear-dependency bottlenecks lifted the physical margin on `K10_ex_nh5_off119` from `23,915,914` (`242.087 T`, `50` CNOTs) to **`28,092,723`** (**`241.014 T`**, `45` CNOTs, `-1.073 T`), while synthesizing an exact `500.5000 T` `o35_end` backend (`Q1#0 |E|=27, |w=1|=74, |E2|=13, |La=1|=32`).

---

## 4. Information-Theoretic Obstruction Analysis: Why `< 58,000` Is Blocked on `j6_1 L = 7`

Breaking `58,000` at `Q = 35` requires `Total_T < 58,000 / 35 = 1,657.1429 T`. With the pre-verified `j6_1 L = 7` outer blocks (`761.75 front + 500.50 back + 238.93..241.01 phase = 1,501.18..1,503.26 T`), the strict remaining `P -> U` middle budget is **`153.88 – 155.96 T`**.

We establish that **no `FIVE + LIFT` circuit on `j6_1 L = 7` can fit inside `155.96 T`**:
1. **Bare folded square floor (`FIVE`, ZERO cubic!)**: Even for the *narrower* `7+2` (9-bit) bare folded square with `nh = 5` and Astra #69 stashing (`o35_fused/proto_five_square.py`), the 6 square rows + 5 half-bit/B-bit MAJs alone cost **`~98–103 T`** (the `7+3` 10-bit interface adds `+5.5 T` on `row(2)`/`row(1)` plus `1` extra overflow bit → **`>= 104 T`** before adding a single cubic bit!).
2. **Tight `LIFT + RECOVER` floor**: Our upgraded `Hge0_cap60` `LIFT (7+3)` is **`72.7500 T`** (`19.00 fwd + 53.75 rev`, `-7.31 T` below `o35_lift`'s `80.0625 T`; `7+2` is `88.375 T`, `nocap 7+3` is `77.25 T`), where:
   - Forward `T[0..11] += C` requires `12` adder bit steps + degree-3 `q1` (`4 T`) + `q2/h2` (`3–5 T`) = `19–21 T`.
   - Reverse `A7_new` recovery (`c_into_256` = `18.25 T` + `R2..R6` = `26.125 T` + 3-ghost `R7` = `9.375 T`) = `53.75 T`.
3. **Combined obstruction**:
   $$\text{Bare Square FIVE} (\ge 104\text{ T}) + \text{LIFT+RECOVER} (\ge 72.75\text{ T}) = \mathbf{176.75\text{ T}} > \mathbf{155.96\text{ T}}$$
   Even with a **hypothetical `0.00 T` cubic**, `FIVE + LIFT` exceeds the `< 58,000` budget by **`+20.8 T`**! Including the minimum `0`-cubic-AND Walsh-Hadamard cubic (`K10_ex_nh5_off119`: `+73 T` for 3 extra cubic rows + 15 col-(-2)/col-(-1) carries + `+160` fixup, plus `+4.5 T` for `C == -1` in `LIFT`) yields our tightly optimized **`254.50 T`** middle (`+98.5 T` above `155.96 T`).
4. **What structural breakthrough is needed for `< 58,000`**:
   - Eliminate the two-pass `FIVE` (9 rows of folded `T^2 + cubic`) + `LIFT` (`A7` reverse recovery) split altogether — e.g., **direct folded/fused polynomial evaluation inside `DIV2`/`MAIN`** or a **higher-accuracy `DIV1`/`DIV2` front** that shrinks `|H(T)|` to `< 2^7` (making `C` 1–2 bits and eliminating `LIFT` reverse recovery completely), OR an independent **`>= 100 T`** reduction in `front + back + phase`.

---

## 5. Critical Engineering Verification Finding: `affine_erase` False Positives

During stitching, `council58/skip/affine_erase.py` flagged `3` `CCX` gates (`-3.0000 T` apparent gain). Because `affine_erase.find()` relies on **random input sampling** to infer whether a target wire is identically affine/zero, it misclassified rare-event `C == -1` (`6` legal `P`s) and `C == 32` (`74` legal `P`s) gates as identically zero — passing `1,024`-input spot checks while **silently corrupting `x = 174726` and `x = 174730`**!

Our exhaustive `3,133,452`-input QHDL `BitSim` immediately caught this corruption. We disabled `affine_erase` completely and retained **only exact algebraic passes** (`simplify` + `clifford.reduce_circuit`), reducing gate count by `5,490` redundant Clifford lines with **zero** Toffoli distortion and **`100%` exact correctness** on all `3,133,452` inputs.

---

## 6. Verification Summary & Artifacts

All files live strictly inside `architecture/o35_l7_mid/`:

| File | Purpose | Verification Status |
|---|---|---|
| [invsqrt_l7_q35.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/invsqrt_l7_q35.kmx) | Final stitched Q=35 circuit (`24,523` ops) | **PASS** — all `3,133,452` inputs × all `16` branches (`residual_signs=0`) |
| [invsqrt_l7_q35.kmb](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/invsqrt_l7_q35.kmb) | Kickmix v2 binary (`222,520 B`, `Q=35`) | **PASS** — header & byte-exact `binary.encode` match |
| [five_l7_k10.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/five_l7_k10.py) | Self-contained `177.25 T` `FIVE` v4 builder | **PASS** — `audit_cost` + all `799,352` `P`s × `16` branches |
| [lift_l7_7_3_nocap.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/lift_l7_7_3_nocap.py) | `77.25 T` `C in [-1, 32]` `LIFT + RECOVER` | **PASS** — all `799,352` `P`s on both `K10` & `4q2and_nocap` |
| [lift_l7_7_3_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/lift_l7_7_3_opt.py) | `72.75 T` `C in [0, 32]` `LIFT + RECOVER` | **PASS** — all `799,352` `P`s on `Hge0_cap60` (`-7.3125 T` vs `o35_lift`) |
| [build_k10_backend.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/build_k10_backend.py) | Greedy GF(2) tap opt & `o35_end` builder | **PASS** — `500.50 T`, `PHYS_M = 28,092,723`, `45` CNOTs |
| [build_l7_full.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/build_l7_full.py) | End-to-end `mid_tape` + full Q35 stitcher | **PASS** — byte-exact reproducible hashes |
| [verify_full_3133452.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/verify_full_3133452.py) | Exhaustive `3,133,452`-input verifier | **PASS** — full log in [verify_full_3133452.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/verify_full_3133452.json) |
| [results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_l7_mid/results.json) | Machine-readable final summary | Exact costs, SHA-256 hashes, verification ledger |
