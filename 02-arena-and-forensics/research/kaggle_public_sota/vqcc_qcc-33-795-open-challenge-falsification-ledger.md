# QCC 33.795 | Open Challenge Across All 3 Tasks & Complete Falsification Ledger

> **A Note to Fellow Competitors**
>
> We are open-sourcing our best verified circuits across **all three benchmarks** — together with our **algebraic seed pools**, **prototype frontier modules**, and **quantitative falsification ledgers** — to invite genuine community breakthroughs on the hard bottlenecks where single-team search has saturated.
> **Please do not copy-paste and re-submit `submission.zip` verbatim.** Duplicating public submissions does not advance the science and converges onto shared risk on private test salts. Use these baselines, lower bounds, and closed-path proofs to avoid dead ends and build original improvements of your own.

---

### Verified Portfolio Summary (Companion Dataset: `maoxin123/vqcc-open-challenge-33794-bundle`)

| Benchmark | Circuit / Artifact | Qubits | Cost | Notes |
|---|---|---:|---:|---|
| **Inverse Square Root (`invsqrt`)** | `R24-1` clean-room (`bb1ada0b`) | `36` | **`59,357.17 pts`** (live Kaggle default; dual-salt mean `59,357.14`) | `T_eq = 1,648.81`, `33` rotations + `1T`, `SWAP = R = sci = dup = 0`, `0 / 200,540,928` shots |
| **DQI (`RS(4095, 70)`)** | `M15 / v72_p14v20_mc49` (`a245d193` raw) | `900` | **`304.626168 B`** | `1.165 GB`, `211.9M` ops, `106,026` cbits, `Z_POW = 0`, `0 / 102,400` default + `2x 0 / 4,096` extra salts |
| **DF-THC-SOS Chemistry (`dfthcsos`)** | `WR #43` (`8e7ed8f4` `.npz`, `3,220 CCX/pass`) | `405` | **`244,111,998.12`** | `lambda_eff = 46.862516 Ha`, `e1 = 19.9871 mHa`, `e2 = 19.9987 mHa`, `E_gap = 3.9148992`, `|1T - 4T| = 7.29e-17` |
| **Combined Geometric Mean** | All 3 verified live below | — | **`~33.7915`** | Live score printed below by the unmodified official verifiers *(companion `M28_Q900` research artifact projects `304.5428 B / GM ~33.7946`, but expands to `22.16 GiB / 3.50B` ops and is rejected in `0.57 s` by Kaggle's `km.Circuit.from_file`)* |

### What Is Included in `maoxin123/vqcc-open-challenge-33794-bundle`
1. **`invsqrt/`**: `cleanroom_r24_slot1_r23_7_ch0x3cc3_q36.kmb`, clean-room from-source builder (`builder/`), dual-salt verification JSONs (`verification/`), and our `m = 7 Centered y_mid U19` prototype modules (`frontier_m7_u19_wip/`) for community experimentation.
2. **`dqi/`**: Kaggle-verified `dqi_m15.kmb.xz` (`15.26 MiB`, `1.165 GB` raw, `211.9M` ops), research artifact `M28_Q900.kmb.xz` (`15.86 MiB`, `22.16 GiB` raw, `3.50B` ops, streaming-verified `1,024` shots), `5` verified finite-field decomposition seed pools (`seeds/`), projective `GF(8)` `CaDiCaL` SAT-LNS solver (`tools/gf8_proj_sat_lns.py`), and `docs/CLOSED_PATHS_AND_SATURATION_LEDGER.md`.
3. **`dfthcsos/`**: Certified `3,220-CCX/pass` `angle_k_0..14.kmb`, `blas_1e6_safe` `submission.npz`, and `DISCOVERY_REPORT.md` (`R001–R200` closure ledger).
4. **`FALSIFICATION_LEDGER.md`**, **`NOTICE`**, and **`LICENSE`** (Apache-2.0, **Syed Asad Ali** credited first).

---

## High-Value Open Challenges for the Community

### 1. DQI — Three Field Primitives Are Literally One Rank Away (`mul12 < 42 T` or `mul24 < 99 T`)
All 4/4 stages of `M28_Q900` are `0`-residual saturated under `(42 T mul12, 99 T mul24)` at `Q <= 900`. Breaking any single sub-challenge below cascades across thousands of field calls:

| Target | Algebraic Goal | Implied `GF(2)` Cost | Included Verified Seed | Alder-Strassen Bound |
|---|---|---|---|---|
| **A1. `GF(8^8)` over `GF(8)`** | `R_{GF(8)} <= 16` | `96 T < 99 T` | `dqi/seeds/gf8_8_ec_r17.txt` (`R=17`, EC `y^2+xy=x^3+x^2+1`, `#E(GF(8))=14`) | `15` (1 rank away) |
| **A2. `GF(4^6)` over `GF(4)`** | `R_{GF(4)} <= 13` | `39 T < 42 T` | `dqi/seeds/gf4_6_ec_r14.txt` (`R=14`, EC `y^2+y=x^3`, `#E(GF(4))=9`) & `gf4_6_crt_r14_pool32.txt` | `11` (1 rank away) |
| **A3. `GF(4^{12})` over `GF(4)`** | `R_{GF(4)} <= 32` | `96 T < 99 T` | `dqi/seeds/gf4_12_r33_diverse_pool32.txt` (`32` states, median overlap `0/33`) | `23` (1 rank away) |
| **A4. Direct `GF(2^{12})` mod `0x1053`** | `R_2 <= 41` or non-bilinear `MC <= 41` | `<= 41 T < 42 T` | `dqi/seeds/gf2_12_from_gf4_r42_pool32.txt` (`32` states, `0/144` errs each) | `23` |
| **A5. Non-Half-GCD Decoder** | Beat `315,614 T_dyn @ 900Q` or `<= 324,200 T_dyn @ <= 888Q` | Any coherent decoder | — | — |

Promising approaches: RL / AlphaTensor tensor decomposition on GPU clusters, higher-genus (`g >= 2`) Chudnovsky-Chudnovsky AG curves, continuous homotopy, or Cube-and-Conquer Frobenius-equivariant SAT (`Z_8 / Z_{12} / Z_{24}`).

### 2. Inverse Square Root — Beyond the `DIV1 + DIV2 + H1 + BM + END_W26` Template (`< 57,000–58,000 pts`)
- **Short-term (`~58,500–59,200 pts`)**: In `invsqrt/frontier_m7_u19_wip/`, resolve the `H1 -> BM` dirty `c8910` carry-ancilla seam conflict (`err_x = 117–118/256`), fix the `5,425 / 3,133,449` `v7 = 127` bit-25 wraps (`w26_flr < 2^25`), and co-design unbiased `BM` rounding with a `3.13M`-input LP at `C_rot <= 238 T_eq`.
- **Paradigm leap (`< 57,000–58,000 pts`)**: Replace the two-division + `BM + END_W26` stack with piecewise rational / Chebyshev / LUT-free approximations, fused phase-polynomial synthesis, or sub-30-rotation non-linear phase-kickback encodings at `Q <= 36`.

### 3. DF-THC-SOS Chemistry — Beyond `Givens brot = 7` on `(9, 127, 45)`
Inside standard `DF-THC + Givens brot = 7`, `(9, 127, 45)` is effectively at the Pareto optimum (see the full calibrated falsification table below). Genuine progress requires:
1. Low-Kolmogorov / non-Givens angle parameterizations bypassing the `~2,360 CCX/pass` random-table Shannon bound.
2. General reversible multiplicative-complexity synthesis beyond QROM `lb = 3/4` under `Q <= 128`.
3. From-scratch joint Stage-B + `(c1, c2)` `MIX + 8 m-cache` co-synthesis (`k = 3`: `200 -> 199 CCX`) or in-the-loop continuous + discrete parity co-training exploiting the measured `+2.94 mHa` unconstrained `(9, 127, 45)` slack.

## Complete Quantitative Falsification & Saturation Ledger

### A. Inverse Square Root (`invsqrt`, `R24-1 = 59,357.14 pts`, `Q = 36`)
| Closed Path | Measured Evidence / Obstruction | Reopen Condition |
|---|---|---|
| `Q = 35` width reduction | Cutting 1 qubit reduces `C_work` in `DIV1_UNDO`, `H1_UNDO`, and `BM_UNDO`, incurring a width tax above the `1/36` (`~45.8 T`) break-even. | Different reversible layout with fewer live wires at `Q_peak = 35`. |
| `W25` / `W24` phase width | Fails full `3.13M`-input LP tolerance (`rho* > 1.09`). | Lower-variance frontend (`err_max <= 1 LSB_25`). |
| `m = 8` BM, `NR24`, division-free QROM | Higher Toffoli/qubit cost at `Q <= 36`. | Approximation family outside restoring-division + `BM`. |
| `ROOT_K8` (`m=7`) / `ROOT_K10..K15` | `ROOT_K9` (`88.0 T_dyn`) uniquely matches `m = 7`; `ROOT_K8` pushes `Q >= 37`. | Different mantissa split. |
| Lossless `DIV1_UNDO`, `DIV2`, `BM_UNDO r12..r1` | `DIV1_UNDO` (`171.562 T`) & `DIV2` (`+5.996` vs `6.000 T`) sit within `0–1 T` of exact Gidney-pebble bounds; `BM_UNDO r12..r1` (`10.2565 T/row`) sits within `+0.0065 T/row` of exact `C_work = 3` carry-pebbling DP (`10.2500`). | Lossy uncompute or stage redesign. |
| Half-range `H1` & extra-ancilla `H1_UNDO` | `27.53%` (`862,729 / 3,133,449`) of real `FE_1x` outputs have `m >= 512`. Full-range wrap-free `H1` (`133.5547 T`) occupies all `6/6` clean ancillas (`30 + 6 = 36Q`); even `Q = 37` only reaches `126.11 T`. | Fused `H1 + BM` or novel polynomial basis. |
| `m = 7 U19` live `BM` LP & `DROP7` | `t12_r16..t14_r16` fail `74–273` inputs (`lp_ratio = 1.080–1.170`); `DROP7` fails `1,096` inputs (`1.275`); only passing LP (`t13_r17`, `DROP6`) inflates `C_rot` to `253.1912 T_eq` (`+14.76` vs `R24-1`). | Unbiased `BM` rounding + `C_rot <= 238 T_eq`. |
| `m = 7 U19` prototype (`r13_t12_r16_m23_sx3_d1`) | `1,401.6758 T_dyn` + `C_rot 253.1912` = **`59,575.21 pts`** (`+218.08` worse than `R24-1`); blocked by `H1` ancillas, `c8910` seam conflict, `SMALLX3` (`+10.05 T`), and `5,425` `v7=127` bit-25 wraps. | Solve all 3 blockers simultaneously. |

### B. DQI `RS(4095, 70)` (`M28_Q900 = 304.542759 B`, `Q = 900`)
- **Stage saturation at `Q <= 900` (`42 T mul12, 99 T mul24`)**: `S1_v74 = 122,342 T` (`+10,976 T` REV asymmetry irreducible; unbounded-`Q` headroom `<= 178 T` vs `+701.6 T/Q`), `S2_p14v21 = 67,361 T` (`0` savings `>= 50 T` at `p_fail < 1e-6`), `S3_v50_p50 = 82,789 T` (`71/71` `15-AND inv6`, `16x` Hensel-`154`), `S4_chien_v92ijm = 45,045 T_stat / 44,162.39 T_dyn`.
- **All `Q <= 888` Half-GCD / `MonicSynth_R88` closed**: `0-Ds_r-leak` `S1` requires `>= 129.5k–131.6k T_dyn` before seam (exceeds `132,514 T_dyn` parity or overflows to `924–936 Q`); `MonicSynth_R88` fails live parity (`16/16` shots `lc_D != 1`); valid seam adapter costs `6,039.5 T_dyn` and overflows to `924 Q`.
- **Field-primitive search exhausted locally (`~820M+` flip-graph moves, `1,200+` `CaDiCaL` `UNSAT`, `3.015B` depth-2 pairs)**:
  - `GF(8^8)`/`GF(8)`: `352.62M` moves (`best R = 17`), `4/4` `3->2` + `4/8` `4->3` projective `49^r` `UNSAT`.
  - `GF(4^6)`/`GF(4)`: `262.16M` moves (`best R = 14`), `29` projective `9^r` `UNSAT`.
  - `GF(4^{12})`/`GF(4)`: `97.97M` moves (`best R = 33`), `50/50` projective `9^r` `UNSAT` + global `Z_6` `R = 32` `UNSAT` (`1.56 s`).
  - Direct `GF(2^{12})` & `GF(4)`-lifted: `1,025` `UNSAT` + `86/87` `UNSAT` (`50.41M` moves); depth-2 `m_2 <= 3` `60/60 UNSAT`, `m_2 = 4` `73.50M` SA evals (`min_err = 16`).
  - Direct `GF(2^{24})`: `113/113 UNSAT`; depth-2 `m_2 = 2` (`160/160 + 193/193 UNSAT`); `m_2 = 3` warm-start `3,015,476,640` `g_3` pairs `UNSAT`.
  - Certified floors: `GF(16^6)` `R_{GF(16)} >= 11`, `GF(2^4) MC >= 9`, `GF(2^6) MC >= 15`.

### C. DF-THC-SOS Chemistry (`WR #43 = 244,111,998.12`, `Q = 405`, `3,220 CCX/pass`)

#### C1. Calibrated `brot = 7` Shape-Shrinking Falsification (`stage_cont_lbfgs`, `d = 2e-5`, `240` outer iters)
Even with a `WR #43`-grade quantizer (`dE_2^2 = +212.5 mHa^2`), passing `e2 <= 20.0 mHa` requires continuous PSD `e2_cont <= 13.69 mHa`. Every shape below was tested with identical optimizer hyperparameters against positive control `CTRL (9, 127, 45)`:

| Shape `(R, B, C)` | `K` | `R*B` | `A` | `n` | `Q` | `Unw` (`d%`) | `W10*` (`d%`) | `e2@240` (mHa) | Ratio vs CTRL | `D` | `maxW` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`CTRL (9,127,45)`** | 405 | 1,143 | 1,219 | 11 | 405 | 258.54M (`+5.9%`) | 245.25M (`+0.5%`) | **`26.070`** | **`1.000×`** | 27.95 | 0.530 | Calibrated baseline |
| `(8,127,50)` (`cholesky`) | 400 | 1,016 | 1,092 | 11 | 404 | 246.80M (`+1.1%`) | 233.55M (`-4.3%`) | `28.057` | `1.076×` | 27.67 | 0.667 | Falsified (`14.25` cont -> `20.38 mHa` +WR43q) |
| `(8,127,50)` (`kmat_ward`) | 400 | 1,016 | 1,092 | 11 | 404 | 246.80M (`+1.1%`) | 233.55M (`-4.3%`) | `28.967` | `1.111×` | 22.42 | 0.701 | Falsified (`14.71` cont -> `20.71 mHa` +WR43q) |
| `(8,111,56)` | 448 | 888 | 964 | 10 | 406 | 236.91M (`-3.0%`) | 223.60M (`-8.4%`) | `32.076` | `1.230×` | 21.23 | 0.767 | Falsified (`1.192→1.230×` widening; `21.86 mHa`) |
| `(22,63,19)` | 418 | 1,386 | 1,462 | 11 | 387 | 234.50M (`-3.9%`) | 221.80M (`-9.1%`) | `33.565` | `1.288×` | 11.65 | 0.572 | Falsified (`1.253→1.288×` widening; `17.05` cont) |
| `(12,79,48)` | 576 | 948 | 1,024 | 10 | 407 | 238.43M (`-2.3%`) | 225.08M (`-7.8%`) | `38.595` | `1.480×` | 10.57 | 0.752 | Falsified |
| `(16,63,38)` | 608 | 1,008 | 1,084 | 11 | 389 | 223.00M (`-8.7%`) | 210.24M (`-13.9%`) | `40.934` | `1.570×` | 11.47 | 0.470 | Falsified |
| `(16,63,26)` | 416 | 1,008 | 1,084 | 11 | 386 | 204.95M (`-16.0%`) | 192.29M (`-21.2%`) | `46.739` | `1.793×` | 15.48 | 0.653 | Falsified |
| `(16,59,44)` | 704 | 944 | 1,020 | 10 | 389 | 225.50M (`-7.6%`) | 212.74M (`-12.8%`) | `48.711` | `1.868×` | 8.50 | 0.488 | Falsified |

`B` (group basis size) and `R*B` govern `e2`, whereas `K > ~400` barely helps (`B = 63`, `C: 26 -> 38`, `+46% K` cuts only `-5.8 mHa`).

#### C2. Heavy-Batch `k = 11` Hard-Locked `u1` PA-PQ Falsification (`WR #43` exact baseline `e2` match `1.04e-13`)
Converting `k = 11` (`238 -> 199 CCX`, `-39 CCX/pass = -0.606%`) requires compressing `12 * 30 = 360 bits/hi` down to `rk_M = 227` (`codim = 133`). Locking `u1` (`a < 76`, `0` flips) freezes `59/60` rows in `hi = 0..4` (`INFEAS = 4..5`). Even completely relaxing `e1`, `E_gap`, and `lambda_eff` (`mu = 0` unconstrained `W`-refit):

| `codim` | `rk_M` | Flips (`u1 = 0`) | `INFEAS` | `raw e2` (mHa) | Unconstrained `W`-refit `e2` (mHa) |
|---:|---:|---:|---:|---:|---:|
| 49 | 311 | 1,538 | 5 | 20.4402 | `20.1230` (FAIL) |
| 80 | 280 | 2,540 | 5 | 21.8357 | `21.4321` (FAIL) |
| 110 | 250 | 3,573 | 5 | 25.6986 | `25.0485` (FAIL) |
| **133** | **227 (`199 CCX` target)** | **4,296** | **5** | **31.2613** | **`30.1816` (`+10.18 mHa` FAIL)** |

#### C3. Other Closed Chemistry Axes
- **`brot = 8` / `brot = 6` / `B >= 159` / `J > 5`**: `brot = 8` pushes `Q = 657–691` (`+72%..+109%`); `brot = 6` suffers `3.3–3.5×/bit` loss vs `1.6×` break-even (`114.5 mHa` post-hoc); `B >= 159` hits the `SpinFreeData_V1` cliff (`Q = 417–422, T_prep = 7,021–9,606`); `J > 5` costs `+7Q/word` (`+1.73%`).
- **Symmetry permutations & `R001–R200` compiler closures**: Total permutation/sign freedom is `8,815.3 bits` (`1.8%` of active table `487,600 bits`, oracle bound `< -0.67%`), while breaking any of the 63 planted `(h7, l4)` relations costs `+350 CCX/pass`. See `dfthcsos/DISCOVERY_REPORT.md` for full `R001–R200` closures (`FWD != BWD`, `Z_POW`, `GL(35,2)`, `GL(11,2)`, `H = 64/69/72/73`, post-hoc `lb=3->4`, `sep_dim`, and `5` `lb=3` Stage-B locks).
- **Non-`WR43` progressive quantization benchmark** (`(9,127,45)` `b6 = 0`): 44-stage micro-LR Adam (`2e-4/5e-5, dpen=6e-5`) achieved `21.3746 mHa` (`dE_2^2 = +281.6 mHa^2`, vs `WR #43` GT `19.6931 mHa` / `+212.5 mHa^2`). Layer-by-layer (`L0..L2 -> 100%`) failed (`23.62–33.40 mHa`), `kmat_ward` hit `24.05 mHa`, and `R = 8` `(8,127,48/51)` hit `25.85–26.98 mHa`.

## Live Staging & SHA-256 Verification

## Live Official Verification (All 3 Tasks, Unmodified Verifiers)

## Package `submission.zip` & Export Challenge Ledgers

## License & Credits (Apache-2.0)

Licensed under the **Apache License, Version 2.0**.

- **Syed Asad Ali** is the original builder of the inverse-square-root generator, the DQI decoder generator, and the chemistry loader compiler lineage ([VQCC own circuit portfolio](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio), Apache-2.0). Per his upstream `NOTICE`, his original builder acknowledgement is carried first.
- **`invsqrt` (`R24-1`, `bb1ada0b`, 36Q, `59,357.14 pts`)**: Clean-room from-source build with 33-rotation HiGHS LP angles and `m = 7 U19` frontier modules (`maoxin123`), built on the upstream lineage of **Syed Asad Ali**, **Team ThemBones**, **Elias T.-H. Shieh**, **Aaron Flouro**, and contributors.
- **`dqi` (`dqi_m15 / v72_p14v20_mc49`, `a245d193` raw, 900Q, `304.626168 B`; plus research artifact `M28_Q900`)**: Coherent `RS(4095, 70)` decoder (`Z_POW = 0`, `leaked_cbits = 0`, `1.165 GB / 211.9M` ops), 5 verified algebraic decomposition seed pools, and projective `GF(8)` SAT-LNS solver (`maoxin123`), built on the upstream lineage of **Syed Asad Ali**, **Tony Li (`tonylica`)**, **SomeJoint (Agniv Banerjee)**, **David Pilny**, **Areeb Ali**, **dennis6886**, **Konrad**, **goodpjw2008**, **kalidenaiarys**, **Youich Wada**, and contributors.
- **`dfthcsos` (`WR #43`, `8e7ed8f4` `.npz`, 405Q, `3,220 CCX/pass`, `244,111,998.12`)**: 4-batch `N_{v2}` `P = 95` nullspace cascade (`k = 0, 1, 5, 7`), `k = 11: 238 CCX`, control-bracketed `k = 2: 205 CCX`, and `blas_1e6_safe` float64 `(W, H2_I)` polish (`maoxin123`), built on **Aaron Flouro**'s 9 unchanged `lb = 4` loaders and base table (`aaronflouro/vqcc-33-62172-bundle`, Apache-2.0), **goodpjw2008** (`qcc-past-the-one-norm-kink-lb-33-62347`, Apache-2.0), **Team ThemBones**, **Syed Asad Ali**, **prvsiyan**, **ozertuu**, **jinusun**, and **kozykappa**.