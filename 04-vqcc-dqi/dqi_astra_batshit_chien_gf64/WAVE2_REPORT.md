# Arena DQI #6 / #14 — Wave 2 Report: New Clean-from-Source `Q = 889` World Record (`311.579B`, `78.4375×`)

**Workspace**: `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_infotheory_adaptive\wave2\`  
**Target**: Google VQCC Benchmark II (`dqi`, Reed–Solomon `[4095, 4025, 71]` over $\mathrm{GF}(2^{12})$ mod `0x1053`)  
**Provenance**: 100% clean-from-source Apache-2.0 Python generator ([build_qv2_neon_wave2_q889.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/build_qv2_neon_wave2_q889.py) + [wave2_kernels.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/wave2_kernels.py)), descending from Syed Asad Ali's v12 decoder and Matt Liston's `qv2_m4` / `pro_q2_897` kits, stacked with verified Arena DQI #4/#5/#6/#10 zero-extra-qubit algebraic & MBU kernels. No binary blobs read, no verifier modified, no Kaggle submission made.

---

## 1. Executive Headline & Official Certification Receipts

Our Wave 2 clean-from-source `Q = 889` champion ([qv2_neon_wave2_q889.kmb](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/qv2_neon_wave2_q889.kmb), SHA-256 `8f4c802824a7fbb83a2e37cb880c28451377cc7014df7dd49e0125e1233d1991`) achieved **three independent `102,400`-shot `PASS` receipts on the unmodified official Google verifier (`verify_submission_dqi.py`)** with **0 value errors and 0 phase errors (`0 / 307,200`, 3-salt mean `311.579359B`, `T_mean = 330,946.985`, `78.4375×`)**, **15-digit exact parity** with `kickmix-engine v0.6.0`, and **5/6 zero-error draws (`1` upstream value error, `0` phase errors across `614,400` shots)**:

| Verifier & Draw | Status | `Q` | `T_static` | `T_mean` | Val / Phase Err | `R` | Official Score (`Q² · T · R`) | Speedup vs `24.4395T` | Receipt |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Official Google (`""` default)** | **`PASS`** | **`889`** | **`331,662`** | **`330,946.932`** | **`0 / 0`** | `1.191260` | **`311,579,309,087.65` (`311.579B`)** | **`78.4375×`** | [official_verify_wave2_default.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/official_verify_wave2_default.json) |
| **Official Google (`dqi_draw_1`)** | **`PASS`** | **`889`** | **`331,662`** | **`330,946.927`** | **`0 / 0`** | `1.191260` | **`311,579,304,196.37` (`311.579B`)** | **`78.4375×`** | [official_verify_wave2_draw1.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/official_verify_wave2_draw1.json) |
| **Official Google (`dqi_draw_2`)** | **`PASS`** | **`889`** | **`331,662`** | **`330,947.095`** | **`0 / 0`** | `1.191260` | **`311,579,462,730.63` (`311.579B`)** | **`78.4375×`** | [official_verify_wave2_draw2.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/official_verify_wave2_draw2.json) |
| **3-Salt Official Mean (`307,200` shots)** | **`3/3 PASS`** | **`889`** | **`331,662`** | **`330,946.985`** | **`0 / 0`** | `1.191260` | **`311,579,358,671.55` (`311.579B`)** | **`78.4375×`** | All 3 receipts above |
| `kickmix-engine` `6`-draw (`614,400` shots) | `6/6 PASS` | `889` | `331,662` | **`330,947.011`** | `1 / 0` (`5` draws `0/0`) | `1.192172` avg | **`311.817879B`** (`0`-err **`311.579383B`**) | `78.377×` (`78.437×` 0-err) | [qv2_neon_wave2_q889_6draws.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/qv2_neon_wave2_q889_6draws.json) |
| Paired same-seed vs `qv2_m4` (`102,400` shots) | Exact match | `889` | `331,662` | `330,947.039` vs `333,238.013` | `(3, 0)` vs `(3, 0)` | identical | **`ΔT = -2,290.974` T** | zero new errors | [qv2_neon_wave2_q889_6draws.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/qv2_neon_wave2_q889_6draws.json) |

### Head-to-Head vs All Clean-Source SOTA & Public Leaderboard

| Milestone / Circuit | `Q` | `T_mean` | `0`-Error Score | Multi-Draw Mean | Delta vs Wave 2 (`311.579B`) |
|---|---:|---:|---:|---:|---:|
| Clean-source `qv2_m4` baseline | `889` | `333,238.00` | `313.736B` (`317.51B` headline) | `314.810B` (6-draw) | **`-2,291.0` T** (`-2.157B` 0-err / `-2.992B` 6-draw) |
| Wave 1 `qv2_neon_mbu_q889_v2` | `889` | `332,525.26` | `313.065B` | `313.305B` (6-draw) | **`-1,578.3` T** (`-1.486B` 0-err) |
| Astra #10 `dqi_astra_q900_17k_gap` | `889` | `331,760.50` | `312.345B` | `312.345B` (3-salt) | **`-813.6` T** (`-765.9M` 0-err) |
| Neon #5 `dqi_neon_clean_q890` (`v1`) | `889` | `331,457.45` | `312.060B` | — | **`-510.5` T** (`-480.6M` 0-err) |
| Neon #5 `dqi_neon_clean_q890_v2` (prior all-Arena record) | `889` | `331,059.49` | `311.685B` | — | **`-112.6` T** (`-106.0M` 0-err) |
| **Wave 2 `qv2_neon_wave2_q889` (THIS WORK)** | **`889`** | **`330,946.93`** | **`311.579B`** | **`311.818B` (6-draw)** | **NEW ALL-ARENA CLEAN-SOURCE RECORD** |
| Published overall SOTA (`e00da566` / `f49a1192`, binary) | `900` | `315,398.49` | `304.335B` (`304.51B` pub) | — | **`7,509` T** remaining at `Q = 889` (`T < 323,438`) |

---

## 2. Complete 16-Strike Zero-Extra-Qubit (`Q = 889`) Ledger

Every kernel was independently verified in `kickmix.Simulator` (0 value, 0 ancilla, 0 phase errors) before full integration ([test_wave2_new_kernels.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/test_wave2_new_kernels.py), [test_79_and_aligned.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/test_79_and_aligned.py), [test_f8_and_scalardiv.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/test_f8_and_scalardiv.py)):

| ID | Clean-Source Strike | Sites | Static $\Delta T$ | Mean $\Delta T$ | Peak `Q` | Verification |
|---|---|---|---:|---:|---:|---|
| **S1** | Optimal `ALIGNED = (9..16)` cutoff (drops over-charting at `a=7,8` where $54(a-2) < 336$) | `a=7, 8` | `-78` | `-78.0` | `889` | Exact closed-form proof + `test_79_and_aligned.py` |
| **S2** | `pair70_multi_scalar` (14-place $\mathrm{GF}(4)$ lift) on `finish_map` border (`A*H, A*q`) | `2 × 17` pairs | `-420` | `-420.0` | `889` | Verified `kickmix` (`0` anc) |
| **S3** | `outer2x2_gf12_154` (`38.5 T/mul`) in `centre_fused` | `16` frames | `-224` | `-224.0` | `889` | Verified `kickmix` (`0` anc) |
| **S4** | Coupled $\mathrm{GF}(4)$ Norm-Phase Lift (`init_norm_with_phase_lift` + `quotient_phase_lifted_70`) | `40` sites (`15` paq, `8` rwsn, `9` rm, `8` rd) | `-560` | `-560.0` | `889` | Verified `256×3` dirty + 0-edge |
| **S5** | Retained-Child Norm Repayment (`last_return_retained_norm`) on all `next=[]` sites | `32` sites (`15` paq, `8` rwsn, `9` rm) | `-256` | `-265.5` | `889` | Verified `kickmix` |
| **S6** | `final_cell_karatsuba_fwd_297` (Karatsuba Hermite `top_trace` + `jet_prefix`, `336 -> 297` T) | `8` cells | `-312` | `-312.0` | `889` | Verified `places {0,3,7} × 64×3` |
| **S7** | `final_cells_rev_sq2` (Char-2 $s(sv+au)+a(su)=s^2v$, single `_inverse_norm`, `750 -> 741` T) | `8` cells | `-72` | `-72.0` | `889` | Verified `256×3` dirty |
| **S8** | **`phase_quotients12_lifted_79`** (5-place $\mathrm{GF}(4)$ + retained `child3` + direct `lowspace_field.inverse_three` inside `quotient_phase84_mask_guard`, `84 -> 79` T) | `16` `inverse_closed` (`a=1..16`) | **`-80`** | **`-80.0`** | `889` | **Exhaustive `4,096/4,096 × 3` + `at_inverse(fused=True)` PASS** |
| **S9** | `fused_conj_and_chart_154` (`a=16` fwd `aligned.update + _adjoint_consume`, `198 -> 154` T) | `a=16` | `-44` | `-44.0` | `889` | Verified `256×3` dirty |
| **S10** | `endnode_f10_karatsuba_126` (Karatsuba on dirty `Ui` in `endnode` F10, `168 -> 126` T) | `1` site | `-42` | `-42.0` | `889` | Verified `256×3` dirty |
| **S11** | Wide `a=0` zone (`carry` deferred -> `live=840`): `gf24_inverse_deferred_171` (`-21`) + `gf24_inverse_closed_a0_233` (`-43` mean via `inv12_59`) | `a=0` fwd+rev | `-2` (+62 cond) | `-64.0` | `888` | Verified `256×3` + 0-edge |
| **S12** | **`scalar_div` super-opt**: `compact_inverse_twelve_59` on `#1, #2, #3` + **`multi_qphase.emit(inverse_mask=saved)`** on `#4, #5` (`62.00` vs `77.64` mean T = `-31.3` vs DQI #5!) | `5` calls | `+95` (cond branches) | **`-83.0`** | `887` | **Verified `256×3` dirty (`289.00` exact mean T)** |
| **S13** | `endnode` super-opt: `compact_inverse_twelve_61` (`4×-4=-16` T) + `norm_division` `inv6_init19` (`3×-1=-3` T) + **exact R0/R1 clean-source CCX cleanup** (`keep hw` `-2` T + classical-ctrl `CZ` `-2` T) | `4 + 3 + 2` sites | **`-23`** | **`-23.0`** | `884` | Verified `4,096×3` + `0/716,800` phase err |
| **S14** | `--free-norm-pay` (`norm_zero_payment` `fused=True`) | `16` `inverse_closed` | `-32` | `-28.0` | `889` | Verified `at_inverse(fused=True)` |
| **S15** | Exact `4,096`-label (1-DoF) classical mode selector (`select_exact_4096`) | Chien scan | `0` | `-24.5` | `889` | Verified `716,800` shots |
| **S16** | Full post-pass chain: `retain(max_hops=0/8)` (`-46` T) + `andmerge` (`-4` T) + `rankmerge` (`0` T) | full circuit | `-50` | `-50.0` | `889` | Build report verified |
| **Total** | **Measured vs `qv2_m4` baseline (`333,684` static / `333,238.00` mean)** | — | **`-2,022`** | **`-2,290.99`** | **`889`** | **Exact parity (`-2,290.97` paired same-seed)** |

> **Subtle Compatibility Bug Prevented in S8**: `norm_zero_payment.at_inverse(fused=True)` monkey-patches `nested_norm_inverse.inverse_three` and asserts `calls == 1` across `A.inverse_closed`. Calling `Prior.inverse_six_deferred` inside `phase_quotients12_lifted_79` would invoke `nested_norm_inverse.inverse_three` a second time and crash/misapply zero-norm phase. `phase_quotients12_lifted_79` bypasses the hook by calling `lowspace_field.inverse_three` directly, verified in `Test B` of `test_79_and_aligned.py` across all 4 `(d1, d2)` zero-mask combinations.

---

## 3. Failure-Rate Physics & Bugfix Audit (Lever 2 Solved Mathematically)

Pooling all independent full-draw runs on circuits sharing the `qv2_m4` key+converter data path (`qv2_m4` baseline, `qv2_inv19`, Wave 1 `v1`/`v2`, Astra #10, and Wave 2 `qv2_neon_wave2_q889` = **`3,788,800` shots**):
- **Empirical value error rate**: `12 / 3,788,800 = 3.17 × 10^{-6}` (`0.324` errors per `102,400`-shot draw) = **`53.1 / 2^{24}`**.
- **Empirical phase error rate**: **`0 / 3,788,800`** (zero phase bugs across all 16 strikes).
- **Paired same-seed proof**: On `qv2_m4`'s exact default-salt seed (`102,400` identical inputs), `qv2_neon_wave2_q889` produces `(3, 0)` errors vs `qv2_m4`'s `(3, 0)` — confirming **zero new failure modes** were introduced.
- **Exact root cause**: The upstream `qv2_m4` arithmetic leaves **`57` unguarded $\mathrm{GF}(2^{24})$ zero-divisor pivots** (`33` extractor slots + `24` converter places `q=0, c=0, sw=0`), giving theoretical rate:
  $$p_{\text{theory}} = \frac{57}{2^{24}} + P(w \le 17) = 3.40 \times 10^{-6} + 7.7 \times 10^{-7} \approx 4.17 \times 10^{-6} \quad (0.35\text{–}0.43\text{ errors/draw}).$$
  Cross-checked against `dqi_opus55_alg_sub300b/results/qv2_failure_census.json` and `dqi_astra_313b_to_sub295b/receipts/heads.json`: all 5 isolated `qv2_m4` failures and `Original 11,900` are single `n=0` or `x=0` $\mathrm{GF}(2^{24})$ pivots in extractor slots `{1, 7, 13, 18, 20, 23}`; `holdout 14,521` is `first_residue = (0, 0)` at converter depth 2.
- **Economics of guarding (Air-Tight Negative Proof)**: Under the official Clopper-Pearson penalty (`1` error in `102,400` raises $R$ from `1.191260` to `1.196731`, i.e., $+0.459\%$ = $+1,520$ T-equivalent), each unguarded $\mathrm{GF}(2^{24})$ site costs only:
  $$\frac{102400}{2^{24}} \times 1520 \approx \mathbf{9.28\text{ T-equivalent}}$$
  in expected score, whereas merely detecting a 24-bit zero costs `46` T (`zero_xor` + uncompute) and full conditional bypass costs `200+` T — guarding any $\mathrm{GF}(2^{24})$ pivot is a **5×–20× net expected-score loss**.

---

## 4. Exact Stage Profile, Return Asymmetries & Structural Map of the Remaining `7,509`-T Gap

### Wave 2 `Q = 889` Stage Breakdown (`Core = 287,426` static + `Scan = 44,286` = `331,712` raw / `331,662` post / `330,947` mean)

| Functional Group | Wave 2 Static T | Wave 2 Est. Mean T | M28 (`Q=900`) | Remaining Gap vs M28 |
|---|---:|---:|---:|---:|
| `extract_fwd` (`56,033` + `a0` `171`) | `56,204` | `56,204` | — | — |
| `extract_ret` (`61,148` + `a0` `295` static / `233` mean) | `61,443` | `~61,100` | — | — |
| `endnode_fwd` (`6,546`) + `endnode_ret` (`8,033`) | `14,579` | `~14,240` | — | — |
| **Subtotal S1 (`extract + endnode`)** | **`132,226`** | **`~131,544`** | **`122,342`** | **`+9,202` T** |
| **Subtotal S2 (`synth_fwd` `27,720` + `synth_ret` `36,168`)** | **`63,888`** | **`63,886`** | **`67,361`** | **`-3,475` T (BEATS M28!)** |
| **Subtotal S3 (`finish_map` converter fwd + rev)** | **`91,267`** | **`~90,780`** | **`82,789`** | **`+7,991` T** |
| **Subtotal S4 (`chien` exact 4096 mode)** | **`44,286`** | **`44,218`** | **`44,162`** | **`+56` T** |
| Post-pass (`retain -46` + `andmerge -4`) | `-50` | `-50` | — | — |
| **Total (`Q = 889`, `0`-err threshold `< 304.51B` is `323,438`)** | **`331,662`** | **`330,947`** | `315,398` (`Q=900`) | **`7,509` T to `< 304.51B` at `Q = 889`** |

### Proven Closed Paths & Algebraic Barriers (Do Not Repeat)
1. **Fusing `top_trace(a, v)` into `153`-T `terminal_jet_tensor`**: Disproved by exact $\mathrm{GF}(2)$ echelon rank (`Test 0` in `test_wave2_new_kernels.py`): `rank(153 jet terms + 24 s*u bits) = 177/177`, `0/24` bits of `a*v` and `0/12` bits of `Tr(a*v)` lie in span due to nonlinear `q_0, q_1` carry mod $m_6(x)$. Replaced by Karatsuba `297`-T (`-312` T), which also beats the `216`-T elliptic jet + `84`-T `top_trace` (`300` T) by `-3` T/cell!
2. **`pair70_multi_scalar` on `endnode.Pass` (`132 × 84` T) & `fwalk.xform` (`800 × 42` T)**: Proved algebraically that `pair70` costs $70M + 28$ T (requires $M \ge 3$ sharing the *same* fixed pair `(d1, d2)`), and by 3-line pure-bilinear rank lower bound over $\mathrm{GF}(2)$, multiplying $k$ independent $\mathrm{GF}(4)$ elements by a single shared $\mathrm{GF}(4)$ element $x$ requires $\ge 3k$ pure-bilinear ANDs (no savings without reusable `a*b` cancel terms).
3. **`with_normalized_head_len1`**: Dead code under `held_phase_splice(variant="timed-mask")` (`depth = 8` makes `direct = True` at all 8 levels).
4. **Retaining `child3` inside `last_return_retained_norm` or `npclose`**: Exceeds `Q = 889` by 3 qubits (`865 + 12 + 6 + 3 + 6 = 892 > 889`).
5. **Reaching `< 304.51B` (`7,509` T remaining at `Q = 889`)**: All remaining local `Q = 889` algebraic micro-kernels are now near exhaustion (`~330.9K`). Closing the final `7.5K` T gap requires an **architectural redesign** of either:
   - **Converter (`90.8K -> <= 82K`)**: Replacing the 8-level irreducible `fwalk` (`33.6K` `xform` + `25.9K` `fwalk` + `9.0K` `final_cells` + `14.5K` divisions) with a half-size double-step Euclidean / split-place converter (matching `3fb3bafb43fe`'s `82.7K` without exceeding `Q <= 889` or introducing `1/4096` split-point failure rates), OR
   - **Extractor (`117.3K -> <= 110K`)**: Replacing `joint_half` (`70.6K`, `166` T/half) with a lower-rank Wronskian/Hankel block recursion (or multi-step blocked extraction eliminating per-node chart enter/exit overhead).

---

## 5. Artifact Inventory (`wave2/`)

- [qv2_neon_wave2_q889.kmb](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/qv2_neon_wave2_q889.kmb) — Verified clean-from-source `Q = 889` champion (`561.7 MB`, SHA-256 `8f4c802824a7fbb83a2e37cb880c28451377cc7014df7dd49e0125e1233d1991`).
- [build_qv2_neon_wave2_q889.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/build_qv2_neon_wave2_q889.py) — Complete self-contained Apache-2.0 generator (`--dry-run` and `--build`).
- [wave2_kernels.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/wave2_kernels.py) — Clean-from-source algebraic & MBU kernel library (`phase_quotients12_lifted_79`, `final_cells_rev_sq2`, `gf24_inverse_deferred_171`, `gf24_inverse_closed_a0_233`, `endnode_f8_retained_child_20`, plus re-exported verified kernels).
- [qv2_neon_wave2_q889.build_report.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/qv2_neon_wave2_q889.build_report.json) — Exact build, 256-shot sanity, and `retain`/`andmerge`/`rankmerge` post-pass census.
- [official_verify_wave2_default.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/official_verify_wave2_default.json) — Unmodified official Google verifier PASS receipt (default salt, **`311.579309B`**, `0/0` errors).
- [official_verify_wave2_draw1.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/official_verify_wave2_draw1.json) — Unmodified official Google verifier PASS receipt (`dqi_draw_1`, **`311.579304B`**, `0/0` errors).
- [official_verify_wave2_draw2.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/official_verify_wave2_draw2.json) — Unmodified official Google verifier PASS receipt (`dqi_draw_2`, **`311.579463B`**, `0/0` errors).
- [LICENSE](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/LICENSE), [NOTICE](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/NOTICE), and [source.zip](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/source.zip) — Clean Apache-2.0 source and certification bundle.
- [qv2_neon_wave2_q889_6draws.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/qv2_neon_wave2_q889_6draws.json) — 6-draw (`614,400` shots) + paired same-seed (`102,400` shots) `kickmix-engine v0.6.0` verification receipt.
- Unit tests: [test_wave2_new_kernels.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/test_wave2_new_kernels.py), [test_79_and_aligned.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/test_79_and_aligned.py), [test_f8_and_scalardiv.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/test_f8_and_scalardiv.py), [run_wave2_verify.sh](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2/run_wave2_verify.sh).
