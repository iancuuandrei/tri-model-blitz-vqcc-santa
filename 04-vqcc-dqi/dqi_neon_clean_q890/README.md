# Neon Clean `Q = 889` DQI Circuit Generator (VQCC Benchmark II)

**100% Clean-From-Source Apache-2.0 Generator — Certified `311.685B` (`78.411×` over Google Baseline, `0 / 307,200` errors across 3 official Google verifier salts).**

## Official Unmodified Google Verifier Receipts (`verify_submission_dqi.py`)

Verified directly against Google's unmodified `data/official/verifiers/dqi/verify_submission_dqi.py` (`m=4095, n=70, degree=12, r=2016, log2_delta=-128`, strict `S0..S69` + `E0..E4094` register contract, `0 Z_POW`):

| Build / Salt | Status | Verified Shots | Value / Phase Errors | `Q` | Mean `T` | Static `T` | Official Score | Speedup vs Google (`24.439T`) | Receipt |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **v2 (`""` default)** | **PASS** | `102,400` | **`0 / 0`** | **`889`** | `331,059.492` | `331,597` | **`311,685,282,402.80`** | **`78.4107×`** | `official_verify_v2_default.json` |
| **v2 (`neon-proof-A`)** | **PASS** | `102,400` | **`0 / 0`** | **`889`** | `331,059.302` | `331,597` | **`311,685,103,374.84`** | **`78.4108×`** | `official_verify_v2_saltA.json` |
| **v2 (`neon-proof-B`)** | **PASS** | `102,400` | **`0 / 0`** | **`889`** | `331,059.422` | `331,597` | **`311,685,216,122.37`** | **`78.4107×`** | `official_verify_v2_saltB.json` |
| **v2 (3-salt pooled)** | **3/3 PASS** | **`307,200`** | **`0 / 0`** | **`889`** | **`331,059.406`** | **`331,597`** | **`311,685,200,633.34`** | **`78.4107×`** | `results_dqi_neon_clean_q890.json` |
| v1 (`""` default) | PASS | `102,400` | `0 / 0` | `889` | `331,457.450` | `331,995` | `312,059,950,551.27` | `78.3166×` | `official_verify_v1_default.json` |

- **Champion Circuit (`v2`)**: `dqi_neon_clean_q890_v2.kmb` (`560,780,580` bytes, `69,853,079` ops, `reaction_depth = 38,981`)
- **SHA-256 (`v2`)**: `a05a65990eb7adb151d05ede3e199c7a6486533aed6b14692f19cd981a7d2eb4`
- **Parity check**: `kickmix-engine v0.6.0` (`engine_verify_v2_default.json`) matches `verify_submission_dqi.py` to all 15 floating-point digits (`311685282402.79846`).
- **Margin over prior clean-source SOTA**:
  - `-5.824B` (`-1.83%`) below `QV2 m4` default (`317.509B`)
  - `-2.051B` (`-2,178.6` mean T) below `QV2 m4` clean (`313.736B`)
  - `-0.660B` (`-700.6` mean T) below Arena DQI #10 (`312.345B`)

## All 13 Clean-Source Optimizations (Zero Ancilla Overflow, `Q = 889` Exact)

Built cleanly in Python on top of Syed Asad Ali's Apache-2.0 v12/v7 backbone and Matt Liston's Apache-2.0 QV2 m4 overlay (`clean_src_bundle.zip`):

1. **Optimal `ALIGNED = (9..16)` Cutoff (`-78 T`)**: Exact break-even with `rank_one_endpoint` (`84 T`) + `STAGE_B` excludes over-charted `a = 7, 8`.
2. **Clean-Room 14-Place `GF(4)` `pair70_multi_scalar` (`-420 T`, `0` ancillas)**: Fuses `A*H` and `A*q` on the `finish_map` border (`70*M + 28` vs `84*M`).
3. **Retained-Child Norm Repayment on All 32 `next=[]` Sites (`-265.5 mean T`)**: Extends `last_return_retained_norm` across `15` `phase_affine_quotient`, `8` `restore_with_shared_norm`, and `9` `CE.restore_multi` sites.
4. **Fused Zero-Phase Norm Payment (`-28 mean T`)**: Enables `norm_zero_payment(..., fused=True)`.
5. **Zero-HMR `M`-Basis `GF(2^12)` Reciprocals + Scalar Handoffs (`-148.6 mean T`)**:
   - `compact_inverse_twelve_61` (`18` helpers, `61 T`) on `endnode` `ci22` sites (exhaustive `4,096/4,096` verified),
   - `compact_inverse_twelve_59` (`24` helpers, `59 T`, integrating Apache-2.0 `pro_q2_897` `inverse6_init19`) on all `5` `finish_map` `scalar_div` calls + `3` unconditional `cz` handoffs + retained-child repayment on calls `#4, #5` (exhaustive `4,096/4,096` verified).
6. **Wide `a = 0` Zone via Deferred Carry Allocation (`-64 mean T`)**: Defers `carry(24)` allocation past `a = 0` (`live = 840`, `49` free qubits), enabling `gf24_inverse_deferred_171` (`171 T`) and `gf24_inverse_closed_a0_235` (`233 mean T` via `pair70` + `multi_qphase` + `59-T` `inv12`).
7. **Fused `a = 16` Forward Chart + Adjoint (`-44 T`)**: `fused_conj_and_chart_154` (`14 × 11 = 154 T` tensor lift of `gf4096_lift_data` × `OUTER11_GF4` vs `198 T`, `+24` helpers).
8. **Dirty-Target Karatsuba in `endnode` F10 (`-42 T`)**: `endnode_f10_karatsuba_126` (`126 T` vs `168 T`, same `+12` scratch qubits).
9. **154-T `GF(2^12)` `2×2` Outer-Product Accumulator in `centre_fused` (`-224 T`, `0` ancillas)**: `outer2x2_gf12_154` across all `16` `centre_fused` frames (`154 T` vs `168 T`).
10. **Exact 4,096-Label (1-DoF) Classical Gauge Selector (`-24.5 mean T`, `0 Q`)**: `kernels/adaptive_gauge_exact.py` implements a pruned Batcher Odd-Even Merge Sort (`136,993` comparators, `17.35M` classical ops) achieving the full 4,096-label 1-DoF optimum (`~6.18` zeros vs `3.95` for `capped64`).
11. **14-Place `GF(4)` Coupled Norm-Phase Lift Across 40 Sites (`-560 T`)**: `init_norm_with_phase_lift` + `quotient_phase_lifted_70` (`42 + 70 = 112 T` vs `126 T`, `+13` helpers) across `15` `phase_affine_quotient`, `8` `restore_with_shared_norm`, `9` `CE.restore_multi`, and `8` `restore_divide` sites.
12. **Fused Karatsuba Hermite `top_trace` + Jet Forward (`-312 T`)**: `final_cell_karatsuba_fwd_297` (`297 T` vs `336 T` across `8` final cells, `+24` helpers).
13. **Char-2 `sw^2 * v0` Single-Norm Reverse (`-72 T`)**: `final_cell_sqnorm_rev_741` (`741 T` vs `750 T` across `8` final cells, `+24` helpers).
14. **Post-Pass Chain (`-56 T`)**: `retain` (`max_hops=0`, `-52 T`) + `andmerge` (`-4 T`) + `rankmerge` (`0 T`).

## Exact Reproduction Commands (WSL2)

```bash
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
WS=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890
VER=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi/verify_submission_dqi.py
export PYTHONPATH=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix:/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers

# 1. Unit-verify all 10 clean-source algebraic kernels (exhaustive GF(2^12) + dirty GF(2^24))
"$PY" "$WS/kernels/neon_kernels.py"

# 2. Build full-scale [4095, 4025, 71] circuit from clean source + post-pass (uses local ext4 scratch)
"$PY" "$WS/build_neon_dqi.py" --build --work-dir "$HOME/neon_q890_repro" --out "$WS/dqi_neon_clean_q890_v2.kmb"

# 3. Certify on Google's unmodified official verifier across 3 independent salts (307,200 shots)
"$PY" "$VER" "$WS/dqi_neon_clean_q890_v2.kmb" --max-workers 3
"$PY" "$VER" "$WS/dqi_neon_clean_q890_v2.kmb" --salt neon-proof-A --max-workers 3
"$PY" "$VER" "$WS/dqi_neon_clean_q890_v2.kmb" --salt neon-proof-B --max-workers 3
```

## License & Attribution

Licensed under **Apache-2.0** (see `LICENSE` and `NOTICE`). Full credit is preserved for Syed Asad Ali (original v12/v7 backbone), Matt Liston (`acceleratorer-vqcc` / QV2 m4 / `pro_q2_897`), areebbb, Team ThemBones, Balram Srinivasan's team, Jeff Emerson, James Barlow, and Arena DQI sibling contributions.
