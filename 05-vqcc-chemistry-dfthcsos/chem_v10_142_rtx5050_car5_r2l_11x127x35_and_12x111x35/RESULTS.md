# FeMoCo76o113e · V10-TITAN 142

**VERIFIED 263,445,867.04** on Windows for `e12_b12_m16_prefix`. The score is +4,326,046.95 against **CERTIFIED #134** (259,119,820.09587416 at 3,597 CCX/pass) and +19,715,867.04 against the supplied public target of 243,730,000. Lower is better.

No qualifying improvement over #134. No submission ZIP was created.
No WSL call, leaderboard upload or external certification was performed. The public target and #134 status are reference values supplied with the assignment.

The best table uses two rank-16 followers at B14 and B12. With λ eff, 405 qubits and the 6,100 fixed Toffolis held constant, matching #134 requires 3,748.00646 CCX per pass. The measured gap is 113.49381 CCX per pass. This arithmetic assumes unchanged chemistry.

All 57 exported tables and both inputs received independent raw-FCIDUMP checks. Of 52 fitted waves, 15 passed and 37 failed. The remaining five exports are exact preprocessing or edge-order checks. The [independent audit](receipts/audit142.json) reopens every wave, verifies its source digest, and checks prior frozen columns, car5, ranks and active masks with the #140 primitives.

The 11/127/35 chain reached B12. Both ranks failed at B11, and the disjoint path failed at B8. On 12/111/35 the chain reached B13 and the disjoint path reached B12. The next steps failed at B12 and B10 respectively. No tested passing table crossed 259.12M, 250M or the public target.

## VERIFIED families

| Shape and table | e1 mHa | e2 mHa | Gap Ha | Λ | λ eff | Fixed T | Observed CCX/pass | Score | Δ #134 | Δ public |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12/111/35 [`e12_b12_m16_prefix`](compiled/e12_b12_m16_prefix/compile_manifest.json) | 19.8304188 | 19.9944816 | 3.914912000 | 284.7813404 | 47.058062413 | 6100 | 3861.50027188 | 263,445,867.04 | +4,326,046.95 | +19,715,867.04 |
| 11/127/35 [`z11_polish`](compiled/z11_polish/compile_manifest.json) | 19.6967114 | 19.4838759 | 3.914912000 | 283.1978558 | 46.926142312 | 6245 | 3883.50089634 | 266,299,322.03 | +7,179,501.94 | +22,569,322.03 |

The unmodified Windows verifier used the empty salt and 64 shots per legal address. Each score uses the measured two-way ANGLES Toffoli mean, the official heuristic costs and 405 walk qubits. Conditional CCZ counts can vary with the simulator seed. Each family also passed four 16-shot native recovery calls, bidirectional symbolic checks, and 30 native terminal-address mutation tests. The packed-matrix search screen conferred no verification status.

### e12_b12_m16_prefix

[Native verification](receipts/e12_b12_m16_prefix.native.json) · [Raw replay](receipts/e12_b12_m16_prefix.raw.json) · [Official Windows result](receipts/e12_b12_m16_prefix.official.json) · [Compiler race](compiled/e12_b12_m16_prefix/races.json)

Expected 3861.5 CCX/pass. Four-salt measured mean 3861.50061590. Maximum loader width 128. Zero Z_POW and zero word, phase, scratch or selection errors. The single-salt run used 90,112 shots. Submission SHA-256 `2331176209742a5439123f4e570e6ac2488796aaa19d30da2801ffc6997857d0`.

| Loader | m | L | Engine | CCX | CCZ_IF | Expected cost | Q | Mutations rejected |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| [B0](compiled/e12_b12_m16_prefix/angle_k_0.kmb) | 30 | 15 | engine38_140 | 275 | 1 | 275.5 | 128 | 12 |
| [B1](compiled/e12_b12_m16_prefix/angle_k_1.kmb) | 30 | 15 | engine38_zerostall_140 | 266 | 0 | 266 | 128 | 11 |
| [B2](compiled/e12_b12_m16_prefix/angle_k_2.kmb) | 30 | 15 | engine38_zerostall_140 | 266 | 0 | 266 | 128 | 11 |
| [B3](compiled/e12_b12_m16_prefix/angle_k_3.kmb) | 30 | 15 | engine38_zerostall_140 | 266 | 0 | 266 | 128 | 11 |
| [B4](compiled/e12_b12_m16_prefix/angle_k_4.kmb) | 30 | 15 | engine38_zerostall_140 | 266 | 0 | 266 | 128 | 11 |
| [B5](compiled/e12_b12_m16_prefix/angle_k_5.kmb) | 30 | 15 | engine38_zerostall_140 | 266 | 0 | 266 | 128 | 11 |
| [B6](compiled/e12_b12_m16_prefix/angle_k_6.kmb) | 30 | 15 | engine38_zerostall_140 | 267 | 0 | 267 | 128 | 11 |
| [B7](compiled/e12_b12_m16_prefix/angle_k_7.kmb) | 30 | 15 | engine38_zerostall_140 | 266 | 0 | 266 | 128 | 11 |
| [B8](compiled/e12_b12_m16_prefix/angle_k_8.kmb) | 30 | 15 | engine38_140 | 266 | 0 | 266 | 128 | 11 |
| [B9](compiled/e12_b12_m16_prefix/angle_k_9.kmb) | 30 | 15 | engine38_zerostall_140 | 266 | 0 | 266 | 128 | 11 |
| [B10](compiled/e12_b12_m16_prefix/angle_k_10.kmb) | 30 | 15 | engine38_zerostall_140 | 267 | 0 | 267 | 128 | 11 |
| [B11](compiled/e12_b12_m16_prefix/angle_k_11.kmb) | 30 | 15 | engine38_zerostall_140 | 267 | 0 | 267 | 128 | 11 |
| [B12](compiled/e12_b12_m16_prefix/angle_k_12.kmb) | 16 | 15 | engine47_140 | 195 | 0 | 195 | 128 | 11 |
| [B13](compiled/e12_b12_m16_prefix/angle_k_13.kmb) | 30 | 15 | engine38_zerostall_140 | 267 | 0 | 267 | 128 | 11 |
| [B14](compiled/e12_b12_m16_prefix/angle_k_14.kmb) | 16 | 15 | engine47_140 | 195 | 0 | 195 | 128 | 11 |

### z11_polish

[Native verification](receipts/z11_polish.native.json) · [Raw replay](receipts/z11_polish.raw.json) · [Official Windows result](receipts/z11_polish.official.json) · [Compiler race](compiled/z11_polish/races.json)

Expected 3883.5 CCX/pass. Four-salt measured mean 3883.49841947. Maximum loader width 128. Zero Z_POW and zero word, phase, scratch or selection errors. The single-salt run used 94,272 shots. Submission SHA-256 `05ae985314ab2343d6cc12f257788db8b856f4664dd4b3079fe69026246f7f5b`.

| Loader | m | L | Engine | CCX | CCZ_IF | Expected cost | Q | Mutations rejected |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| [B0](compiled/z11_polish/angle_k_0.kmb) | 30 | 15 | engine38_140 | 283 | 1 | 283.5 | 128 | 12 |
| [B1](compiled/z11_polish/angle_k_1.kmb) | 30 | 15 | cache89 | 274 | 0 | 274 | 128 | 11 |
| [B2](compiled/z11_polish/angle_k_2.kmb) | 30 | 15 | cache89 | 274 | 0 | 274 | 128 | 11 |
| [B3](compiled/z11_polish/angle_k_3.kmb) | 30 | 15 | engine38_zerostall_140 | 275 | 0 | 275 | 128 | 11 |
| [B4](compiled/z11_polish/angle_k_4.kmb) | 30 | 15 | engine38_140 | 274 | 0 | 274 | 128 | 11 |
| [B5](compiled/z11_polish/angle_k_5.kmb) | 30 | 15 | engine38_140 | 274 | 0 | 274 | 128 | 11 |
| [B6](compiled/z11_polish/angle_k_6.kmb) | 30 | 15 | engine38_140 | 274 | 0 | 274 | 128 | 11 |
| [B7](compiled/z11_polish/angle_k_7.kmb) | 30 | 15 | engine38_140 | 274 | 0 | 274 | 128 | 11 |
| [B8](compiled/z11_polish/angle_k_8.kmb) | 30 | 15 | engine38_zerostall_140 | 274 | 0 | 274 | 128 | 11 |
| [B9](compiled/z11_polish/angle_k_9.kmb) | 30 | 15 | cache89 | 274 | 0 | 274 | 128 | 11 |
| [B10](compiled/z11_polish/angle_k_10.kmb) | 30 | 15 | engine38_140 | 274 | 0 | 274 | 128 | 11 |
| [B11](compiled/z11_polish/angle_k_11.kmb) | 30 | 15 | engine38_140 | 274 | 0 | 274 | 128 | 11 |
| [B12](compiled/z11_polish/angle_k_12.kmb) | 16 | 15 | engine47_140 | 203 | 0 | 203 | 128 | 11 |
| [B13](compiled/z11_polish/angle_k_13.kmb) | 16 | 15 | engine47_140 | 203 | 0 | 203 | 128 | 11 |
| [B14](compiled/z11_polish/angle_k_14.kmb) | 16 | 12 | engine47_140 | 179 | 0 | 179 | 128 | 11 |

## Wave ledger

The listed prices are **PROJECTED** from #140’s car5 table, including 230 CCX for the 1,473-row L15/m20 case. A rejected fit has no finite competition score. Each lock is shown as batch, rank and L. The single-step screens, all seed costs and fit iterations are retained in [results.json](results.json).

### 11/127/35

Raw base e1 = 17.828345 mHa and e2 = 17.201343 mHa. The maximum absolute ray error after commuting edge reorder, within-block Hungarian row assignment and car5 was 4.44e-16. The detector found five independent high controls on all 14 adjacent transitions.

| Trial | Locks B/m/L | e1 mHa | e2 mHa | Gate | Projected CCX | Projected score |
|---|---|---:|---:|---|---:|---:|
| [t11_b14_m16_L13](receipts/t11_b14_m16_L13.wave.json) | 14/16/13 | 19.642870 | 18.696560 | PASS raw | 4035.5 | 272,778,295 |
| [t11_b14_m16_L14](receipts/t11_b14_m16_L14.wave.json) | 14/16/14 | 19.602981 | 18.569682 | PASS raw | 4042.5 | 273,051,759 |
| [t11_b14_m16_L12](receipts/t11_b14_m16_L12.wave.json) | 14/16/12 | 19.974852 | 20.888060 | FAIL raw | 4027.5 | — |
| [t11_b14_m16_L12_prefix](receipts/t11_b14_m16_L12_prefix.wave.json) | 14/16/12 | 19.864966 | 17.824467 | PASS raw | 4027.5 | 272,656,076 |
| [t11_b14_m16_L15](receipts/t11_b14_m16_L15.wave.json) | 14/16/15 | 19.822637 | 17.692841 | PASS raw | 4051.5 | 273,292,615 |
| [t11_b14_m20_L15](receipts/t11_b14_m20_L15.wave.json) | 14/20/15 | 19.821237 | 17.353329 | PASS raw | 4078.5 | 274,309,986 |
| [r11_b13_m16](receipts/r11_b13_m16.wave.json) | 14/16/12, 13/16/15 | 19.935694 | 18.565596 | PASS raw | 3956.5 | 270,010,829 |
| [e11_b12_m16](receipts/e11_b12_m16.wave.json) | 14/16/12, 12/16/15 | 20.181274 | 19.224305 | FAIL raw | 3956.5 | — |
| [e11_b12_m16_joint](receipts/e11_b12_m16_joint.wave.json) | 14/16/12, 12/16/15 | 19.935950 | 19.159049 | PASS raw | 3956.5 | 270,004,402 |
| [r11_b12_m16](receipts/r11_b12_m16.wave.json) | 14/16/12, 13/16/15, 12/16/15 | 19.936752 | 19.366493 | PASS raw | 3885.5 | 267,432,961 |
| [r11_b11_m16](receipts/r11_b11_m16.wave.json) | 14/16/12, 13/16/15, 12/16/15, 11/16/15 | 21.387980 | 20.526208 | FAIL raw | 3814.5 | — |
| [r11_b11_m16_prefix](receipts/r11_b11_m16_prefix.wave.json) | 14/16/12, 13/16/15, 12/16/15, 11/16/15 | 21.625206 | 20.271347 | FAIL raw | 3814.5 | — |
| [r11_b11_m20](receipts/r11_b11_m20.wave.json) | 14/16/12, 13/16/15, 12/16/15, 11/20/15 | 21.487047 | 19.583434 | FAIL raw | 3841.5 | — |
| [r11_b11_m20_joint](receipts/r11_b11_m20_joint.wave.json) | 14/16/12, 13/16/15, 12/16/15, 11/20/15 | 21.301913 | 19.659051 | FAIL raw | 3841.5 | — |
| [e11_b10_m16](receipts/e11_b10_m16.wave.json) | 14/16/12, 12/16/15, 10/16/15 | 20.244709 | 18.907648 | FAIL raw | 3885.5 | — |
| [e11_b10_m16_joint](receipts/e11_b10_m16_joint.wave.json) | 14/16/12, 12/16/15, 10/16/15 | 20.024505 | 18.931250 | FAIL raw | 3885.5 | — |
| [e11_b10_m20](receipts/e11_b10_m20.wave.json) | 14/16/12, 12/16/15, 10/20/15 | 20.565756 | 18.669062 | FAIL raw | 3912.5 | — |
| [e11_b10_m20_joint](receipts/e11_b10_m20_joint.wave.json) | 14/16/12, 12/16/15, 10/20/15 | 19.962993 | 18.641985 | PASS raw | 3912.5 | 268,311,496 |
| [e11_b8_m16](receipts/e11_b8_m16.wave.json) | 14/16/12, 12/16/15, 10/20/15, 8/16/15 | 21.695309 | 19.788785 | FAIL raw | 3841.5 | — |
| [e11_b8_m16_joint](receipts/e11_b8_m16_joint.wave.json) | 14/16/12, 12/16/15, 10/20/15, 8/16/15 | 21.318918 | 19.904292 | FAIL raw | 3841.5 | — |
| [e11_b8_m20](receipts/e11_b8_m20.wave.json) | 14/16/12, 12/16/15, 10/20/15, 8/20/15 | 28.846016 | 19.503784 | FAIL raw | 3868.5 | — |
| [a11_b10_m16](receipts/a11_b10_m16.wave.json) | 14/16/12, 13/16/15, 12/16/15, 10/16/15 | 20.949577 | 19.847140 | FAIL raw | 3814.5 | — |
| [a11_b10_m16_joint](receipts/a11_b10_m16_joint.wave.json) | 14/16/12, 13/16/15, 12/16/15, 10/16/15 | 20.222429 | 20.000602 | FAIL raw | 3814.5 | — |
| [z11_rescue](receipts/z11_rescue.wave.json) | 14/16/12, 13/16/15, 12/16/15, 10/16/15 | 19.926422 | 20.131413 | FAIL raw | 3814.5 | — |
| [z11_polish](receipts/z11_polish.wave.json) | 14/16/12, 13/16/15, 12/16/15 | 19.696711 | 19.483876 | PASS raw | 3885.5 | 266,375,308 |

### 12/111/35

Raw base e1 = 18.420135 mHa and e2 = 19.310567 mHa. The maximum absolute ray error after commuting edge reorder, within-block Hungarian row assignment and car5 was 4.44e-16. The detector found five independent high controls on all 14 adjacent transitions.

| Trial | Locks B/m/L | e1 mHa | e2 mHa | Gate | Projected CCX | Projected score |
|---|---|---:|---:|---|---:|---:|
| [t12_b14_m16_L13](receipts/t12_b14_m16_L13.wave.json) | 14/16/13 | 19.489811 | 22.204522 | FAIL raw | 3926.5 | — |
| [t12_b14_m16_L14](receipts/t12_b14_m16_L14.wave.json) | 14/16/14 | 19.545134 | 21.809120 | FAIL raw | 3934.5 | — |
| [t12_b14_m16_L14_prefix](receipts/t12_b14_m16_L14_prefix.wave.json) | 14/16/14 | 19.834861 | 19.850120 | PASS raw | 3934.5 | 266,276,070 |
| [t12_b14_m16_L12](receipts/t12_b14_m16_L12.wave.json) | 14/16/12 | 22.541302 | 26.137473 | FAIL raw | 3918.5 | — |
| [t12_b14_m16_L15](receipts/t12_b14_m16_L15.wave.json) | 14/16/15 | 19.822753 | 20.124639 | FAIL raw | 3942.5 | — |
| [t12_b14_m16_L15_prefix](receipts/t12_b14_m16_L15_prefix.wave.json) | 14/16/15 | 19.675533 | 19.551816 | PASS raw | 3942.5 | 266,319,173 |
| [t12_b14_m20_L15](receipts/t12_b14_m20_L15.wave.json) | 14/20/15 | 19.821115 | 19.558960 | PASS raw | 3968.5 | 267,215,595 |
| [r12_b13_m16](receipts/r12_b13_m16.wave.json) | 14/16/15, 13/16/15 | 24.101524 | 26.585817 | FAIL raw | 3870.5 | — |
| [r12_b13_m20](receipts/r12_b13_m20.wave.json) | 14/16/15, 13/20/15 | 19.830291 | 19.985927 | PASS raw | 3896.5 | 264,802,461 |
| [e12_b12_m16](receipts/e12_b12_m16.wave.json) | 14/16/15, 12/16/15 | 19.834039 | 20.036216 | FAIL raw | 3870.5 | — |
| [e12_b12_m16_prefix](receipts/e12_b12_m16_prefix.wave.json) | 14/16/15, 12/16/15 | 19.830419 | 19.994482 | PASS raw | 3870.5 | 263,788,910 |
| [r12_b12_m16](receipts/r12_b12_m16.wave.json) | 14/16/15, 13/20/15, 12/16/15 | 19.901778 | 21.811830 | FAIL raw | 3824.5 | — |
| [r12_b12_m16_prefix](receipts/r12_b12_m16_prefix.wave.json) | 14/16/15, 13/20/15, 12/16/15 | 19.875666 | 21.629111 | FAIL raw | 3824.5 | — |
| [r12_b12_m20](receipts/r12_b12_m20.wave.json) | 14/16/15, 13/20/15, 12/20/15 | 19.841074 | 20.526565 | FAIL raw | 3850.5 | — |
| [r12_b12_m20_prefix](receipts/r12_b12_m20_prefix.wave.json) | 14/16/15, 13/20/15, 12/20/15 | 19.837246 | 20.479177 | FAIL raw | 3850.5 | — |
| [e12_b10_m16](receipts/e12_b10_m16.wave.json) | 14/16/15, 12/16/15, 10/16/15 | 19.869115 | 20.591019 | FAIL raw | 3798.5 | — |
| [e12_b10_m16_prefix](receipts/e12_b10_m16_prefix.wave.json) | 14/16/15, 12/16/15, 10/16/15 | 19.868693 | 20.556397 | FAIL raw | 3798.5 | — |
| [e12_b10_m20](receipts/e12_b10_m20.wave.json) | 14/16/15, 12/16/15, 10/20/15 | 19.836250 | 20.258084 | FAIL raw | 3824.5 | — |
| [e12_b10_m20_prefix](receipts/e12_b10_m20_prefix.wave.json) | 14/16/15, 12/16/15, 10/20/15 | 19.849852 | 20.247438 | FAIL raw | 3824.5 | — |
| [a12_b10_m16](receipts/a12_b10_m16.wave.json) | 14/16/15, 12/16/15, 10/16/15 | 19.895605 | 20.562117 | FAIL raw | 3798.5 | — |
| [a12_b10_m16_prefix](receipts/a12_b10_m16_prefix.wave.json) | 14/16/15, 12/16/15, 10/16/15 | 19.858766 | 20.588808 | FAIL raw | 3798.5 | — |
| [g12_b10_m20](receipts/g12_b10_m20.wave.json) | 14/16/15, 12/16/15, 10/20/15 | 19.841358 | 20.314555 | FAIL raw | 3824.5 | — |
| [g12_b10_m20_prefix](receipts/g12_b10_m20_prefix.wave.json) | 14/16/15, 12/16/15, 10/20/15 | 19.686643 | 20.352641 | FAIL raw | 3824.5 | — |
| [b12_e12_b10_m20_prefix](receipts/b12_e12_b10_m20_prefix.wave.json) | 14/16/15, 12/16/15, 10/20/15 | 19.848176 | 20.253913 | FAIL raw | 3824.5 | — |
| [b12_r12_b12_m20_prefix](receipts/b12_r12_b12_m20_prefix.wave.json) | 14/16/15, 13/20/15, 12/20/15 | 19.834121 | 20.214731 | FAIL raw | 3850.5 | — |
| [z12_rescue](receipts/z12_rescue.wave.json) | 14/16/15, 12/16/15, 10/20/15 | 19.606348 | 20.256466 | FAIL raw | 3824.5 | — |
| [z12_polish](receipts/z12_polish.wave.json) | 14/16/15, 12/16/15 | 19.594708 | 20.006599 | FAIL raw | 3870.5 | — |

## Scope and reproducibility

Paired projection moves both free endpoints. Chained projection moves only the preceding batch. Every accepted table preserves prior frozen words and carrier parity, and satisfies the mixed rank and active-mask bounds. Prefix trials relax only unlocked columns with the periodic v9_lock penalty before re-snapping. The search stops a path when both trellis ranks fail or its budget expires. It is not an exhaustive lower bound. Soft L13, L14 and L12 candidates received first-wave fits and later physical screening before selecting further fits.

The #140 compiler raced eligible 3|8 and 4|7 schedules with three GL(11,2) shears. The legacy #134 cache89 routine is specialized to 1,473-row dense 30-bit schedules. B0 has a quadratic capacity of 27. The two initial cache89 settings exceeded it. Compatible reruns passed at 289, 289 and 287 CCX, above the 283.5 CCX selected for B0. See the [rerun record](legacy_check/outcomes.json) and each race record for eligibility, failures and winning engines.

GPU worker time 44.15 min. NVML v2 sampled peak 1787.10 MiB and minimum free 6122.90 MiB. PyTorch peak allocated 1058.90 MiB and peak reserved 1620.00 MiB. GPU worker peak RSS 1020.006 MB. CPU peak RSS 244.392 MB. Device use before CPU work and at the final check was 0 MiB. Device measurements are samples. Peak RSS and PyTorch peaks are high-water counters.

The first 11/127/35 family check stopped at the inherited 240 MB assertion with 244.392 MB peak RSS, within the requested 250 MB limit. Both final family runs reapplied a 155 MB working-set setting after imports and repeated the full checks from hash-matched circuit caches.

All runs used a single GPU worker at a time and one numerical thread per process. CPU runs hid CUDA. [Reproduction notes](REPRODUCE.md) describe the two serial search runs, source dependencies and verification. [Checksums](SHA256SUMS.txt) include the artifacts, source and logs.
