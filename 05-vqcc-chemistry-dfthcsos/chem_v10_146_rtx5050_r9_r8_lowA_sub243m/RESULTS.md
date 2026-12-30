# FeMoCo76o113e · Experiment 146

**No passing submission.** The closest seven-bit table was 9/127/48. Its larger error exceeded 20 mHa by 0.251204777 mHa. No base qualified for the follower portfolio, full 15-loader verification, or a ZIP.

## VERIFIED numerical replay

The unmodified official vector and angle evaluators used the raw FCIDUMP and fixed shifts. The results below measure chemistry only. There is no official score, verified submission CCX/pass, or CERTIFIED result for this run.

| R/B/C | Continuous e_c (mHa) | Lock e₂ (mHa) | Selected e₁ (mHa) | Selected e₂ (mHa) | E_gap (Ha) | Lambda | λ_eff | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 9/127/48 | 12.588239741239 | 20.332262347 | 19.748145221598 | 20.251204776595 | 3.914912000000 | 284.713660671651 | 47.052431578901 | e₂ above 20 |
| 9/127/45 | 13.772212011127 | 20.977867936 | 19.520617880816 | 20.894077060776 | 3.915043360877 | 285.141579626265 | 47.088806864629 | e₂ above 20 |
| 9/111/47 | 18.297175740508 | — | — | — | — | — | — | e_c above 15 |
| 8/118/53 | 18.122449602697 | — | — | — | — | — | — | e_c above 15 |

The input replay measured 12.759001548475 mHa. The 48-copy LM polish ran for 200 seconds. Covariance trimming from the polished checkpoint and a 525-second LM polish produced the 45-copy seed. Both used the selected Givens chart, 320 sinusoidal locking stages, grid sweeps, a one-body solve and four coupled refits. The cold starts each used a 1,020-second DirectContinuation and LM budget.

### Coupled refits

- 9/127/48 selected fit2. The best coupled refit was fit2 with e₁ 19.748145221598 mHa, e₂ 20.251204776595 mHa and λ_eff 47.052431578901.
- 9/127/45 selected one. The best coupled refit was fit2 with e₁ 18.993135783470 mHa, e₂ 20.894326640943 mHa and λ_eff 47.058959872085.

## Resource checks

The supplied #144 target was 255,829,990.81. The later local #144 Windows receipt records 255,563,837.89. The supplied public target was 243,730,000. The PROJECTED ceilings in [results.json](results.json) assume passing chemistry and a maximum loader width of 128. They are conditional limits only.

Synthetic single-loader checks passed on 1,219, 1,075 and 1,020 addresses. The 1,020-address circuit used 10 selection bits. These checks used synthetic data and furnish no submission score.

Across 1021 GPU samples the highest usage was 1,402 MiB and the lowest free memory was 6,509 MiB. Peak worker RSS was 1,022,373,888 bytes. Raw replay peaked at 211,820,544 bytes. [Final GPU receipt](logs/final-nvidia-smi.txt) shows 0 MiB. No WSL or upload was used.

## SHA-256

| File | SHA-256 |
|---|---|
| [inputs/corrected.npz](inputs/corrected.npz) | c3244ad24ebf0a97c574eb59e4a854fe601c0d148c3c957f95097c7372c332fe |
| [inputs/9_127_48.npz](inputs/9_127_48.npz) | 2f8d85458884462abf05b0ff734f13c3f7d70f731ad37387e838c62043061ffb |
| [inputs/9_127_45.npz](inputs/9_127_45.npz) | 0f16c2514676636f90bd0fda528f07e5ee0ece4911dc03c62ea37d10f4be5ec1 |
| [inputs/9_111_47.npz](inputs/9_111_47.npz) | 96933919c797e03c0de3cdc54f5bc891bce348c3023384cb078185261dd2a624 |
| [inputs/8_118_53.npz](inputs/8_118_53.npz) | b28d94122b75bd17b6097110bbe5cd988baf9d41669f425e964b18ef52be0a5d |
| [exports/9_127_48_base.npz](exports/9_127_48_base.npz) | 6404385f12c122eec8c4d04eb94db1368ea731e67c152e290fa2c343921577f1 |
| [exports/9_127_45_base.npz](exports/9_127_45_base.npz) | 838689cb3d399517eaac694276027cda55684e6f8a161b6c9f386a92c38fe89d |
| [results.json](results.json) | fe116347eca7bfd7f8a733060c0a2029c7f3fe8eea18b96e858d3a94d835afff |
| [logs/final-nvidia-smi.txt](logs/final-nvidia-smi.txt) | c4d6e1f915bb58afc3973ca6f0fd830b3f57104b4cf1bd6ebe3d8a62675ee55b |

FCIDUMP SHA-256 is e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd. See [results.json](results.json) for all trial hashes, full-precision values and checkpoints. [SHA256SUMS.txt](SHA256SUMS.txt) covers retained source, measurements and outputs.
