<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10-TITAN 163 · 04dc0 shared-dictionary queue job

**CPU verification passed.** The script is staged only in the assigned directory. No GPU run, Colab deployment, upload, circuit compilation or score verification was performed. The compressed smoke table failed chemistry as expected for a small derivative and serialization fixture. Its replay drift was exactly zero.

## Queue handoff

Deploy only `job_04dc0_v10_a100_gl11_k1024_k512_sub190m.py` into the standard Colab v9 environment used by 04db. The normal invocation is

```sh
python3 -B -u job_04dc0_v10_a100_gl11_k1024_k512_sub190m.py
```

The parent runs three subprocesses and waits for the full first wave before launching the second. Use `--workers 1` or `--workers 2` for lower concurrency. A standalone `--worker K512_14_95_29` runs only that task. The queue parent owns the mirror.

| Wave | Tag | Addresses | Free rows after pin |
|---|---|---:|---:|
| 1 | K1024_14_95_29 | 1406 | 948 |
| 1 | K512_14_95_29 | 1406 | 436 |
| 1 | K512_18_95_22 | 1786 | 436 |
| 2 | K1024_15_95_27 | 1501 | 948 |
| 2 | K1024_12_111_33 | 1408 | 948 |
| 2 | K512_16_79_25 | 1340 | 436 |

The Colab root is `/content/titan_7bbe6381f300/colab_v9_sub200m`. The output is `runs/V10_job04dc0_gl11_k1024_k512_sub190m`. The parent copies complete files by temporary sibling and replace to `/content/drive/MyDrive/vqcc_chem_colab_v9_sub200m/checkpoints/7bbe6381f300/V10_job04dc0_gl11_k1024_k512_sub190m` every 300 seconds, after each task and at exit. It publishes the summary last. Drive mounting and remote rename behavior were not tested.

Each worker reads 04db, 04e, 04c, 04b and 100.npz sources. It ranks matching shapes by FP64 residual, merges projectors by weighted SVD, then refits PSD blocks. Missing shapes use spectral modes and orthogonal frames. The job uses fixture trees scored on the H1 eigensystem with a balanced fallback.

1. Optimize all angles and W by strict FP32 L-BFGS and matrix-free LM for 1,200 seconds, with TF32 disabled. Log approximately every 30 seconds. Retain the best audited FP64 state in `cont_h2only.npz`. Residuals above **16.5 mHa** produce a clean gate skip and result, with no candidate expected.
2. Compute the physical H1 matrix in FP64, refine offsets, quantize its eigenvectors and freeze 76 dictionary entries. Retry increasing offset softening for a 16 mHa pin target. If all trials miss, retain the best measured pin and record the miss. Refitting W and the free dictionary rows takes 240 seconds.
3. Apply the #160 dictionary-coordinate adaptation of v9 lock at beta 5e-7. Count 500 stages over the free angles only. The method uses per-dictionary stiffness and the v9 priority and guide. A physical-row lock would split shared entries. The 900-second pacing target includes a final fixed-grid polish that may overrun. Two waves using all three time budgets come to roughly 78 minutes before initialization, fitting and replay. Gate skips shorten this.
4. Canonicalize car5 once per dictionary entry and gather the entire table. Refit W and offsets with three coupled trials at gap 3.914906. Save `candidate.npz`, `dictionary.npz`, the raw report and an explicitly decoupled H1 diagnostic. The latter is excluded from tied results. Pinning fixes vectors. Subsequent W and offset changes can move the H1 eigensystem, so final e1 must be read from raw replay. No separate H1 selector is used. Actual CCX and score remain unmeasured.

## Local verification

```powershell
python -B -m py_compile job_04dc0_v10_a100_gl11_k1024_k512_sub190m.py
python -B -u job_04dc0_v10_a100_gl11_k1024_k512_sub190m.py --smoke --cpu
python -B -u integration_cpu.py
```

The Windows smoke uses the read-only #146 numerical bundle and #160 fixtures, with the original official raw checker. It blocks torch imports and forces one CPU thread. The hard working-set maximum was **184,999,936 bytes** and measured peak RSS was **185,008,128 bytes**. The torch import flag was false.

| Check | Measured result |
|---|---|
| GL(11,2) shear | Bijection across 2,048 inputs, all six shapes checked |
| Projection | 76 unique H1 IDs, no within-group H2 collisions, full K coverage in each task |
| Gather | Independent scalar reconstruction matched all legal addresses including H1. Global reuse is intentional |
| Relative adjoint errors | Free 7.13938e-7, pinned 7.37978e-7 |
| Objective before, after LM, after L-BFGS | 7.11942e-6 → 6.76661e-7 → 3.29449e-9 |
| Pin invariance | All 76 rows bitwise identical after both optimizers and each of 500 freezes |
| Real 11/127/37 control | Raw chemistry passed. H1 pin 14.542914 mHa after offset refinement |
| Three CPU coupled fits on control | Two iterations per eta, gap within 1e-8 of 3.914906, fixed angle bytes |
| K512 compressed smoke serialization | Raw e1 25,509.852261 mHa and e2 4,741.160871 mHa. Both replays identical, drift **0.0 mHa** |
| Local mirror | Summary parsed exactly, file digests matched, no syncing files left |
| Additional integration | Real spectral cold start and matching checkpoint reload for 16/79/25, mock subprocess wave barrier and six task summaries |

The compressed smoke uses a four-group derivative probe and a separate real coefficient fixture for serialization. Its H1 rows come from the control. It does not estimate full-budget chemistry. The A100 backend, actual Drive I/O and full two-wave runtime remain untested.

## Provenance

- #160 base SHA-256 `fe4e5eb8d3e3ebccd9d2572ddae9c6165037bbc16f984e3b43491343b66f578f`
- 04db queue reference SHA-256 `f6c5226d7c6aebaee173b3aea53e79c51b02c4a79f990d0ee786a80b572cb1c3`
- FCIDUMP SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`

Full measurements are in `smoke_results.json`, `integration_results.json` and `logs/peak.jsonl`. File digests are in `SHA256SUMS.txt`.

