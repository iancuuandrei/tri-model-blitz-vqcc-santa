<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo #133 · Softest-first seven-bit locking

**No seven-bit table passed both chemistry limits.** The #129 Windows reference of 259,195,847.33 remains unbeaten. No family qualified for loader compilation, mutation tests, an official 64-shot score or best.zip.

**CERTIFIED** · None. Native Windows only. **VERIFIED** · [Raw molecular replay](receipts/raw_waves.json), fixed entries, ranks and mask checks. **PROJECTED** · Hypothetical prices only.

## VERIFIED · Final raw FCIDUMP replay

| Table | e₁ pre → final (mHa) | e₂ (mHa) | Gap (Ha) | λ_eff | Strict gate |
|---|---:|---:|---:|---:|---|
| [B1_k3](exports/B1_k3.npz) | 113.532845 → 107.044701 | 184.644865 | 3.9149120500 | 50.495214 | [FAIL](receipts/raw_B1_k3.json) |
| [D24_k2](exports/D24_k2.npz) | 103.034497 → 92.210769 | 142.205147 | 3.9149120505 | 49.098280 | [FAIL](receipts/raw_D24_k2.json) |
| [D34_k3](exports/D34_k3.npz) | 133.137008 → 132.974923 | 131.763122 | 3.9149120599 | 48.908133 | [FAIL](receipts/raw_D34_k3.json) |

### Where the error grew

| Run | First measured e₂ > 20 at stage | Last packet size | e₂ before → after last packet | Last 5% of stages, cost share | Last packet, cost share |
|---|---:|---:|---:|---:|---:|
| B1_k3 | 180 | 320 | 103.609 → 186.423 | 95.13% | 63.39% |
| D24_k2 | 220 | 346 | 126.835 → 225.511 | 97.12% | 63.41% |
| D34_k3 | 180 | 283 | 131.107 → 227.284 | 96.61% | 60.39% |

The cost shares use the unjittered sum of stiffness × squared grid distance at each decision. They describe the ranking proxy. The e₂ values are separate physical measurements before final polishing. In particular, the last packet fixes hundreds of expensive angles at once with no free two-body angles left for compensation. [Interactive comparison](trajectory.html).

B1 missed the 0.5 mHa follow-up condition, so P1_k2 received a raw checkpoint replay only. The opposite ordering substantially reduced early error but produced a worse final B1 e₂ than #132.

Each replay parsed the pinned FCIDUMP, evaluated the seven-bit words with the unmodified official math and checked passes_accuracy. The strict gate also requires e₁ and e₂ ≤ 20.0 mHa, a valid gap and E_gap ≥ 3.914912 Ha. The pre-snap and final tables share W and every two-body word. The #126 offset snap uses the corrected #132 packing and alternates with protected one-body polish.

## VERIFIED · Same B1 checkpoint, different locking schedules

The #113 campaign calls turbo.py → fine4.lock. It ranks by ascending mean Schur stiffness times squared word displacement, multiplied by uniform jitter in [0.94, 1.06]. Each stage takes ceil(free / stages remaining). The prefix has singleton packets, including the last 5%. The standalone v9_lock.py uses descending top-k with geometric counts. #132 used its own descending score s(1.015 − 2|x − round(x)|)^0.68, geometric counts and ten final fine4 stages.

The table aligns measurements by nearby locked counts. A dash means no sample at a comparable count. e₁ still has continuous one-body prefix angles. Physical e₂ includes gap correction.

| #132 stage | Locked | e₁ | e₂ | #133 stage | Locked | e₁ | e₂ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12 | 15.558 | 17.964 | — | — | — | — |
| 60 | 236 | 20.501 | 20.377 | 1 | 321 | 15.569 | 17.307 |
| 80 | 648 | 21.463 | 23.804 | — | — | — | — |
| 100 | 1,778 | 21.302 | 26.879 | — | — | — | — |
| 120 | 4,880 | 18.138 | 31.013 | 15 | 4,815 | 14.602 | 17.409 |
| 140 | 13,396 | 21.483 | 32.828 | 40 | 12,840 | 14.728 | 17.389 |
| 160 | 36,770 | 18.437 | 33.806 | 120 | 38,520 | 14.640 | 17.452 |
| 170 | 60,919 | 21.467 | 33.702 | 190 | 60,925 | 27.956 | 35.602 |
| 180 | 64,125 | 18.749 | 33.805 | 200 | 64,125 | 246.525 | 186.423 |

The raw #132 endpoint was 46.761325 / 33.757674 mHa. This end-to-end comparison also changes the warm-up, whitening, boundary handling and solver budget. The [fixed-state control](receipts/order_control.json) isolates ranking at identical clipping and W. In one unrelaxed batch of 4,880 angles, e₂ was 320.242495 mHa for the descending order and 16.910037 for the ascending order. Rounding all 64,125 at once gave both orders the same 354.256128 mHa. This control measures immediate rounding cost only.

## VERIFIED · Continuous 24/63/24 wave

| Wave | Added pair or continuation | Free | e₁ (mHa) | e₂ (mHa) | Gap (Ha) | λ_eff |
|---|---|---:|---:|---:|---:|---:|
| [T24_k0](waves/T24_k0.npz) | #111 seed | 113,400 | 0.000000 | 13.285176 | 3.9149120000 | 46.97533 |
| [T24_k1](waves/T24_k1.npz) | B13/14 r12 | 98,280 | 1.596716 | 14.620512 | 3.9149120500 | 47.07044 |
| [T24_k2](waves/T24_k2.npz) | B11/12 r12 | 83,160 | 3.084598 | 15.915432 | 3.9149120500 | 47.07402 |
| [T24_k3](waves/T24_k3.npz) | B9/10 r12 | 68,040 | 10.585008 | 19.578016 | 3.9149120500 | 47.13891 |
| [T24_k4](waves/T24_k4.npz) | B7/8 r16 | 52,920 | 14.793570 | 22.619895 | 3.9149120500 | 47.18630 |
| [D24_k2](waves/D24_k2.npz) | k2 extended | 83,160 | 11.257555 | 15.784999 | 3.9149120500 | 47.05940 |
| [D34_k3](waves/D34_k3.npz) | k3 extended | 68,040 | 7.909851 | 19.542874 | 3.9149120500 | 47.12108 |

All followers use L12. k4 exceeded the 17.5 mHa e₂ condition for k5 and k6. The two extensions used up to 96 more projected LM steps, with fixed pair words. Only the k2 extension met its continuous targets. The 24/63/24 locks start from D24_k2 and D34_k3. A separate [k2 W and offset fit](receipts/T24_k2_joint.json) gave 16.50 / 15.90 mHa and was excluded.

## VERIFIED · Locking measurements

| Run | Stage | Locked | e₁ (mHa) | e₂ (mHa) | Seconds |
|---|---:|---:|---:|---:|---:|
| [B1_k3](receipts/B1_k3_trajectory.json) | 1 | 321 | 15.5692 | 17.3068 | 12.4 |
| [B1_k3](receipts/B1_k3_trajectory.json) | 100 | 32,100 | 15.4816 | 17.3161 | 701.3 |
| [B1_k3](receipts/B1_k3_trajectory.json) | 180 | 57,725 | 18.6805 | 22.8939 | 1211.8 |
| [B1_k3](receipts/B1_k3_trajectory.json) | 190 | 60,925 | 27.9565 | 35.6021 | 1297.1 |
| [B1_k3](receipts/B1_k3_trajectory.json) | 200 | 64,125 | 246.5247 | 186.4226 | 1367.8 |
| [D24_k2](receipts/D24_k2_trajectory.json) | 1 | 347 | 3.2523 | 15.7914 | 14.6 |
| [D24_k2](receipts/D24_k2_trajectory.json) | 120 | 41,640 | 3.2661 | 15.8079 | 724.1 |
| [D24_k2](receipts/D24_k2_trajectory.json) | 220 | 76,240 | 12.5998 | 23.0026 | 1302.6 |
| [D24_k2](receipts/D24_k2_trajectory.json) | 230 | 79,700 | 21.9502 | 37.5554 | 1362.7 |
| [D24_k2](receipts/D24_k2_trajectory.json) | 240 | 83,160 | 466.7104 | 225.5114 | 1441.6 |
| [D34_k3](receipts/D34_k3_trajectory.json) | 1 | 284 | 7.9426 | 19.5359 | 12.1 |
| [D34_k3](receipts/D34_k3_trajectory.json) | 120 | 34,080 | 7.9449 | 19.5549 | 711.6 |
| [D34_k3](receipts/D34_k3_trajectory.json) | 220 | 62,380 | 21.6958 | 27.0618 | 1303.9 |
| [D34_k3](receipts/D34_k3_trajectory.json) | 230 | 65,210 | 40.3997 | 42.1500 | 1364.2 |
| [D34_k3](receipts/D34_k3_trajectory.json) | 240 | 68,040 | 420.5722 | 227.2844 | 1442.7 |

The #113 source hashes match for fine4, StageLM, shared_residue and schur_fast. Canonical rephasing precedes every packet. All locked suffix words remain fixed. Seed 133, 200 stages for B1 and 240 for each 24/63/24 run. Each stage uses FP64 fine4 L-BFGS capped at 20 iterations (100 on the last stage), whitening every tenth stage and one StageLM step with 12 CG iterations. This is a reduced solve budget compared with the Colab preset of 4,000 iterations and two 32-CG steps. No CUDA graphs. Stage times exclude discrete descent, W refitting, one-body quantization, snapping and raw replay.

## VERIFIED · Numerical limits at fixed words

| Table | e₁ lower bound with arbitrary W | Relaxed e₂ interval (mHa) |
|---|---:|---:|
| B1_k3 | [63.5769](receipts/B1_k3_floors.json) | [99.3971 – 100.3660](receipts/B1_k3_bound.json) |
| D24_k2 | [44.1331](receipts/D24_k2_floors.json) | [131.4792 – 132.2161](receipts/D24_k2_bound.json) |
| D34_k3 | [68.6754](receipts/D34_k3_floors.json) | [122.8249 – 122.8836](receipts/D34_k3_bound.json) |

FP64 diagnostics only. The first relaxation allows arbitrary coefficients on all projector rows. The second keeps the groups but replaces their W Wᵀ blocks with unrestricted symmetric matrices and bounds the remaining least-squares improvement from the normal residual. Different words or different groups may do better.

## PROJECTED · Conditional loader arithmetic

At A = 1,588, Q = 390 and T_nl = 5,462, the formula is λ_eff × 390 × (5,462 + 2 × CCX). #131’s hash-matched 301-CCX receipt covers one diagnostic transition. The projections assume that price for every dense leader and #124 reference costs of 166 and 202 for r12 and r16 followers. They use the measured continuous λ_eff. No claim is made that these prices transfer to another transition.

| Wave | CCX/pass | Hypothetical score |
|---|---:|---:|
| T24_k1 | 4,380 | 261,079,936.79 |
| T24_k2 | 4,245 | 256,142,904.04 |
| T24_k3 | 4,110 | 251,532,296.16 |
| T24_k4 | 4,011 | 248,141,451.14 |
| D24_k2 | 4,245 | 256,063,354.62 |
| D34_k3 | 4,110 | 251,437,113.89 |

## Resource and integrity receipts

RTX 5050, peak per-process PyTorch allocated / reserved 1058.8 / 1458.0 MiB. Largest sum of logged overlapping high-water marks 1858.0 MiB. Peak host RSS 256,917,504 bytes. 5/5 GPU processes recorded zero bytes allocated and reserved at release. The allocator fraction was at most 0.34 and the overlapping wave and extension helpers used a 1,250 MiB cap. Four numerical thread settings were fixed at one. M.npy was mapped read-only from #106. [Final device sample](receipts/post_D34_k3.csv) recorded 7,910 MiB free, matching the first admission.

[Full results and digests](results.json) · [SHA-256 manifest](SHA256SUMS.txt) · [Provenance](receipts/source_pins.json) · [Run instructions](REPRODUCE.md)

FCIDUMP SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`

- B1_k3 SHA-256 `1bdd75b903e89417e3b132ce14853b102bbc7b05428c26724cd7f89d20b3d883`
- D24_k2 SHA-256 `7cc09a98b77b9aea6db445bffa2179745d31b85678fc6ee1b9f0668cdd7847f8`
- D34_k3 SHA-256 `661e0856c883973b1d682119d2397557d71e1abce6696b41cd3e1f241c0ffc66`
