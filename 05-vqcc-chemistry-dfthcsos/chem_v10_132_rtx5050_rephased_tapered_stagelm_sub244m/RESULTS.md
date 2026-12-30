<!-- SPDX-License-Identifier: Apache-2.0 -->

# FeMoCo #132 · Rephased reverse pairs

**No qualifying seven-bit table.** Two three-follower checkpoints passed the endgame entry gate. Neither four-follower projection qualified. Both completed tables missed the chemistry gate. The supplied #129 score of 259,195,847.33 stands.

**CERTIFIED** · None. **VERIFIED** · Native Windows raw FCIDUMP chemistry, locked entries, ranks and masks. **PROJECTED** · Hypothetical loader prices only. No official score, 64-shot recovery, mutation result or best.zip.

## VERIFIED · Final raw chemistry

| Export | e₁ pre → final, mHa | e₂, mHa | E_gap, Ha | λ_eff | Strict gate |
|---|---:|---:|---:|---:|---|
| [J1_k3](exports/J1_k3.npz) | 56.002778 → 49.118839 | 33.532264 | 3.9149120501 | 47.5858104 | [FAIL](receipts/raw_J1_k3.json) |
| [B1_k3](exports/B1_k3.npz) | 53.286096 → 46.761325 | 33.757674 | 3.9149120500 | 47.6110266 | [FAIL](receipts/raw_B1_k3.json) |

Each replay independently parsed the official FCIDUMP, evaluated the angle words and called verify.passes_accuracy. The strict gate also requires e₁ and e₂ ≤ 20.0 mHa and E_gap ≥ 3.914912 Ha. The pre-snap table already includes discrete one-body polish. The final table alternates #126 exact-manifold snapping and further protected polish. The two-body rows and W stayed fixed across this step.

## VERIFIED · Wave checkpoints

Each cell gives e₁ / e₂ in mHa. All branches share k0–k2. J1 and P2 share k3. The k3 alternatives use exactly the same six frozen batches. [Raw vector receipts](receipts/raw_waves.json) cover every saved wave.

| Branch | k0 | k1 | k2 | k3 | k4 | k5–7 |
|---|---:|---:|---:|---:|---:|---|
| P1 | [0.0000 / 12.4758](waves/P1_k0.npz) | [0.4424 / 13.2073](waves/P1_k1.npz) | [10.8151 / 14.2978](waves/P1_k2.npz) | [30.1887 / 16.8745](waves/P1_k3.npz) | — | — |
| J1 | [0.0000 / 12.4758](waves/J1_k0.npz) | [0.4424 / 13.2073](waves/J1_k1.npz) | [10.8151 / 14.2978](waves/J1_k2.npz) | [15.3882 / 17.4756](waves/J1_k3.npz) | [35.0630 / 18.2945](waves/J1_k4.npz) | — |
| P2 | [0.0000 / 12.4758](waves/P2_k0.npz) | [0.4424 / 13.2073](waves/P2_k1.npz) | [10.8151 / 14.2978](waves/P2_k2.npz) | [15.3882 / 17.4756](waves/P2_k3.npz) | [32.4228 / 17.9344](waves/P2_k4.npz) | — |
| B1 | [0.0000 / 12.4758](waves/B1_k0.npz) | [0.4424 / 13.2073](waves/B1_k1.npz) | [10.8151 / 14.2978](waves/B1_k2.npz) | [17.9418 / 16.9097](waves/B1_k3.npz) | — | — |

P1 locked B13/14, B11/12 and B9/10 at r12 L12. It stopped at k3 on e₁. J1 jointly refitted the one-body prefix and offsets, then restored the gap by scaling the offset-parallel W component. J1 tried another r12 L12 at B7/8 and P2 tried r16 L12. Both stopped on e₁ above 19.0 mHa. J1 also exceeded the 18.2 e₂ stop. No r20 or r24 pair was reached. B1 is a second k3 backup with a joint W, offset and continuous one-body fit. Its k4 was not attempted.

The extra [r12](receipts/J1_k4_joint.json) and [r16](receipts/P2_k4_joint.json) fixed-row CPU fits also missed the endgame entry limits of 18.5 / 17.8. The best e₁ from the r12 control was 18.6075 with e₂ of 18.5891. The r16 fit took no improving step. These auxiliary measurements used the packed target.

## Prefix trajectory · Corrected physical errors in mHa

[Interactive trajectory](trajectory.html) · [Data for all 180 stages](results.json)

| Stage | Newly fixed prefix total | J1 e₁ | J1 e₂ | B1 e₁ | B1 e₂ |
|---:|---:|---:|---:|---:|---:|
| 1 | 12 | 15.7763 | 18.1867 | 15.5581 | 17.9642 |
| 20 | 31 | 16.2887 | 18.9004 | 17.4844 | 17.9555 |
| 40 | 86 | 16.4347 | 19.5398 | 20.4722 | 18.4118 |
| 60 | 236 | 16.3224 | 21.2812 | 20.5006 | 20.3772 |
| 80 | 648 | 19.2015 | 23.8228 | 21.4625 | 23.8043 |
| 100 | 1,778 | 19.6006 | 26.7142 | 21.3022 | 26.8788 |
| 120 | 4,880 | 20.1739 | 30.7799 | 18.1380 | 31.0130 |
| 140 | 13,396 | 19.9322 | 32.8152 | 21.4831 | 32.8282 |
| 160 | 36,770 | 21.0812 | 33.4533 | 18.4373 | 33.8062 |
| 170 | 60,919 | 21.0922 | 33.5406 | 21.4673 | 33.7023 |
| 180 | 64,125 | 21.0923 | 33.5398 | 18.7485 | 33.8049 |

Both runs recomputed the weight-eliminated Schur stiffness at every stage, selected only free prefix angles, and used #113 fine4 singleton packets on the last 3,206 angles. J1 ran projected #106 StageLM at every stage. B1 used #113 FP64 StageLM with up to 12 CG iterations at every stage. Each run also performed a separate #113 step at measurement stages. The starting fits differ, so this comparison does not isolate the effect of the solver.

- [J1_k3](receipts/J1_k3_trajectory.json) first measured e₂ above 20 at stage 60 with 236 words fixed. Its ordinary gap-corrected e₂ before extra one-body fitting was already 20.1907. 196 primary LM accepts, 11 extra accepts, 14,828 L-BFGS iterations during locking and 430.4 s through stage 180.
- [B1_k3](receipts/B1_k3_trajectory.json) first measured e₂ above 20 at stage 60 with 236 words fixed. Its ordinary gap-corrected e₂ before extra one-body fitting was already 20.3015. 180 primary LM accepts, 11 extra accepts, 14,828 L-BFGS iterations during locking and 564.4 s through stage 180.

The reported checkpoints use the physical matrix after gap correction. The training objective used the tilted target. W refitting, two-body grid descent and final one-body discretization followed stage 180. Both runs preserved all 45,030 original pair words. The strongest early evidence against an offset-only explanation is that e₂ crossed 20 at the same measured stage before the extra one-body refit in both runs. B10, B12 and B14 retained M16 rank 12 and passed masks 9, 11 and 13 on every legal bank.

## Why another coefficient fit cannot recover these words

Numerical lower bounds in mHa apply to the exact final rows and groups. The one-body fit permits independent eigenvalues and arbitrary offsets. The last column also permits every group covariance to be any symmetric matrix. [Derivations and numerical checks](DERIVATION.md).

| Table | e₁ floor at fixed W | e₁ floor allowing W to vary | Relaxed e₂ minimum interval |
|---|---:|---:|---:|
| J1_k3 | 38.5675 | [24.8714](receipts/J1_k3_floors.json) | [29.4251–29.4475](receipts/J1_k3_bound.json) |
| B1_k3 | 35.2968 | [24.7461](receipts/B1_k3_floors.json) | [29.5543–29.6524](receipts/B1_k3_bound.json) |

The #130 r12 k3 control ended at e₂ = 86.042 mHa. J1 reduced that to 33.532 mHa, still well over 20. Both the starting fits and the locking procedures changed. The improvement cannot be attributed to sign transport alone.

These are FP64 diagnostics for the completed tables. Other word assignments, including a different prefix with the same suffix, remain open. Track 2 required a successful Track 1 endgame. Track 3 required a raw pass. Neither condition was met.

## PROJECTED · Price sensitivity

At J1 k3’s partial λ_eff of 47.17849007, Q = 405 and T_nl = 5,751, the strict limits are 3,907 CCX/pass to beat #129 and 3,509 to beat 244M. Using the proposed 292 / 160 / 211 gate prices per dense / r12 / r20 loader, k3 would cost 3,984 CCX and 262,132,891. A hypothetical k6 would cost 3,690 CCX and 250,897,805. No loader was compiled or scored.

## Provenance and resources

Native RTX 5050 Laptop. Peak allocated 1033.85 MiB, reserved 1382.00 MiB, allocator limit 2,600 MiB. Largest measured working set 256,913,408 bytes. 0 memory backoffs. Production GPU workers reported zero allocated and reserved bytes at cleanup. All runs used single-thread BLAS. No WSL, external PID inspection or uploads.

Across 13,500 boundary and random test rows, the largest absolute projector difference was 1.17e-15. The two prefix runs transported 765 positive endpoint roundings.

Backward sign transport preserved the prefix projectors through half-turns, including +32 grid endpoints. Zero clipping. The one-body trellis reranked eight candidate bank labels with exact matched residuals and relaxed the free one-body prefix. The #126 handoff indexed the group and packed axes together, transposing the NumPy result. [Local copy](snap132.py) separates those lookups. Its packed tensor agreed with an independent construction on J1. The original source and official verifier remain untouched.

[Reproduction and failed pilot](REPRODUCE.md) · [Input hashes and gauge tests](receipts/invariants.json) · [Structured results](results.json) · [Full SHA-256 manifest](SHA256SUMS.txt)

| File | SHA-256 |
|---|---|
| FCIDUMP | e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd |
| J1_k3.npz | 5e353c92a6afbce0a55c9005e3b098b7339ab54e562b38cbdd1ba37d18af049c |
| B1_k3.npz | c0e0293e4b0df8f6e924b5156c63e16eca5294bd740c395ba3e57250a1f33f0d |
