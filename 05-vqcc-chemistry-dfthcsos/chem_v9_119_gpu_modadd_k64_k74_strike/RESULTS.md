<!-- SPDX-License-Identifier: Apache-2.0 -->
# V9-TITAN 119 | FeMoCo76o113e

**KILL for the tested K ≤ 74 fits.** Best continuous e₂ 18.508791500790 mHa, λ_eff 46.976691156001. The 16.5 mHa gate was missed by 2.008791501 mHa. No modular word locking was triggered.

The best state was `15_K74_perbank_deep_refined_long_lm_settled_trust_extra`. The two relaxed errors were 7.757553474 and 8.149391165 mHa. These refer only to the fitted projector span. They allow cross-sector coefficients unavailable in the grouped model.

The final fixed-penalty LM continuation accepted 47 of 156 attempts. The final 48 changed e₂ by 0 mHa. The operational plateau test used a tolerance of 0.01 mHa improvement over 48 attempts above 17.5 mHa. At the damping cap, retries can repeat the same direction. This is a local stopping decision. Earlier longer L-BFGS runs were still improving. No global impossibility follows.

## 11/127/37 fallback

**Two strict passes on one seven-bit table. Sub-244M missed.** [balanced119](exports/balanced119.npz) is preferred at e₁ 19.945736284351 mHa, e₂ 19.958250137285 mHa and λ_eff 46.943361519906. The alternative weights are in [safe0_1](exports/safe0_1.npz). Both preserve three m16 L12 transitions (B10, B12, B14) and four m20 transitions (B4, B5, B7, B8).

The best fit changed 44 one-body words and one two-body word in B0–B2 versus #100. B3–B14 are byte-identical. The handoff passed 88,380 address checks and 845,502 parity checks across both weight sets. All seven attempts to attach one more m20 transition missed the chemistry gate. B13 came closest on e₂ at 25.21245 mHa. Disjoint seven-L12 and chained eight-, nine- and ten-L12 trials met their structural checks but missed the error caps.

At Q=405 and T_nl=6,439, a pass must cost at most 3,197 CCX for a score under 244M. This gives 243,981,784.146 versus 244,019,808.269 for one more CCX. Reusing the historical 3,603 figure as a scenario gives 259,419,578.015, 406 CCX over budget. The changed words require a fresh compiler run. No physical cost, official circuit check or salt run is claimed for these exports.

## Independent raw FCIDUMP replay of integer tables

| Candidate | e₁ (mHa) | e₂ (mHa) | Λ | E_gap (Ha) | λ_eff | L12 | m20 | Strict |
|---|---:|---:|---:|---:|---:|---|---|---|
| balanced119 | 19.945736284351 | 19.958250137285 | 283.404291942733 | 3.914912000000 | 46.943361519906 | 10,12,14 | 4,5,7,8 | PASS |
| safe0_1 | 19.937846334170 | 19.958856307942 | 283.422451298412 | 3.914912000000 | 46.944875922165 | 10,12,14 | 4,5,7,8 | PASS |
| fixed100_2 | 19.922050351663 | 19.982213525960 | 283.267567760893 | 3.914912000000 | 46.931957816697 | 10,12,14 | 4,5,7,8 | FAIL |
| fixed100_1 | 19.926199216299 | 19.981669063061 | 283.274672661482 | 3.914912000000 | 46.932550480763 | 10,12,14 | 4,5,7,8 | FAIL |
| fixed100_0 | 19.916239039453 | 19.981424008937 | 283.310630843989 | 3.914912000000 | 46.935549862229 | 10,12,14 | 4,5,7,8 | FAIL |
| margin_2 | 19.944698439645 | 19.961336384038 | 283.352816047665 | 3.914912000000 | 46.939068414168 | 10,12,14 | 4,5,7,8 | FAIL |
| margin_1 | 19.943068417753 | 19.960020629819 | 283.377996014230 | 3.914912000000 | 46.941168480306 | 10,12,14 | 4,5,7,8 | FAIL |
| margin_0 | 19.948777051957 | 19.956744701993 | 283.430709621063 | 3.914911999997 | 46.945564610071 | 10,12,14 | 4,5,7,8 | FAIL |
| import100 | 19.961023485921 | 19.996646138330 | 283.433156507020 | 3.914911999997 | 46.945768661773 | 10,12,14 | 4,5,7,8 | FAIL |
| unchanged119 | 19.926007424229 | 19.965099302908 | 283.465687232160 | 3.914911999997 | 46.948481392876 | 10,12,14 | 4,5,7,8 | FAIL |
| grid98 | 15.892538652201 | 17.420036102454 | 283.485587393651 | 3.914912000000 | 46.950140786384 | – | – | FAIL |
| safe0_edit | 19.945944580487 | 19.950443646233 | 283.631467492778 | 3.914876533567 | 46.962092098458 | 10,12,14 | 4,5,7,8 | FAIL |
| trade100_1 | 19.950304913868 | 19.950511570148 | 283.631502959211 | 3.914912000000 | 46.962306300463 | 10,12,14 | 4,5,7,8 | FAIL |
| safe0_0 | 19.894823551620 | 19.951579017063 | 283.640723091409 | 3.914912000000 | 46.963074910730 | 10,12,14 | 4,5,7,8 | FAIL |
| trade100_0 | 19.944979182399 | 19.948687123707 | 283.770493149678 | 3.914912000000 | 46.973891490780 | 10,12,14 | 4,5,7,8 | FAIL |
| four16_refit | 170.512288315593 | 38.385394582723 | 285.676581052637 | 3.914912000000 | 47.132481523852 | 8,10,12,14 | 3,4,5,6 | FAIL |
| bridge13 | 88.460520500591 | 25.212448843510 | 283.455714142972 | 3.948174844561 | 47.145279250947 | 10,12,14 | 4,5,7,8,13 | FAIL |
| five16_refit | 229.702826347260 | 45.832135925880 | 286.008544413491 | 3.914912000000 | 47.160046960178 | 6,8,10,12,14 | 2,3,4 | FAIL |
| full10_refit | 217.884204180028 | 43.087737864664 | 286.029314372123 | 3.914911999997 | 47.161771111831 | 10,12,14 | 2,3,4,5,6,7,8 | FAIL |
| seven16_refit | 278.957353799303 | 59.106935034741 | 287.566397285298 | 3.914912000000 | 47.289192666933 | 2,4,6,8,10,12,14 | – | FAIL |
| bridge8 | 177.958667626350 | 39.324183205238 | 283.497947979029 | 3.990408680616 | 47.398544109145 | 8,10,12,14 | 4,5,7 | FAIL |
| four16_0 | 158.661156233071 | 44.605226360869 | 289.387981785337 | 3.914912000000 | 47.439755786964 | 8,10,12,14 | 3,4,5,6 | FAIL |
| prefix20_119 | 137.064302930424 | 34.365200374781 | 284.054604718835 | 4.039168065392 | 47.732312931129 | 10,12,14 | 2,4,5,7,8 | FAIL |
| seven16_1 | 241.637246242287 | 80.285150327743 | 313.281888415497 | 3.914912000000 | 49.372213974192 | 2,4,6,8,10,12,14 | – | FAIL |
| prefix16_119 | 586.103043869903 | 119.800073344920 | 284.429058864787 | 4.413622211345 | 49.912370836202 | 2,10,12,14 | 4,5,7,8 | FAIL |
| full10_1 | 177.393067956654 | 68.646607877425 | 321.748994414607 | 3.914912000000 | 50.039099337176 | 10,12,14 | 2,3,4,5,6,7,8 | FAIL |
| chain8_refit | 695.407188768024 | 127.853082244901 | 322.816304998531 | 3.914912000000 | 50.122533021598 | 4,5,7,8,10,11,13,14 | – | FAIL |
| five16_1 | 191.791589565515 | 86.251554669303 | 332.283583367630 | 3.914912000000 | 50.856616480948 | 6,8,10,12,14 | 2,3,4 | FAIL |
| chain9_refit | 988.741137238350 | 171.549880526959 | 334.742223591556 | 3.914912000000 | 51.045530265861 | 2,3,5,6,8,9,11,12,14 | – | FAIL |
| chain10_refit | 1265.963400558796 | 202.191363552853 | 349.743259903946 | 3.914912000000 | 52.183346330669 | 1,2,4,5,7,8,10,11,13,14 | – | FAIL |

The strict gate requires e₁ and e₂ ≤19.96 mHa, λ_eff ≤46.945 and an in-domain gap. The numerical SHL input is the byte-identical copy in #102 of #98 joint0_1. The #100 control is the released submission. Trials include protected free-leader edits, joint offset and W refits, and disjoint or chained follower layouts. Rank alone does not determine the physical CCX cost.

- [balanced119](exports/balanced119.npz) · SHA-256 `dc9b8a40f963402c0b0b49aa677aab318c0a507a72106cd75ac6e90bf5fb92bb` · maximum 3197 CCX/pass to beat 244M at Q=405 and T_nl=6439.
- [safe0_1](exports/safe0_1.npz) · SHA-256 `4c77b11d95737aba2caba518b988fb1dbeb45b85a7d94b6ab6447536c2366e8e` · maximum 3197 CCX/pass to beat 244M at Q=405 and T_nl=6439.

## Continuous grid

Each row is the lowest e₂ checkpoint below λ_eff 47.0 within that cell. The independent CPU verifier reconstructed all two-body rows from B, α, π and the four exceptions. U₁ uses the 76 free one-body eigenvectors. The JSON files preserve unrounded values, every checkpoint digest and all cycle traces.

| Shape | K | Mode | Steps | e₁ (mHa) | e₂ (mHa) | Λ | E_gap (Ha) | λ_eff | All PSD | RC PSD |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 15/95/29 | 74 | [perbank](checkpoints/15_K74_perbank_deep_refined_long_lm_settled_trust_extra.npz) | 22249 | 4.167e-11 | 18.508791501 | 283.804086520 | 3.914911999997 | 46.976691156 | 7.757553474 | 8.149391165 |
| 15/95/29 | 74 | [affine](checkpoints/15_K74_affine_deep_v2_refined.npz) | 2095 | 4.316e-11 | 23.795412665 | 283.731791682 | 3.914912000000 | 46.970665911 | 9.797496771 | 10.101262889 |
| 15/95/29 | 74 | [msb3](checkpoints/15_K74_msb3_fresh_v3_refined.npz) | 590 | 4.125e-11 | 32.442190275 | 283.846682221 | 3.914911999997 | 46.980240834 | 13.470351781 | 13.682793795 |
| 15/95/29 | 74 | [msb4](checkpoints/15_K74_msb4_fresh_v3_refined.npz) | 710 | 4.371e-11 | 33.583332430 | 283.125178605 | 3.914912000000 | 46.920078671 | 13.680676012 | 13.887892418 |
| 15/95/29 | 74 | [selective40](checkpoints/15_K74_selective40_fresh_v2.npz) | 660 | 3.959e-11 | 41.810679279 | 283.798223046 | 3.914912000000 | 46.976202507 | 13.242314326 | 13.468388534 |
| 15/95/29 | 74 | [selective25](checkpoints/15_K74_selective25_fresh_v2.npz) | 660 | 4.469e-11 | 44.659261478 | 283.983613392 | 3.914912000000 | 46.991650064 | 13.600368545 | 13.820696393 |
| 15/95/29 | 64 | [msb4](checkpoints/15_K64_msb4_fresh_v3_refined.npz) | 710 | 4.643e-11 | 50.757947323 | 283.122137210 | 3.914912000000 | 46.919824903 | 21.903519308 | 22.015305220 |
| 15/95/29 | 64 | [msb3](checkpoints/15_K64_msb3_fresh_v3_refined.npz) | 710 | 4.253e-11 | 51.569213484 | 283.120935286 | 3.914911999997 | 46.919724616 | 21.422882686 | 21.539950644 |
| 15/95/29 | 64 | [perbank](checkpoints/15_K64_perbank_deep_v3.npz) | 445 | 3.966e-11 | 54.430521607 | 283.127967670 | 3.914912000000 | 46.920311384 | 19.062470406 | 19.204839109 |
| 15/95/29 | 64 | [selective25](checkpoints/15_K64_selective25_fresh_v3.npz) | 445 | 4.178e-11 | 55.393195854 | 283.126716629 | 3.914912000000 | 46.920207000 | 20.754386706 | 20.884359448 |
| 15/95/29 | 64 | [selective40](checkpoints/15_K64_selective40_fresh_v3.npz) | 445 | 4.157e-11 | 55.408511425 | 283.123277269 | 3.914912000000 | 46.919920027 | 20.618302884 | 20.749857330 |
| 15/95/29 | 64 | [affine](checkpoints/15_K64_affine_fresh_v3.npz) | 445 | 4.362e-11 | 57.982511452 | 283.141869100 | 3.914912000000 | 46.921471270 | 21.217495894 | 21.344169568 |
| 15/95/29 | 48 | [msb4](checkpoints/15_K48_msb4_fresh_v3_refined.npz) | 710 | 4.161e-11 | 91.641858056 | 283.140666588 | 3.914912000000 | 46.921370938 | 41.710274095 | 41.756276582 |
| 15/95/29 | 48 | [msb3](checkpoints/15_K48_msb3_fresh_v3_refined.npz) | 710 | 4.236e-11 | 91.658477865 | 283.138655653 | 3.914912000000 | 46.921203154 | 41.295536375 | 41.342430262 |
| 15/95/29 | 48 | [perbank](checkpoints/15_K48_perbank_fresh_v3.npz) | 445 | 3.868e-11 | 94.932778653 | 283.141239700 | 3.914912000000 | 46.921418755 | 39.530618648 | 39.588081285 |
| 15/95/29 | 48 | [selective25](checkpoints/15_K48_selective25_fresh_v3.npz) | 445 | 4.284e-11 | 97.095608090 | 283.122445697 | 3.914912000000 | 46.919850642 | 40.360164278 | 40.416092652 |
| 15/95/29 | 48 | [selective40](checkpoints/15_K48_selective40_fresh_v3.npz) | 445 | 4.109e-11 | 98.019597684 | 283.126832299 | 3.914912000000 | 46.920216651 | 40.735489808 | 40.790665677 |
| 15/95/29 | 48 | [affine](checkpoints/15_K48_affine_fresh_v3.npz) | 445 | 4.271e-11 | 105.659175445 | 283.127734594 | 3.914911999997 | 46.920291937 | 45.107364033 | 45.154266243 |
| 24/63/24 | 74 | [perbank](checkpoints/24_K74_perbank_deep_v2_refined.npz) | 2095 | 4.102e-11 | 28.265755830 | 283.860529151 | 3.914912000000 | 46.981394699 | 11.124761245 | 11.133096539 |
| 24/63/24 | 74 | [affine](checkpoints/24_K74_affine_deep_v2.npz) | 440 | 4.821e-11 | 40.325014036 | 283.759904047 | 3.914911999997 | 46.973008962 | 14.047587570 | 14.054101522 |
| 24/63/24 | 74 | [msb3](checkpoints/24_K74_msb3_fresh_v3_refined.npz) | 710 | 4.493e-11 | 40.411710633 | 283.129128775 | 3.914912000000 | 46.920408264 | 15.863574664 | 15.868791433 |
| 24/63/24 | 74 | [msb4](checkpoints/24_K74_msb4_fresh_v3_refined.npz) | 710 | 4.239e-11 | 40.716158146 | 283.125492300 | 3.914912000000 | 46.920104845 | 15.950053246 | 15.955104518 |
| 24/63/24 | 74 | [selective25](checkpoints/24_K74_selective25_fresh_v3.npz) | 445 | 4.021e-11 | 46.894111915 | 283.126208145 | 3.914912000000 | 46.920164573 | 16.059908339 | 16.065515339 |
| 24/63/24 | 74 | [selective40](checkpoints/24_K74_selective40_fresh_v2.npz) | 990 | 4.742e-11 | 79.468638455 | 283.954838361 | 3.914912000000 | 46.989252732 | 21.248913672 | 21.253055476 |
| 24/63/24 | 64 | [msb3](checkpoints/24_K64_msb3_fresh_v3_refined.npz) | 710 | 4.779e-11 | 62.150856240 | 283.144274830 | 3.914912000000 | 46.921671992 | 24.127299954 | 24.130369231 |
| 24/63/24 | 64 | [msb4](checkpoints/24_K64_msb4_fresh_v3_refined.npz) | 710 | 3.994e-11 | 64.325631103 | 283.152816724 | 3.914912000000 | 46.922384680 | 25.859052470 | 25.861688060 |
| 24/63/24 | 64 | [perbank](checkpoints/24_K64_perbank_fresh_v3.npz) | 445 | 4.439e-11 | 68.104953262 | 283.169222151 | 3.914912000000 | 46.923753427 | 23.945871535 | 23.949170209 |
| 24/63/24 | 64 | [selective40](checkpoints/24_K64_selective40_fresh_v3.npz) | 445 | 4.433e-11 | 70.152850322 | 283.206138158 | 3.914912000000 | 46.926833278 | 25.289178866 | 25.292281573 |
| 24/63/24 | 64 | [selective25](checkpoints/24_K64_selective25_fresh_v3.npz) | 445 | 4.284e-11 | 71.711771139 | 283.182104607 | 3.914912000000 | 46.924828215 | 25.306738316 | 25.309846960 |
| 24/63/24 | 64 | [affine](checkpoints/24_K64_affine_fresh_v3.npz) | 445 | 4.688e-11 | 76.693730452 | 283.145829783 | 3.914912000000 | 46.921801730 | 25.662382542 | 25.665603197 |
| 24/63/24 | 48 | [msb4](checkpoints/24_K48_msb4_fresh_v3_refined.npz) | 710 | 5.05e-11 | 104.344998205 | 283.273585311 | 3.914912000000 | 46.932459779 | 46.644591893 | 46.645817436 |
| 24/63/24 | 48 | [msb3](checkpoints/24_K48_msb3_fresh_v3_refined.npz) | 710 | 4.244e-11 | 106.298716250 | 283.280545050 | 3.914911999997 | 46.933040328 | 45.767124605 | 45.768424120 |
| 24/63/24 | 48 | [perbank](checkpoints/24_K48_perbank_fresh_v3.npz) | 445 | 4.369e-11 | 106.620277913 | 283.277641522 | 3.914912000000 | 46.932798130 | 43.383644028 | 43.385225288 |
| 24/63/24 | 48 | [selective40](checkpoints/24_K48_selective40_fresh_v3.npz) | 445 | 4.471e-11 | 112.822876205 | 283.254319395 | 3.914912000000 | 46.930852668 | 45.963402892 | 45.964866132 |
| 24/63/24 | 48 | [selective25](checkpoints/24_K48_selective25_fresh_v3.npz) | 445 | 4.114e-11 | 113.782912278 | 283.290780057 | 3.914912000000 | 46.933894071 | 45.828623377 | 45.830164118 |
| 24/63/24 | 48 | [affine](checkpoints/24_K48_affine_fresh_v3.npz) | 445 | 4.357e-11 | 131.038764317 | 283.316152746 | 3.914912000000 | 46.936010444 | 53.733654420 | 53.734816191 |

## Method and limits

A preliminary leader sweep caught an address-offset error when checking the sign carrier. The corrected sweep checks complete addresses before slicing away the 76 one-body rows. Rejected trials and solver stops are retained in results.json. The two-body fit uses an FP64 residual anchor, FP32 differentials, native CUDA Givens kernels and a preconditioned limited-memory inverse. Each W block enters through W Wᵀ. Conditional sweeps use Cholesky whitening followed by a truncated symmetric eigensolve. The inner λ penalty is smooth. Exact eigenvalues, copy rotations and a gap retraction to 3.914912 Ha control checkpoint selection. The strongest branch also used matrix-free shared-coordinate LM with the normal operator pulled back through the angular Jacobian. Steps count accepted updates on the saved lineage after import. A fixed budget was used for weaker cells. Their endpoints cannot establish asymptotic floors.

The affine model uses seven high-address bits with a donor gauge. Arbitrary high shifts use a zero donor reference. The selective variants rank mass times squared incoming amplitude among the first 40 edges. MSB shifts start on the 3- or 4-bit grid and undergo a one-tick neighbor screen with joint acceptance, with continuous base angles throughout. Only legal addresses were tested. The arbitrary π maps and high-address exceptions require a separate circuit design.

The CPU check recomputed the joint derivative of the unpenalized residual with relative difference 1.178e-09. Raw FCIDUMP SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. See [continuous replay](replay_continuous.json), [word replay](replay_words.json), [full ledger](results.json), [handoff](loader_handoff.json) and [independent rank check](handoff_check.json).

## Hardware and reproduction

Windows peak working set 734,019,584 bytes per process. CUDA allocator peaks 1,278,580,736 bytes allocated and 1,805,647,872 bytes reserved. Maximum sampled board use 2135 MiB including external usage. WDDM provides no exact per-process board high-water mark here. The first pilot had only point observations. Final board memory 0 MiB. Active external GPU processes at final readback numbered 0.

The first GPU run saw only PID 58852 at 246 MiB. A session interruption stopped one optimization after 26 completed cells. On resume the device was empty. The external hoj.exe process reappeared with Python PID 38360. The admission guard was updated only after checking its ancestry and the restored 246 MiB baseline. By the last GPU launch the external process was gone again. No external process was touched. No WSL, upload, graph capture or online service was used.

Run from this directory in Windows PowerShell for numerical verification. Replaying a full ledger refreshes local reports. For trajectory regeneration use a fresh sibling copy with only source files and the same relative sibling inputs. Use stage1.ps1, then stage3.ps1 only if the stored plateau rule fires. These commands use the existing native virtual environment and one BLAS thread. Timing and CUDA reductions can vary. Exact comparisons start with the archived checksums.

~~~powershell
. .\env.ps1
$env:CUDA_VISIBLE_DEVICES='-1'
& $py -B -u replay119.py continuous
& $py -B -u audit119.py
& $py -B -u collect119.py list
& $py -B -u replay119.py words
& $py -B -u collect119.py select
& $py -B -u report119.py
~~~
