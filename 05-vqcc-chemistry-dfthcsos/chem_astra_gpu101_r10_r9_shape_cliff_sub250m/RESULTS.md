# Astra 101 · FeMoCo76o113e

**R10_L3fit · 10/127/43 · 3,628 CCX per pass · 264,128,447.07620102 projected**

The best table misses the 260,380,000 comparison point by 3,748,447.0762. The comparison uses the rounded target supplied for this experiment.
Independent raw chemistry gave e₁ = 19.938695828149 mHa and e₂ = 19.993056780520 mHa. The gap was 3.914912000000 Ha, Λ = 283.229257286328 and λ_eff = 46.928761972111.
Projected score = (6641 + 2 × 3628) × 405 × 46.928761972111. The calculation uses the unrounded λ_eff.

CCX from B0 through B14 are 273, 257, 258, 257, 258, 258, 258, 258, 258, 258, 173, 258, 173, 258, 173.

[Table](best_submission.npz) · [Raw replay](independent_best.json) · [Symbolic proof](proof_best.json) · [Full data](RESULTS.json) · [Reproduction](REPRODUCE.md)

At this λ_eff and shape the 260.38M comparison point permits 3,529 CCX. Reaching it would take another 99 CCX of savings. The measured loader count equals the 3,628-CCX reference in the brief, while Tₙₗ increases from 6,439 to 6,641. At fixed λ_eff that change costs 3,839,242.02.

L3 couples B10, B12 and B14 at L = 12. The initial L3 fit missed e₂ by 0.158816 mHa. The second fixed-assignment cycle passed. Physical replay measured 3,660 CCX initially, 3,642 after seed 189 and 3,628 after seed 394. Coefficient-only normalization preserved all angle words and tree edges. The final e₂ margin is 0.006943 mHa. The more aggressive B2, N1 and H4 layouts failed chemistry after recovery. No estimated loader savings are counted for those trials.

VERIFIED denotes an independent raw-FCIDUMP chemistry pass and complete double symbolic replay for a promoted table. The numerical scores remain PROJECTED. The 260.38M, 257.5M, 254M and 250M targets were missed. No WSL verification, binary circuit emission, upload or salt certification was performed. Continuous, short-probe and partial-lock results are measurements only.

## 10/127/43

The official SpinFreeData_V1 model gives A = 1346, H16 = 85, Q = 405 and Tₙₗ = 6641.

| Signed step label | Gap-corrected e_c (mHa) | Receipt |
|---:|---:|---|
| 62,000 | 12.930814939490 | [20ea17dec5cb](runs/start10/cpu.json) |
| 77,000 | 12.350680590256 | [bd7de9df26eb](runs/depth10/k77/cpu.json) |
| 92,000 | 11.843847312543 | [a583a56bf4a6](runs/depth10/k92/cpu.json) |
| 107,000 | 11.584797977605 | [aca54342a1f6](runs/depth10/k107/cpu.json) |
| 122,000 | 11.433824145701 | [fb1966526ae3](runs/depth10/k122/cpu.json) |
| 137,000 | 11.361622507560 | [53522b75c723](runs/depth10/k137/cpu.json) |
| 152,000 | 11.309394150350 | [47ef988df207](runs/plus10/k152/cpu.json) |
| 167,000 | 11.248133106068 | [79ff10ac80c6](runs/plus10/k167/cpu.json) |

| CPU probe | Native | Fresh refined | Fresh minus native | Archived aligned |
|---|---:|---:|---:|---:|
| depth10/k137 | 22.329594156299 | 21.561018309901 | -0.768575846399 | 21.120246593279 |
| plus10/k167 | 22.169960886284 | 21.575778117183 | -0.594182769101 | 20.758908260887 |

All 64-wave probes used the same budget. **T167_archived** won at 20.758908260887 mHa unshifted e₂. Each grid passed the orbital rewrite on every legal row, all 14 adjacent transitions and 64 additional gauge cases. 

The archived aligned tree uses exactly the tree_edges array from the pinned #90 candidate. At 167k it reduced e₂ by 1.411053 mHa against native and 0.816870 mHa against fresh refinement.

| Wave | Locked words | CPU e₂ (mHa) | 400 − e₂² (mHa²) |
|---:|---:|---:|---:|
| 240 | 302 | 11.828192055149 | 260.09387271 |
| 488 | 975 | 12.622021946908 | 240.68456197 |
| 736 | 3,147 | 14.148110669875 | 199.83096447 |
| 984 | 10,165 | 16.980474490699 | 111.66348607 |
| 1044 | 22,735 | 18.207564850359 | 68.48458222 |
| 1144 | 95,250 | 18.649307336761 | 52.20333586 |

[Joint fit](runs/end10/report.json) joint0_2 measured e₁ = 17.433706863459 mHa, e₂ = 18.580175701957 mHa and 54.77707088 mHa² of remaining squared-error budget. Chemistry passed.

## 9/127/48

The official SpinFreeData_V1 model gives A = 1219, H16 = 77, Q = 405 and Tₙₗ = 6658.

| Signed step label | Gap-corrected e_c (mHa) | Receipt |
|---:|---:|---|
| 137,000 | 12.961047867728 | [c83435f23a0f](runs/start9/cpu.json) |
| 152,000 | 12.883827592739 | [c7b50abec759](runs/depth9/k152/cpu.json) |
| 167,000 | 12.827849763112 | [911d30cb76ad](runs/depth9/k167/cpu.json) |
| 182,000 | 12.786873600906 | [eee29358a034](runs/depth9/k182/cpu.json) |
| 197,000 | 12.769793281369 | [2b2f122d5208](runs/depth9/k197/cpu.json) |
| 212,000 | 12.759001548475 | [d85ed3728250](runs/depth9/k212/cpu.json) |

| CPU probe | Native | Fresh refined | Fresh minus native | Archived aligned |
|---|---:|---:|---:|---:|
| depth9/k212 | 24.592932419186 | 24.479544344865 | -0.113388074320 | — |

All 64-wave probes used the same budget. **T212_refined** won at 24.479544344865 mHa unshifted e₂. Each grid passed the orbital rewrite on every legal row, all 14 adjacent transitions and 64 additional gauge cases. 

The 212k e_c exceeded 12.65 mHa and the better probe exceeded both 21.8 and 22.5 mHa. The full lock gate stayed closed. There was no R9 endgame, follower search or C = 45 reduction. The separate [R9 compiler regression](regression9/regression.json) used the winning short-probe words with a fixed one-body placeholder. It checked 36,570 directed cases per decoder and rejected 90 mutations. It provides no physical table or score.

## Rank reduction to 10/127/41

0 steps → 14.142751990832 mHa, 15,000 steps → 12.091851502527 mHa, 20,000 steps → 12.046112164889 mHa.
The 20k CPU reading exceeded the 11.9 mHa launch threshold. No full C = 41 lock was run.

## Replayed tables

| Arm | e₁ (mHa) | e₂ (mHa) | λ_eff | CCX/pass | Loader width | Checks/decoder | Mutations rejected | Projected score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [R10_L3fit](arms/R10_L3fit/raw.json) | 19.938695828149 | 19.993056780520 | 46.928761972111 | 3628 | 128 | 40,380 | 90/90 | 264,128,447.07620 |
| [R10_0](arms/R10_0/raw.json) | 17.433706863459 | 18.580175701957 | 46.968785652260 | 3928 | 128 | 40,380 | 90/90 | 275,767,126.66833 |

All promoted traces passed selector, word, scratch and phase assertions in both directions. Each loader rejected six mutations. All have zero Z_POW and zero HMR residual. The second decoder propagates both directions together. Loader width is separate from the full algorithm qubit multiplier.

## Unsuccessful discrete fits

These are selected endpoints from individual stages. A later recovery may pass on the same layout.

| Stage | e₁ (mHa) | e₂ (mHa) | λ_eff |
|---|---:|---:|---:|
| [R10_B2](arms/R10_B2/result.npz) | 25.982897397364 | 22.410001648826 | 46.959071647972 |
| [R10_H4](arms/R10_H4/result.npz) | 33.989466204104 | 23.909585645458 | 46.933345187431 |
| [R10_L3](arms/R10_L3/result.npz) | 19.731979151008 | 20.158815836708 | 46.945699162083 |
| [R10_N1](arms/R10_N1/result.npz) | 30.051424190113 | 23.649286635244 | 46.944530193965 |
| [R10_B2fit](extensions/R10_B2fit/step0.npz) | 19.897804285913 | 22.282940649623 | 46.935420183394 |
| [R10_B2relax](extensions/R10_B2relax/step2.npz) | 19.815483442196 | 21.389100837684 | 47.005838652636 |
| [R10_H4fit](extensions/R10_H4fit/step0.npz) | 20.086288284744 | 23.849810987414 | 46.928319420604 |
| [R10_H4relax](extensions/R10_H4relax/step1.npz) | 21.168315067934 | 23.043009573826 | 46.979761149362 |
| [R10_N1fit](extensions/R10_N1fit/step0.npz) | 19.905520579230 | 23.525994901268 | 46.936533537472 |
| [R10_N1relax](extensions/R10_N1relax/step0.npz) | 19.615065400542 | 22.804614740460 | 46.933963685288 |

## Limits and provenance

Device use began and ended at 0 MiB. The highest stage sample was 928 MiB. Peak reserved PyTorch memory was 750.0 MiB. Maximum recorded Windows working set was 1034.0078 MiB. Device memory between samples was not measured. CPU helpers used one numerical thread each and at most two concurrent workers.

The cost model and chemistry evaluator are the original external files. The fresh raw checks reproduced 31 continuous and lock endpoints and 14 selected physical fits. The compiler handles the last two or three legal addresses explicitly. An interpolated terminal bank must satisfy the additional low-row equations. Otherwise it uses the full high space. No benchmark table was used for initialization. The historical #90 tree improvement was a comparison of complete recipes. This study compares trees under matched budgets on one cold lineage per shape. It provides no seed-independent or optimality claim.

## SHA-256

- [audit101.json](audit101.json) `38e9fdf9ad54fd82f1637091c1220702b830aadfbf5d0c1d25825868b0058985`
- [raw_vectors101.json](raw_vectors101.json) `004a10b77efc9ef2df39fa8acb213b7fbdd7e3ff02880a2905649ddd2e77ec61`
- [raw_endpoints101.json](raw_endpoints101.json) `6cc582ad08ff0cf53df86c7e04df7ee76e10ab7f4cd12364e4c547bbabdca3d0`
- [regression9/regression.json](regression9/regression.json) `5b0c754ab71c061f27372fedaa1a98fb1bed22e0a75ad092561bacf9f0c57562`
- [best_submission.npz](best_submission.npz) `771aa3777d9bb4d221411ac3474e0848ceea67e6621fd3e1be564823842b2ad1`
- [proof_best.json](proof_best.json) `39f45893816505f65a3695692665dcce9339e89fe7d3e354feb968a6cd181abe`
- [independent_best.json](independent_best.json) `39adb939bad07103bd6bcaf613da83dc5fb33a92a145fab6fc303d51001fd3c3`
- [gpu_final.csv](gpu_final.csv) `a43d9c7a1932eb2922b34e6c1dbd316a829cbfee26c506740dfafd3b80a5f327`
