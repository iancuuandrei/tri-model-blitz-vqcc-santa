<!-- SPDX-License-Identifier: Apache-2.0 -->
# V9-TITAN #110 · FeMoCo76o113e

**No 40–60 relation pass.** The strongest 40-relation trial reached 23.286108 mHa on #60, above 19.5. At 20 relations #100 reached 18.850405 mHa mod 2 and #60 reached 18.917054 mHa mixed. Neither met the 46.88 normalization target. New physical tables obtained by direct two-body snapping all failed. No new score or loader certification follows.

**The proposed 46.83–46.86 range falls below all four numerical lower bounds when directions and per-group covariance are held fixed.** For #60 and the two #105 inputs even 46.88 is below the bound. A search at that target must change the two-body fit on those three. The bound leaves 46.88 open on #100.

## FP64 floor polish

Each row uses the unmodified official angle or vector evaluator. The endpoint files preserve the original angle words on #100 and #60. The other two inputs retain their continuous directions and use the exact one-body eigenvectors at replay. The intermediate column precedes optional active-gap descent. e₁ and e₂ are in mHa.

| Input | λ_eff before | Intermediate | λ_eff after | Reduction | e₁ after | e₂ after | Lower bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| [#100](tangent/100.npz) | 46.945768661773 | 46.941793963474 | 46.941763201993 | 0.004005459780 | 19.955515469 | 19.996646138 | 46.873174110 |
| [#60](tangent/60.npz) | 46.929799768056 | 46.929677886199 | 46.922827912095 | 0.006971855961 | 19.452242985 | 19.009134384 | 46.897290852 |
| [15/95/29](polish/15_95_29.npz) | 46.969757582261 | 46.964736185963 | 46.964736185963 | 0.005021396298 | 0.000000000 | 12.475784722 | 46.919142761 |
| [24/63/24](polish/24_63_24.npz) | 46.999018868919 | 46.990232825991 | 46.990232825991 | 0.008786042928 | 0.000000000 | 13.471874613 | 46.919365428 |

#60 spends one-body slack from 12.805340 to 19.452243 mHa. #100 started at 19.961023 and ends at 19.955515, still above the stricter 19.5 research target. The two #105 endpoints use native offsets. For physical tables the stored H2_I equals the native offset plus the weight sum over B. Do not mix these conventions.

The standalone tool uses independent orthogonal Cayley updates in each copy space. It smooths absolute values only during search and retains lower exact block costs. FP64 L-BFGS-B then varies each native offset within ±0.035 of its phase origin. A rematched trial must preserve the gap and one-body guard. For the physical tables, a final optional projected descent follows the active gap surface. The two-body error is invariant to rounding precision because the per-group W W-transpose is invariant.

### Numerical witness for the normalization limit

Write Y for the stack of packed two-body factors, o for native offsets, H = base − unpack(Yᵀo), g₀ = −559.1324731485038, f = 3.914898 and g = E_gap ≥ f. Each column's sum of absolute weights plus the absolute shifted identity coefficient is at least |o| by the triangle inequality. Hence Λ₂ ≥ ‖o‖²/4. The official gap identity implies

    λ_eff² ≥ g (−g₀ + 2 Tr H₊).

For any k in (0, −g₀/(2f)] choose a symmetric witness D with spectrum in [−1/k, 2]. The positive and negative spectral parts give Tr H₊ + 2k Tr H₋ ≥ −k ⟨D,H⟩, where H₋ is the positive part of −H. Completing the square in the offsets gives

    Tr H₊ + k(g − f) ≥ L = k (g₀ − f − ⟨D,base⟩ − ‖Y pack(D)‖²/2).

Since Tr H₊ ≥ max(0,L−k(g−f)), the lower envelope for λ_eff² is concave up to g = f + L/k and increasing thereafter for L positive. The stated range of k makes the endpoint at f the smaller one. Thus λ_eff ≥ √[f (−g₀ + 2 max(0,L))]. The bound holds across orthogonal copy rotations because they leave the squared norm in L unchanged. It does not assume a converged optimizer. FP64 witnesses in polish/*_scale.npy were checked against the original inputs by tighten.score. This is floating-point evidence with spectral margins around 1e−10, without interval arithmetic. The argument does not constrain a new fit with altered covariance or directions.

## Joint search and matched controls

Each cell pair reports e₁ in mHa and λ_eff on fixed two-body directions. The matched control follows #104's one-body suffix reordering on the supplied topology. For the two continuous checkpoints there is no archived #104 result, so the control uses #100's topology. Both arms use the same polished intermediate factors, 38 annealing rounds per temperature, the same address carriers, the same rematched packed offset descent and paired seeds. The joint arm changes both topology and near-degenerate initialization. Its results cannot isolate the two effects.

Reverse merges use one-body energy, a lane residue cost and a weighted two-body incoming-amplitude approximation. Candidate orders include a legal topological suffix ordering. The comparison uses normalized proxy weight α = 0.22 on two-body loss. Disjoint same-sign eigenpairs within 0.012 Ha receive rotations on a 31-point grid, followed by exact overlap rematching. The full negative controls use Schur pricing. Each profile is right-aligned in groups of five. Pure mod 2 uses k/5 one-bit transitions. Mixed uses floor(k/20) two-bit transitions and fills the remaining bit budget with one-bit transitions. The 70 mixed profile therefore has eight one-bit and three two-bit transitions.

The joint arm lowered e₁ in 37 of 48 matched trials. No matched trial met both targets. The more expensive runs below are kept separate.

### #100 · 11/127/37

| Relations | Profile | Fixed e₁ | Fixed λ_eff | Joint e₁ | Joint λ_eff |
|---:|---|---:|---:|---:|---:|
| 20 | mod2 | 23.114198155 | 46.949980097 | 21.071672254 | 46.949954189 |
| 20 | mixed | 23.125125444 | 46.949808285 | 22.382702228 | 46.949997402 |
| 30 | mod2 | 25.011314250 | 46.949769750 | 23.444592779 | 46.949997496 |
| 30 | mixed | 25.383348761 | 46.949991498 | 22.771430320 | 46.949896060 |
| 40 | mod2 | 26.680141986 | 46.949949513 | 25.609419971 | 46.949749024 |
| 40 | mixed | 28.419566933 | 46.949689808 | 27.239649677 | 46.949992002 |
| 50 | mod2 | 30.897422984 | 46.949961824 | 29.055797191 | 46.949833537 |
| 50 | mixed | 30.555615554 | 46.949998031 | 28.454275667 | 46.949986398 |
| 60 | mod2 | 34.669437173 | 46.949735618 | 35.866614154 | 46.949915545 |
| 60 | mixed | 33.764791672 | 46.949988589 | 30.239237296 | 46.949978534 |
| 70 | mod2 | 44.239361324 | 46.949990155 | 42.211686971 | 46.949974761 |
| 70 | mixed | 37.844373852 | 46.949961230 | 35.825556642 | 46.949980396 |

### #60 · 28/63/24

| Relations | Profile | Fixed e₁ | Fixed λ_eff | Joint e₁ | Joint λ_eff |
|---:|---|---:|---:|---:|---:|
| 20 | mod2 | 20.567686993 | 46.949814849 | 21.599598079 | 46.949586743 |
| 20 | mixed | 20.542561968 | 46.949345874 | 20.537048807 | 46.949979346 |
| 30 | mod2 | 22.249015556 | 46.949247940 | 23.212117932 | 46.949991803 |
| 30 | mixed | 23.059623851 | 46.949822352 | 25.901713124 | 46.949789208 |
| 40 | mod2 | 26.194346603 | 46.948534274 | 24.624605800 | 46.949733976 |
| 40 | mixed | 26.453394720 | 46.949043029 | 25.459433265 | 46.949987343 |
| 50 | mod2 | 29.323671432 | 46.949030054 | 30.286017415 | 46.949748883 |
| 50 | mixed | 28.909836648 | 46.949498903 | 29.014765344 | 46.948768736 |
| 60 | mod2 | 33.528372571 | 46.948694997 | 36.139744719 | 46.949665859 |
| 60 | mixed | 33.189939957 | 46.949011422 | 32.659886432 | 46.949432385 |
| 70 | mod2 | 46.041981647 | 46.949853234 | 43.153777307 | 46.949030885 |
| 70 | mixed | 37.298863573 | 46.949386950 | 36.291572786 | 46.949488292 |

### 15/95/29 · 15/95/29

| Relations | Profile | Fixed e₁ | Fixed λ_eff | Joint e₁ | Joint λ_eff |
|---:|---|---:|---:|---:|---:|
| 20 | mod2 | 26.303951580 | 46.971716197 | 26.076845594 | 46.971728519 |
| 20 | mixed | 25.287284123 | 46.971723805 | 23.167494789 | 46.971735264 |
| 30 | mod2 | 26.836260828 | 46.971490690 | 26.911130003 | 46.971674660 |
| 30 | mixed | 27.923962750 | 46.971414532 | 27.304108683 | 46.971559787 |
| 40 | mod2 | 29.536545874 | 46.971707255 | 30.233197198 | 46.971661275 |
| 40 | mixed | 31.742114050 | 46.971573074 | 28.749019922 | 46.971694699 |
| 50 | mod2 | 36.469475289 | 46.971674946 | 34.063521973 | 46.971627179 |
| 50 | mixed | 34.462482388 | 46.971622843 | 32.141792742 | 46.971710888 |
| 60 | mod2 | 42.252017893 | 46.971645071 | 40.922071493 | 46.971731189 |
| 60 | mixed | 38.655509989 | 46.971687617 | 36.798443294 | 46.971647293 |
| 70 | mod2 | 50.336340097 | 46.971714013 | 44.919360626 | 46.971714422 |
| 70 | mixed | 44.857383016 | 46.971674382 | 42.997357743 | 46.971623931 |

### 24/63/24 · 24/63/24

| Relations | Profile | Fixed e₁ | Fixed λ_eff | Joint e₁ | Joint λ_eff |
|---:|---|---:|---:|---:|---:|
| 20 | mod2 | 26.348242409 | 46.997163487 | 23.949486093 | 46.997210051 |
| 20 | mixed | 26.087653190 | 46.997231610 | 24.036991817 | 46.997075201 |
| 30 | mod2 | 27.488175790 | 46.997130302 | 26.088059575 | 46.997166702 |
| 30 | mixed | 28.068274001 | 46.997031757 | 27.946835982 | 46.997214665 |
| 40 | mod2 | 29.068603101 | 46.997152417 | 29.672174433 | 46.997130729 |
| 40 | mixed | 30.659997730 | 46.997209084 | 29.293044934 | 46.997222654 |
| 50 | mod2 | 37.027349002 | 46.997207361 | 34.533823213 | 46.996961196 |
| 50 | mixed | 33.141501713 | 46.997229866 | 32.744393395 | 46.997225799 |
| 60 | mod2 | 42.274058139 | 46.990232826 | 40.035221998 | 46.997231333 |
| 60 | mixed | 37.373284264 | 46.997187627 | 35.389844018 | 46.997168807 |
| 70 | mod2 | 50.913980537 | 46.997119458 | 51.842806150 | 46.997231987 |
| 70 | mixed | 43.270028086 | 46.997109074 | 41.693703456 | 46.997182706 |

## Longer joint runs and direct historical comparison

These reruns use 240 annealing rounds per temperature on the same joint trees. Archived #104 controls used 195, earlier-stage warm starts, their original factors and the original offset solver. A dash means no identical archived profile. The historical 70 trial was pure mod 4, distinct from both new 70 profiles.

| Input | Relations | Profile | #104 e₁ | #104 λ_eff | Joint e₁ | Joint λ_eff |
|---|---:|---|---:|---:|---:|---:|
| [#100](deep/100_joint_mod2_20.npz) | 20 | mod2 | 20.184802160 | 46.949997423 | 18.850404762 | 46.949998896 |
| [#100](deep/100_joint_mod2_40.npz) | 40 | mod2 | 25.613343170 | 46.949981013 | 23.484078479 | 46.949916284 |
| [#60](deep/60_joint_mixed_20.npz) | 20 | mixed | — | — | 18.917053946 | 46.949798388 |
| [#60](deep/60_joint_mod2_20.npz) | 20 | mod2 | 18.039751669 | 46.949998491 | 19.961872581 | 46.949968181 |
| [#60](deep/60_joint_mod2_30.npz) | 30 | mod2 | — | — | 21.339994538 | 46.949826425 |
| [#60](deep/60_joint_mod2_40.npz) | 40 | mod2 | 24.934762790 | 46.949812224 | 23.286108346 | 46.949442540 |
| #100 | 70 | mod4 | 36.209427930 | 46.949980526 | — | — |
| #60 | 70 | mod4 | 36.766941827 | 46.949999098 | — | — |

## Full physical negative controls

The matched joint mod-2 40 trees were used on every row. Exact Schur diagonals priced a direct two-body snap. No subsequent LM or weight refit was performed. All masked XORs and carrier checks passed. The unmodified angle evaluator found the following chemistry failures.

| Input | e₁ mHa | e₂ mHa | λ_eff |
|---|---:|---:|---:|
| #100 | 2781.327409 | 551.284259 | 87.870191206 |
| #60 | 2201.582428 | 456.196219 | 77.047351241 |
| 15/95/29 | 3032.718276 | 579.185255 | 88.520832576 |
| 24/63/24 | 3363.600494 | 641.663816 | 92.707304906 |

## Validation and release

* The official [math source](../../data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py) was read unchanged. Its SHA-256 is `ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8`. The replay reconstructs reference arrays by reversing #105's packing and shift and rebuilding the one-body contraction from context. It uses 113 electrons and upper energy −22140.27335. This is a replay from the pinned numeric inputs, without a fresh FCIDUMP parse. The one-body sweeps use official reconstruction, assignment, λ₂ and Decimal effective normalization functions. The endpoint and negative-control replays use the full official evaluator.
* Peak measured Python process working set was **159,010,816 bytes** including resident mapped pages, below 280,000,000. The local process guard applies a 159,000,000-byte working-set maximum with page rounding. One thread, CUDA hidden. No WSL, Kaggle or Drive operations. The large scratch TEI mapping is regenerable.
* [CPU checks](test_cpu.json) cover six- and seven-bit native moves, actual Schur B values 63, 95, 127, the portable projector adjoint, StageLM, masked L-BFGS, four miniature stages and restart. Maximum relative Schur difference is 1.19e-15. The Windows native build was exercised. The Linux g++ recipe was shell-checked. No A100/H100 run, Linux shared-library execution, throughput claim or full-scale lock result is available.
* [Archive](colab_v9_turbo.tar.gz) · [Notebook](FeMoCo_V9_TITAN_Colab.ipynb) · [Checksums](SHA256SUMS.txt) · [Instructions](colab_v9_turbo/README.md) · [Full data](results.json). All 31 archive members were streamed back and hash-checked. Python source and notebook code cells were parsed. Archive SHA-256 is `d4939edfff3ae5508e419ae250a4745c71564a49be439f8f09c28f922e6efc35`.
* Run the notebook with its archive on a CUDA runtime or use the Linux commands in the README. To add a future checkpoint locally, run `python -B guard.py pack.py 15_95_29_new.npz=PATH_TO_NPZ`. The packager regenerates hashes and the notebook without network access. No future checkpoint has been included.

## Reproduction on the local Windows host

Run from the assigned directory. Keep the #104 and #105 inputs and the official math source at their existing paths. The current directory includes the local MinGW DLL for the CPU sweeps. The archive excludes that DLL. Use a Python environment containing NumPy and SciPy, plus PyTorch for the last CPU tests.

```powershell
python -B guard.py colab_v9_turbo/lambda_floor_polish.py colab_v9_turbo/checkpoints/60.npz colab_v9_turbo/checkpoints/100.npz colab_v9_turbo/checkpoints/15_95_29.npz colab_v9_turbo/checkpoints/24_63_24.npz --out polish --iters 180
python -B guard.py sweep.py joint,fixed 38
python -B guard.py dual.py
python -B guard.py tighten.py
python -B guard.py replay.py one official negative
python -B guard.py tangent.py
python -B guard.py deep.py
$env:TEST_LOG='test_cpu.json'
python -B guard.py colab_v9_turbo/test_cpu.py
python -B guard.py pack.py
python -B guard.py report.py
```

The sweep and deep scripts resume existing outputs. For new measurements use a fresh copy without their saved trial files. Exact comparisons in [results.json](results.json) retain the original unrounded values, hashes, transition levels and row checks.
