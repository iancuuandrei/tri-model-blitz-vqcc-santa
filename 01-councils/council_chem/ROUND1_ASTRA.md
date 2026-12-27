# Round 1 · Astra · FeMoCo DFTHC-SOS

26 December 2026 · Independent chemistry and compilation analysis · Native Windows CPU

**Decision.** Spend the first serious run on a new cold 9 × 127 × 45 basin. Test a much cheaper 36 × 31 × 12 six-bit model with a short continuous screen before committing a full run. I find no evidence that a passing <175M combination already exists. The best raw-derived result I can substantiate remains **312,402,444.66479546**. At the requested reference of 6,881,997,448.62, 175M would mean 39.3257×.

Three results change the plan.

1. **The FeMoCo multiplier must exceed 46.7861795925.** The suggested 43 and 40 are impossible under the supplied Hamiltonian and fixed shifts. Only 0.1620% of the public factor's score or 1.5285% of #48's could be saved by normalization alone, even at the bound.
2. **The public fit and the strongest cold 45-copy fit have almost the same local noise sensitivity.** Their projectors span different spaces. An optimistic projection explains 53.75% of the squared-error difference before copy count, grouping, gap or positivity matter. The unknown public training history prevents a claim that its actual quantization loss was 5 mHa.
3. **The proposed compiler needs a step change.** At the reported public normalization and five words, the 175M ceiling is 1,399 CCX per pass. The reported ten followers alone cost 2,083 and would already score 200,951,232.67 if every other loader cost zero. At six bits and B=31 the qubit model offers a much larger concession. The unresolved issue there is chemical expressivity.

## 1 · What is actually verified

I read the local [verifier](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py), [metrics](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py), [SpinFreeData_V1](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/costs_prepare.py), [reference loader](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/reference.py) and [register and simulation code](/D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py). The archived method files are under the release directories.

| Evidence | Result | Interpretation |
|---|---|---|
| [#48 salt log](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/logs/cert-best.log) and [method](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/release/METHOD.md) | Three local PASS results, 110,528 shots each, 4,859 per pass, H=6,517, Q=405, λ=47.51241520792914 | Archived official CLI. I rehashed the ZIP and independently recomputed 17.994908409 / 19.937000001 mHa from the saved words. |
| [#45 method](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave11_r12_b127_brot7/release/METHOD.md) | 336,254,183.20092756, J=6, 5,351 per pass, Q=412 | Earlier raw 13 × 127 × 32 control. |
| [#43 method](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_cold_brot7_admm/release/METHOD.md) | 24.334749702 mHa at **C=48**, λ=49.531376697. Same directions at C=45 give 26.073622042 mHa | No qualifying 127-direction circuit. |
| [#37 method](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_doublecliff_wf_j6/release/METHOD.md) | 14.941473 continuous and 24.709323351 integer mHa at **C=45**, λ=47.9065575 on the integer table | Best matched 45-copy comparison here. Its eight-bit release uses another shape. |
| [#35 method](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_signedw_allgreen_brot7/release/METHOD.md) | 16.158055 continuous, 300.999219 direct snap, 26.645233 final mHa. #27 late chart was 28.709303 | Positive versus signed training also changed several other variables. |
| Public endpoint, isolated read-only measurement | e₁=19.9999999896, e₂=19.9999939241 mHa, g=3.91489804958, Λ=282.431692327, λ=46.86209700945 | Only a forensic comparator. No public number, tree, word, checkpoint, basis or compiled gate enters initialization or generation. |

At λ=46.862097009445804, H=6,422 and 3,210 CCX/pass, J=5 gives **243,730,235.17** and J=6 gives **247,942,856.52**. J=6 with 3,101 also rounds to 243.73M. A rounded score cannot identify a private implementation. J=5 with 3,308 gives 247,450,148.43. Those are independent arithmetic checks of reported counts. I did not authenticate the leaderboard or the sibling's build. The [previous dossier](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_chem_neon_xhigh_paradigm/DOSSIER_DQI_CHEM_PARADIGM.md) is a source of hypotheses. Its 385-bit mixed rank and water-filling forecasts do not constitute a CCX certificate on new words.

[Topic 753092](/D:/tri-model-blitz/00-alphaevolve-arena/public_forensics/forum_rulings_CLEAN.md:23) explicitly allows only the specified reachable forward and reverse inputs at every valid address. The [768065 export](/D:/tri-model-blitz/00-alphaevolve-arena/public_forensics/forum_rulings_host_CLEAN.md) contains follow-up questions. The [metadata](/D:/tri-model-blitz/00-alphaevolve-arena/public_forensics/forum_rulings_host.txt:3) identifies the author and title but lacks the host post body. A [separate host reply](/D:/tri-model-blitz/00-alphaevolve-arena/public_forensics/forum_rulings_part2_CLEAN.md:71) requires generation logic and excludes starting from a public compiled circuit. Retain all cold fitting, search, quantization and emission code, seeds, logs, licenses and hashes. Prize eligibility remains unconfirmed.

## 2 · A FeMoCo lower bound that survives the large-gap branch

Use the verifier's native notation. Each column has weights w (file W), sum s, one-norm ℓ, file offset z=H2_I and physical offset o=z−s. Let h be the eigenvalues of H′=A−ΣoX, A=H1_THC−56.5 S+βI. Google replaces submitted symmetry shifts with the fixed ones. There is no independent fitted β, c₀, shift or alias precision.

Streaming the checked raw inputs with the original float32 ERI and S rounding gave ecore=−21021.2140122, β=4.955104996915907 and

```text
g₀ = Eupper − ecore + 113β = −559.1324731485038 Ha
g  = g₀ + Σ(|h|−h) + ½Σo²
Λ  = Σ|h| + ¼Σ(ℓ+|z|)²
2Λ−g = −g₀ + 2Σmax(h,0) + ½Σ[(ℓ+|z|)² − (z−s)²].
```

Every bracket is nonnegative by |z−s| ≤ |z|+ℓ. This identity does not require approximate orthogonality or g≤Λ. Hence **2Λ−g ≥ 559.1324731485038**, **Λ > 281.52368557425** and

**λ_eff = √[g(2Λ−g)] > √[3.914898 × 559.1324731485038] = 46.78617959252637.**

This is an exact algebraic lower bound with rounded input constants displayed. The sharp feasible infimum is unknown. Approaching equality requires a gap tending to the strict floor, negligible positive one-body spectrum and vanishing column slack. No proof those can coexist with both error gates is available. The public endpoint bounds the feasible multiplier from above at about 46.86210 if external provenance is allowed. The official high-precision radicand check rejects serious cancellation. The algebra is for the mathematical metric, without relying on floating-point edge cases.

| Measured endpoint | 2Σh₊ | ½Σ(ℓ²−s²) | Σ(ℓ·abs(z)+zs) | Total excess over −g₀ |
|---|---:|---:|---:|---:|
| Public 9/45 | 1.815914 | 0.0000685 | 0.0000311 | 1.816013 |
| #37 9/45 | 2.776879 | 16.893139 | 7.429000 | 27.099018 |
| #43 9/48 | 2.899899 | 20.632067 | 8.253809 | 31.785775 |
| #48 13/32 | 3.059705 | 10.050425 | 4.382348 | 17.492478 |

For fixed projectors, orthogonal copy rotations of w and o together preserve ΣX⊗X, ΣoX and ‖o‖². Use these to reduce mixed-sign slack after finding the right directions. A global change of sign of any column with its offset changes nothing. A nuclear penalty on w is invariant under those rotations and cannot make that choice. For fixed Y, minimize the gap using the dual max over 0≤D≤2I of g₀−⟨D,A⟩−½‖Y pack(D)‖², with o=−Y pack(D) at a saddle. This follows by representing 2Tr(−H′)₊ as max −Tr(DH′), then minimizing the quadratic in o. Check the actual spectrum, restore a small positive gap margin and solve e₁ explicitly. Minimize λ² or the exact slack under constraints. A 10–25% saving through this multiplier is ruled out.

## 3 · Complete cost envelope with continuous multiplier and loader count

Define b=brot, J=words, K=ceil(75/J), Aₙ=76+RB, a=ceil(log₂ Aₙ), L=RC, X=76+L, x=ceil(log₂ X), y=ceil(log₂(B+1)), d=ceil(log₂ B)+11. The verifier fixes χ=10. There is no separate b_amp or L_eff knob. If using a blocked inner length, it is L·ceil((B+1)/2^k) in the charged forward lookup. The block-selection test uses B without the extra slot.

Let QR(n,m) return the minimizing k and ceiling of n/2^k + (2^k−1)m. Compare costs before ceiling, with smaller k on ties at n=2m·4^k. QI(n)=QR(n,1). Denote the cost by V and the exponent by k. With k₁=k(X,x+10), start k_Q at k(LB,d) and reduce until

```text
ceil(log₂[L·ceil(B / 2^k_Q)]) + (2^k_Q−1)d < 75 b.
k_T = min(k_Q, floor(log₂ B)).
Tₒ = 8x + V(X,x+10) + V(X,1) + 2(x+10) + 1
Tᵢ = L·ceil((B+1)/2^k_T) + 2^k_T d + V(L,B+1) + B+1 + 76 + d + 8y
H  = Tₒ + Tᵢ + 300b − 150
P  = 2x + 36 + d + y + ceil(log₂ R)
Uₒ = 2x − 2 − k₁ + 2^k₁(x+10)
Uᵢ = max(0,y−2) + ceil(log₂[L·ceil((B+1)/2^k_Q)]) + (2^k_Q−1)d
Q  = P + Jb + max(Uₒ,Uᵢ,Uangle),      0 ≤ Uangle ≤ 128−a−Jb.
```

**Only T caps the block by B.** This is the important difference at B=31. Selection is charged through its width constraint, without a second persistent charge. For unconditional cost c per pass, score=λ Q (H+2c). More generally c is half the simulator mean over both passes, including CCX, CCZ and CSWAP, with measured conditions counted when executed. For a strict target M the entire continuum is

```text
c < (M/(λQ)−H)/2                λ < M/[Q(H+2c)]
integer c_max = ceil((M/(λQ)−H)/2)−1.
```

There are infinitely many real λ and mean-cost pairs. These open regions and the [executable sweep](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/cliffs.py) give all crossings without grid spacing. They permit a full finite search over the other coordinates, with the following safe eliminations.

* Pack normalized projectors as rows Pᵣ in the 2,926-dimensional symmetric basis with √2 off diagonal, Yᵣ=wᵣᵀPᵣ, M₂=packed shifted ERI target. The nearest PSD Gram of rank 289 leaves 20.187308109 mHa, rank 290 leaves 19.858425813. Count the squared negative spectrum even if retained. Thus RC≥290 and RB≥290. The rank-405 floor alone is 3.895499579 mHa.
* Every X has matrix rank ≤B, so (Tr X)²≤B‖X‖². Contracting M₂ with packed identity twice gives 521.849238355 and Tr M₂=53.2970005701. Cauchy–Schwarz at 0.020 Ha forces **B≥(521.849238355−76·0.020)/(53.2970005701+√2926·0.020)=9.568596**, hence B≥10.
* Realign the shifted tensor as K(pr,qs)=M₂(pq,rs) in unscaled orbital indices. Its restriction to normalized antisymmetric pairs is M₂(pq,rs)−M₂(ps,rq). Each group's action lives on the exterior square of its common orbital span. Realignment preserves Frobenius norm and compression contracts it. The measured rank-2821 and rank-2822 tails are 20.31773 and 19.83513 mHa. Therefore **R·B(B−1)/2≥2822**. This additional filter and the PSD tail use numerical eigenspectra with margins, without interval certificates.
* b=1,2 produce signed coordinate vectors in exact arithmetic. The packed (21,21) entry alone is 64.504042 mHa. Test b=3…63 as the metric permits. T≥L, Q≥156 on the filtered domain and TQ≥L(B+1)d by the forward lookup and inner workspace. For 220M, TQ≤4,702,243. These inequalities bound B, L and R|L. No arbitrary rank limit or preferred batch size enters. The implementation uses AM–GM for a further optimistic bound on the forward lookup, monotonic workspace in b, and counts the exact allowed J interval. All potentially qualifying cells had enough preparation workspace to hide all legal ANGLE scratch.

The CPU sweep considered **6,008,601** (R,B,C) triples after prefilters. I compared the integer implementation to the unmodified model at **1,900** random and boundary settings with zero discrepancies. Counts below are optimistic pricing cells (R,B,C,b,J) at c=0 and the limiting λ. They are necessary cost conditions. The chemistry and the loader still have to exist.

| Sublevel | Largest integer TQ | Cells | b=6 | b=7 | Maximum b |
|---|---:|---:|---:|---:|---:|
| <220M | 4,702,243 | 186,208,653 | 24,219,119 | 17,688,047 | 40 |
| <200M | 4,274,766 | 149,384,265 | 20,105,851 | 14,074,667 | 36 |
| <175M | 3,740,420 | 110,842,658 | 15,667,375 | 9,896,686 | 32 |
| <150M | 3,206,074 | 78,222,411 | 11,246,702 | 6,216,568 | 27 |

**The literal relaxed minimum** is (58,11,5,b=3,J=1,λ→46.7861795925 from above,c=0), Aₙ=714, H=1,992, Q=199, TQ=396,408. The limiting product is 18,546,415.88. It allows 8,402 integer CCX/pass at the limiting multiplier for <175M. This endpoint cannot establish an absolute physically feasible optimum. A circuit with zero nonlinear gates cannot generally write its arbitrary words, the floor is strict, and rank 290 leaves almost no residual freedom. For perspective, a generic three-bit table here admits a constructive upper budget of 4,801 via 32 positions, 23 banks, 43 cache products, one repeated sign label, and at most 11 paired writes for each of two payload bits per batch (matrix rank ≤22). That gives 109,592,285 at λ=47.5 **if** chemistry existed. I would not spend the GPU budget on this relaxation.

### Discrete boundaries that matter in practice

| Change | k_Q / k_T | Q change | H change |
|---|---|---:|---:|
| R=9,C=45,J=5,b=7, B 32→33 | 5/5→4/4 | 625→386 | 3,981→4,151 |
| Same, B 63→64→65 | 4/4 | 386→388→404 | 4,649→5,064→5,083 |
| Same, B 111→112 | 4/4 | 405→405 | 5,985→6,392 |
| Same, B 127→128→129 | 4/4 | 405→407→423 | 6,422→6,837→6,856 |
| Same except b=8, B 128→129 | 5/5→4/4 | 699→428 | 5,805→7,156 |
| R=9,B=127,C=45,J=5, b 6→7→8 | 4/4→4/4→5/5 | 400→405→697 | 6,122→6,422→5,390 |
| **R=36,B=31,C=12,J=8, b 7→6** | **5/4→4/4** | **645→382** | **3,780→3,480** |

The 10-bit selection boundary is RB≤948. Going from 1,025 to 1,024 addresses alone frees one ANGLE wire, with no automatic Q or H discount. Bank count and synthesis can change substantially. Other cliffs follow from the formulas above, including the QR ties, B+1 steps, R and 76+RC bit boundaries, and the last batch K. For b=8,B=129 the k_Q drop also depends on RC. It occurs when ceil(log₂[5RC])≥11 because 31·19=589. Do not extrapolate a single shape across all ranks.

## 4 · Quantization forensics

### Where the error goes

Let Π project onto the span of **all** packed projectors, allowing unrestricted real coefficients between every pair of groups. The best symmetric tensor in this space is ΠM₂Π. If G=YᵀY, then

```text
e₂² = ‖M₂−ΠM₂Π‖² + ‖ΠM₂Π−G‖² = e_out² + e_in².
```

This is an orthogonal identity. It grants more freedom than an actual DFTHC solver. The [diagnostic](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/geometry.py) whitens the projectors with a Cholesky factor of (uᵢ·uⱼ)², then measures ‖M₂‖²−‖Qₚ M₂ Qₚᵀ‖² in strips. Treat the last digits as floating-point diagnostics. All errors are mHa.

| Endpoint | e₂ | e_out | e_in | W Frobenius | Median κ₂(wᵣ) | Mean IPR | RMS₇ |
|---|---:|---:|---:|---:|---:|---:|---:|
| #37 raw b7seed, continuous before gap correction | 14.2772 | 6.8734 | 12.5138 | 4.9140 | 11.57 | 3.151 | 342.39 |
| #37 q7tight, 9/45 | 24.7093 | 16.3234 | 18.5498 | 4.8034 | 11.10 | 3.139 | 336.13 |
| #43 fin45, 9/45 | 26.0736 | 16.7549 | 19.9777 | 4.6312 | 10.29 | 3.053 | 318.91 |
| #43 clean160, 9/48 | 24.3347 | 16.7549 | 17.6480 | 4.6713 | 10.76 | 3.053 | 318.80 |
| Public endpoint, 9/45 | 20.0000 | 12.3806 | 15.7073 | 4.7326 | 10.69 | 3.067 | 336.71 |
| #48 cold 13/33, continuous | 10.4797 | 3.6615 | 9.8192 | 4.8438 | 10.62 | 3.147 | 332.81 |
| #48 d13c32joint | 19.3747 | 9.9853 | 16.6034 | 4.7024 | 9.56 | 3.214 | 327.24 |
| #48 certified words, 13/32 | 19.9370 | 10.2799 | 17.0824 | 4.6973 | 9.53 | 3.214 | 327.20 |

#37 to public saves 210.551 mHa². **113.173 mHa² is outside the projector span, 97.377 inside.** Holding #37 directions would require e_in≤11.556 mHa to pass. Its own unrestricted within-group least-squares floor was about 22.3353 mHa total. #43's was about 22.5214. Coefficient-only repair on either grid is a poor use of time. These last two are historical numerical relaxations, with conditioning estimates in the method reports.

The public table has *higher* linearized noise RMS than #43. Even its effective number of sensitive rows, (Σsᵢ)²/Σsᵢ² for row sums of squared Jacobian norms, is 251.19 versus #37's 250.51. Its median individual Jacobian norm is lower, 0.005279 versus 0.007207, with a larger 99th percentile, 0.411999 versus 0.392523. It has 2.67% zero-incoming cells versus #37's 3.69%. The endpoint suggests concentrating error on a smaller set of costly coordinates while opening many cheap ones. It does not show that more exactly dead cells, simpler W spectra, shallower trees or reduced average curvature caused the pass.

For #48 the 33-copy beam was 18.548472, an increase of 8.068815 relative to 10.479657. Rank reduction, the one-body fit and compiler constraints take the released result to 19.937000. The final change is 9.457343 with a copy-count change. #48's 9/45 screen stopped at 15.211422 continuously. It did not produce the 24.33475 result. No matched pre-quantization public checkpoint was identified. Subtracting another solver's continuous result from the public endpoint cannot recover its quantization loss.

### Why independent nearest steps fail

For projector i define aᵢ=Σ_c wᵢc Yᵣc. If edge e carries incoming amplitude m, its tangent v=∂u/∂θₑ has norm |m| and is perpendicular to u. Then dP=pack(vuᵀ+uvᵀ), dG=aᵢdPᵀ+dPaᵢᵀ and

```text
‖dG‖² = 4 m² ‖aᵢ‖² + 2 ⟨aᵢ,dP⟩².
RMS_b = (2π/2^b) √(Σᵢₑ ‖dGᵢₑ‖² / 12).
```

RMS assumes independent uniform angle noise, frozen weights and linear response. It predicts hundreds of mHa. The [tree control](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/trees.py) measures actual nearest integer words with identical continuous vectors and frozen weights. Three permutations keep orbital 0 and the tree topology fixed. Each continuous inverse was checked against its original vector.

| Source | Bits | Fitted labels | Three relabelings, range | Balanced natural order | Path |
|---|---:|---:|---:|---:|---:|
| #37 b7seed | 7 | 305.821 | 334.457–340.716 | 357.397 | 632.450 |
| #37 b7seed | 6 | 666.284 | 647.676–693.826 | 824.223 | 1,130.032 |
| #48 cold 13/33 | 7 | 299.435 | 315.298–321.946 | 345.990 | 599.819 |
| #48 cold 13/33 | 6 | 596.785 | 621.793–649.921 | 812.286 | 1,134.680 |

Orbital ordering matters at fixed depth. The best seven-bit tree can lose to a simple relabeling at six bits. A bit-specific tree search is warranted. Equivalent sign changes do not improve the projector. A local π addition alone can change a whole subtree. Use bottom-up daughter signs and check every reconstructed projector. The verifier enforces exactly 75 parent-before-child tree edges rooted at zero, leaving no extra continuous rotation for cancellation.

### A stronger local move tested on #37

I ran a small [exact conditional refit experiment](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/exchange.py). Freeze the other groups and set N=M₂−Σ_{s≠r}YₛᵀYₛ. Delete one projector, QR the 126 remaining rows, then append the normalized orthogonal residual of a trial row to get orthonormal columns U. The optimum squared error after refitting **all 127×45 weights of that group** is

```text
‖N‖² − Σ_{j=1..45} max(λⱼ(UᵀNU),0)²     (descending eigenvalues).
```

This includes positivity and rank exactly and relaxes one-body, gap and normalization. I sampled one row from each group at increasing quantiles of ‖aᵢ‖. Compare each proposal with the unchanged row after the same unrestricted group refit. The 16 best single steps seeded pairs on distinct columns. Foreign replacements were the 32 most aligned outside projectors per row.

| Proposal | Tested | Improved >10⁻⁷ mHa |
|---|---:|---:|
| Live ±1 steps | 1,292 | 8 |
| Shortlisted pairs | 1,028 | 21 |
| Replace with a foreign projector | 288 | 0 |

The strongest single improvement was **0.0000221202 mHa**. Summing each row's best independent improvement gives only 0.00006940 mHa, with no claim the moves compose. Refit alone put individual baselines at 24.6660–24.6869. This sample cannot exclude collective improvements. It argues against making late single-row descent the main strategy. #43 already tried ordinary consensus ADMM (45.15 mHa), warm duals, differentiated periodic penalties, beams and compensating pairs. A new search should change which directions are learned before freezing.

From 14.941473 to 24.709323 the excess in quadrature is 19.6800 mHa. Passing from that continuous baseline permits 13.2948. A +2 mHa total increase permits only 7.9854. These are budget conversions, without assuming orthogonal noise. No six-bit pass or +2 mHa method has been demonstrated.

## 5 · A compiler with an explicit training constraint

Use J=8 and K=10, so the last batch keeps three slots. Split the raw address into low five bits and high bank h=floor(a/32). There are H_b=ceil(Aₙ/32) banks. On a prefix of H_b binary values, the monomials with masks 0…H_b−1 form a triangular Boolean evaluation matrix. The set is closed under submasks. This realizes 39, 35, 32 or 38 banks directly, including the partial last bank. No reversible address remapping is needed. Permute the 76 one-body rows independently and only permute two-body rows within groups, carrying w with them. A whole-group permutation is also valid. A generic across-group row sort would change chemistry.

Expose one label per word by XORing its top two bits. To impose the label, traverse edges backwards. Negate θ modulo a turn when the daughter signs differ, then add π if necessary to set the desired top-bit XOR, and propagate the parent sign. The residual root sign cancels from uuᵀ. Use distinct low quadratic labels from masks 3,5,6,9,10,12,17,18. The first loader writes them. The eight middle loaders use all eight as inherited controls and the last borrows only three, toggling the other five to clear them. Inverse traversal starts that last call with five zero labels. Never assume they are already computed.

Cache cost D=26+H_b−1−ceil(log₂ H_b). Make each nonsingleton monomial from an existing parent and one address bit. Release in reverse order by HMR and the corresponding conditioned CZ on still-live factors. Two clean wires hold arbitrary affine control XORs. A paired write with output fan f costs one CCX conjugated by CNOTs on payload targets. Over GF(2) its form is

```text
f · [l₁(low) ⊕ h₁(bank)] [l₂(low) ⊕ h₂(bank)] .
```

Both pure terms can be corrected by XOR from the basis. In the exposed coordinates, controls never depend on any changing payload. Only read an invariant gauge, keeping it unchanged until cleanup. Reverse the exposing CNOTs. Upper width is a+8b+D+2. With Pₖ paired writes, **c=10D−67+ΣPₖ**. The first cache costs D, eight cost D−8 and the last D−3. Any extra nonlinear correction, address remap, recurring product or uncomputation must be charged.

[budget.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/budget.py) tested a synthetic family at the tighter budgets. It generated arbitrary low/high functions, recovered them from monomials via the binary Möbius transform, and replayed each endpoint from the invariant controls. Reusing the same padded-slot fan twice makes its cumulative XOR vanish. Unpadded fans may differ. The check covered **90,480** address/transition/direction cases over four tables and counted the prescribed products. This checks Boolean semantics, padding and the budget. It does not synthesize Kickmix, simulate HMR or show that the words encode FeMoCo.

### End-to-end projections at λ=47.5

The multiplier is a design assumption. All numbers include both traversals. P is uniform per loader in these examples. Separate larger and smaller P schedules are shown. Every score in this table is conditional on both errors, gap, width, algebraic correctness and that normalization.

| R,B,C,b | Aₙ / banks | Width / Q | H | Base c | P → c for <200M | Score | P → c for <175M | Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 9,127,45,7 | 1219 / 39 | 127 / 426 | 6,422 | 513 | 120 → 1,713 | 199,274,280 | 60 → 1,113 | **174,992,280** |
| 8,127,48,7 | 1092 / 35 | 123 / 425 | 6,235 | 473 | 136 → 1,833 | 199,876,437.50 | 74 → 1,213 | **174,843,937.50** |
| 9,105,45,7 | 1021 / 32 | 120 / 426 | 5,973 | 453 | 150 → 1,953 | 199,901,565 | 88 → 1,333 | **174,810,165** |
| 36,31,12,6 | 1192 / 38 | 118 / 382 | 3,480 | 503 | 322 → 3,723 | 198,252,270 | 250 → 3,003 | **172,123,470** |

| Same shape order | CCX/pass <220M | <200M | <175M | <150M |
|---|---:|---:|---:|---:|
| 9/127/45/7 | 2,225 | 1,730 | 1,113 | 495 |
| 8/127/48/7 | 2,331 | 1,836 | 1,216 | 597 |
| 9/105/45/7 | 2,449 | 1,955 | 1,337 | 719 |
| 36/31/12/6 | 4,322 | 3,771 | 3,082 | 2,393 |

The 9/45 projection has almost no slack. One extra CCX/pass makes **175,032,750**. Require λ<47.50209552 at 1,113. At the measured #48 λ and its existing J=5 pricing, the four caps are 2,458 / 1,938 / 1,288 / 639. Its published nine-position separated architecture lower bound of 3,850 on followers alone rules it out on those fixed words. Even the current public pricing at J=5 has caps 2,584 / 2,057 / 1,399 / 740.

**The main objection to my compiler is information capacity.** For an arbitrary complete-bank mixed payload with r=8(b−1) bits there are 31·(floor(Aₙ/32)−1)·r independent entries. A product can specify at most 2(31+H_b−1)+r meaningful binary choices after removing pure terms. For 9/45 that is 55,056 bits versus at most 60·186=11,160 choices in log₂ units, even before padding constraints. For 36/31 it is 44,640 versus 250·176=44,000. These give counting obstructions for generic tensors in this architecture, without a lower bound for a specific chemical table. Fixed low rank per output or a small number of parity locks alone will not bridge this gap. At seven bits, the 60-product budget is a demanding research target. The six-bit cliff is the only one of these four close to generic capacity.

## 6 · Round 3 execution plan for one 8 GB RTX 5050

No GPU work took place in this round. The proposed run uses one process and one candidate on-device at a time. Budget 4.5 GiB for framework allocations, keep an explicit reserve for CUDA, the display and other jobs, and measure peak allocation before increasing history or batches. A 2,926² FP64 matrix is 65.32 MiB. A 432×2,926 factor is 9.64 MiB. A 1,143×2,926 projector matrix is 25.52 MiB. Use strips of 64–128 rows for loss, feature projections and candidate checks, a 12-pair quasi-Newton history, no dense angle Hessian, no TF32 at acceptance. A full N⁴ reference expansion is unnecessary for training. Run official verification separately after GPU release under the future round's resource authorization.

**Stage A · cold screens.** Reuse the raw parser and the licensed source paths in [#48 screen12](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/screen12.py), [integrated](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/integrated.py) and [grid12](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/grid12.py). Recompute all starts from the checked Google inputs. No archive from this analysis is a seed. Use pivoted Cholesky, spatial grouping, positive cone warmup and a signed solve. Reproduce seed 42, then seeds 8731 and 5507 under identical steps. Start with 7,600 cone steps and 3,000 / 3,300 / 2,400 localized steps. Give promising candidates the 4,400 / 5,400 continuation. Keep an unmodified cold control. Fit 9/45 directly plus a 9/48→45 branch. Screen 36/31/12 cheaply, then 8/127/48 and 9/105/45 only if resources remain. For small B explicitly cluster modes by joint orbital support and alternate assignment with local span refits. With B=31 every group has to share a 31-dimensional orbital subspace. This may fail before quantization.

**Stop conditions are experimental policy.** Reject a converged continuous start above 20 mHa. To allocate a long seven-bit run prefer ≤14.5 and e_out≤7.5. For six bits request ≤11 and e_out≤5 because the measured snap cost roughly doubles. #48's best 10-bit candidate 9/105/45 was already 22.254070 continuously. Its 15/63/28 was 35.305059. No known 8/127/48 pass follows from a cheap cost. If the alternate shapes fail the cold gate, reinvest only in the nine-group search and honestly retire the six-bit target for this wave.

**Stage B · make the angle search sensitive to the fitted subspace.** Optimize an annealed joint loss for e₂², e_out², signed slack and loss after rounding. Refresh the Cholesky projector every 100 steps or on a large change. For fixed spanning rows Z, let G=ZZᵀ, Π=ZᵀG⁻¹Z. The gradient of e_out² with respect to Z is −4G⁻¹ Z M₂ Π M₂(I−Π). Apply with triangular solves. Monitor conditioning, use a rank-revealing QR at validation, and report exact errors on the unmodified M₂. A small ridge in the training solve changes the surrogate and must not enter the reported projection. Measure e_in alongside e_out to catch gains bought with loss of group structure.

Run a matched ablation with and without this projection objective. Anneal around the native step Δ=2π/2ᵇ with a periodic loss sin²(πθ/Δ). Re-estimate a bit-specific ordered tree per seed before locking. Score affordable alternatives against the actual data, including balanced and relabeled controls. Use the existing 96×209 path as a control and 154×266 for the finalist. Move the orbital and coefficient variables together. Compare at equal evaluations. Avoid ending with loose floating-point angles and an unmeasured snap.

**Stage C · change correlated angles before they freeze.** In a block of 8–16 high-interaction coordinates across 2–4 rows, form Jacobian columns of G, project away the locally refittable weight directions by damped least squares and use the resulting small Gram for a nearest-integer search. Choose coordinates by normalized off-diagonal coupling. Test ±1, then a constrained beam on the projected triangular system and one compensating distant row. Refine the best proposals with the exact conditional eigensolve from Section 4, then check the full packed objective and current offset fit. A short four-temperature exchange is an ablation only if exact integer acceptance stalls. Exchange entire configurations with probability min(1,exp[(1/Tᵢ−1/Tⱼ)(Eᵢ−Eⱼ)]), using a fixed loss within an epoch and T chosen from positive pilot energy changes. No claim that local lattice rounding or replicas yield +2 mHa. Kill a variant that fails to improve hard-grid e₂ and its compiler-residual curve at equal work.

**Stage D · put the gate constraint inside training.** At every tenth annealing stage re-encode canonical sign labels, align within-group rows to bank cells using sensitivity-weighted assignment, then refit a limited set of shared low directions and output fans. For fixed fans and low directions, each bank supplies independent binary high coefficients. Solve its weighted residual over the resulting 2P-dimensional span, keep pure terms separately, and share paired occurrences for padded slots. Use small exact syndrome solves on the expensive bits and evaluate both signed angular corrections after carry propagation. Reprice the actual nonlinear products. Reuse a dead cell only after an integer zero test on the incoming amplitude, and check the whole signed projector afterward. Target a chemical fit without a hard product ceiling first, then price <220M, <200M and <175M from the current λ. Drop any trial whose hard compiler projection destroys chemical accuracy. If the compressed words do not exist, the score in Section 5 has no operational meaning.

**Stage E · acceptance.** Reconstruct one-body eigenvectors from the final decoded X, optimize all 76 integer rows against the Hungarian assignment on absolute overlaps and recheck after every offset change. Target e₁,e₂≤19.90 mHa and g≥3.91491 as engineering margins, then use the exact gates e₁,e₂≤20, g>3.914898, Λ>49 and 0<g<2Λ with the decimal check. Audit register identities, selection restoration, padding, clean scratch, no Z_POW, and phase cancellation for each independent HMR outcome at both endpoints. Mutate a control and a phase repair to test the proof. Only then generate, hash, replay from clean raw source and run the actual unchanged CLI on independent salts. The verifier samples 64 trajectories per address by default. A sampled PASS and an algebraic phase proof answer different questions.

## 7 · Round 2 challenges

* **Fable** — Attack the group geometry. Can the 36/31/12 shared spans represent the dominant modes at all? Can a clean 9/45 trajectory keep e_out below 12.5 and e_in below 15.5 after seven-bit locking? That pair would give 19.912 mHa. Test whether the projection objective helps after matching step count and λ. Try to tighten the bound through a positive-spectrum witness without assuming an exact public training history.
* **Neon** — Attack the gate budget. Find a more expressive reversible family at ≤1,113 per pass for J=8 or ≤1,399 at public five-word pricing. Count both gauge initialization and padding cleanup. Check if weighted product sharing survives real word tables. Show a constructive schedule or a rank obstruction on the actual table. The synthetic checks do not settle either.
* **Chair's falsifier** — A fresh cold result beating the public e₂ with comparable e_out but a different in-span penalty would shift the priority toward grouping. If the cheap continuous screen fails or the smallest valid loader exceeds the strict cap, report the measured miss. No forecast should be promoted to a record.

## 8 · Reproduction and limits

Run these from [scripts_astra](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra) in native Windows Python with NumPy, SciPy and psutil. The scripts use one numerical thread, disable CUDA visibility and write no checkpoints. The optional comparator path is only for a separate historical measurement. No cost, generation or training path requires it.

```powershell
python -B raw.py
python -B wedge.py
python -B cliffs.py scan
python -B cliffs.py cell 9 127 45 7 5 46.862097009445804 3210
python -B cliffs.py catalog 7 8 47.5 1113 175
python -B geometry.py
python -B trees.py
python -B exchange.py
python -B budget.py
```

The catalog streams qualifying rows to standard output. To repeat only the public cross-check, pass `--only` and the [read-only comparator](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_depth3_fullxor/replay_B/guarded.npz) to geometry.py. It is an external control. The cold scripts never select that file by default. Raw streaming and the two spectral checks are in [raw.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/raw.py) and [wedge.py](/D:/tri-model-blitz/00-alphaevolve-arena/council_chem/scripts_astra/wedge.py).

| Item | SHA-256 |
|---|---|
| Official FCIDUMP | `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd` |
| Fixed shifts | `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87` |
| verify.py | `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` |
| costs_prepare.py | `7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da` |
| #37 q7tight | `b6f4992d684f5969963e1a0e6a60fdb080738d0f23123e46cb579f9fd619cf86` |
| Public comparator | `aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8` |
| #48 best.zip | `422cfefda9ac4508dd58d0e74cafad37c9db1c597bcfee4b0aae1fa9537c28e5` |

Largest observed diagnostic process peak was **256,061,440 bytes**. The fresh packed computations were independent of the verifier's full N⁴ allocation and agree closely with historical metrics. I did not run the full CLI, build a KMB, use WSL, allocate GPU memory, upload anything or read another Round 1 report. No new score was certified.
