# FeMoCo dfthcsos · Council 4 · Astra · Blind round 1

26 December 2026 · Numerical methods, grid search and GPU design · CPU evidence only

**My vote is to train the 902/3452 quotient from the first update, keep the target copy count through the main fit, price angular sensitivity during the continuous solve, and use a stiffness-weighted periodic path with discrete circuit constraints.** Use exact conditional PSD updates sparingly, then a short joint integer search. Promote a change only on integer chemistry, normalization and a reconstructed loader. Keep 1856, 1928 and the 9-group private control fixed as specified.

I found three constraints on that vote.

* **Old weights can be impossible to rescue.** For the released #48 directions and group cores, a new numerical lower bound gives **λ_eff ≥ 46.926097** even after arbitrary offsets and orthogonal copy rotations. For its 32-copy pre-compiler fit the bound is **46.929046**. Both exceed 46.92. A trainer must be allowed to change the cores while controlling chemical error. The bound is specific to those cores.
* **A better continuous minimum did not select the better grid.** On the 24-orbital paired proxy, the exact-block arm without flatness obtained median **29.372** continuously and **52.759** on the grid. The same schedule with tree-weighted flatness obtained **30.558** and **48.760**. Holding the grid start fixed, periodic QAT was competitive with progressive Gauss–Newton. MSB-first locking performed poorly.
* **The compiler is the major open problem.** I constructed and checked Boolean tables for J=7 and J=5 within a **1,680 CCX/pass** analytic budget on the 26-group shear. Every one-body row was preserved up to a whole-vector sign. The construction changed **42.69% / 42.87%** of the six remaining two-body bit positions in a real-word stress test. Its median squared row overlap was below 0.011. This is a feasible code family and a failed projection onto it. No passing tied chemical table, loader binaries, official score or GPU timing for this new engine is claimed.

## 1. What the cold runs actually establish

I checked the executable paths, logs and five numerical outputs. [ledger.py][ledger] independently reconstructed the projectors, assignment, both errors, gap, Λ and multiplier from the official Hamiltonian. [ledger.json][ledgerjson] contains the paths and SHA-256 digests. #27 and #35 below are historical records only. Errors in this report are mHa unless marked Ha.

| Run | R/B/C, seven bits | e₁ | e₂ | Gap (Ha) | λ_eff |
|---|---|---:|---:|---:|---:|
| [#27 late chart][27] | 9/127/45 | 19.342 | 28.709 | — | 46.9384 |
| [#35 signed][35] | 9/127/45 | 19.510 | 26.645 | — | 46.8988 |
| [#37 relative tree][37] | 9/127/45 | 19.860 | 24.709 | 3.914901 | 47.9066 |
| [#43 fin45][43fin] | 9/127/45 | 19.985 | 26.074 | 3.914901 | 48.1920 |
| [#43 clean160][43clean] | **9/127/48** | 19.405 | **24.335** | 4.151771 | 49.5314 |
| [#48 d13c32joint][48log] | 13/127/32 private | 18.922 | 19.375 | 3.914901 | 47.8725 |
| [#48 released][48cert] | 13/127/32 private | 17.995 | 19.937 | 3.914901 | 47.5124 |

The archived #48 release passed the unchanged CLI at 312,402,444.66479546 on three salts. It misses both the new 19.90 buffer and the multiplier target. The **24.335** figure belongs to only one 48-copy run. [#48's private 45-copy screen][screenlog] stopped at 15.211422 continuously, above its 12.5 promotion threshold. These runs do not establish a common plateau at 24.33 for C=45.

### Where accuracy went

**#27, #35 and #37.** [#27 progressive.py][prog] already locked coordinates by sensitivity and grid distance. #35 added a transported angular metric and signed fitting. [#37 stage2.py][stage2] trained a depth-weighted sensitivity penalty, used a coarse-grid pull, then explicitly masked high-scoring angles with μ^½ |m| (1.025−2 dist)^0.53, followed by a hard straight-through phase. The [method][37] records 10 of 120 relative-merge proposals accepted and 548 words changed. Its 14.941473 continuous fit would allow only 13.144 in quadrature to 19.90. The 24.709 result corresponds to about 19.68. Its unrestricted within-group symmetric coefficient relaxation was 22.33528 on the selected grid. Even removing PSD and copy rank cannot rescue those particular directions.

**#43.** [extended.py][extended] invokes the integrated periodic path for 87+3 stages × 201 inner calls, a nine-round search, and then [unpriced.py][unprice] for **160 exact conditional rank-C eigensweeps**. [The direct trajectory][i1] went from 287.008 on a naive snap to 24.525 raw and 24.543 after priced refitting. Integer proposals reached 24.404. Unpriced sweeps 1/5/20/160 gave 24.33936 / 24.33614 / 24.33521 / 24.33475. The last 140 sweeps bought 0.00046. [The block relaxation][43bound] bracketed the unrestricted symmetric fit at 22.521354–22.521365. This is a floating-point dual calculation, conditional on that grouping. The evidence directly rules against spending a large budget solely on W after snap.

**#48.** [The recipe][recipe] and [screen][screen] use 600 Adam initialization iterations inside [initialize.py][init], 7,600 positive-cone L-BFGS evaluations with W=q², then 3,000/3,300/2,400 and 4,400/5,400 signed evaluations. [Local][local] prices ‖WY‖², localization and signed slack. [Transport][transport] already maps the inverse row kernel through the angular chart. [Integrated][integrated] differentiates the squared incoming amplitude and the response norm. It cools every angle with a **sensitivity-dependent**, eighth-power ramp, then hardens at 2/12/72. Calling this Cartesian Adam, absent flatness or uniform rounding gives the wrong diagnosis.

| #48 event, same 13 private groups | e₂ | Increment from previous line |
|---|---:|---:|
| Signed deep continuous, C=33 | 10.47966 | — |
| Periodic path, raw snap | 18.64840 | +8.16874 |
| Priced weight-only step | 18.67068 | +0.02228 |
| Eight [beam rounds][moves] | 18.54847 | −0.12220 |
| Drop 33→32 and refit | 19.37541 | +0.82694 |
| Joint offset and one-body choice | 19.37473 | −0.00068 |
| [Paired compiler syndromes][cx] | 19.67192 | +0.29719 |
| Final [joint constrained polish][blend] | 19.93700 | +0.26508 |

The reported +9.46 is 19.937−10.480 across **different C, directions and constraints**. The matched C=33 beam change is +8.069, or √(18.54847²−10.47966²)=15.304 as a descriptive quadrature difference. These differences are not orthogonal noise measurements. The signed solves optimize a target tilted by about 0.0021 Ha along the density outer product. The official residual must be recomputed against unmodified M. On #48, the pre-compiler coefficient step had e₁ 20.055 at price .08 and 18.922 at .03. The code at cx13b raised e₁ to 20.466 before [one-body repair][ref12]. A separate [water-fill run][wf] ended at 34.469 after its beam.

**Coupling existed, but its timing was incomplete.** [adjust][adjust] solves offsets, restores the gap and copies the adjusted weights back every tenth stage. The contemporaneous one-body rows are continuous eigenvectors, so e₁ ≈ 0 by construction. The integer assignment risk and actual code defects are invisible there. [joint12.py][joint] later optimizes exact spectrum, assignment, gap, e₁, e₂ and ℓ₁ on a fixed grid. Its target deliberately consumes chemical slack. A new run needs the integer one-body test and a gauge-invariant multiplier feasibility test earlier.

**Concrete wasted work.** [solve.py][solver] zeroes history at every call and at the start of each 120-evaluation block resets the trial to the base. This re-evaluates an unchanged point on block boundaries. It explicitly synchronizes every 24 replays and at block ends. At steps below 10⁻⁵ even a finite uphill trial can pass. In [moves.py][moves], one winner per physical row survives the initial screen, and `un[ii]<0` rejects a compensating uphill partner. It builds a dense interaction matrix and transfers it to the CPU. The FP64 atomic recheck is worth preserving. The #48 beam bought only 0.00809 after round 2. Stopping, re-estimating directions and spending those evaluations on an earlier grid decision is testable. I have no hardware profile attributing latency to any one kernel.

**Opus evidence.** The [source][opus] has matrix-free damped Gauss–Newton, truncated CG, stiff-first locks, re-locking and an integer one-body solve. On the same cold43 decoder, the logged [starter tree][starter], [pooled tree][pooled] and [seed-5 tree][seed5] reached 27.774, 23.413 and 25.495 in 3,444, 2,975 and 2,921 CG products. The pooled run beats #43's grid yet remains above 20. A [Newton correction][newton] used 729 additional products for 17.879→17.852. These are different budgets. I excluded unfilled dossier placeholders and did not execute that trainer.

## 2. A stronger early rejection test for λ_eff

Use the [official definitions][math]. Pack symmetric matrices isometrically with √2 off diagonal. Z has distinct rows pᵢ=pack(uᵢuᵢᵀ), Zᵣ gathers rows via the fixed incidence. Yᵣ=Wᵣᵀ Zᵣ, Y stacks the groups, and E=YᵀY−M. For column sums s, stored b=H2_I, offset o=b−s and column ℓ=‖w‖₁, let H=A−unpack(Yᵀo). The fixed shift gives g₀=−559.1324731485038. Write g for the gap, m=3.914898 and H₊ for the positive spectral part.

```text
g = g₀ + 2 tr(−H)₊ + ‖o‖²/2
Λ = ‖H‖_* + Σ(ℓ+|b|)²/4
2Λ−g = −g₀ + 2 tr H₊ + Σ[(ℓ²−s²)/2 + ℓ |b| + s b]
λ_eff² = g(2Λ−g).
```

At g=3.91491 the total excess over −g₀ may be only **3.201374**. The last term is nonnegative. At fixed offsets and common copy rotations it is at least 2Σ(Wᵣbᵣ)₊ by the triangle inequality. Here is a stronger bound on the other term.

### A PSD correction to the absolute Gram bound

For each group let K=WWᵀ and T=|W||W|ᵀ, with elementwise absolute values. Then T is PSD, T≥|K| entrywise and diag T=diag |K|. For any PSD matrix B with **off-diagonal** entries ≤1,

```text
Σᵢⱼ (T−|K|)ᵢⱼ ≥ ⟨B,T−|K|⟩ ≥ −⟨B,|K|⟩.
Bcore = Σgroups { Σᵢⱼ (−Kᵢⱼ)₊ + max(0,−⟨B,|K|⟩)/2 }
      ≤ Σcolumns (ℓ²−s²)/2.
```

Choose B proportional to the negative-eigenspace projector of |K|, scaled to maximum positive off-diagonal 1−10⁻⁹. This exploits the fact that entrywise absolute value need not preserve PSD. For the release, the entrywise term is 0.729643 and the correction adds 0.157643. The entire inequality survives any change of copy basis.

### Eliminate all offsets simultaneously

Let c=−g₀+Bcore. For 0<τ≤c/m and g≥m, expand the product and drop nonnegative terms to obtain

```text
λ_eff² ≥ m [ c + 2 tr H₊ + τ(g−m) ].
For every symmetric D with −2I ⪯ D ⪯ (2/τ)I,
2 tr H₊ + 2τ tr(−H)₊ ≥ τ⟨D,H⟩.
Minimizing over o by completing the square gives
η(D,τ) = τ [g₀−m + ⟨D,A⟩ − ‖Y pack(D)‖²/2].
Thus λ_eff ≥ √{m [ −g₀ + Bcore + η(D,τ) ]}.
```

The square-root form is used for a positive right-hand radicand. The feasible witness suffices regardless of convergence. The maximizing iteration projects D + (A−unpack(YᵀY pack(D)))/‖Y‖₂² onto the eigenvalue box, with acceleration and an inward margin of 10⁻¹⁰. Only projected points are used. The relaxed norm depends on YᵀY alone. [dual_certificate.py][dual] produced [witnesses][witness]. [core_bound.py][core] recomputes Y pack(D) as the sum of w times uᵀDu with independently decoded words. It checks the matrix inequalities, matching hashes and the scalar bound. These are numerical witnesses in FP64, without directed-rounding interval certification.

| Historical endpoint | Bcore | τ | η | Rotation-only lower λ | Any offsets + rotations lower λ |
|---|---:|---:|---:|---:|---:|
| #37 C45 | 0.35651 | 8 | 2.15192 | 46.91711 | 46.89101 |
| #43 C45 | 0.63059 | 8 | 2.17998 | 46.93634 | 46.90362 |
| #43 C48 | 0.62375 | 142 | 20.97718 | 48.33238 | **47.68136** |
| #48 C32 before compiler | 1.06348 | 8 | 2.35648 | 46.96017 | **46.92905** |
| #48 C32 released | 0.88729 | 8 | 2.46197 | 46.95104 | **46.92610** |

A lower bound below 46.92 leaves the question open. A bound above 46.92 eliminates a **fixed** set of group cores and projectors. For #48 release the offset dual with just the entrywise bound gives 46.91952. The PSD correction changes the decision. In training, freeze feasible witnesses for a short block. The active correction has W gradient `[(1−B) ⊙ sign(K) − 11ᵀ] W`, with 1 the all-ones matrix inside the elementwise expression. The η gradient in Y is −τ(Yd)dᵀ for d=pack(D). Recompute witnesses, the true nonsmooth multiplier and the exact assignment before accepting an endpoint. This is an inexpensive warning signal even if full λ minimization is deferred.


## 3. Continuous and discrete solvers

### Exact local projection and how to use it

For block r hold **all other** groups fixed. Form thin rank-revealing Zᵣᵀ=QR and T=M−Σ_{s≠r}YₛᵀYₛ. Orthogonal decomposition separates an irreducible off-span part and ‖QᵀTQ−RWᵣWᵣᵀRᵀ‖². If QᵀTQ=V diag(d) Vᵀ, then

```text
Wᵣ = R† V_C diag(√max(d_C,0)) O,     O orthogonal.
```

Take the C **largest algebraic** eigenvalues. In rank-deficient cases collapse duplicate rows or take the thin SVD and work in the supported space. Choose O by Procrustes against the current factor before pricing the true ℓ₁ cost. With fixed U the full objective has cross-group products, so one sweep gives exact block minimizers and no global W*(U). The rank constraints are nonconvex. A repeated eigenvalue at the cutoff can make the reduced objective nonsmooth. The envelope derivative for a stationary profiled fit does not justify dropping ∂W*/∂U at a loose solve. My implementation takes explicit joint steps between block sweeps. In the priced phase accept a spectral proposal only after evaluating all terms.

Let L=‖E‖²/4, G=YE. Then ∇Wᵣ=ZᵣGᵣᵀ and ∇Z is the scatter-sum of WᵣGᵣ. The sphere gradient is 2(I−uᵢuᵢᵀ) unpack(∇Zᵢ)uᵢ. Normalize u+δu, project new secants to the destination tangent and retain a short history. The CPU implementation keeps older secants in the embedding, projecting the final direction. It is an approximation to transporting all old pairs. For a full transport use the same tangent projection on every pair and redo the curvature test.

For the coupled inverse metric, let Pᵣ=(ZᵣZᵣᵀ+0.004I)⁻¹, Hᵣ=(YᵣYᵣᵀ+εI)⁻¹. A tangent induces dZ. The compensating weight step Cᵣ(du)=Pᵣ Zᵣ dZᵣᵀ Wᵣ removes its within-group component. Apply the symmetric change of variables to the preconditioner.

```text
g̃u = gu − C* gw
du = project[ (K + ridge)⁻¹ project(g̃u) / 2 ]
dwᵣ = Pᵣ gwᵣ Hᵣ − Cᵣ(du)
Kᵢⱼ = (aᵢ·aⱼ)(uᵢ·uⱼ),   aᵢ = Σᵣ (Σ_{b mapped to i} Wᵣ[b,:]) Yᵣ .
```

The result preconditions a joint solve. It omits terms of the exact GN matrix. Add .012 Kᵢᵢ+.0001 mean(diag K)+ε² on the row diagonal. Refresh every 40 accepted steps in the proxy, keep 12 pairs, and take Armijo retries ×0.25. For the chart, insert the orthogonal tangent basis before/after this solve and apply m/(m²+.002²) on both sides. Floor the denominator at zero parents and never divide by an actual zero. When most angles are locked I use the cheaper row metric. It wins the measured equal-time locking comparison.

For matrix-free GN, δYᵣ=δWᵣᵀZᵣ+WᵣᵀδZᵣ. Replace G by (YδYᵀ)Y+(YYᵀ)δY and use the same pullback. This is the GN action for L. Zero locked directions on both sides, damp, truncate PCG after 30 products, and compare actual improvement with −gᵀd−dᵀBd/2. [gn.py][gn] tests the JVP, symmetry and curvature identity. The measured defects were 2.2×10⁻¹¹ relative, 2.1×10⁻¹⁴ absolute and 1.1×10⁻¹³ absolute.

### Quantization geometry and what to penalize

A legal common tree orthogonalizes the angular tangents vᵢₑ, with ‖vᵢₑ‖²=mᵢₑ² for incoming amplitude m. The exact fixed-weight diagonal of the squared residual Jacobian is

```text
hᵢₑ = 4 ‖aᵢ‖² mᵢₑ² + 8 (vᵢₑᵀ unpack(aᵢ) uᵢ)².
```

Sum shared responses **before** squaring. For the leading term Σₑmᵢₑ²=Σₚ depthₚ uᵢₚ², so penalize γ Σᵢ‖aᵢ‖² Σₚ depthₚ uᵢₚ². The derivative includes W through a and Y, and u through the subtree mass. This is the isotropic part of a diagonal noise model. Its Δ²/12 interpretation assumes independent local rounding. It is a proxy for grid robustness. A bound on the final integer residual requires a separate calculation.

For the unrestricted projector lower bound compute Π=Zᵀ(ZZᵀ)†Z on **unique** rows. Then e_out²=‖M−ΠMΠ‖² and on a fixed full-row-rank stratum ∂e_out²/∂Z=−4(ZZᵀ)⁻¹ZMΠM(I−Π). [algebra.py][algebra] measured a directional derivative defect of 4.30×10⁻¹¹. Use this quantity primarily as a screen after a proposed hard update. A 20% all-step auxiliary term consumed many dense projections and lost in the reduced ablation.

For Δ=π/64, the baseline periodic term is Σᵢₑ ‖aᵢ‖² mᵢₑ² h̃ᵢₑ sin²(64θᵢₑ)/64². At a stage boundary freeze h̃=clip(.008 min(15,‖a‖ |m|/τ)^8,10⁻⁸,2). Differentiate the remaining factors exactly. Lower τ from .94 through .048 to .0007, then h̃=2,12,72. On an allowed residue q≡r mod 2ᵏ, use ω=64/2ᵏ and sin²(ω(θ−rΔ))/ω². Once a whole Boolean code is mandatory, its shared discrete center replaces independent residue choices.

### Exact cheap candidates versus exact weight minimization

For one unique direction changing by packed δp, define tᵣ as the summed coefficient row in group r. With weights fixed, ΔM̂=aᵀδp+δpᵀa+Σ‖tᵣ‖²δpᵀδp. This has rank at most two regardless of the number of occurrences. With compensation, consider one occurrence j in a group and choose t=δp Zᵀ(ZZᵀ+ρI)⁻¹. Then

```text
W′ = (I+eⱼ t)⁻ᵀ W = W − tᵀ W[j,:]/(1+tⱼ)
d  = (δp−t Z)/(1+tⱼ)
Y′ = Y + W[j,:]ᵀ d
v  = W[j,:] Y + ‖W[j,:]‖² d / 2
D  = dᵀv + vᵀd .
```

Those are exact identities for the proposed W′, even with a ridge. They do not prove that W′ globally minimizes anything. Reject 1+tⱼ≤.25 in the screen. Sum D over all groups for an ID, then evaluate 2⟨E,ΣD⟩+‖ΣD‖². Two disjoint group sets give exact pair interactions 4Σ[(d·d′)(v·v′)+(d·v′)(v·d′)]. Keep positive-cost singles for the pair search. For shared groups gather k edits in J, use W′=W−Tᵀ(I+JᵀTᵀ)⁻¹JᵀW for Z′=(I+JT)Z+F, and recompute the full trial. Here J has the affected coordinate columns. Summing separately compensated edits in the same group loses the inverse coupling.

There is also a genuine **rank-two change of the conditional eigenproblem**. Remove the old projector j, orthonormalize the remaining span as Q₀ and diagonalize Q₀ᵀTQ₀ once. The replacement's normalized innovation v against Q₀ appends a row and column (Q₀ᵀTv, vᵀTv). Only that border changes. Diagonalize the small arrowhead, keep its top C positive part and triangular-solve for W. The minimizing factor can change in all columns. The CPU check compared 24 such replacements against separate complete QR solutions, obtaining rank two each time, maximum eigenvalue error 2.67×10⁻¹⁵ and maximum core disagreement 7.59×10⁻¹⁴. Use this for finalists, refreshing T when another affected group changes. The common subspace and T can be cached only while those other groups are fixed.

## 4. Controlled CPU evidence

[chemdata.py][data] streams checked FCIDUMP records, preserves the verifier's float32 rounding on two-electron values and the symmetry matrix, and accumulates the unshifted one-body contraction before shifting. The isometric 2,926-pair norm was 12.1841849780011 Ha. The first 24 orbitals give 300 pairs, norm 6.631208627599 Ha. Use six groups, 40 slots, C=15 and every unordered pair of groups sharing exactly eight rows, hence 120 distinct directions. The proxy reproduces the complete pair-incidence problem from the older council. It does not imitate the exact four-way shear graph, the full spectrum, or the physical one-body/gap constraints. Its absolute mHa are **not transferable** to FeMoCo76.

All arms share the same cold rank-90 spectral root, 20 polar quartimax iterations, balanced group assignment and joint ray selection per seed. The 120-row tree uses pooled sensitivity Huffman splits. CPU time is Windows process time on one BLAS thread. Timed runs count retries, refits and preconditioners. Initializer and end-of-run measurement are outside the budget. The shared machine changes how many evaluations fit in a time window. I also ran a fixed-evaluation replay. There are three starts, no confidence-interval or global-optimality claim.

### 4.1 Continuous · 8 CPU seconds per arm per start

[Full log][contjson] · risk is the independent isotropic RMS at seven bits using the common starting tree. Snap has no refit.

| Method | Seed 42 | 8731 | 5507 | Median | Median e_out | RMS risk | Snap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normalized Cartesian Adam, cosine .008/.004 | 46.31 | 38.83 | 40.23 | 40.23 | 28.22 | 325.59 | 306.38 |
| Row-preconditioned joint L-BFGS | 31.68 | 29.25 | 29.28 | 29.28 | 20.89 | 305.15 | 322.81 |
| Coupled inverse, ten restarts | 33.16 | 30.34 | 29.39 | 30.34 | 21.58 | 468.72 | 444.85 |
| Coupled + ten exact cyclic sweeps | 30.72 | 28.42 | 29.37 | 29.37 | 20.67 | 467.68 | 464.55 |
| Same, C=18→15 | 29.06 | 30.03 | 29.10 | **29.10** | 20.67 | 423.85 | 419.47 |
| Same continuation + flatness | 30.77 | 30.79 | 29.99 | 30.77 | 21.52 | 281.94 | 278.75 |
| Target C + flatness | 31.43 | 29.41 | 30.56 | 30.56 | 21.22 | 282.29 | **278.48** |

The target-C coupled solver starts each tenth with one exact sweep. The higher-C arm gets an additional expansion sweep inside the budget, then cuts after three tenths and immediately refits. The flatness coefficient is 2×10⁻⁶ · .35^floor(k/3) at tenth k, ε=10⁻⁴→2×10⁻⁵ halfway. The best median continuous improvement versus the row solver was only 0.18. Neither a blanket commitment to rank continuation nor a claim that the old GPU solver was missing second-order methods follows.

### 4.2 Seven bits · 10 CPU seconds per arm per start

All [primary arms][quantjson] start from the **same continuation + flatness** checkpoint per seed. Allocate 80% to 33 stages and 20% to integer search, except direct search, which gets the entire budget. Integer batches use 20 IDs, two tree-beam candidates and ±1 at the two best predicted coordinates, with exact compensated scoring. A sweep follows each six packets. All hard tables are decoded again in double precision. “Single” limits acceptance to one ID per packet, while “pair” permits any two with disjoint group sets. This is a reduced implementation of #48's mechanism. The historical solver had additional proposals and a different simultaneous-selection step.

| Grid method | 42 | 8731 | 5507 | Median | Median e_out |
|---|---:|---:|---:|---:|---:|
| Periodic + single | 53.60 | 49.10 | 50.43 | 50.43 | 39.23 |
| Stiff-first + block refit + single | 55.12 | 51.92 | 49.88 | 51.92 | 40.09 |
| Binary MSB→LSB prefix boxes + single | 87.04 | 79.49 | 81.31 | 81.31 | 60.51 |
| Nearest + direct compensated pairs | 73.32 | 68.72 | 68.62 | 68.72 | 51.27 |
| Stiff-first + block refit + pairs | 54.46 | 51.60 | 49.59 | 51.60 | 39.69 |
| Periodic + pairs | **53.02** | **48.52** | 50.08 | **50.08** | 39.06 |
| Stiff-first with coupled inverse + single | 57.33 | 54.14 | 50.04 | 54.14 | 42.09 |
| Freeze J=5 lane parity within locking | 76.93 | 75.31 | 72.16 | 75.31 | 59.71 |
| Impose the same parity family after locking | 247.34 | 287.66 | 233.23 | 247.34 | 229.02 |

The measured resolution of the process clock was 15.625 ms. The 27 arms consumed 270.156 CPU seconds in total. Stiffness order recomputes ‖a‖²m² on each stage and increases the cumulative fixed count geometrically from two to 2,760 with exact cyclic W updates. In the prefix arm the representative range is −64…63. Each stage chooses the half-bin containing the nearest integer and enforces a closed interval with integer endpoints for remaining bits. This is particularly brittle at carries and sign branches. No general theorem about alternative bit encodings follows. All unconstrained terminal searches may edit the final words.

The parity probe chooses a common LSB per lane per ID by incoming-mass weighted nearest-residue cost, constraining lanes 3 and 4 to even for padding. All subsequent five-lane differences have zero LSB. Both code arms use their last 20% for weight solves. Early assignment cuts the median by a factor of 3.28 versus late projection, yet still costs about 23 mHa relative to the unconstrained lock. The parity family is far weaker than a full 1,680-gate constraint.

[Matched 17-stage control][gnjson], common pair tail and same 10-second budget, gave GN **53.10 / 49.81 / 50.30** against L-BFGS **53.19 / 53.25 / 50.07**. GN used 1,454 / 1,602 / 1,685 matrix products. Median 50.30 versus 53.19 supports testing GN at difficult lock transitions. The difference between periodic + pairs at 50.08 and GN at 50.30 is too small to declare a reliable winner.


### 4.3 Two checks against selection bias

[matched.py][matched] and [control.py][control] gave every start 8 CPU seconds for continuous fitting, 33×36=1,188 periodic function/gradient calls, two exact sweeps, then 60 common candidate packets and ten sweeps for the tail. The cold starts have no imported numerical state. The “old penalties” control reimplements the five #48 signed-stage price, IPR, soft-|u| and unweighted response schedules with the same time proportions. It shares the proxy initializer, tree, QAT and reduced beam. It omits the positive-cone warmup, density tilt, native GPU graph and full-system offset and one-body stages. This isolates an optimizer package on a common proxy. No claim of reproducing an entire #48 run on CPU follows.

| 8-second fit → common grid and pair tail | 42 | 8731 | 5507 | Median | Median with single tail |
|---|---:|---:|---:|---:|---:|
| [Old penalties][controljson] | 51.647 | **48.482** | 50.203 | 50.203 | 50.223 |
| [Target C, cyclic projection][matchjson] | 52.759 | 52.601 | 59.224 | 52.759 | 52.779 |
| Rank continuation + flatness | 53.928 | 49.151 | 50.405 | 50.405 | 50.453 |
| Target C + flatness | **50.340** | 48.760 | **48.475** | **48.760** | 48.785 |
| Target C + flatness + .20 e_out²/4 | 53.493 | 48.832 | 54.821 | 53.493 | 53.499 |

Of the nine original matched single-versus-pair tails, all nine improved, by a median **0.0213**. Across 540 packets the solver accepted 532 pairs, 22 containing a move with positive standalone cost. Maximum absolute rank-update defect against a fresh tensor was 5.96×10⁻¹⁸ Ha² or less. Aggregate tail CPU times were 14.95 s single, 15.48 s pair. The fixed candidate counts and the independent timed comparison both matter. The larger gain comes from conditioning the trajectory before snap.

I repeated the principal comparison at [equal CPU time][headjson] with 8 seconds for the saved continuous fits and 10 seconds for periodic + pairs. Old penalties gave **52.385 / 48.422 / 50.351**. Target C with tree-weighted flatness gave **51.631 / 48.997 / 48.385**, median 48.997 versus 50.351, a 2.69% reduction in medians. It lost seed 8731 under both protocols. This small, selected study supports a first production test. It cannot prove a speedup or an accuracy win on 76 orbitals.

## 5. Put the circuit in the optimization

### A reverse-safe 1,680-product budget

[codebook.py][code] implements a truth-table experiment with an explicit schedule. The [results][codejson] use the first 1,024 rows of the **independently cold** #48 release as a stress fixture, kept separate from every optimizer input. This prefix is neither a tied fit nor a chemically meaningful regrouping. I tested reconstruction on every address of the three quotient layouts in both traversal directions. The integer counts are constructive upper budgets from the following gate identities. No KMB or simulator run was made.

1. For 26 groups shear the high-five-bit field q=a>>7 by q XOR 24·(parity(7&q) AND parity(25&q)), then eliminate the pivots of 902 and 3452 and keep bits 0…8 and 10. Keep the two spectator bits live and undo the map afterward. The shear uses one CCX each way. The other masks are linear. [The earlier map proof][archA] provides the reversible wiring. This audit recounted 277,718 / 170,876 / 178,014 ordered pairs. The 26-group ID multiplicities are 2 / 178 / 128 / 640 for one through four occurrences. **Mask 1928 has four within-group duplicates** in zero-based group 7. Physical addresses 968…971 coincide with 1088…1091. Sum the four coefficient pairs before QR, retain one effective coefficient per ID and allow one physical occurrence to have weight zero. This preserves the group and the loader. No one-body slots collide.
2. Propagate child signs toward the root in reverse topological order. For child sign bits l,r replace q by ((−1)^(l XOR r)q +64l) mod 128, pass its top bit to the parent and keep the bottom six. This leaves an irrelevant whole-row sign. A sign edit can reflect lower bits, so canonicalize **before** fitting the code. Test actual projectors. All sign lanes can now remain zero.
3. Split each 10-bit ID into 5+5. Cache the 26 nonlinear square-free monomials of each half in inclusion order, one product each. Together with address wires and constants they span every function of each half. There are 63 independent pure functions over time. One product (a(H) XOR d(L)) AND (c(H) XOR b(L)) gives a(H)b(L) XOR c(H)d(L) after removing ac and bd using the pure basis. Two scratch wires form the controls. Conjugate one target with CNOTs to fan the product into any nonempty payload subset. Reverse the controls. Erase cached monomials in reverse order by HMR with an outcome-controlled CZ on the two still-live parents. Its measurement phase and repair have equal exponents, so they cancel for either outcome. This price assumes that reversible implementation and the existing cost convention. The Boolean test checks the product identity, table membership and endpoints. It does not simulate measurement phases.
4. **J=7.** Number the eleven batches 0…10. Assign a new set of 51 mixed functions to each k<10, and 66 to the last. For the leading five lanes represent the XOR transition in pure + current + previous mixed functions. For the last two lanes represent **absolute** words using pure + current only, so their transitions fit the same union. Batch 10 clears them exactly. Pay 51 + 9×102 + 117 = 1,086 mixed products, 11×52 cache products and 22 wrapper gates. Total 1,680, at most 12+49+52+2=115 wires. Caches are rebuilt every invocation. Reuse here is between output columns of one invocation.
5. **J=5.** Fifteen full batches. Use independent deltas with 58 mixed functions each, no boundary dependencies. Pay 15(52+58+2)=1,680, at most 101 wires. For any table in either code, XORing the same transition in reverse restores its exact predecessor and finally zero. No reliance on a forward-only overwrite.

To generate real test functions, remove the first row and column of a desired bit matrix by XOR, factor its residual over GF(2), rotate the rank factors by invertible binary elimination and pack two outer products per mixed gate. Use spare mixed functions for additional rank. Verify that restriction to the 76 one-body IDs has row rank 76. Interpolate each remaining output by prioritizing those IDs, then high incoming mass. Check the entire transition against the span again. I anchored 34 full bit-5 columns in the J=7 construction and 45 in J=5. All 76 canonical one-body rows survived, with zero padding and valid forward/reverse XOR endpoints. The J=7 transition ranks were 114, nine times 165 and 180. J=5 obtained 121 throughout. The six-bit two-body word equality rates were just **9.76% / 7.13%**, median projector overlaps **0.00789 / 0.01085**. The fitness of these planted tables is unacceptable.

[Official preparation arithmetic][costs] and the [resource formula][verifier] give the following at λ_eff=46.92. The strict cap is the largest integer c with λ_eff Q(H+2c)<195,000,000. It includes both shear gates per invocation where applicable.

| R/C, J | H | Q | Constructed budget c | Strict cap | Conditional score |
|---|---:|---:|---:|---:|---:|
| 26/16, 7 | 6517 | 420 | 1680 | 1689 | 194,640,113 |
| 26/16, 5 | 6517 | 406 | 1680 | 1859 | 188,152,109 |
| 13/32, 7 | 6517 | 419 | 1658 | 1700 | 193,311,667 |
| 13/32, 5 | 6517 | 405 | 1650 | 1872 | 186,548,524 |
| 14/30, 7 | 6552 | 419 | 1658 | 1683 | 193,999,749 |
| 14/30, 5 | 6552 | 405 | 1650 | 1854 | 187,213,615 |

### Training against this code

I favor J=7 first for its larger transition span, with J=5 as the cheaper fixed control. A rank count cannot predict a chemical pass. A binary rank penalty on absolute columns is also a poor representation of paid mixed products. Use the actual 5+5 function matrices, or an independently measured cheaper synthesis of the same words, in the loss.

* Keep one code state per **quotient ID**, one global tree, and the 76 one-body codes in the same solve. Do not initialize with the stress fixture. Build initial high-plane factors from the current cold continuous pilot. Use only a few hard lane equalities first. Measure the integer distortion from each additional paid constraint.
* At cooling stage k, let Bₖ contain the available Boolean functions. The optimization variables are the factors of mixed functions and the binary output masks Cₖ. Actual words are the prefix XOR of Bₖ Cₖ for full lanes, or absolute words for the last two J=7 lanes. For fixed functions, enforce one-body equations by elimination and parameterize their nullspace. Prioritize inconsistent two-body equations by predicted loss, using gradient × wrapped angular displacement plus half the conditional curvature times its square. Periodically re-solve **jointly** for one-body codes. When V changes, rank 76 permits new one-body payloads, but doing so perturbs other IDs. Price those changes too.
* Use a split continuous/discrete objective F_chem + Σ ρᵢₑ wrap(θᵢₑ−Δqᵢₑ+uᵢₑ)²/2 with an actual code-feasible q. Start ρ relative to local GN stiffness at 10⁻⁴ and geometrically raise the median ratio to 1, then 4,16,64 on the last passes. Rescale the scaled dual when ρ changes. Limit each accepted dual change to 0.25 grid steps, reset after a basis change and retain the best feasible hard table. These parameters are proposed. The full Boolean split was not validated by the parity probe.
* Alternate continuous L-BFGS, masked GN, exact conditional weight sweeps, and discrete code updates. Search the nullspace by toggling one or two masks, then replace one rank-two function, using cheap lower-plane residuals to propose changes. Account for all later batches touched by an XOR delta. Score the actual changed projector rows together. The single-row fast formula is for sparse support. Use a blocked rebuild when a function has dense support. Keep the checked gate sum ≤1,680 for the final dictionary. Temporarily larger dictionaries are continuation variables only. Delete a product after all affected transitions pass a hard refit.
* Prefer setting an internal word exactly to a multiple of 32 when a weak branch can disappear. A sine child vanishes at q mod 64=0, a cosine child at q mod 64=32. Its descendants are free until that parent changes. Track this structurally with integer tests and restore their constraints on reactivation. The #48 release had 3,915 such descendants out of 129,525 total words, including one-body. The earlier [post-hoc completion][archA] at 10% of independent noise had an unrestricted e_out of 40.174. That observation and the current parity experiment argue for enforcing the actual code during training. Neither predicts success with the full code.

**Falsifier.** Use the same cold route without any code as a reference. If that hard route already misses, diagnose the chemical fit first. On a constrained route, project just one added set of equations at a time. If the measured e_out of a fixed completion exceeds 19.90, retire that completion before weight-only polishing. If every near-budget completion fails on e_out, spend engineering time on adaptive joint function selection or a different loader, and hold back any claim of a sub-195M path.


## 6. The engine I would implement

1. **Cold input.** Verify the two pinned files. Use the fixed shifts only. Generate a rank-RC spectral root, apply 20 orthogonal polar quartimax updates to concentrate per-orbital squared row mass, and cluster the resulting factor profiles into equally sized groups. Maximize Σᵣₛ |IDsᵣ∩IDsₛ| · cos(profileπ(r),profileπ(s)) by deterministic pair swaps. For a shared ID, pool candidate eigenrays across its incident groups and select high joint projection energy with near-collinear exclusions inside each group. Fit initial W by ridge regression to the grouped factors. Initialize the 26-group shear tied from step zero. Use masks 1856 and 1928 and the 9/127/45 control for equal-time comparisons. The proxy uses the simpler complete pair graph. The production clustering and swaps are proposals.
2. **Continuous.** Ten blocks of up to 600 accepted steps. Keep C=16 on the main path, do one conditional sweep at the start of each block, ε and γ as in section 4.1, recomputing the true gradient of the sensitivity. Refresh the metric every 64 accepted steps, reset history after a sweep or changed penalty, keep it across unchanged graph chunks. Train on unmodified M. Evaluate the spectral offset and invariant slack every 256 accepted steps. If the bound exceeds 46.92, activate its gradient to change the core. For any auxiliary loss normalize its first gradient to 5% of the main gradient and cap its norm at 20% during the accuracy phase. Keep the lowest actual hard loss among feasible points. Replay one C=18→16 branch only on a stalled initialization, using 30% of its budget before the cut and testing the rank drop explicitly.
3. **Grid.** Every 512 accepted steps check a small hard pilot including offsets. Prefer continuous e₂≤12.7 and e_out≤7.5 as promotion heuristics. At 15.0 only 13.077 remains in quadrature. A poor inequality is a risk, whereas e_out over threshold excludes that fixed table. Start the compiler constraints before the long path. Use 96+3 periodic stages of at most 209 trials, keeping two integer elites around the current center. Every eighth stage and whenever a mask changes run a full hard trial. Use three to six GN corrections of at most 30 PCG products for the highest-risk transitions, with a second-stage unlock of the softest 20% only if the previous hard error improves by ≥0.05. Re-evaluate the coded and uncoded routes at equal elapsed time. The 96-stage production allocation is based on historical runs. The proxy used 33 stages.
4. **Couple one-body and gap while they can still affect the grid.** For current Y obtain an offset seed by projecting the spectral dual of min g onto 0⪯D⪯2I, with o=−Y pack(D). Track signed-column cost as in section 2. Let H=V diag(h)Vᵀ. Use the decoded integer rows vᵢ and the exact assignment π maximizing Σ |vᵢᵀ V_{π(i)}|. Minimize e₁=‖F₁‖ with F₁=Σ h_{π(i)}vᵢvᵢᵀ−H. On a fixed simple-eigenvalue, fixed-assignment region, the H gradient of e₁²/2 is V diag((vᵢᵀF₁vᵢ)_{π⁻¹}) Vᵀ−F₁. Pull it through δH=−unpack(δYᵀo+Yᵀδo). Include the v gradient 2h_{π(i)}F₁vᵢ through the tree. Recompute the assignment after each proposed change, check the best rival by forbidding matched edges near degeneracy, and backtrack or rebuild the local model on a branch change. At zero eigenvalues treat the sign as an active set. Do not divide by tiny eigenvalue gaps.
5. **Constrained finish.** Minimize λ² subject to e₁,e₂≤.01985 Ha, g≥3.91491 and λ≤46.92. Add an inequality to the active set on violation or near contact. Reserve the actual acceptance cutoff e₁,e₂<.01990 Ha. Use a scaled SQP normal correction −Jᵀ(JJᵀ)†r on active rows, project the L-BFGS direction into the nullspace, and re-evaluate the nonsmooth exact constraints. If the gap optimum is too high, move W and the directions. If below the floor, solve a bracketed one-dimensional offset or coefficient correction with fresh diagonalization. Never force equality by clipping the reported gap. Rotate (W,o) together per group to reduce ℓ₁, then try orthant-restricted steps with zero coefficients allowed. At fixed U, W→WO and o→Oᵀo preserve YᵀY, Yᵀo and ‖o‖². They cannot change section 2's lower bound.
6. **Stopping and certification.** Stop a continuous block after three complete 256-step checks with <0.01 mHa improvement and relative preconditioned gradient norm ‖g‖_P/‖g_start‖_P<10⁻⁴, or its stated cap. Use a refreshed common metric for the ratio. An unpriced sweep is converged for scheduling purposes after three decreases <0.001 mHa, maximum 20 sweeps. Stop pair polishing after two complete sweeps with no accepted move improving by >10⁻¹³ Ha, or eight sweeps. Reject nonfinite states and restore the best true checkpoint after a failed line search. For release check finite values, every word 0…127, legal shared tree, shifts, assignment, e₁/e₂, g>3.914898, Λ>49, 0<g≤2Λ, radicand and λ, all forward and reverse endpoints, scratch, phase, width ≤128 and measured pass cost. Only a later authorized build and the unmodified verifier can certify a submission. Neither is part of this CPU investigation.

## 7. RTX 5050 implementation contract

**Precision.** Treat 15 TFLOP/s FP32 and 1/64 of that for FP64 as supplied planning assumptions. Disable TF32 and reduced-precision reductions for residual and solver GEMMs. Store angle words as uint8 and map IDs as int32. Precompute the 128 sine/cosine values in FP64 for the exact path. FP32 suffices for trial projectors, grouped WᵀZ, gradient GEMMs, chart transport, PCG, L-BFGS history and proposal screening. Use pairwise FP64 scalar reductions for line slopes, norms, predicted gain and curvature, with compensated FP32 partial sums in custom reductions if needed. Retain the checked FP64 reference, an FP64 residual anchor and copy of its Y. Use FP64 for QR and rank checks, integer comparisons for duplicates, small eigensystems, exact angular finalist decoding, offsets, gap, assignment and final acceptance. The assignment is a small synchronized CPU Hungarian solve at checkpoints unless a tested device implementation is available.

**Residual stability.** At an anchor store E₀=Y₀ᵀY₀−M. For a local trial form δ=Y−Y₀ and X=δᵀ(Y₀+δ/2), E=E₀+X+Xᵀ. Form δ from factor differences when cancellation is severe, using ΔWᵀZ + W₀ᵀΔZ and Δp=pack(Δu u₀ᵀ+u₀Δuᵀ+ΔuΔuᵀ). Avoid subtracting two separately rounded FP32 roots when close to acceptance. Refresh the anchor every 64 accepted trials, after a weight sweep, on ‖δ‖_F>0.02‖Y₀‖_F, or if a sampled exact residual differs by >0.001 mHa. Recheck every accepted integer packet and every promotion in FP64. For a 24-orbital perturbation with δ-entry σ=10⁻⁴, the CPU tensor discrepancy was 0.001303 mHa for direct FP32 subtraction versus 0.00000222 for anchoring. This test supplied δ before casting. It excludes error in constructing δ and is not a GPU result.

**Memory.** [resources.py][res] prices a single candidate with packed stride 2,944, orbital stride 80, 1,152 unique rows, 26×128 slots, capacity for 480 total copies and up to 48 per group in separately padded W buffers. Only a shape with RC≤480 is admitted to that arena. Use row-major Z[unique,pair], gathered Z[group,b,pair], Y[group,c,pair], W[group,b,c] and E[pair,pair]. Zero padding explicitly. Sort occurrence lists by unique ID and reduce up to four terms in deterministic order. Never construct a 76⁴ tensor, full Jacobian or occurrence-space inverse for tied rows.

| Allocation | MiB |
|---|---:|
| Three FP64 and three FP32 pair-square arrays | 297.56 |
| Three unique and three gathered FP32 projector banks | 150.94 |
| Six FP32 and two FP64 root banks | 53.91 |
| FP64 Z and group QR basis | 100.63 |
| Five unique-space and ten group-space square work arrays | 83.13 |
| L-BFGS 12 pairs + 12 vectors and eight GN vectors | 42.28 |
| Candidate tiles, up to 96 trials × four occurrences, 16 exact finalists | 37.38 |
| IDs, metrics, trees, masks, small products | 64.00 |
| Library scratch and graph/pool allowance | 832.00 |
| **Exact sum of specified allocations** | **1,661.8125** |

[Byte ledger][resjson] totals 1,742,536,704 bytes, leaving 2,946.1875 MiB inside 4.5 GiB. This is a layout budget. Driver context, allocator fragmentation, unseen library workspaces and other processes require device measurements. Set a hard 4.5 GiB allocation policy, preflight available memory and trim the candidate tile before growing history. Capture only stable shapes. Retain device-side Armijo and curvature checks in a graph, use a history ring, poll on block boundaries and leave QR/eigen checks and output promotion outside capture.

**Time per 1,000.** The actual laptop logs constrain first estimates. Dividing wall time by scheduled evaluations, [#48][48log] had 37.74/7,600 = **4.966 s/1,000** in the cone phase, (64.0+71.1)/18,500 = **7.303** for the signed phases and 148.7/(99×209) = **7.187** for periodic stages. [#43][i1] had 217.1/(90×201) = **12.001**. These include retries and some reporting or joint work, exclude setup outside each timer, and are not accepted-step timings. The #48 beam reserved a peak 1,440,743,424 bytes in that log.

For a 416-copy grouped evaluation at p=2,926 the dominant unpadded dense count is 4 RC p² + 6 RC B p = **15,173,814,656 FLOPs**, counting multiply-add as two. A residual anchor adds 2 RC p²=7,123,148,032 FP64 FLOPs for its main GEMM. At the assumed peaks the FP32-only arithmetic floor is about 1.012 s/1,000 before overhead. With sustained FP32/FP64 rates in TFLOP/s and 16 anchors,

```text
seconds per 1,000 ≈ 15.173814656/r32 + 0.113970368512/r64 + overhead.
```

At r32/r64=4/.15 with 1.5 s overhead, 2.5/.10 with 2.5 s, and 1.6/.06 with 4 s this gives **6.05 / 9.71 / 15.38 s**. These scenarios exclude full spectral sweeps, expensive code updates and exact integer retries. A 6,000-evaluation screen plus 20,691 periodic trials costs roughly 259 s in the middle scenario before these additions and additional line-search trials. There is no exact measured runtime for an unwritten GPU engine. Record 200 warmups, then five synchronized CUDA-event blocks of 1,000 trials per mode. Log median, range, actual accepted steps, anchor count, solver and compiler time separately, peak reserved and free bytes, frequencies and software versions. Match the control by wall time and shadow the FP64 objective on the same initial conditions.

## 8. Round 2 challenges

**Fable.** Try to invalidate the PSD correction or eliminate the remaining looseness using the coupled offset term. Test whether a conditional stiffness based on the Schur complement of unlocked weights and angles predicts the *next hard* e₂ better than ‖a‖²m². Compare shared-ID gradients before and after the C cutoff. The strongest counterexample to my preferred path is seed 8731, where the old penalties win twice.

**Neon.** Attack the 51+51 mixed-function schedule, especially the two last padded lanes and the price of changing the 76 one-body equations. Supply a paid basis with a small weighted syndrome on the 948 two-body rows, exact padding and an e_out measurement. Check the four same-group collisions of mask 1928. Demonstrate that adaptive function selection can prevent the severe projector destruction in the current constructive test.

**For my own proposal.** Rerun the short cold screen on the full shear and both masks with the same clock, same graph alignment and held-out seeds. Reject the extra metric complexity if a cheaper row baseline wins on integer e₂ at comparable λ. The central open question is the intersection of a good tied grid, near-nonnegative cores and a low-cost code. None of the three separate measurements proves that intersection is nonempty.

## 9. Reproduction and limits

All new files are in the designated report and [scripts_astra][scripts]. Native Windows CPython 3.13.7, NumPy 2.4.4, one numerical thread, no GPU use, no WSL, no binary circuit generation, no Kaggle access and no process termination. The largest observed diagnostic process peak was **168,407,040 working-set bytes / 180,355,072 commit bytes** in the historical reconstruction. The numerical source paths for fitting and historical diagnostics are separate. No inherited array initializes a fit. The small saved NPZs are 24-orbital CPU checkpoints and mathematical witnesses.

[Input ledger][inputjson] · FCIDUMP `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd` · fixed shifts `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87`. The 24-orbital NPY digest is `aa7b1da629ef8da51f5746620b5aed8dd2962eadad13a21eb7fdb4034c6c1a97`. The [historical architecture notes][archA], [Neon’s earlier critique][archN] and [Fable’s earlier geometry][archF] were used as read-only background. No current-round peer report was consulted.

Run serially from the scripts directory. To preserve the timed evidence, rerun in a separate fresh copy of the scripts. Timed runs can change the iterates, seeded fixed-work comparisons replay from the saved CPU starts.

```powershell
python -B chemdata.py
python -B engine.py
python -B continuous.py 8
python -B quant.py 10
python -B matched.py
python -B control.py
python -B headtohead.py
python -B gn.py
python -B algebra.py
python -B ledger.py
python -B dual_certificate.py
python -B dual_certificate.py --check
python -B core_bound.py
python -B codebook.py
python -B resources.py
```

The historical reconstruction requires the five read-only cold endpoints listed in [ledger.json][ledgerjson]. The training experiments require only the two packaged inputs and the installed numerical libraries. [Solver source][engine] · [discrete source][disc] · [quantization source][qsrc] · [additional checks][algejson] · [numerical bounds][corejson].

**Decision.** Proceed to a bounded training pilot, with the normalization witness and a real circuit constraint from the first hard trial. Withhold an all-green claim until a single raw-derived candidate clears every gate.

[27]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_allgreen_brot7_tree_qat/METHOD.md
[35]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_signedw_allgreen_brot7/README.md
[37]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_doublecliff_wf_j6/release/METHOD.md
[prog]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_allgreen_brot7_tree_qat/progressive.py
[stage2]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_doublecliff_wf_j6/stage2.py
[43fin]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_cold_brot7_admm/logs/wsl-fin.log
[43clean]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_cold_brot7_admm/logs/clean.log
[43bound]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_cold_brot7_admm/logs/floorbest.log
[extended]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_cold_brot7_admm/src/extended.py
[unprice]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_cold_brot7_admm/src/unpriced.py
[i1]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave10_cold_brot7_admm/logs/i1.log
[48log]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/logs/baseline.log
[48cert]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/logs/cert-best.log
[screenlog]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/logs/screen.log
[recipe]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/release12.json
[screen]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/screen12.py
[init]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/initialize.py
[local]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/local.py
[transport]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/whiten.py
[integrated]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/integrated.py
[moves]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/moves.py
[cx]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/logs/cx13.log
[blend]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/logs/blend13.log
[ref12]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/refine12.py
[wf]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/logs/wf13.log
[adjust]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/adaptive.py
[joint]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/joint12.py
[solver]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_wave12_allgreen_b7_sub220m/src/solve.py
[opus]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_opus56_femoco_physics_basin/train_femoco_sub190m.py
[starter]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_opus56_femoco_physics_basin/logs/q-starter.log
[pooled]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_opus56_femoco_physics_basin/logs/q-pow43.log
[seed5]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_opus56_femoco_physics_basin/logs/q-seed5.log
[newton]: /D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_opus56_femoco_physics_basin/logs/newton-200.log
[math]: /D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py
[costs]: /D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/costs_prepare.py
[verifier]: /D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py
[archA]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem/ROUND2_CRITIQUE_ASTRA.md
[archN]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem/ROUND2_CRITIQUE_NEON.md
[archF]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem/ROUND1_FABLE.md
[scripts]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/
[ledger]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/ledger.py
[ledgerjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/ledger.json
[dual]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/dual_certificate.py
[witness]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/dual_witness.npz
[core]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/core_bound.py
[gn]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/gn.py
[algebra]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/algebra.py
[data]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/chemdata.py
[contjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/continuous.json
[quantjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/quant.json
[gnjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/gn.json
[matched]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/matched.py
[control]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/control.py
[controljson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/control.json
[matchjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/matched.json
[headjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/headtohead.json
[code]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/codebook.py
[codejson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/codebook.json
[res]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/resources.py
[resjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/resources.json
[inputjson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/input.json
[engine]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/engine.py
[disc]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/discrete.py
[qsrc]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/quant.py
[algejson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/algebra.json
[corejson]: /D:/tri-model-blitz/00-alphaevolve-arena/council_chem_trainer/scripts_astra/core_bound.json
