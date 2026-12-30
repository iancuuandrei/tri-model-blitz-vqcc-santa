<!-- SPDX-License-Identifier: Apache-2.0 -->
# R40 S2 · Can the next closing pay for the previous norm?

**Decision. No integration credit.** I tested releasing the 12-bit norm early, retaining its 6-bit child, and paying the missing signs through the point products and the next closing. A new identity moves all but one term of the half-word sign onto the existing point products. That term matters. The complete fallback costs **361 T per closing** against **338 T** in #76. The apparent **319 T** subtotal has two open signs. No result here changes the benchmark score.

**VERIFIED, isolated.** The coefficient identity holds on the native grids. A two-step obstruction applies even when the two steps use different quadratics. It excludes a free payment for every nonzero half mask in the local model below. Independently, all 63 nonzero masks of the discarded child have degree four.

**PROJECTED, conditional.** Even granting the child sign and the last edge for free, the fixed #76 grid allows at most **403.055 T** mean saving from the tested local repair family. A more permissive argument with a classical mask-dependent grid gives at most **499.001 T**. Both ceilings ignore the existing guard discount. Neither is a construction.

## What is paid already

**VERIFIED.** [field.py](field.py) reads the archived fused_crt_synthesis.py, #76 [npclose.py](../../source76/stack/code/npclose.py), [confluent_ext.py](../../source76/stack/code/confluent_ext.py), and text accounting members from the isolated evidence. [certificate.json](certificate.json) records the digests, node order, counts and per-edge witnesses.

For slot i let r = 34−i, f = X²+X+κ, α = t+θ with θ²=θ+2048. Work over F = GF(4096) modulo 0x1053 and K = F[α]. Entry at synthesis return is (A,D) with A=fE+P D, deg E < r, deg D ≤ r, P=p+qX. The closing sees a=A(α), d=D(α), returns P(α)=a inv₀(d) and recovers E on r scalar points. Its physical head basis is (p+tq,q). The next step starts with (D,E).

* The 660 forward products cost 27,720 T. The 594 dirty-target return products cost 24,948 T. These remain unchanged.
* The 33 unguarded closing bodies account for 11,154 T. Their split is 99+42+84+15+19+60+15+4. Only the last four are conditional. The original totals are 36,102 T return and 63,822 T both ways, static.
* The helper limit is 24 on top of 865 live qubits. The 13 environment wires are occupied. No stored head, arbitrary dirty pivot, or future zero is counted as a clean helper.
* [pair67.py](../../source76/pair67.py) supplies the converter border. The independent targets of [return_pass.py](../../source76/return_pass.py) are for reciprocal phases. Neither replaces a native synthesis closing. I used the actual 42-term point table, checked against google_terms.json and all 144 column products. No new credit is assigned to the global multiplication census, the old paired derivative construction, or a cache.

## Tested schedule

Let n=d·conj(d) in F, C=n⁶⁵ in GF(64), z=inv₀(C), w=inv₀(Norm₆→₃(C)). All products replacing a live word are written to clean space, swapped, then the old word is HMR measured. The old masks remain classical. CZ phases with one classical control cost zero T in this accounting.

| Operation | T | Peak helpers | Helpers left |
|---|---:|---:|---:|
| Y = conj(d) a, measure a | 99 | 24 | 0 |
| n from d | 42 | 12 | 12 |
| Two halves Y ← n⁶⁴ Y, measure old Y | 84 | 24 | 12 |
| Form C, measure n, pay n against d | 15 | 18 | 6 |
| fresh17(C, keep_w=True), retain C,z,w | 17 | 19 | 15 |
| Four quarters times z, pay old quarters against C and the new quarters | 60 | 21 | 15 |
| Measure z, pay using C,w, retire w with two transpositions and a conditional CZ | 2 | 15 | 6 |
| Measure C | 0 | 6 | 0 |
| **Subtotal with debts** | **319** | **24** | **0** |
| Complete fallback, reconstruct n on d, settle both signs, measure and pay n again | 42 | 12 | 0 |
| **Completed** | **361** | **24** | **0** |

**VERIFIED, isolated logical schedule.** The sign of a is paid against dP(α). The old halves are Y=nP(α), the old quarters are C P(α). The z sign is linear in products of conjugate C halves with w. The retirement implements the last transposition of w by a measured phase on its two remaining wires. The new schedule uses [fresh17](../../source76/inverse17.py) and [retire_child](../../source76/retire_child.py) from the existing retained division. Keeping n throughout this schedule would peak at 865+12+21=898 Q. Dropping n before inversion brings the logical peak to 889 but leaves the masks of nP(α) and C. The first is generally cubic in d and P, the second quartic in d. Rebuilding n once pays both using conditional quadratic phases. It uses no further multiplication for C.

On the legal zero-source interface a=d=0 all local replacements give zero, including inv₀(0). The quotient tail remains A/f. A nonzero a with d=0 is outside the unguarded contract. The original prefix head may differ from the locally recovered zero. I retained the nine delayed head payments on odd slots 15 through 31 and checked the end carrier and swaps before paying those masks. In particular no original head was substituted for a recovered head in a zero case.

**PROJECTED.** The completed schedule costs 36,861 T on return and 64,581 T together, **759 more static T** than #76. These are isolated arithmetic sums before any whole-circuit lowering. The fallback directly pays Y with rebuilt n. It does not also pay the stand-alone residual repair below.

## A point-product identity with a single residual

**VERIFIED.** For the r scalar points βⱼ let H=∏(X+βⱼ), h=leadᵣ(D), U=H(α)≠0 and M=Norm(U). Define

    uⱼ = D(βⱼ) / (H′(βⱼ) f(βⱼ))
    V = Σ uⱼ                 W = Σ βⱼ uⱼ
    Z = Σ P(βⱼ) uⱼ = pV+qW
    B = h+W+V                L = B²+κV²+V²

Partial fractions give d/U=B+αV. Thus n/M=B²+BV+κV². Expanding the two output coefficients gives the identity

    n p / M = Z(W+h) + p L + q W² + q h W
    n q / M = Z V    + q L + p V² + q h V.

Here W,V,h and all their squares are binary linear in D. Neither Z nor a product of two D coordinates needs a clean register. Each existing return target changes from A(βⱼ) to A(βⱼ)+P(βⱼ)D(βⱼ). Apply the same classically masked bilinear phase of that target with W+h or V on the two sides of the change, with its public coefficient. The old target cancels even if dirty, leaving precisely the terms in Z. All terms with L, W² and V² are ordinary conditional CZs.

The unpaid vector is **M q h (W,V)**. A separate exact repair computes qh in one 12-bit clean temporary at 42 T, applies the masked phase with W,V, then HMR measures the temporary and pays it with q,h. This only repairs the halves. It leaves the child sign. The full 361-T fallback instead uses one rebuilt n for both.

[obstruction.py](obstruction.py) checks the linear coordinate formulas on 627 basis columns and the quadratic forms on the diagonals and all 7,139 off-diagonal pairs, for both formal head coefficients. [bits.py](bits.py) executes the dirty-target phase sandwich, the XOR inverse, and the optional qh repair independently.

## Why the next closing cannot supply the residual for free

**VERIFIED, two-step model.** The half mask is fresh when Y is measured. In the proposed repair the retained-division block finishes and the n-dependent work wires are released before the point sweep. The current point products and the next native closing are unchanged. Permit arbitrary free linear changes, conditional Z/CZ, including signs on raw point ANDs via their target difference, and the next ordinary step's outputs. The head P is a spectator after the current point sweep. Any still later synthesis operations on the remaining polynomial pair can be used, with both recovered heads restricted to spectators. This is a local interface identity on all regular two-step inputs. It does not assume all such inputs occur in the weighted sampler.

Write the half mask as Tr₁₂(n ℓ(P)), where ℓ(P)=a₀p+a₁q after absorbing the basis change. Fix E first to 1, then to X. Both are legal at the next irreducible quadratic g. Take

    D = D* + h H + E v,       v = v₀+v₁X,       A=fE+P D.

The next recovered head is (D*+hH)/E mod g plus v. Its quotient F′ is independent of v. All arithmetic of the next native closing with divisor E fixed is affine in h,v on this slice. Later nonlinearities depend on F′ and E, independently of v. A free phase involving P there cannot give a mixed difference in **all three** P,v,h. The finite witnesses choose offsets so that all sampled divisors are units. For the polynomial identities at fixed P, potential exceptions at d=0 cannot support a nonzero polynomial of degree below 24 in its 24 binary coordinates.

At a current point the h direction is invisible because H(β)=0. The mixed difference can only come from the h part of a linear D witness times a bilinear point form in P(β), E(β)v(β). For E=1 the native 42 ANDs have identical left and right masks. Every such difference is symmetric in P and v. For general bilinear point decompositions or E=X, sum over (P,v) → (ρP,ρ⁻¹v) for all ρ in F*. On a binary bilinear form only matched Frobenius powers survive. Each term becomes Tr₁₂(c·P(β)v(β)), again symmetric. This is a proof operation, with no circuit implementation assumed.

For the required sign the mixed difference is Tr₁₂(h ℓ(P) T_E(v)), where T_E(v) is the polar norm of U and E(α)v(α). It is invariant under that averaging. Adding its transpose gives

    Tr₁₂(h K_E (p v₁ + q v₀)),       K_E = det(ℓ,T_E).

The determinant of the rows T₁ and T_X equals M≠0. For every nonzero mask at least one of the two choices has K_E≠0. Hence no combination of the allowed free phases supplies this sign. The argument works on 16 repeated-root edges and 16 changed-root edges. [certificate.json](certificate.json) contains 64 explicit nonzero mixed differences, both choices on each edge. The last slot is granted free in all ceilings.

Extra retained C, z or w bits used only in CZs with linear or point signals cannot fix this obstruction. At fixed P,F′, D is affine in d because E is invertible modulo g. In K the exponents for C,z,w are 4097·65 times 1, −1, −9 modulo 2²⁴−1. Their Frobenius orbits and their products with one affine D signal have weights 4 through 21. They do not enter a degree-two field polynomial in d. The check covers 375 distinct exponents. Phases independent of P drop out when differencing P.

There is a second problem with the measured C. At P=0 and E=1, vary v while fixing F′. Until that mask appears there is no way to preselect it. After C is gone, all current and next wires are affine in v, later nonlinear wires independent of v. Even additional CCZs on affine inputs only reach degree three. All 10,626 fourth-order Boolean columns of C were evaluated. Their rank is six, so **every nonzero child mask** requires a higher-degree witness in this model.

### Quantitative bounds on the half repair alone

**VERIFIED, restricted model.** Grant the entire child repair for free. Additional charged phases at each site are CCZs of arbitrary affine forms in the local P,D, with no intermediate nonlinear controls. Classical masks may select them. Repairs are local, without a new multistep CCZ acting on previous spectator heads. This last condition is needed to sum charges. The next unchanged step has no way to act on an earlier P except through the free phases just tested.

* With the fixed native grid and E=1, K₁≠0 for 1−1/4096 of uniform masks. For each nonzero h the displayed alternating form has binary rank 24. The 4,095 trace pairings were verified nonsingular. An affine CCZ contracts in h to a decomposable two-form, hence rank at most two on the P by v block and at most four after adding its transpose. It vanishes when its three h projections vanish, so it is active for at most 3,584 of the 4,096 h values. At least six must be active at each nonzero h. Thus at least ceil(4095·6/3584)=7 gates are needed. A gate of the separated form R(P)B(D)C′(D) gives rank at most two after transposition and is active for at most 3,072 h values, giving at least 16 gates.
* If k projections of n are granted for **direct** masked products with head parities, the rank can fall by at most 2k. Three such bits fit beside the 21-helper peak on paper. The general bound is then six gates. This extension does not cover multiplying retained projections by other nonlinear signals.
* With any r distinct finite scalar points, even chosen per classical mask, and all n projections released, use E=1 or X and the averaged form above. As h varies the required family has binary dimension 12 by nondegeneracy of trace. Each additional affine CCZ depends on h through at most three binary projections. Averaging scales P,v only, so it cannot increase that dimension. At least four additional gates are needed for every nonzero mask. This argument even allows nonsymmetric binary point multipliers.

**PROJECTED.** The apparent budget is 33·(338−319)=627 T. The fixed-grid ceiling is 627−32·7·4095/4096=403.0546875 T. With three direct projections it is 435.046875 T. Allowing a mask-dependent grid with no retained n projections gives 627−32·4·(1−2⁻²⁴)=499.00000763 T. These generous bounds use fair independent HMR masks, leave the original four guarded gates priced statically, and charge nothing for C or the final edge.

## Tests and limits

**VERIFIED, isolated.** [receipt.json](receipt.json) combines the ledgers and file hashes. [weighted.json](weighted.json) and [historical.json](historical.json) keep the two populations separate. The read-only native.npy and heads.npy fixtures are checked against the prior F10 and head digests. The replay uses the archived wₖ² sample and physical scale.

| Check | Weighted | Historical |
|---|---:|---:|
| Inputs | 102,400 | 14 |
| Return steps | 3,379,200 | 462 |
| Zero divisors | 128,753 | 14 |
| Changed heads before ripple | 42,131 | 5 |
| Nonzero residual coefficient after free point signs | 3,120,154 | 432 |
| Value or exposed phase-coefficient errors after repair | 0 | 0 |

In weighted row 0, slot 0, d=(466,896), h=2580 and (p,q)=(2604,3541). The free part is (2054,2208). The missing vector is (2424,921). These are coefficient discrepancies for some masks, not measured shot errors.

The binary checks use the actual #76 42-term table and fresh17 row schedule, and independently constructed equal-cost 99- and 15-term multipliers from the previous Apache-2.0 algebra lab. They cover 8,192 local closures including all 4,096 n, all 64 small inverses, every internal discarded coordinate of fresh17, all eight w masks, 152,064 sampled dirty point updates and their inverses. Of 8,448 sampled point signs, omitting qh flipped 4,190. The repaired checks had zero errors. The full weighted replay checks word and mask-coefficient identities. It is not a gate simulation of the complete decoder.

**Open.** A new nonlinear witness carried between two steps, a schedule changing both adjoints, a different measurement order that changes the revealed mask, or a stronger invariant on physically reachable trajectories falls outside these bounds. A useful next test would exhibit a witness depending jointly on the hidden coefficient h and the next head v **before** v becomes a spectator, and account for how C disappears. Merely paying a phase on the existing raw point products fails the alternating test.

## Reproduction and credits

Run each command separately from tandem_39_40 with the assigned environment. The guard serializes the lane. The largest observed guarded peak was 73,158,656 bytes. The four modes write only inside s2.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:TEMP=$env:TMP=Join-Path $PWD 's2'
python -I -B guard.py s2/your_driver.py certificate
python -I -B guard.py s2/your_driver.py weighted
python -I -B guard.py s2/your_driver.py historical
python -I -B guard.py s2/your_driver.py summary
~~~

Original analysis and local code under Apache-2.0. Upstream builder copyright 2026 Syed Asad Ali. The preserved-norm method is credited to Balram Srinivasan's team in npclose.py. See the [source notices](../../source76/NOTICE), [license](../../source76/LICENSE), [prior tensor helpers](../../s3_chien_s2_council_01/neon_cross/check.py), [word-scale fixture provenance](../../s3_chien_s2_council_01/receipts/native.json) and [sample manifest](../../s3_chien_s2_council_01/receipts/fixtures.json). No circuit file, verifier, upload or reference edit was used.
