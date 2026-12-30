# Astra · S3 at the degree-17 to degree-15 cut

**VERIFIED algebraic obstruction.** A scan polynomial can be accumulated in the order of deflation. But a child that returns a self-contained answer, letting the parent finish without consulting the child locator, needs at least **420 bits** even when told the parent frame. A reusable answer independent of that frame needs **528 bits**. This rules out the specific one-pass compression below. No build candidate, no T credit.

## Identity tested against #76

Use F of order p = 4096. Write X = t², lift a polynomial by substituting t² for X and combine two rows as U = U₀(X) + t U₁(X). Coefficient squaring of a t-polynomial, with indices unchanged, gives the scan polynomial. Use #76 after the border, with A the odd square-root half, B the reduced even half, γ the border ratio, H the payload border and P the product of the eight public quadratics. In one frame

    A = m C + r B,    B = m E + q C,    Y = m Y' + h C.
    S = m S' + q T' + P_tail h,          T = m T' + r S.

Thus A S + B T = P Y for the current suffix, starting at S = 0 and T = Y/E at the scalar leaf (E denotes the terminal constant). The scan wants the coefficients of B + (t+γ) A and P H + S + (t+γ) T, squared.

**New simultaneous forward contraction.** Start (a,b,z) = (1,t+γ,P H). At each descending frame set g = a + b r and simultaneously replace

    (a,b,z) ← (m g, m b + q g, z + g P_tail h).

The invariants are a B + b A and z + a S + b T. Both follow by substitution. At the leaf output a E + b C and z + b T. This bypasses the explicit cross and Hermite formulas algebraically. It leaves the cost of representing a,b,z and reversing their products open.

## Precisely what fails

Consider replacing the child by a single message in the payload and scratch. The parent can decode arbitrarily using its own r,q,h,γ,H,s, but cannot query any other child data, including the locator, to interpret the message. Even an arbitrary additive locator-only correction to the output is allowed. All information used jointly with the payload counts towards the message. This includes any saved child controls. We require the exact #76 scan output for all regular word inputs and both arbitrary RHS. The bound also holds with fixed independent HMR masks in a basis-state computation. It is not a bound for a promise restricted to physical syndromes.

Fix the first frame to r = γ = H = h = 0 and q = 1 or 2. Let m be its quadratic, R the remaining seven-factor product. For the child, deg C = 15, deg E ≤ 14. Restrict E to units mod R and write L = C/E mod R. The entire child answer space is

    deg S_i < 14,   T_i = (L S_i mod R) + τ_i R,   i = 0,1.

Indeed C S_i + E T_i = R Y'_i determines Y'_i of degree <15. Conversely regular deflation implies gcd(C,E)=1 by lifting from the nonzero leaf using determinant m_j² and the first pivot at each step. The degree bound on T_i then gives uniqueness. This gives 30 free field words. At the parent the output before coefficient squaring is

    Z_q = m S + (q + t m) T.

There are at least M = p¹⁴(1 − 2/p − 36/p²) different L valid for both contexts. Count all p³¹ pairs (C,E). Lose at most 1/p each for the leading C and leaf E. Each of 14 child pivot failures loses at most 1/p² because every preceding half-step injects into a same-size coefficient box (save the two ratio coefficients and shorten the dividend by two), and every tested polynomial still has at least two words. Exclude another 7 + 1 quadratic zeros for E mod R and C mod m, and 14 for the two parent locators at the seven remaining places. Each last condition fixes E mod that place for fixed C. At m the parent locator is q²C². A given L has at most p¹⁷ preimages, from E and the two quotient coefficients of C. Rescaling each pair by its common leading normalization C₁₅⁻¹ keeps L and all regularity conditions, so the parent may also know s = 1. These bounds concern the algebraic domain.

**Even a parent-aware message needs 35 words.** For q = 1 put g = 1 + t m. In unrestricted (S,T) of lengths 28,30 the kernel of m S + g T is (g U,m U) with deg U < 23, since gcd(m,g)=1. Two ratio spaces agreeing at exactly d places sum to the space constrained only at those d places, by CRT. On the kernel those 4d scalar constraints require (m + L g) U = 0 modulo the shared product evaluated at t². The multiplier is a unit there because its square times E² is the parent locator, nonzero at every shared place. Hence the joint output rank is

    58 − 4d − max(0,23 − 4d) = 35 − max(0,4d − 23).

In particular each output space has dimension 30. Two such spaces intersect in dimension 25 for d ≤ 5, 26 for d = 6 and 30 for equality. Translation by a locator-dependent offset can only preserve or decrease intersection size. There are at most 7(p²−1) other ratios with d = 6 per ratio. By Cauchy–Schwarz on output multiplicities, the union has at least

    p³⁵ / (1 + [7(p²−1)(p−1) + p⁵−1]/M) > p³⁵/2

elements, requiring 420 bits even for nonlinear encoding.

**A context-independent message needs 44 words.** The pair (Z₁,Z₂) recovers T by subtraction and then S. For two ratios differing at e places the joint-answer spaces intersect in dimension 30−4e, since both S_i must vanish there. The same multiplicity bound gives at least M p³⁰ / (1+(p²−1)/p⁴)⁷ > p⁴⁴/2 possible pairs, including after additive translations.

## Width and evidence

**VERIFIED lower bounds for this cut.** The live environment is 36 locator words, 13 other wires, four parent head words and H, leaving 30 child words plus 24 scratch at Q = 889. A fixed-frame message with those five parent words preserved needs Q ≥ 432+13+60+420 = **925**. An independent message needs Q ≥ **1033**, or **973** even if given all five parent words. No sign payment or gate count could rescue those layouts. Without fresh locator access the fixed-frame layout would have to repurpose at least three parent words at Q = 889. #76 escapes by reading C again. The proof does not rule out a coupled in-place contraction or charging a few fresh locator products at the join.

**VERIFIED word tests.** Run `python -I -B cut.py` here. It imports the archived #76 pure word routines project and packed in finish_fusion.py and compact_finish.py, using chart63.py's actual places. The forward identity matched D, the full K and the independent congruence D' K = P² N mod D on 258 directed inputs and 256 weighted-locator trials. Omitting the first q g term changed K in all 514. Joint ranks matched on every one of the 128 shared-place subsets. The weights come from the council v2 weights.csv (all 36 masses), with the #76 factor schedule for weights 18–35 after chair review. The earlier physical_locators.dat table differs at weights 19–32. The reviewed test uses this new padding, random distinct positions, scale and free RHS. Zero missing padding or singular cases occurred in 256 attempts. This is an algebra test only. No sampler qualification, gate simulation, return or HMR verification.

**Next falsifier.** Let the child consume three parent words and mix the locator into the join. Require an invertible update that still recovers the overwritten h and H on return without an additional bank. A new basis for a standalone 30-word answer cannot fix this cut.

