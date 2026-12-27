# Arithmetic and admission checks

The circuit implements the phase oracle for the structured Reed–Solomon benchmark. Its only quantum inputs are the 70 twelve-bit syndromes. For each of 4,095 positions, the decoder must add the parity of the classical mask against the recovered error value, restore all syndrome bits and leave scratch clean. A charged gate means a Toffoli-like operation under the host verifier. The price for a draw is the reported repetition factor times the square of the width times the mean executed gate count.

## Arithmetic actually compiled

The starting point is the supplied Astra 313-to-295 source archive with SHA-256 `fc315e385b3f274b6adab2d18ca77c57f42a796d9b198a6a6321044c55f8915e`. The loader checks the nested source archives and field witnesses. Neither a competition submission nor a precompiled primitive is input to generation. The original host installation is read through dependency links and the verifier and extension SHA-256 values are checked at runtime. The release preserves the names of the source directories because the upstream drivers use relative imports.

### Conversion

Put F = GF(4096), write D(z) = B(z)² + z A(z)², and take the coefficient-wise square root of the raw numerator to obtain F₀(t²) + t F₁(t²). In the t representation of the quotient ring, B(t²) = t A(t²). For payload X, solve A Q + B Δ = X with deg Q ≤ 17 and deg Δ ≤ 16. The two right sides share the same 35 by 35 matrix. The result before squaring coefficients has even part Q₀ + y Δ₁ and odd part Q₁ + Δ₀, with y = t². Substitution gives D′ C = N modulo D when the inverse exists. The projected numerator used by the scan additionally multiplies C by the square of a public product of quadratics, absorbed into the classical scan masks.

The circuit already used an equivalent pair of half-size solves in a quadratic residue basis. The new middle step in fourway.py keeps the two payloads synchronized. In each frame the four updates are q₀τ₀, q₀τ₁, q₁τ₀, q₁τ₁. The 11-product GF(4) rule applies at 14 CRT sites. This costs 154 gates per frame, down from 168. Eight forward and eight reverse frames save 224 gates before postprocessing. The lower payload maps, back-transforms, source reconstruction and HMR correction remain necessary. The note's estimate of 85,000 gates for a different Euclidean schedule does not include a working narrower implementation.

The new quadratic panel uses z² + z + d for d from 3584 to 3591. These factors are irreducible and distinct from all 17 fixed factors used by the extractor. The converter, its transpose, the trace coefficients and the scan multiplier all use the same panel. In halves.py an independent dense Sylvester solve and a direct polynomial congruence checked 256 generic locators and 256 split locators. All 512 comparisons agreed. This changes which residue pivots can vanish. It cannot turn a repeated factor into a square-free one. The archived square-free holdout's zero at depth 2 disappears. The two archived repeated-factor locators still encounter a zero at depth 7.

### Terminal and end node

The full elliptic map takes s,a,u,w to the pair su and sw + au in two distinct accumulator words. Its 24 multiplications in GF(16) use the curve y² + y = x³ + 8, the degree-six point with coordinates 0xee9b6f and 0xc05004, 23 affine points and infinity. The derivative of y along the curve is x². The supplied linear forms for the small outer-product and Frobenius leaves serve as search witnesses. The new generator determines every output column from binary basis equations and checks consistency.

The decoder also needs H updated by a projection of aw. The joint schedule from the Arena Q900 study computes P = aw, updates H and adds (s+a)(u+w) into the same temporary. The temporary now holds su + sw + au. The word replaces w, the measured old w keeps its phase record, and one last product writes su. XORing it into the derivative gives the required result. The two measured inputs are repaid on the return. The total is 297 per cell, including the trace, with 24 spare qubits. The old 252-gate jet plus 84-gate trace cost 336. Eight cells save 312 gates.

The separately exercised elliptic path costs 216 + 84 = 300 per cell and needs 48 spare qubits. With 865 already occupied, that version reaches 913. The endpoint test uses the same eight interfaces, native reverse path and independent random output masks, with 4,096 simulator lanes per implementation. Both restored dirty inputs and all scratch, including the measured phases. A lower-width schedule for that full two-output tensor remains open.

At F10 the targets are a dirty high coefficient and one clean derivative word. The degree-three projective-line jet computes p₁d₁ and p₁d₀ + p₀d₁ together in 99 gates. The remaining low product costs 42. The saving relative to the original 168 is 27. The Q900 study's alternative three-product schedule for this isolated update costs 126. The build uses the requested 99-gate jet, paying 15 gates more at this one site. The 79-gate quotient phase and the merged norm test come from the Q900 study and m4 source.

### Extractor compatibility

For a two-output field tensor, contract its output with an arbitrary binary mask to get a binary matrix. Separate invertible linear changes of input bases preserve its rank. An invertible output transformation permutes the masks. For a Frobenius pair, the trace pairing reduces a contraction to the map y ↦ a y + b y^(2^k). Nonzero contractions have ranks n or n − gcd(n,k) in dimension n. Thus the 55-gate conjugation pair over the 12-bit field has ranks 6 or 12. The aligned 62-term square pair has a rank-11 contraction and direct substitution also fails 132 of 144 basis pairs.

The 24-bit conjugation pair permits ranks 12 and 24. The 177-gate square pair permits 23 and 24. The early A steps exhibit 12 and 23, the early B steps exhibit 22, and the 110 distinct aligned charts each exhibit rank 12 and another rank outside the conjugation pair's spectrum. These witnesses exclude direct reuse with separable linear basis changes. The aligned tensor already costs 166 per step. The 363-gate outer product requires all four independent cross-products with compatible outputs. The two-RHS converter has that pattern at the 12-bit centre. The 24-bit row operations here either have only one shared operand or have a dependency on the previous output.

### Chien scan and testing

The inherited 32-point additive FFT runs with 69 fixed zero masks and a variable pivot. After normalization the exact mode selector sorts a copy of the 4,026 labels including the virtual pivot, finds the most frequent label, applies the corresponding linear compensation on the input syndromes and restores the original masks after the scan. The selected label maximizes zero cells within this one-parameter family. Each nonzero mask pays 11 gates. The classical selector increases binary size and simulator work. The separate two-parameter histogram estimate is not counted as an emitted circuit.

The launch script uses the unmodified host package. The Rust engine retains the circuit in one process across five draws, avoiding a shared socket outside the output directory. The official replay calls the stock verify function with the default size and no seed override. The first three draws overlap the five engine draws. Repeated historical fixtures do not increase the official sample count.

For the diagnostic regression, a separate run of the initial register stage reveals each lane's HMR-selected rotation. An inverse pre-rotation of the test syndrome then puts each historical case at the chosen effective label. The oracle truth is evaluated independently on the corresponding error positions and fresh binary masks. Tests cover each unshifted origin, all 256 shifted coordinates, and ordinary randomized executions. The generator and the official verifier never receive fixture-specific controls.

Credits and license details are in NOTICE. New code is Apache-2.0. Upstream attributions, including the CC BY 4.0 mathematical seed, are preserved.


## The remaining key-equation failure

For fourway-C, batch 334 and lane 159, the simulator returned the same single failed lane as the engine. The weight was 35. Rotation 84 gives the third double node alpha = theta + 6. Starting from the raw evaluation at alpha, the five stored heads at nodes 0,1,1,2,2 give successive numerator values 12,559,873, 13,250,663, 12,525,820, 15,640,207 and 0 in packed extension coordinates. The denominator remains 15,640,207. The key prefix enters its zero-safe arithmetic at slot 5, before the tail guard begins at slot 17. The source cut shows all later heads and both synthesized polynomials are zero. The normal locator checker rejects this state because the leading coefficient vanishes. The separate trace_check.py computes this case without assuming an admissible locator. The monic polynomial formed from the 35 true positions evaluates to 11,952,499 at alpha.

In the synthesis recurrence the step for that node maps a tail pair to (D, q N + P D), where q(alpha) = 0. A finite head P therefore gives second component P(alpha) times the first at alpha. It cannot represent a nonzero second component when the first is zero. At full weight there is no degree available for multiplying the true locator by an extra quadratic to mask that contact. Changing only the panel used downstream cannot resolve this case. No selection of samples, hard-coded exceptions or skipped corrections was used.
