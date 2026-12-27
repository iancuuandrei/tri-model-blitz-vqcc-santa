# Conversion (the Forney step) of the 889-qubit decoder, restated

The notation follows the QV2 kit's word model (`src/dqi_math/model.py`). F = GF(2^12) is the base field and
L = F[θ]/(θ² + θ + 2048). D is the locator from synthesis: degree 35, stored with its leading coefficient in 36
words. N is the numerator: 35 words. The scan needs, at every root x of D, a value that is F₂-linear in the error
value e_x.

## 1. Target
C ≡ N·(D′)⁻¹ (mod D), so that at each root x_k, C(x_k) = N(x_k)/D′(x_k) = w_k = e_k·x_k·U(x_k), with U the
fixed node product. The production decoder scans K = M·C mod D instead, where M is a fixed polynomial. At a root,
K(x) = M(x)·C(x), and the scan mask absorbs the classical factor M(x)/(x·U(x)).

## 2. Characteristic 2: the half-degree split
* Write D = Ẽ(z)² + z·Õ(z)². Ẽ and Õ hold the square roots of the even and odd coefficients; their degrees are
  ≤ 17 and 17.
* The derivative is D′ = Õ². Squaring and square roots of coefficients are F₂-linear, so they cost nothing.
* In the t-domain (y = t²): D̂(t) = Ẽ(y) + t·Õ(y) and R := F[t]/(D̂). In R, s := t satisfies s·Õ = Ẽ, so
  s = Ẽ/Õ is a square root of z modulo D.
* Write N̂ = F(y) + t·G(y). Then Ĉ = N̂·Õ(y)⁻¹ in R, and C is the coefficient-wise square of Ĉ.

## 3. Ĉ as two Sylvester solves
For a polynomial X, let (Q(X), Δ(X)) be the unique pair with

  X = Q(X)·Õ + Δ(X)·Ẽ,  deg Δ(X) ≤ 16

(Bézout/Sylvester inverse; it exists because gcd(Õ, Ẽ) = 1 when D is squarefree). In R, X/Õ = Q(X) + t·Δ(X).
Therefore

  Ĉ = (F + tG)/Õ = [Q(F) + y·Δ(G)] + t·[Q(G) + Δ(F)].

The first bracket has degree ≤ 17 and the second ≤ 16: 35 words, the canonical representative. The converter is
therefore two half-size Sylvester solves against the pair (Õ, Ẽ), for right-hand sides F (18 words) and G
(17 words), followed by a free recombination (shift and Frobenius).

## 4. Cost model of the textbook in-place realisation
Run the remainder sequence (Õ, Ẽ mod Õ) with degree-1 quotients q = a·y + b over levels m = 17…1.
* **Remainder step.** One inversion (≈ 60 T), 2–3 products for q, and an evaluation-domain shear r ← r + q·r′
  at m+1 points. Each point costs one K-product: two scratch words hold r′(γ) and q(γ), which are free linear
  evaluations, and the product is accumulated into r's value at γ, which needs no inversion.
* **Payloads.** X is untouched while 2m − 4 ≥ deg X, that is for m ≥ 11. For m ≤ 10, two digits are extracted per
  level (≈ 2(m+1) products). On the way up, D = A + T + B·q costs m products per level.
* **Totals.** The remainder sequence runs four times (convert down and up, unconvert down and up): 4·Σ(m+1) = 680
  products, plus 3 × 17 inversions. The two payloads run twice: ≈ 1,130 products. Together ≈ 1,800 K-products plus
  about 50 inversions, ≈ 85K T in both directions.
* **Comparison.** QV2's measured conversion is 92.7K T and the 900-qubit public line's is 81.5K T, so the textbook
  realisation alone does not reach sub-304B at 889 qubits.

## 5. Where the remaining factor must come from
* **Products modulo a fixed modulus are cheap.** If P is quantum and the other factor is a free linear image, then
  P·Q mod a fixed M of degree ≥ n is computed by CRT at fixed nodes: one product per node pair, with free
  conversions. The 900-qubit line's projective finish uses exactly this: K′ = B′·H(M′)X + M′·H(B′)X ≡ B′·H(M′)X
  (mod M′) costs 17 L-products, replacing a 4,641-T Hankel step.
* **Open (not solved here).** Apply the same principle to the Sylvester solve itself, either by
  * computing the remainder sequence once per direction instead of twice, or
  * folding the second payload into the first: the pair (F, G) is one element of R, but the half-Euclid treats it
    as two independent right-hand sides.

  Either would remove a whole triangle of K-products (≈ 300–600 products, 12–25K T), enough for sub-304B at 889
  qubits with zero failed shots.

## 6. Levers that do not apply to this decoder
* **Montgomery batched inversion.** 58 + 126(n−1) > 58n for n ≥ 2. A GF(2^12) inverse (58–63 T) is cheaper than two
  products (84 T).
* **Skipping discrepancies by symmetry.** It needs S_{2i} = S_i², that is binary error values. Here the error
  values are uniform in GF(2^12)*.
* **Sharing work across scan positions.** The 12-bit forms of B(x) at distinct x are linearly independent, so no
  first-level AND is shared. Cyclotomic orbits do not help: B(x²) ≠ B(x)² because B has GF(2^12) coefficients.
* **Free quadratic phases.** s₀, s₁, s₂ of N/D at ∞ are quadratic only when D is monic. QV2 keeps d₃₅ explicit,
  so s₀ = n₃₄/d₃₅.
