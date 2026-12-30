# Exact quantization moments for a rooted Givens tree

## Define the random experiment first

A fixed checkpoint and nearest rounding are deterministic. For that experiment the expected squared error is its actual squared error. The official evaluation in [chemistry.csv](chemistry.csv) measures it. I also evaluated two separate independent-angle experiments.

* **Discrete stochastic rounding to seven bits.** Set δ = π/64. For an angle θ, write θ/δ = t + f with t integral and 0 ≤ f < 1. Use (t+1)δ with probability f and tδ otherwise, modulo 128 words. All rows and angles draw independently. This gives an exact expectation for a specified seven-bit random quantizer.
* **Uniform noise.** Add a continuous independent uniform error on [−δ/2, δ/2]. This is the familiar high-resolution noise model. Its exact full-tensor expectation differs from the diagonal approximation. The model does not itself produce integer words.

Both experiments hold the two-body weights and physical target fixed. They average neither a retraining procedure nor the angular distribution of new molecules.

## Binary split geometry and its limitation

Each parent-before-child edge splits the current amplitude of a single wire between two descendant subtrees. Reading the rotations backward recovers these subtrees. Denote the union at split j by Sⱼ. For a normalized row uᵢ the squared input amplitude is

    Aᵢⱼ = ∑_{p in Sⱼ} uᵢₚ² = ‖∂uᵢ/∂θᵢⱼ‖².

All later rotations are orthogonal. They preserve the derivative length. Tangents for distinct splits in one row are orthogonal, since disjoint splits have disjoint support and a descendant's tangent is perpendicular to its own subtree vector.

Use the symmetric isometry pᵢ = pack(uᵢuᵢᵀ), with √2 on off-diagonal entries. P has rows pᵢᵀ. Let G be block diagonal with block WᵨWᵨᵀ, R = PᵀGP − M and aᵢ = ∑ⱼ Gᵢⱼ pⱼ. The shifted target M is the packed FeMoCo tensor plus (pack(S)pack(I)ᵀ + pack(I)pack(S)ᵀ)/2. Then e₂² = ‖R‖²_F exactly. The continuous carrier stiffness is hᵢ = ‖aᵢ‖². The diagonal price used for training is hᵢ Aᵢⱼ.

The first-order tensor change is aᵢ dpᵢᵀ + dpᵢ aᵢᵀ. Its squared norm is 4hᵢ Aᵢⱼ dθ² + 2(aᵢᵀdpᵢ)². Curvature of the residual adds a term involving R and the second derivative. Therefore h alone cannot determine the exact physical expectation. The familiar independent uniform diagonal estimate is

    E_local[Δe₂²] = (δ²/3) ∑ᵢⱼ hᵢ Aᵢⱼ
                  = (δ²/3) ∑ₚ massₚ depthₚ
    massₚ = ∑ᵢ hᵢ uᵢₚ².

The second equality counts how often a leaf appears in a split. Repeatedly merging the two lightest subtrees minimizes this weighted external path length. Indeed the lightest two leaves can occupy deepest sibling slots without increasing cost, and collapsing that pair adds their combined weight. This gives the Huffman recurrence. Any such binary tree admits orbital 0 as its starting wire by keeping the smaller representative at every merge, without changing any physical label. This optimality result only covers the displayed local objective.

## Exact expectation of the full residual

Let pᵢ now be the random packed projector. It always has norm one. Write μᵢ = E[pᵢ], Tᵢ = E[pᵢpᵢᵀ], Σᵢ = Tᵢ − μᵢμᵢᵀ, τᵢ = 1 − ‖μᵢ‖², dᵢ = Gᵢᵢ and bᵢ = ∑_{j≠i} Gᵢⱼ μⱼ. With rows μᵢᵀ in Uₘ and bᵢᵀ in B,

    R̄ = Uₘᵀ B + ∑ᵢ dᵢ Tᵢ − M.

Set zᵢ = pᵢ − μᵢ. Expand the random residual as its mean plus single-row centered terms

    Lᵢ = zᵢ bᵢᵀ + bᵢ zᵢᵀ + dᵢ (pᵢpᵢᵀ − Tᵢ)

and pair terms Gᵢⱼ(zᵢzⱼᵀ + zⱼzᵢᵀ) for i < j. Distinct groups are orthogonal in expectation. Each cross term contains a variable appearing only once with zero mean, or a centered single-row factor independent of the other. Expanding their squared norms yields

    E[e₂²] = ‖R̄‖²_F + ∑ᵢ Vᵢ + 2∑_{i<j} Gᵢⱼ² (τᵢτⱼ + tr(ΣᵢΣⱼ))

    Vᵢ = 2 ‖bᵢ‖² τᵢ + 2 (bᵢᵀTᵢbᵢ − (bᵢᵀμᵢ)²)
       + dᵢ² (1 − ‖Tᵢ‖²_F) + 4 dᵢ (μᵢᵀbᵢ − bᵢᵀTᵢμᵢ).

Subtract the squared continuous residual for E[Δe₂²]. In the pair term,

    tr(ΣᵢΣⱼ) = tr(TᵢTⱼ) − μⱼᵀTᵢμⱼ − μᵢᵀTⱼμᵢ + (μᵢᵀμⱼ)².

The arrays have 2,926 packed components per orbital projector. Materializing one T per row would exceed the memory cap. [moments.cpp](moments.cpp) instead updates ∑dᵢTᵢ as a symmetric array with one entry per sorted quartet of orbital indices, computing the two scalar contractions with bᵢ at the same time. It assigns each quartet to its lowest common ancestor. If a leaves fall on the left and 4−a on the right, the factor there is E[cosᵃ θ sin⁴⁻ᵃ θ] times the expected fourth power of the incoming amplitude and the independent lower child moments. DFS storage indices are translated back to the physical ordering before subtraction of M.

For tr(TᵢTⱼ), use independent row replicas and evaluate E[(uᵢᵀuⱼ)⁴]. A subtree overlap is cᵢcⱼ X_left + sᵢsⱼ X_right. The binomial recurrence needs only moments through degree four. For μⱼᵀTᵢμⱼ evaluate E[(uᵢᵀuⱼ)²(uᵢᵀuⱼ′)²] with an independent j′ and the same i. Its bivariate recurrence uses degrees up to (2,2). All angular moments come from harmonics through order four. Under uniform noise harmonic k has multiplier sinc(kδ/2), with sinc(x) = sin(x)/x. The discrete law uses the probability-weighted adjacent harmonics directly.

## Numerical checks

The reference values are computed analytically in floating point. The implementation uses double precision and a reassociating native C++ build for the moment kernels, so exact equations do not imply bit-exact real arithmetic. A three-row test evaluated every outcome of four independently perturbed sites. The [binary perturbation check](results/moment_test.json) agreed to 2.80 × 10⁻¹⁴ Ha². The [stochastic integer rounding check](results/stochastic_test.json) agreed to 5.33 × 10⁻¹⁵ Ha². The official deterministic calculations use unmodified NumPy and SciPy code separately.

| Continuous case and tree | Nearest extra | Uniform diagonal | Uniform full | Stochastic full |
|---|---:|---:|---:|---:|
| R11B balanced | 287.302 | 275.088 | 275.327 | 388.228 |
| R11B skewed | 296.256 | 274.098 | 274.352 | 386.667 |
| R11B Huffman | 272.534 | 271.375 | 271.608 | 381.487 |
| R11B minimum observed | 231.520 | 279.509 | 279.811 | 365.124 |
| R11B protected | 236.716 | 277.059 | 277.335 | 360.933 |
| B28 protected | 231.570 | 258.174 | 258.530 | 343.573 |

The units are mHa. For random experiments the columns report √(E[e₂²] − e_continuous²), in mHa. [All tree metrics](tree_metrics.csv), [uniform moments](expectations.json) and [discrete moments](expectations_stochastic.json) include the complete precision and separate mean, single-row and pair contributions. These are different objectives. Grid-aligned trees can win on nearest rounding while losing on uniform noise.
