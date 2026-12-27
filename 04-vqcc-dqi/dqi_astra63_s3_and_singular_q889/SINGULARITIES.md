# One rank defect, two failure sites

## A test independent of the simulator

Work over F = GF(4096) with characteristic two. Let mⱼ be the successive monic irreducible quadratics, including repetitions, and Hⱼ their product through step j−1. For extraction take (A,B) = (1,G), where G is the transformed syndrome polynomial. For the converter take the square roots of the odd and even locator coefficients and remove the leading multiple of the odd half from the even half. Each converter level uses its quadratic twice.

With X₋₁ = A and X₀ = B, the usual update is

    pⱼ = Xⱼ₋₁ / Xⱼ  modulo mⱼ
    Xⱼ₊₁ = (Xⱼ₋₁ + pⱼ Xⱼ) / mⱼ .

The failure condition on a previously regular path is **Xⱼ mod mⱼ = 0**. An equivalent test forms the matrix of

    (U,V) → U A + V B  modulo Hⱼ mⱼ,      deg U < j, deg V ≤ j.

This matrix has 2j + 2 rows and 2j + 1 columns over F. Exactly one dimension is lost at that pivot. This test is performed offline. No check of a syndrome, weight, lane, salt or digest is added to the decoder.

## Why this test works

Write Hⱼ Xⱼ = Uⱼ A + Vⱼ B. The initial coefficient pairs are (0,1) and (1,p₀). For j ≥ 1 the next pair is the current pair times pⱼ plus the previous pair times mⱼ₋₁. Thus deg Uⱼ < j and deg Vⱼ ≤ j. The determinant of the current pair and mⱼ₋₁ times the previous pair is Hⱼ, by induction. At least one of the two degree bounds is tight, since otherwise the determinant would have degree below 2j.

Assume gcd(A,B) = 1, checked on every example. For any two pairs whose combinations vanish modulo Hⱼ, their determinant is divisible by Hⱼ. Indeed it annihilates both A and B modulo Hⱼ. The two displayed rows therefore form a polynomial basis for these pairs by Cramer's rule. The determinant of any pair inside the small degree bounds with the current row has degree at most 2j−1. Divisibility forces it to vanish, so such a pair is a polynomial multiple of the current row. Tightness forces that multiple to be constant. The same argument at j = 0 follows directly from (0,1).

Consequently the one-dimensional space left by the earlier conditions survives the next two equations exactly when Hⱼ Xⱼ is divisible by Hⱼ mⱼ. This proves the equivalence even with repeated factors. Since the matrix depends on the product of the prefix factors, changing only their internal order can leave the same exceptional minor.

## Measurements

Rows are zero-based. The first five are the required #55 control failures. The others appeared in the first four #63 circuits. The ranks were measured by Gaussian elimination on the full polynomial map. The last column is the Pencil *model* at the same step. It is separate from the circuit and phase test.

| Batch / lane | Weight | Source | Site | j | Failed rank / columns | Pencil rank |
|---|---:|---|---|---:|---:|---:|
| 249 / 211 | 31 | wave10-kf-B | S3 level 7 first | 14 | 28 / 29 | 29 |
| 141 / 159 | 33 | Clean C | S1 second | 28 | 56 / 57 | 57 |
| 364 / 9 | 31 | Full default | S1 second | 6 | 12 / 13 | 13 |
| 40 / 206 | 34 | Full B | S3 level 4 second | 9 | 18 / 19 | 19 |
| 101 / 154 | 32 | Full D | S1 second | 18 | 36 / 37 | 37 |
| 101 / 98 | 30 | First on Full D | S3 level 2 second | 5 | 10 / 11 | 11 |
| 208 / 135 | 33 | First default | S1 first | 19 | 38 / 39 | 39 |
| 4 / 255 | 32 | Sparse on wave10-kf-B | S1 first | 5 | 10 / 11 | 11 |
| 109 / 103 | 33 | Sparse C | S3 level 1 first | 2 | 4 / 5 | 5 |
| 110 / 163 | 30 | Hoist default | S1 first | 21 | 42 / 43 | 43 |
| 94 / 19 | 29 | Chart D | S1 first | 5 | 10 / 11 | 11 |

The evidence file common63.json contains A, B, the product modulus, a nonzero null vector (U,V) for each failed case, all earlier pivots and ranks, and the same computations after the new public schedule. The checks run in common63.py. The independent small high-coefficient test is in minor63.py. In prefix63.py, for each of the three originally failed second heads, all 32 sampled permutations that kept the same set of prefix labels reproduced the defect, even with a different last label allowed. In 32 boundary exchanges per case all three sets of 32 cleared that step. These are sensitivity tests with possible repeated permutations.

## The physical consequences in #55

* In the converter the first quotient at polarized_gf16_kernels.py line 1196 uses B mod m and the second at line 1208 uses C mod m. The two failed denominators are (0,0). The normalized numerators are (2699,252) and (546,1311), respectively. No quotient exists. All quadratics here are irreducible. This is a true zero in an extension field.
* In the extractor, v8_model.py lines 69–71 compute x = e/n + sqrt(Pₛ[1]) and Pₛ₊₁ from the square of its inverse, with zero mapped to zero. At s = 27, 5 and 17 the values e/n are exactly (1965,0), (3995,0) and (1634,0). Each equals the corresponding slope root. The preceding pivot n is nonzero. After the zero second head, D_old is a multiple of the same quadratic at the preceding synthesis step. The unguarded closing in stack/code/npclose.py then sees 0/0. It returns zero and loses a nonzero head. The suffix ripple cannot restore this isolated interior zero. The actual missing head images are (3077,1697), (2632,3017) and (3422,731).
* For all five #55 controls the normalized forward locator is squarefree and the independent minimal recurrence and rational-identity check pass. Checking only the rational identity misses the failed inverse walk or the failed closing. The archived Clean and Full wrong-wire sets, and a diagnostic simulator with controlled initial shifts, agree on all five sets of 426, 417, 411, 419 and 426 wires. The diagnostic simulator is used only for tracing. The qualification replays instead use the native sampler and the original full 256-lane streams.
* In the crossed word tests, the old design recovers zero of five. Changing only the extraction order recovers three. Changing only the converter places recovers two. Combining both recovers five. The permutations and public irreducibles cost no extra T at those call sites. They change the exceptional input sets. They do not prove a reduction in their measure or solve all possible zero pivots. A new random stream can still fail, as the preliminary builds demonstrate.

## New inputs after the last geometry change

The final Pencil native run found three more value errors. All three have the same polynomial defect. The polynomial inputs defining the matrices and their null vectors are in pencil_failures63.json. There was no additional chart search after this run.

| Native salt | Batch / lane | Weight | Site | Rank / columns |
|---|---|---:|---|---:|
| A | 345 / 30 | 28 | S1 first pivot at slot 13 | 26 / 27 |
| B | 19 / 43 | 31 | S3 level 2 first | 8 / 9 |
| D | 332 / 75 | 33 | S3 level 0 first | 0 / 1 |

The selected Chart program has the earlier D failure at batch 94, lane 19 in its native run. Its mandatory five historical batches are clean. The paired interpolation optimization changes how the phases of an already valid product are paid. None of the observed native failures requires a phase mismatch to explain it.
