# An order-independent cap on the proposed scan

At 14 live parity bits the requested savings of 1,500 to 5,000 Toffolis cannot come from the specified one-pass trace or GF(4) norm predictor. A tighter upper bound for the fixed six-row layer is **325**. The implemented schedule attains **241** before zero-mask adjustments. The exact best permutation remains open. This argument assumes one avoided gate per predicted bit, a fixed scan with no revisits, and parity as the only state carried between evaluation points.

## Why the block bound works

Take any permutation of the 4,026 tested field points. Partition it into 19 consecutive blocks of 202 points and one final block of 188. Each predicted bit corresponds to a linear relation whose last term is recovered locally. Within equal endpoints, triangularize the equations to give distinct leading bits. Across a cut, at most W independent relation states can be live. For a minimal-span basis this follows because the prefix portions of the crossing rows have distinct starts and the suffix portions have distinct ends. Thus both families are independent. In an interval implementation this is simply the capacity restriction. The union of the 19 cuts can account for at most 19 W independent crossing checks, even if a long check uses several cuts.

For a check supported inside a block, inspect the polar expansion in METHOD.md. The degree-1 and degree-32 twists give all powers 0 through 1,155. The degree-1 and degree-8 twists give all powers 0 through 315. Since a block has at most 202 points, their weighted Vandermonde equations force both multipliers to vanish at each point. Only the degree-1 and degree-2 pair remains.

In the supplied six norm rows, exactly one nonempty subset of rows has both higher multipliers zero. Its cubic trace coefficient is the same at each point. The same one-dimensional property holds for the single-trace layer. As a result any collection of local checks in a block forms a binary linear code on its points. Each nonzero word has at least 107 nonzero positions by the remaining power equations, and it has even weight by the constant equation. Its minimum distance is at least 108.

A binary linear subspace of dimension k and minimum weight d requires at least the sum of ceil(d/2^i) for i from zero through k−1 positions. To see the bound, choose a minimum-weight word. Restrict the code to its complement. The kernel consists of that word and zero. Every other coset has a representative with at most floor(d/2) ones inside the removed positions, so its restricted weight is at least ceil(d/2). Apply the same argument recursively.

Four dimensions would require at least 108 + 54 + 27 + 14 = 203 positions. Three require at least 108 + 54 + 27 = 189 positions. A block of 202 therefore contributes at most three checks, and the block of 188 at most two. The total is bounded by

    19 W + 19 × 3 + 2 = 19 W + 59.

| Parity wires | Constructed in native order | Upper bound over all orders |
|---:|---:|---:|
| 14 | 241 | 325 |
| 20 | 331 | 439 |
| 25 | 406 | 534 |

If the six disjoint GF(4) pair coordinates are changed separately at each point, two independent pure cubic contractions still cannot be represented in the same six pair products. The polar-rank argument in METHOD.md proves this. The remaining nonzero coefficient may vary with the point, so one may lose even weight but still has distance 107. Split into 18 blocks of 201, one of 200 and one of 208. Four dimensions require 107 + 54 + 27 + 14 = 202 positions, and five require 209. Thus there are at most 19 W + 19 × 3 + 4 = 19 W + 61 checks, giving 327 at width 14. This last assertion assumes the local coordinates remain GF(4)-linear projections whose norms have only odd twist differences.

Even granting an oracle that supplies all twelve independent cubic traces at each point for free, each nontrivial relation still occupies 106 or more cuts. The weaker width-times-length bound then gives at most 531 checks at width 14 and 949 at width 25. Same-point linear dependencies among gratuitously supplied redundant rows cannot be charged as gate savings.

## Scope of the result

The unrestricted 32,891-AND construction uses a different memory model. A different cost tradeoff could arise from a new zero predicate, a nonlinear representation of the state, a different decoder, or changes outside the scan. These are not ruled out here. No claim is made about a global lower bound on the number of gates in a Reed–Solomon decoder.
