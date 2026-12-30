<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10 #124 · Streaming 4|7 angle loaders

**The complete J=5 strict-XOR synthetic family costs 2,684 CCX per pass.** At λ = 46.95, 24/63/24 projects to **198,302,715**. The J=4 family costs 2,872 CCX and projects to **201,504,611.10** on that shape. Both use 75 words and the original Windows Kickmix recovery function. No new chemistry-qualified score is claimed.

For job_03, the first strict-XOR target on 24/63/24 is **one dense J=5 batch and fourteen r12 L12 transitions**. Train for zero raw ANF coefficients at 9, 11 and 13 as well as a mixed rank at most 12. The complete synthetic example uses 358 for B0, twelve 166s and two 167s. A real export needs fresh compilation, a fresh λ and both chemistry checks. The archived 24/63/24 diagnostic failed its two-body test. No live training export was used.

[All receipts, source digests, profiles and sensitivity calculations](results.json) · [Compiler](stream47.py) · [Native solver](stream47.cpp) · [Global cover search](global47.cpp) · [CLI](compile47.py) · [Proof and replay](verify47.py)

## VERIFIED complete circuits and PROJECTED walk scores

Each family uses a separately generated synthetic table. The final J=4 transition depends on its predecessor. Their r12 follower masks differ. This is a feasibility demonstration for each chosen recipe. Width alone cannot explain the difference in score.

| Receipt | J | Loaders | Followers | CCX/pass | Both passes | Loader Q | Shots/dir/loader |
|---|---|---|---|---|---|---|---|
| [families/J5](families/J5/audit.json) | 5 | 15 | r12 L12 | 2684 | 5368 | 128 | 101632 |
| [families/J4](families/J4/audit.json) | 4 | 19 | r12 L8 | 2872 | 5744 | 128 | 101632 |

* J=5 in batch order — 358, 166, 167, 166, 166, 166, 166, 166, 166, 167, 166, 166, 166, 166, 166. Concatenated KMB SHA-256 `da7bc8bc9eab8dd2a7f7728bd85556a89c9d94fbb3390d88fe910c09fafd4505`.
* J=4 in batch order — 280, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144, 144. Concatenated KMB SHA-256 `e76eb225889cadc3d0830c2f12d3d27458a99fd89a3f8be08500f689d5708bf2`.

The J=4 initial fourth lane is constrained to L8 so the last transition can erase that lane. B18 writes three new fields and clears the previous fourth. The official call used num_angles=75 and checked the zero padding. J=5 needs no padding.

| Shape | J | Fixed T | Q | CCX/pass | Projected score | λ at 200M | Spare integer CCX/pass below 200M |
|---|---|---|---|---|---|---|---|
| 24/63/24 | 5 | 5462 | 390 | 2684 | 198,302,715.00 | 47.351847906 | 46 |
| 24/63/22 | 5 | 5245 | 390 | 2684 | 194,329,336.50 | 48.320033244 | 154 |
| 24/63/20 | 5 | 5020 | 389 | 2684 | 189,721,757.40 | 49.493532680 | 281 |
| 24/63/24 | 4 | 5462 | 383 | 2872 | 201,504,611.10 | 46.599429903 | -42 |
| 24/63/22 | 4 | 5245 | 383 | 2872 | 197,602,549.65 | 47.519629765 | 66 |
| 24/63/20 | 4 | 5020 | 382 | 2872 | 193,051,263.60 | 48.639930270 | 193 |

## VERIFIED loader pricing

Each cell shows **arbitrary-word strict XOR / borrowed signs**, in CCX per loader. Every row represents one specified transition. A rank and mask count alone do not determine a universal price. The 1,588-address cases apply to C=24, 22 and 20 because C does not change A. Matrix values use the best verified 4|7 candidate for each exact delta and mode. The unmodified older controls below stay separate.

### A = 1,588

| J | Mixed rank | Full L15 | L12 | L10 | L8 |
|---|---|---|---|---|---|
| 5 | 30 | 359 / 339 | 310 / 298 | — | 228 / 218 |
| 5 | 24 | 306 / 291 | 258 / 248 | — | 204 / 199 |
| 5 | 20 | 272 / 262 | 223 / 218 | 206 / 201 | 171 / 171 |
| 5 | 16 | 244 / 234 | 207 / 202 | 175 / 173 | 156 / 156 |
| 5 | 14 | 232 / 227 | 194 / 186 | 163 / 163 | 148 / 148 |
| 5 | 12 | 214 / 209 | 166 / 166 | 155 / 154 | 144 / 144 |
| 4 | 24 | 279 / 271 | 244 / 236 | — | 197 / 193 |
| 4 | 20 | 258 / 250 | 216 / 212 | 199 / 195 | 171 / 171 |
| 4 | 16 | 230 / 222 | 200 / 196 | 173 / 173 | 156 / 156 |
| 4 | 14 | 223 / 219 | 178 / 178 | 163 / 163 | 148 / 148 |
| 4 | 12 | 207 / 203 | 166 / 166 | 153 / 153 | 144 / 144 |

### A = 1,714

| J | Mixed rank | Full L15 | L12 | L10 | L8 |
|---|---|---|---|---|---|
| 5 | 30 | 399 / 379 | 341 / 323 | — | 253 / 243 |
| 5 | 24 | 339 / 323 | 282 / 272 | — | 221 / 215 |
| 5 | 20 | 313 / 302 | 262 / 251 | 231 / 226 | 192 / 184 |
| 5 | 16 | 282 / 270 | 225 / 218 | 191 / 181 | 165 / 164 |
| 5 | 14 | 249 / 243 | 207 / 196 | 172 / 171 | 159 / 158 |
| 5 | 12 | 233 / 225 | 175 / 175 | 164 / 162 | 152 / 152 |
| 4 | 24 | 303 / 295 | 268 / 260 | — | 213 / 209 |
| 4 | 20 | 298 / 290 | 247 / 239 | 224 / 220 | 184 / 184 |
| 4 | 16 | 257 / 253 | 216 / 211 | 181 / 181 | 164 / 164 |
| 4 | 14 | 241 / 235 | 187 / 186 | 171 / 171 | 158 / 158 |
| 4 | 12 | 221 / 218 | 174 / 174 | 162 / 162 | 152 / 152 |

### A = 1,501

| J | Mixed rank | Full L15 | L12 | L10 | L8 |
|---|---|---|---|---|---|
| 5 | 30 | 328 / 306 | 288 / 268 | — | 210 / 200 |
| 5 | 24 | 282 / 267 | 240 / 230 | — | 198 / 188 |
| 5 | 20 | 254 / 244 | 211 / 206 | 202 / 192 | 170 / 170 |
| 5 | 16 | 226 / 216 | 195 / 190 | 167 / 167 | 150 / 150 |
| 5 | 14 | 214 / 204 | 180 / 179 | 157 / 157 | 143 / 143 |
| 5 | 12 | 202 / 197 | 160 / 160 | 148 / 148 | 138 / 138 |
| 4 | 24 | 261 / 259 | 226 / 224 | — | 185 / 185 |
| 4 | 20 | 240 / 235 | 204 / 202 | 188 / 187 | 170 / 170 |
| 4 | 16 | 212 / 207 | 188 / 183 | 167 / 167 | 150 / 150 |
| 4 | 14 | 200 / 195 | 172 / 172 | 157 / 157 | 142 / 142 |
| 4 | 12 | 195 / 192 | 160 / 160 | 148 / 148 | 138 / 138 |

L15 uses all nonconstant masks. L10 and L8 are explicit design choices. The raw omission test includes the pure low component and applies only to observable coefficients in the partial last bank.

| L | Retained ANF masks | Omitted masks |
|---|---|---|
| 15 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 | none |
| 12 | 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15 | 9, 11, 13 |
| 10 | 1, 2, 3, 4, 5, 6, 7, 8, 10, 12 | 9, 11, 13, 14, 15 |
| 8 | 1, 2, 3, 4, 5, 7, 8, 12 | 6, 9, 10, 11, 13, 14, 15 |

### Matched input provenance

* At 1,588 the dense B1 at each J uses the unchanged #106 b2joint_3 diagnostic. Its prior errors were 19.908398 and 22.663115 mHa. J=5 r24, r20 and r16 at L15 and L12 use the exact #112 fixtures. The remaining entries are synthetic. None of these prices certifies a new fit.
* At 1,501 both dense B1s use #106 compressed. Its J=5 B14 is the r20 L15 case. The r20 L12 row uses the changed #112 fixture. J=5 r16 L12 uses the unchanged #111 F02_L12_fit_one20_2_1 B14. #106 and #111 export bytes match their prior passing raw replay receipts. The chemistry checks belong to the original 75-word tables. No refit or new integral replay was performed.
* At 1,714 all entries are synthetic. Other unspecified entries at 1,501 are synthetic. The generation seed, exact pair, and every delta and source digest are retained for replay. J=4 and J=5 B1 span different columns.

| Exact input | Inherited receipt replay | Inherited CCX-equivalent | New strict / sign |
|---|---|---|---|
| 1,501 #106 B1 | [controls/prior1501_30](controls/prior1501_30/audit.json) | 289 | 328 / 306 |
| 1,501 #106 B1 cubic | [controls/bridge1501](controls/bridge1501/audit.json) | 288.5 | 328 / 306 |
| 1,501 #106 B14 | [controls/stage1501_20_1](controls/stage1501_20_1/audit.json) | 249 | 254 / 244 |
| 1,501 changed B14 | [controls/omit1501_20](controls/omit1501_20/audit.json) | 211 | 211 / 206 |
| 1,501 #111 B14 | [controls/stage1501_16_0](controls/stage1501_16_0/audit.json) | 196 | 195 / 190 |
| 1,588 diagnostic B1 | [controls/borrow1588](controls/borrow1588/audit.json) | 320 | 359 / 339 |

The comparison controls are inherited Apache KMBs reverified on the same deltas. The 288.5 entry is a symbolic expectation with one conditional CCZ. Its fresh observed mean was 288.499573201. The additional real #111 B12 rank-20 check measured 254 / 244.

### What consumed the gates

| A | J | r | L | Mode | Plan | Work | Distinct nonlinear high rank | High CCX | Low CCX | Writes | Evictions | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1588 | 5 | 30 | 15 | strict | 555 | 82 | 92 | 146 | 11 | 202 | 69 | 359 |
| 1588 | 5 | 30 | 15 | sign | 555 | 87 | 92 | 126 | 11 | 202 | 44 | 339 |
| 1588 | 4 | 24 | 15 | strict | 555 | 89 | 92 | 106 | 11 | 162 | 20 | 279 |
| 1588 | 4 | 24 | 15 | sign | 555 | 93 | 92 | 98 | 11 | 162 | 8 | 271 |
| 1588 | 5 | 16 | 12 | strict | global12 | 82 | 92 | 110 | 8 | 89 | 36 | 207 |
| 1588 | 5 | 16 | 12 | sign | global12 | 87 | 92 | 105 | 8 | 89 | 26 | 202 |
| 1588 | 5 | 12 | 12 | strict | global12 | 82 | 92 | 92 | 8 | 66 | 18 | 166 |
| 1588 | 5 | 12 | 12 | sign | global12 | 87 | 92 | 92 | 8 | 66 | 13 | 166 |
| 1588 | 4 | 12 | 8 | strict | 8 | 89 | 92 | 92 | 4 | 48 | 7 | 144 |
| 1588 | 4 | 12 | 8 | sign | 44 | 93 | 92 | 92 | 4 | 48 | 1 | 144 |
| 1714 | 5 | 30 | 15 | strict | 555 | 82 | 100 | 186 | 11 | 202 | 107 | 399 |
| 1714 | 5 | 30 | 15 | sign | 555 | 87 | 100 | 166 | 11 | 202 | 84 | 379 |
| 1501 | 5 | 16 | 12 | strict | global12 | 82 | 86 | 98 | 8 | 89 | 24 | 195 |
| 1501 | 5 | 16 | 12 | sign | global12 | 87 | 86 | 93 | 8 | 89 | 14 | 190 |

The 92 nonlinear directions at A=1,588 describe one simultaneous high basis. Dense paired writes can require both controls to be linear combinations of many banks. The next cut can use a direction that a previous cut discarded. HMR removes a wire without a Toffoli charge when its quadratic repair exists. A newly needed direction still costs a product. Even an ideal 92-product high span with the observed J=4 dense write plan and 11 low products exceeds 220. This calculation constrains that plan only.

## PROJECTED job_03 budgets

The original SpinFreeData_V1 was evaluated at N=76, χ=10, β=7 and cross-checked against resource_costs. Q includes 7J persistent word qubits and the larger of preparation and loader temporary space. For one-way price P, the score model is λ × Q × (T_nl + 2P). All main tables fix λ = 46.95 as a planning assumption. It has not been measured on the synthetic words. Budget arithmetic uses rational numbers. The JSON includes strict and inclusive thresholds and alternative λ values.

| Shape | J | Loaders | Outer | Inner | Givens | T_nl | Q | P <220M | P <210M | P <200M |
|---|---|---|---|---|---|---|---|---|---|---|
| 24/63/24 | 5 | 15 | 395 | 3117 | 1950 | 5462 | 390 | 3276 | 3003 | 2730 |
| 24/63/24 | 4 | 19 | 395 | 3117 | 1950 | 5462 | 383 | 3386 | 3108 | 2830 |
| 24/63/22 | 5 | 15 | 382 | 2913 | 1950 | 5245 | 390 | 3384 | 3111 | 2838 |
| 24/63/22 | 4 | 19 | 382 | 2913 | 1950 | 5245 | 383 | 3494 | 3216 | 2938 |
| 24/63/20 | 5 | 15 | 369 | 2701 | 1950 | 5020 | 389 | 3512 | 3239 | 2965 |
| 24/63/20 | 4 | 19 | 369 | 2701 | 1950 | 5020 | 382 | 3623 | 3344 | 3065 |
| 26/63/20 | 5 | 15 | 380 | 2879 | 1950 | 5209 | 390 | 3402 | 3129 | 2856 |
| 26/63/20 | 4 | 19 | 380 | 2879 | 1950 | 5209 | 383 | 3512 | 3234 | 2956 |
| 15/95/29 | 5 | 15 | 343 | 3458 | 1950 | 5751 | 405 | 2909 | 2646 | 2383 |
| 15/95/29 | 4 | 19 | 343 | 3458 | 1950 | 5751 | 398 | 3011 | 2743 | 2476 |

### Minimum follower counts in the verified 4|7 menu

Entries give the number of dense leaders plus the number and type of followers. At least one dense leader is retained in this planning model. The JSON also prices all-follower designs separately. Each row minimizes follower count, breaking ties by larger r × L and then larger r. This tie-break is a heuristic for training flexibility. The lowest score at a fixed width comes from using the cheapest follower for every available transition. Mixed-profile optima in the JSON maximize total r × L at the minimum follower count. These are exact discrete calculations conditional on repeating the measured unit prices. They do not prove that the profile can fit the chemistry, or that a different table will have those unit prices.

#### Strict arbitrary-word XOR

| Shape | J | Leader | Below 220M | Below 210M | Below 200M | Cheapest with one leader |
|---|---|---|---|---|---|---|
| 24/63/24 | 5 | 359 | 5 + 10 × r14 L8 (219.946M) | 3 + 12 × r16 L8 (208.007M) | 2 + 13 × r14 L8 (196.765M) | 186.987M |
| 24/63/24 | 4 | 279 | 4 + 15 × r14 L8 (218.192M) | 2 + 17 × r14 L8 (208.769M) | none | 201.469M |
| 24/63/22 | 5 | 359 | 5 + 10 × r16 L8 (218.902M) | 4 + 11 × r14 L8 (208.245M) | 3 + 12 × r12 L8 (198.760M) | 183.013M |
| 24/63/22 | 4 | 279 | 5 + 14 × r14 L8 (219.001M) | 3 + 16 × r14 L8 (209.578M) | 1 + 18 × r12 L8 (197.567M) | 197.567M |
| 24/63/20 | 5 | 359 | 6 + 9 × r14 L8 (219.016M) | 5 + 10 × r12 L8 (209.848M) | 3 + 12 × r16 L8 (199.401M) | 178.435M |
| 24/63/20 | 4 | 279 | 6 + 13 × r14 L8 (219.093M) | 4 + 15 × r14 L8 (209.695M) | 2 + 17 × r12 L8 (197.858M) | 193.015M |
| 26/63/20 | 5 | 399 | 4 + 11 × r12 L10 (219.891M) | 3 + 12 × r14 L8 (209.088M) | 2 + 13 × r12 L8 (196.966M) | 187.921M |
| 26/63/20 | 4 | 303 | 4 + 15 × r12 L8 (219.253M) | 2 + 17 × r12 L8 (208.392M) | none | 202.961M |
| 15/95/29 | 5 | 328 | 4 + 11 × r14 L8 (219.069M) | 3 + 12 × r12 L8 (209.752M) | 1 + 14 × r14 L8 (197.963M) | 195.300M |
| 15/95/29 | 4 | 261 | 3 + 16 × r12 L8 (219.244M) | none | none | 210.050M |

#### Reachable sign subspace only

| Shape | J | Leader | Below 220M | Below 210M | Below 200M | Cheapest with one leader |
|---|---|---|---|---|---|---|
| 24/63/24 | 5 | 339 | 5 + 10 × r16 L8 (219.213M) | 4 + 11 × r14 L8 (209.289M) | 2 + 13 × r16 L8 (199.108M) | 186.254M |
| 24/63/24 | 4 | 271 | 5 + 14 × r12 L8 (219.450M) | 2 + 17 × r14 L8 (208.194M) | none | 201.181M |
| 24/63/22 | 5 | 339 | 6 + 9 × r14 L8 (219.305M) | 4 + 11 × r16 L8 (208.538M) | 3 + 12 × r14 L8 (198.321M) | 182.281M |
| 24/63/22 | 4 | 271 | 5 + 14 × r14 L8 (217.562M) | 3 + 16 × r14 L8 (208.715M) | 1 + 18 × r14 L8 (199.868M) | 197.279M |
| 24/63/20 | 5 | 339 | 6 + 9 × r14 L10 (219.564M) | 5 + 10 × r12 L10 (209.848M) | 4 + 11 × r12 L8 (199.073M) | 177.704M |
| 24/63/20 | 4 | 271 | 6 + 13 × r12 L10 (219.703M) | 4 + 15 × r14 L8 (208.547M) | 2 + 17 × r14 L8 (199.723M) | 192.728M |
| 26/63/20 | 5 | 379 | 4 + 11 × r14 L10 (219.781M) | 3 + 12 × r16 L8 (209.088M) | 2 + 13 × r14 L8 (198.358M) | 187.188M |
| 26/63/20 | 4 | 295 | 4 + 15 × r12 L8 (218.102M) | 2 + 17 × r12 L8 (207.816M) | none | 202.673M |
| 15/95/29 | 5 | 306 | 4 + 11 × r16 L8 (218.651M) | 3 + 12 × r14 L8 (209.524M) | 1 + 14 × r12 L10 (199.788M) | 194.464M |
| 15/95/29 | 4 | 259 | 3 + 16 × r12 L8 (219.020M) | 1 + 18 × r12 L8 (209.976M) | none | 209.976M |

### If the initial batch is also constrained

No leader is mathematically required by the verifier. Calling every batch a follower means imposing the same rank and mask restriction on B0 relative to zero. This can change feasibility. The table shows the least expensive repeated unit price without a dense leader and the minimum follower count below 200M when zero leaders are allowed. These all-constrained examples have no full-family chemistry evidence.

| Shape | J | Minimum strict <200M | Cheapest strict recipe | CCX/pass | Projection |
|---|---|---|---|---|---|
| 24/63/24 | 5 | 2 + 13 × r14 L8 | 0 + 15 × r12 L8 | 2160 | 179.113M |
| 24/63/24 | 4 | 0 + 19 × r14 L8 | 0 + 19 × r12 L8 | 2736 | 196.614M |
| 24/63/22 | 5 | 3 + 12 × r12 L8 | 0 + 15 × r12 L8 | 2160 | 175.140M |
| 24/63/22 | 4 | 1 + 18 × r12 L8 | 0 + 19 × r12 L8 | 2736 | 192.711M |
| 24/63/20 | 5 | 3 + 12 × r16 L8 | 0 + 15 × r12 L8 | 2160 | 170.582M |
| 24/63/20 | 4 | 2 + 17 × r12 L8 | 0 + 19 × r12 L8 | 2736 | 188.173M |
| 26/63/20 | 5 | 2 + 13 × r12 L8 | 0 + 15 × r12 L8 | 2280 | 178.875M |
| 26/63/20 | 4 | 0 + 19 × r12 L8 | 0 + 19 × r12 L8 | 2888 | 197.531M |
| 15/95/29 | 5 | 1 + 14 × r14 L8 | 0 + 15 × r12 L8 | 2070 | 188.075M |
| 15/95/29 | 4 | none | 0 + 19 × r12 L8 | 2622 | 205.454M |

### Rank-12 L12 training option

Form the wordwise XOR delta between consecutive batches, starting from zero. Let D(h,l) be its output-bit vector at address 16h+l. The rank constraint is the GF(2) column rank of the legal rows D(h,l) ⊕ D(h,0) ⊕ D(0,l) ⊕ D(0,0). For each bank and each omitted mask m in {9,11,13}, require the XOR of D(h,l) over all submasks l of m to be zero whenever 16h+m is legal. Enforce these conditions on the quantized words. A lower floating-point factor rank alone does not ensure either condition.

These estimates use one full-rank leader and a common follower price. The 1,588 family above illustrates real variation across independently generated synthetic transitions. For each shape, the final column gives the number of additional integer CCX per pass permitted before reaching 200M. A negative number is the required saving.

| Shape | J | Leader | r12 L12 | CCX/pass | Projection | Headroom |
|---|---|---|---|---|---|---|
| 24/63/24 | 5 | 359 | 166 | 2683 | 198.266M | 47 |
| 24/63/24 | 4 | 279 | 166 | 3267 | 215.710M | -437 |
| 24/63/22 | 5 | 359 | 166 | 2683 | 194.293M | 155 |
| 24/63/22 | 4 | 279 | 166 | 3267 | 211.808M | -329 |
| 24/63/20 | 5 | 359 | 166 | 2683 | 189.685M | 282 |
| 24/63/20 | 4 | 279 | 166 | 3267 | 207.220M | -202 |
| 26/63/20 | 5 | 399 | 175 | 2849 | 199.713M | 7 |
| 26/63/20 | 4 | 303 | 174 | 3435 | 217.203M | -479 |
| 15/95/29 | 5 | 328 | 160 | 2568 | 207.014M | -185 |
| 15/95/29 | 4 | 261 | 160 | 3141 | 224.850M | -665 |

### Alternative using reverified earlier dense loaders

These are separate projections. The previous 3|8 dense circuits were measured on the same transitions. Their reuse as prices for other leaders is an assumption. For the cubic case, eligibility uses the expected price. A salt-dependent borderline case must be rerun.

| Shape | Mode | Inherited leader | Below 220M | Below 210M | Below 200M |
|---|---|---|---|---|---|
| 24/63/24 | sign | 320 | 6 + 9 × r14 L8 (219.103M) | 4 + 11 × r16 L8 (209.728M) | 3 + 12 × r12 L8 (198.449M) |
| 24/63/22 | sign | 320 | 6 + 9 × r16 L8 (217.767M) | 5 + 10 × r14 L8 (208.831M) | 3 + 12 × r16 L8 (199.749M) |
| 24/63/20 | sign | 320 | 7 + 8 × r16 L8 (219.090M) | 6 + 9 × r12 L8 (209.154M) | 4 + 11 × r14 L8 (197.904M) |
| 15/95/29 | strict | 288.5 | 5 + 10 × r14 L8 (218.594M) | 3 + 12 × r12 L10 (209.809M) | 2 + 13 × r12 L8 (199.522M) |

## Construction and checks

The compiler factors the legal mixed tensor after removing its pure low and high components. Möbius inversion gives the low ANF masks. It extends only unobservable tail coefficients. In a paired write, (u(h) ⊕ b(l))(v(h) ⊕ a(l)) supplies the two mixed products u·a and v·b. Their pure high and low spill is corrected by linear broadcasts. A high correction can be written at any previous birth in its span.

The staged searches include 5+5+5, 7+8, 6+6, 4+4 and 5+5. The global search draws constraints from the flattening nullspace. For each output vector it solves the compatible low kernel, accepts two independent columns with a legal product spill and solves the final basis exactly. Search is bounded. The selected minimum is over emitted candidates only. The compiler does not guarantee a global circuit optimum.

At a cut, the scheduler extends the desired space with live directions. It eliminates a quotient pivot from surviving wires and proves its HMR correction over the remaining basis. A random linear form u is chosen. The native solver finds v in the kernel of multiplication by u modulo the current plus desired space, with u·v outside the live span. A final combination schedule discharges the remaining phase terms.

Strict mode leaves every initial word symbol independent. Sign mode first exposes bit 6 ⊕ bit 5, borrows the resulting zeros, transfers each spent sign ancilla to clean scratch and restores the public bits. Public qubits are never measured. The proof covers all legal addresses and every word input with matching sign bits in sign mode. That is a narrower contract than the official arbitrary-z XOR specification. Use strict mode for general exports.

| Eviction control | CCX | CCZ_IF | Expected | Observed mean | Receipt |
|---|---|---|---|---|---|
| Early + CCZ_IF | 362 | 1 | 362.5 | 362.500122993 | [controls/cubic_True](controls/cubic_True/audit.json) |
| Early + recompute | 363 | 0 | 363 | 363.000000000 | [controls/cubic_redo](controls/cubic_redo/audit.json) |
| Keep parent | 363 | 0 | 363 | 363.000000000 | [controls/cubic_False](controls/cubic_False/audit.json) |

The cubic ablation compares early eviction and conditional correction, early eviction and coherent recomputation, and keeping the parent. One independent HMR bit sets a conditional CCZ with probability one half. Holding a parent can still be preferable when capacity permits.

**407 retained KMBs across 375 receipts**, 2008 calls to unmodified dfthcsos.scoreinfra.circuits.recover_words_from_circuits, 41,617,280 loader executions per direction and 4,479 rejected mutations. Maximum loader width 128. Zero Z_POW, word, phase, scratch or selection errors. The isolated official calls run zero → delta → zero. The symbolic proof checks two consecutive applications on the full declared input domain, including the actual nonzero boundaries. Both full families run through all 75 columns. Salts use the concatenated KMB digest, with four groups of 16 or eight groups of 8 shots per address per direction. No Kaggle salt certification or submission was attempted.

The final ledger recomputes rank and mask support from packed physical words independently of the compiler. [Additional symbolic tests](sanity.json) cover fully occupied seven-bit words, zero, pure high, a last-row impulse and sign extension. Decoded KMBs are reserialized byte for byte. The symbolic simulator propagates all address rows together and keeps input-word symbols separate from Boolean constants. Every HMR creates an independent phase coefficient. Each must vanish on all rows, with all scratch zero after both directions. The tests inject address, output, phase, scratch, reference, public measurement and rotation faults and delete gates, including CCZ where present.

Peak simulator process RSS was **156,995,584 bytes**. The highest Windows job commit was 195,633,152 bytes. The two compiler build trees sampled 63,516,672 and 65,830,912 bytes. A Windows Job limits process commit to 260 MB and job commit to 275 MB. SetProcessWorkingSetSizeEx enforces a 282 MB hard working-set maximum, lowered to 102 MB for the second batch. The conservative sum of the two simulator process peaks was 258,473,984 bytes. No external process inspection, WSL, GPU, leaderboard traffic or new chemistry evaluation was needed.

## Reproduce on Windows

Use this directory, the original sibling Apache #112 plane library, the official verifier and the native Windows Kickmix installation. The compiler checks the #112 DLL hash. NumPy and psutil are required. The source and dependency hashes are in results.json. Use fresh output names. Each successful audit retains its KMB files and receipts.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:TEMP = (Get-Location).Path
$env:TMP = $env:TEMP
python -B build.py
python -B build_global.py
python -B stream47.py compile D:\path\to\preset_A.npz --J 5 --mode strict --out preset_A_J5
python -B stream47.py replay families/J5
python -B stream47.py replay families/J4
python -B stream47.py synthetic --J 5 --out replay_J5 --chunk 8
python -B stream47.py synthetic --J 4 --out replay_J4 --chunk 8
python -B atlas.py
python -B refine.py early
python -B refine.py controls
python -B refine.py late
python -B sanity.py
python -B ledger.py
python -B report.py
python -B check_results.py
~~~

Substitute the real .npz path containing angle_words or a .npy array of shape (A,75). Add --try-cubic to test a conditional CCZ eviction against holding its parent on dense transitions. The CLI refuses out-of-tree output folders and nonempty family destinations. Replaying a receipt reads its exact bytes and verifies its hashes. The atlas resumes completed rows. Archived KMBs from #121 are used only as labeled controls. See [NOTICE](NOTICE) and [LICENSE](LICENSE).
