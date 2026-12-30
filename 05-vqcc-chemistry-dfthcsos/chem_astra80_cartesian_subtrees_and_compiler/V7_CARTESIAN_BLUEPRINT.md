# FeMoCo V7 | Cartesian and reversible compiler study

**No new chemistry-passing record.** The exact #78 strict11 table passes the mathematical checks and costs **4,039 CCX/pass, 286.770217M** in the best circuit emitted here. The comparison point is 277.677784M. Among ten complete Cartesian chemistry tests only one had a conditional cost below 243M. The T3 chart on 11/127/37 costs 3,028 CCX and gives **913.100 mHa** at seven bits. The best new tied fit across the search still gives **93.893 mHa** after progressive locking.

**Decision for #81.** Retain 11/127/42 as the control. Test a learned 22-column, six-low-feature transition on the last batch before extending it across the eleven followers. A connected 2,806-CCX circuit exists with the original first four batches and exact M8 gauge. Its hand-projected table fails at 5,787.35 mHa. Stop early if a one-batch joint lock cannot recover chemistry. See the [GPU spec](V7_GPU_SPEC.md).

The reported model uses λ_eff × Q × (T_nl + 2 CCX_pass). Costs for failed and synthetic tables are **conditional at λ_eff=46.94**. The unchanged-CCX shape sensitivity uses the measured strict11 normalization. Failed chemistry gives no finite official score. No salt, release binary, upload or GPU was used. All counts are constructive upper bounds.

## 1. Audit of strict11

The input SHA-256 is 505b7b61e3e334de4aae98a11786b43f290feacb789802313b54a505ccce346b. The post-sign words match the saved hash be3e0f244fc810097cb513eca6a1182fb93fdd99ea8695c7fed671edd4972679 byte for byte. The unmodified angle-word evaluator gave **19.709327 / 19.530649 mHa**, λ_eff **46.9323337705202**, Λ **283.2720747** and gap **3.914912** before and after the rewrite within rounding. Q=407, T_outer=364, T_inner=4,621, T_givens=1,950 and T_nl=6,935.

The five saved controls change across **48, 50, 44, 38 and 43** of the 92 complete half-bank pairs. They cannot serve as five pure-M16 controls. Physical m16 is 35,30,30,30 then eleven 24s. Every follower has L16=15. None has the three low checks. A direct 4+7 split with the mixed control wires excluded costs 295 per follower and **4,357 CCX/pass, 298.918745M**. The first four M8 leaders cost 286, 276, 275 and 275.

The cheaper construction unfolds the 24 independent M16 columns on M8. Write each dependent column as their XOR plus a pure M16-high and a pure M16-low function. Splitting the latter into two halves leaves an M8-low function plus address bit 3 times the difference of the two halves. Those corrections have rank 5 or 6. The 24 main columns cost 84 writes and the correction costs 5 or 6. The exact M8 gauge is usable throughout. [Trace ledger and metrics](f11_strict11_audit.json)

| Loaders | CCX per loader | Subtotal |
|---|---|---:|
| 0–3 | 286, 276, 275, 275 | 1,112 |
| 4–14 | 266, 265, 266, 266, 266, 266, 266, 266, 267, 266, 267 | 2,927 |

At the measured λ the strict upper bounds on CCX/pass for 277.677784M, 270M, 243.73M, 243M and 195M are **3,800, 3,600, 2,912, 2,893 and 1,636**. The deficit to beat #61 is 239 CCX. Holding 4,039 CCX fixed would give 275.933M at C=37 and 279.773M on 10/127/43. These are shape sensitivities. In an actual 42→37 copy truncation at fixed words, projecting each X onto its first 37 singular directions gave 28.012 mHa. After 25 exact W block sweeps the result was 24.648 mHa, e₁=96.030 mHa and λ_eff=63.280. [Copy ablation](results/C37_ablation.json) · [Thresholds](results/shape_sensitivity.csv)

## 2. State preparation

The [23,036 exact budget rows](cost_shapes_exact.csv) cover B in 63, 64, 95, 96, 127 and 128, every positive R with 76+RB≤2048, C from 1 to B, and J=5,6. The smaller-C rows describe costs alone. Q shares temporary preparation and angle workspace. The strict integer cap is ceil((target/(Qλ)−T_nl)/2)−1. The table uses J=5 and λ_eff=46.94. Separate columns give caps at 46.93.

| R/B/C | A | Q | Outer | Inner | Givens | T_nl | <243M | <220M | <195M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11/128/37 | 1484 | 407 | 335 | 4571 | 1950 | 6856 | 2931 | 2329 | 1675 |
| 10/128/43 | 1356 | 407 | 342 | 4789 | 1950 | 7081 | 2819 | 2217 | 1562 |
| 9/128/45 | 1228 | 407 | 335 | 4552 | 1950 | 6837 | 2941 | 2339 | 1684 |
| 10/127/43 | 1346 | 405 | 342 | 4349 | 1950 | 6641 | 3070 | 2465 | 1808 |
| 11/127/37 | 1473 | 405 | 335 | 4154 | 1950 | 6439 | 3171 | 2566 | 1909 |
| 28/64/24 | 1868 | 392 | 410 | 4209 | 1950 | 6569 | 3318 | 2693 | 2014 |
| 24/64/24 | 1612 | 392 | 395 | 3705 | 1950 | 6050 | 3578 | 2953 | 2273 |
| 22/64/24 | 1484 | 392 | 382 | 3453 | 1950 | 5785 | 3710 | 3085 | 2406 |
| 14/96/31 | 1420 | 405 | 343 | 3887 | 1950 | 6180 | 3301 | 2696 | 2038 |
| 16/96/27 | 1612 | 405 | 342 | 3872 | 1950 | 6164 | 3309 | 2704 | 2046 |
| 11/127/42 | 1473 | 407 | 364 | 4621 | 1950 | 6935 | 2892 | 2290 | 1635 |
| 28/63/24 | 1840 | 390 | 410 | 3525 | 1950 | 5885 | 3694 | 3066 | 2383 |
| 9/127/45 | 1219 | 405 | 335 | 4137 | 1950 | 6422 | 3180 | 2575 | 1917 |
| 14/95/31 | 1406 | 405 | 343 | 3451 | 1950 | 5744 | 3519 | 2914 | 2256 |
| 16/95/27 | 1596 | 405 | 342 | 3438 | 1950 | 5730 | 3526 | 2921 | 2263 |

A 127-row block straddles pairs and quads. A multiple of four keeps quads aligned because 76 mod 4 is zero. Even for B divisible by eight, 76 mod 8 is four. The first two-body octet is partial and octets can straddle later ρ boundaries. The experiments use absolute addresses, preserve each W row within its original ρ, and allow shared parameters across a boundary. Exemption applies to exactly 0..75.

## 3. Verified follower costs

The [690 selected cells](bit_tied_compiler_frontier.csv) are projected transition fixtures. The 324 partial cells have a second sparse implementation. Only compatible verified alternatives compete within each cell. The full five-lane width is 30. Six lanes have **36** payload bits, so the CSV includes 36 as well as the matched ranks. When the free bits consume the entire requested m, tied columns have only high offsets. Input and output ranks are over GF(2). Physical M16 rank is reported separately from the virtual bank rank. All costs include the physical scratch and phase cleanup.

For t tied bits, split the address into h, p remaining low bits and t fine bits. For the first E=ceil(76/2^(p+t)) banks append the nonzero fine values as extra high rows. Encode those rows with a reversible comparison and gated address bits. The partial bank still receives the exact tied two-body data. This costs H+E(2^t−1) virtual high rows. For two or three tied bits the benchmark uses M32-constant controls, a valid restricted choice of M16 gauge. The real T3 chain instead retains the actual M16 gauge and excludes incompatible high controls. The partial-MSB variant rotates the tied bits to the top of the low bank, applies the dense core and writes a sparse correction on the first 76 rows. CX-bracketed output fanout uses no temporary target.

### One constructed transition per cell

P1 and P2 tie all rows. E1–E3 exempt one-body rows. The last six columns exempt one-body rows and show partial ties as tied-address-bits / tied-MSBs. The inputs come from #74 and #60. Shorter shapes are slices and longer shapes are extended samples. Rows of this table are circuit fixtures only.

| A | J | m | P1 | E1 | P2 | E2 | E3 | 1/3 | 1/4 | 1/5 | 2/3 | 2/4 | 2/5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1219 | 5 | 18 | 131 | 136 | 91 | 101 | 76 | 210 | 209 | 198 | 206 | 202 | 191 |
| 1219 | 5 | 22 | 145 | 150 | 103 | 114 | 82 | 238 | 230 | 212 | 236 | 226 | 197 |
| 1219 | 5 | 24 | 152 | 157 | 109 | 120 | 85 | 251 | 237 | 219 | 248 | 229 | 200 |
| 1219 | 5 | 30 | 171 | 177 | 124 | 138 | 94 | 278 | 259 | 238 | 269 | 238 | 209 |
| 1219 | 6 | 18 | 130 | 135 | 91 | 101 | 75 | 209 | 208 | 199 | 209 | 205 | 195 |
| 1219 | 6 | 22 | 144 | 149 | 102 | 113 | 81 | 239 | 237 | 214 | 237 | 234 | 201 |
| 1219 | 6 | 24 | 151 | 156 | 108 | 119 | 84 | 252 | 245 | 221 | 250 | 240 | 204 |
| 1219 | 6 | 30 | 169 | 176 | 123 | 137 | 93 | 289 | 265 | 242 | 285 | 249 | 213 |
| 1219 | 6 | 36 | 193 | 198 | 150 | 161 | 102 | 311 | 287 | 263 | 294 | 258 | 222 |
| 1346 | 5 | 18 | 139 | 144 | 96 | 106 | 80 | 218 | 217 | 206 | 214 | 209 | 199 |
| 1346 | 5 | 22 | 153 | 158 | 108 | 118 | 86 | 246 | 238 | 220 | 243 | 234 | 205 |
| 1346 | 5 | 24 | 160 | 165 | 114 | 124 | 89 | 261 | 245 | 227 | 254 | 237 | 208 |
| 1346 | 5 | 30 | 180 | 186 | 130 | 142 | 98 | 287 | 267 | 248 | 277 | 246 | 217 |
| 1346 | 6 | 18 | 138 | 143 | 95 | 105 | 79 | 220 | 219 | 207 | 220 | 216 | 203 |
| 1346 | 6 | 22 | 152 | 162 | 107 | 117 | 85 | 253 | 248 | 222 | 248 | 242 | 209 |
| 1346 | 6 | 24 | 159 | 169 | 113 | 124 | 88 | 267 | 256 | 229 | 263 | 251 | 212 |
| 1346 | 6 | 30 | 179 | 195 | 129 | 141 | 97 | 301 | 277 | 250 | 296 | 260 | 221 |
| 1346 | 6 | 36 | 201 | 216 | 155 | 165 | 106 | 322 | 298 | 271 | 305 | 269 | 230 |
| 1473 | 5 | 18 | 147 | 152 | 101 | 111 | 84 | 233 | 231 | 216 | 229 | 224 | 209 |
| 1473 | 5 | 22 | 162 | 173 | 112 | 122 | 90 | 262 | 252 | 232 | 255 | 246 | 215 |
| 1473 | 5 | 24 | 170 | 180 | 118 | 129 | 93 | 277 | 259 | 239 | 266 | 249 | 218 |
| 1473 | 5 | 30 | 191 | 201 | 136 | 147 | 102 | 305 | 281 | 260 | 294 | 258 | 227 |
| 1473 | 6 | 18 | 146 | 151 | 99 | 110 | 83 | 247 | 243 | 223 | 248 | 238 | 216 |
| 1473 | 6 | 22 | 168 | 178 | 112 | 122 | 89 | 288 | 280 | 246 | 279 | 262 | 225 |
| 1473 | 6 | 24 | 175 | 185 | 118 | 128 | 92 | 303 | 288 | 253 | 297 | 275 | 228 |
| 1473 | 6 | 30 | 196 | 219 | 136 | 146 | 101 | 341 | 317 | 282 | 328 | 292 | 237 |
| 1473 | 6 | 36 | 225 | 240 | 160 | 170 | 110 | 362 | 338 | 303 | 337 | 301 | 250 |
| 1484 | 5 | 18 | 147 | 152 | 101 | 111 | 84 | 233 | 231 | 216 | 229 | 225 | 209 |
| 1484 | 5 | 22 | 163 | 173 | 112 | 123 | 90 | 262 | 251 | 232 | 256 | 246 | 215 |
| 1484 | 5 | 24 | 170 | 180 | 119 | 129 | 93 | 277 | 258 | 239 | 268 | 249 | 218 |
| 1484 | 5 | 30 | 191 | 201 | 136 | 147 | 102 | 306 | 280 | 260 | 294 | 258 | 227 |
| 1484 | 6 | 18 | 146 | 151 | 99 | 110 | 83 | 248 | 243 | 223 | 248 | 239 | 219 |
| 1484 | 6 | 22 | 168 | 178 | 112 | 122 | 89 | 288 | 280 | 246 | 282 | 264 | 225 |
| 1484 | 6 | 24 | 175 | 185 | 118 | 128 | 92 | 303 | 288 | 253 | 302 | 275 | 228 |
| 1484 | 6 | 30 | 196 | 219 | 136 | 146 | 101 | 341 | 317 | 282 | 328 | 292 | 237 |
| 1484 | 6 | 36 | 225 | 240 | 160 | 170 | 110 | 362 | 338 | 303 | 337 | 301 | 250 |
| 1840 | 5 | 18 | 183 | 189 | 113 | 122 | 95 | 311 | 295 | 273 | 308 | 289 | 245 |
| 1840 | 5 | 22 | 203 | 217 | 125 | 136 | 101 | 348 | 332 | 304 | 333 | 305 | 271 |
| 1840 | 5 | 24 | 224 | 237 | 132 | 142 | 104 | 375 | 341 | 318 | 347 | 308 | 275 |
| 1840 | 5 | 30 | 249 | 260 | 149 | 160 | 113 | 415 | 366 | 339 | 394 | 317 | 284 |
| 1840 | 6 | 18 | 188 | 194 | 112 | 121 | 94 | 338 | 331 | 288 | 338 | 318 | 260 |
| 1840 | 6 | 22 | 220 | 234 | 125 | 135 | 100 | 400 | 367 | 330 | 378 | 348 | 290 |
| 1840 | 6 | 24 | 239 | 250 | 131 | 141 | 103 | 416 | 388 | 340 | 409 | 353 | 293 |
| 1840 | 6 | 30 | 266 | 289 | 148 | 160 | 112 | 470 | 431 | 377 | 437 | 380 | 302 |
| 1840 | 6 | 36 | 311 | 327 | 173 | 183 | 121 | 495 | 460 | 412 | 446 | 401 | 317 |
| 1868 | 5 | 18 | 187 | 193 | 114 | 123 | 96 | 319 | 301 | 279 | 317 | 298 | 254 |
| 1868 | 5 | 22 | 207 | 221 | 127 | 137 | 102 | 358 | 338 | 310 | 343 | 311 | 275 |
| 1868 | 5 | 24 | 228 | 242 | 133 | 143 | 105 | 385 | 349 | 326 | 357 | 314 | 281 |
| 1868 | 5 | 30 | 255 | 266 | 151 | 161 | 114 | 425 | 374 | 347 | 402 | 323 | 290 |
| 1868 | 6 | 18 | 192 | 198 | 113 | 122 | 95 | 346 | 337 | 294 | 346 | 327 | 267 |
| 1868 | 6 | 22 | 224 | 238 | 126 | 136 | 101 | 410 | 378 | 337 | 390 | 354 | 293 |
| 1868 | 6 | 24 | 244 | 256 | 132 | 143 | 104 | 426 | 394 | 346 | 421 | 359 | 297 |
| 1868 | 6 | 30 | 272 | 295 | 150 | 161 | 113 | 481 | 439 | 385 | 447 | 386 | 306 |
| 1868 | 6 | 36 | 319 | 335 | 174 | 184 | 122 | 509 | 468 | 420 | 456 | 407 | 323 |

### Low-check and paired-plane fusion

For D=Bₖ XOR Bₖ₋₁ remove additive row and column terms. The two measured dimensions m and L are the output and low unfoldings of the remainder. For L=12 enforce three disjoint four-sums on (0,1,8,9), (2,3,10,11) and (4,5,12,13). These eliminate three directions specifically in the second phase. The eight first-phase slices use four scratch products and the #77 beam solver. The second phase uses seven scratch products and contracts the surviving planes with #79. A single high cache spans both phases. Tail cells have an additive completion. L=6 here uses a separate single-phase rank-six fixture with all eleven low products. The next section uses a more efficient structured basis. A projection does not prove that a permutation of the original words exists.

| A | J | L | m14 | m16 | m18 | m20 | m22 | m24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1219 | 5 | 12 | 154 | 165 | 177 | 188 | 200 | 212 |
| 1219 | 5 | 6 | 117 | 123 | 129 | 135 | 141 | 147 |
| 1219 | 6 | 12 | 153 | 164 | 176 | 187 | 199 | 210 |
| 1219 | 6 | 6 | 116 | 122 | 128 | 134 | 140 | 146 |
| 1346 | 5 | 12 | 162 | 173 | 185 | 196 | 208 | 219 |
| 1346 | 5 | 6 | 125 | 131 | 137 | 143 | 149 | 156 |
| 1346 | 6 | 12 | 161 | 172 | 186 | 198 | 210 | 221 |
| 1346 | 6 | 6 | 124 | 130 | 136 | 142 | 152 | 161 |
| 1473 | 5 | 12 | 172 | 183 | 195 | 211 | 225 | 236 |
| 1473 | 5 | 6 | 133 | 139 | 145 | 151 | 157 | 171 |
| 1473 | 6 | 12 | 177 | 188 | 206 | 227 | 242 | 253 |
| 1473 | 6 | 6 | 138 | 144 | 150 | 156 | 170 | 183 |
| 1840 | 5 | 12 | 235 | 241 | 255 | 274 | 308 | 335 |
| 1840 | 5 | 6 | 162 | 179 | 187 | 193 | 199 | 217 |
| 1840 | 6 | 12 | 246 | 252 | 270 | 299 | 335 | 358 |
| 1840 | 6 | 6 | 167 | 185 | 194 | 200 | 214 | 232 |

## 4. Connected experiments and depth

The six-feature chart uses the four low address bits and the products l₀l₁, l₂l₃. All 16 low labels are distinct. Pair (l₀,l₀l₁), (l₂,l₂l₃) and (l₁,l₃). The third low correction l₁l₃ is the only additional product. Hence three low products plus at most 3m paired writes and a measured high cache. The test below held all four strict11 leaders fixed, used no M16 word controls, and chose the nearest of 128 constant-plus-feature bit functions in each bank. Inactive columns had just an intercept. The chemistry columns use the original W and offsets with these altered words. Every projection failed.

| m | Min | Max | Pass | Conditional M | Changed words | e₁ mHa | e₂ mHa | λ_eff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 164 | 166 | 2931 | 244.481 | 65014 | 31852.656 | 5782.243 | 346.408 |
| 22 | 154 | 154 | 2806 | 239.705 | 66703 | 31888.310 | 5787.350 | 346.111 |
| 20 | 148 | 148 | 2740 | 237.183 | 68466 | 31767.693 | 5789.434 | 347.153 |
| 18 | 142 | 142 | 2674 | 234.662 | 69744 | 31981.367 | 5799.050 | 346.633 |

For four leaders totaling 1,112, [the repeated-follower sensitivity](results/depth.csv) gives these J=5 cutoffs at 46.94. Each number is the largest tested m that clears the stated budget at L=12 or L=6 under that allowance. The strict11 gauge cannot simply be substituted for an M16-only control set. The smaller R shape also needs its own leaders. A dash means no tested width cleared the budget.

| Shape | L | <270M | <243.73M | <243M | <195M |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11/127/42 | 12 | 22 | — | — | — |
| 11/127/42 | 6 | 24 | 22 | 22 | — |
| 11/127/37 | 12 | 24 | 16 | 16 | — |
| 11/127/37 | 6 | 24 | 24 | 24 | — |
| 10/127/43 | 12 | 24 | 16 | 16 | — |
| 10/127/43 | 6 | 24 | 24 | 24 | — |
| 28/63/24 | 12 | 20 | 14 | — | — |
| 28/63/24 | 6 | 24 | 24 | 24 | — |

### Synthetic all-batch paths

Each pass starts at zero and includes the initial gauge write and final zero padding. J=6 has thirteen loaders and clears the last three words. The five-lane sign-safety proof does not transfer to J=6. These circuits use synthetic words with the correct gauges, not fitted chemistry. [Detailed chain counts](results/narrow_chains.csv)

| Shape | J | m | L | Q | First | Last | CCX/pass | Conditional M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9/127/45 | 6 | 20 | 6 | 412 | 132 | 132 | 1650 | 188.016 |
| 10/127/43 | 6 | 18 | 6 | 412 | 134 | 134 | 1676 | 193.257 |
| 10/127/43 | 6 | 24 | 6 | 412 | 157 | 157 | 1920 | 202.695 |
| 11/127/37 | 5 | 14 | 6 | 405 | 130 | 125 | 1880 | 193.890 |
| 11/127/37 | 5 | 24 | 6 | 405 | 166 | 155 | 2336 | 211.228 |
| 11/127/37 | 6 | 18 | 6 | 412 | 144 | 142 | 1782 | 193.451 |
| 11/127/37 | 6 | 20 | 6 | 412 | 150 | 148 | 1860 | 196.468 |
| 11/127/37 | 6 | 24 | 6 | 412 | 175 | 173 | 2085 | 205.170 |
| 28/63/24 | 6 | 14 | 6 | 397 | 163 | 163 | 1987 | 183.724 |
| 28/63/24 | 6 | 18 | 6 | 397 | 188 | 186 | 2318 | 196.061 |

## 5. Real 76-orbital chemistry

The local, unmodified reference reader rebuilt the raw FCIDUMP cache. The packed target, expanded tensor and base matched the independently pinned hashes. All reported chemistry uses evaluate_dfthc_vectors for continuous rows or evaluate_dfthc_angle_words for seven-bit rows, with the fixed shifts and upper energy. The untied R11B and B28 checkpoints scored **13.05007** and **11.84540** mHa continuous. An exact zero-weight duplicate per ρ expands B28 from 63 to 64. The starting X is unchanged. [Other verified warm starts](results/warm_starts.csv)

T1 leaves 20 angles free, then ties bit 0. T2 leaves 15 free, ties bit 0 for 30 and bit 1 for 30. T3 leaves 10 free, ties bits 0–1 for 30 and bits 2–3 for 35. T4 leaves the first 20 free and ties 3, 4 or 5 payload MSBs on the last 55 angles over pairs or quads. T5 reorders physical orbitals on each topology by the normalized exchange integral |(pq|pq)| divided by the geometric mean of the self integrals. Slot swaps maximize shared subtree affinity with vertex 0 fixed. This is an integral-based clustering proxy. No chemical ligand labels were assumed.

For a fixed ρ, P contains normalized packed orbital projectors. For residual R after removing the other groups, whiten P with the positive eigenspace of PPᵀ. The top C positive eigenpairs of the projected R give the exact conditional rank-C PSD solution in that span. A relative 1e−11 numerical cutoff discards null directions. Orthogonal Procrustes aligns the copy frame. Alternate Gauss–Seidel sweeps with analytic Givens backpropagation and L-BFGS. This is a block optimum for fixed other groups, with no global lower-bound claim. The shared-parameter finite-difference test differed by 1.46e−13.

The first screen used 8+16 iterations. T4 chose an initial weighted coarse bin and retained independent fine variables in the corresponding interval. Inclusive spreads are 7π/64, 3π/64 and π/64. The early unrestricted angles were clipped to signed grid endpoints at lock, which can increase the discrete penalty. The second screen imposed signed canonical bounds during optimization for the strongest pair topologies, restarted from the same warm starts and used 16+32+48+64 iterations. The remaining-variable lock progressively froze stiff angles and repeated W refits. All one-body rows were independently optimized. The loss targeted e₂, then offsets were reprojected. λ and one-body error were measured without a joint λ-constrained recovery. Short runs and fixed bin assignments do not establish impossibility.

### Matched 24-iteration screen

Each cell gives continuous e₂ / seven-bit e₂ in mHa. T4 names use MSB count and address mask, with mask 3 meaning both low bits. [Complete 68-row chemistry ledger](chem_expressivity_76o.csv)

| Topology | 11/127/37 | Clustered 11 | 28/64/24 | Clustered 28 |
| --- | ---: | ---: | ---: | ---: |
| T1 | 148.42 / 410.34 | 123.15 / 309.46 | 193.67 / 447.50 | 171.94 / 334.92 |
| T2 | 264.22 / 490.85 | 222.79 / 404.21 | 303.43 / 548.26 | 271.69 / 436.91 |
| T3 | 626.53 / 913.10 | 475.38 / 692.19 | 737.39 / 1031.17 | 599.95 / 802.28 |
| T4_3_1 | 170.66 / 270.78 | 130.33 / 301.41 | 223.15 / 318.44 | 192.12 / 309.18 |
| T4_4_1 | 207.73 / 304.89 | 163.70 / 323.75 | 281.12 / 370.75 | 248.38 / 357.09 |
| T4_5_1 | 254.44 / 344.65 | 199.94 / 350.84 | 352.54 / 431.57 | 306.55 / 410.98 |
| T4_3_3 | 513.99 / 635.85 | 389.71 / 559.27 | 648.02 / 761.35 | 554.08 / 677.26 |
| T4_4_3 | 609.04 / 731.39 | 470.51 / 634.24 | 782.22 / 889.87 | 704.66 / 820.33 |
| T4_5_3 | 698.98 / 813.87 | 547.01 / 703.26 | 901.93 / 1001.43 | 819.69 / 930.40 |

### Bounded repeat and progressive lock

The 48 and 160 columns are continuous e₂. The final three columns use the best available lock at 160, including progressive refinements where marked. Errors are mHa.

| Shape | Topology | 48 | 160 | Nearest e₂ | Lock steps | Final e₁ | Final e₂ | λ_eff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11/127/37 | T1 | 127.771 | 93.189 | 198.659 | 0 | 41.066 | 198.659 | 68.649 |
| 11/127/37 | T5_T1 | 108.274 | 79.180 | 199.087 | 60 | 33.073 | 93.893 | 58.809 |
| 11/127/37 | T4_3_1 | 144.615 | 118.007 | 198.817 | 0 | 41.597 | 198.817 | 65.888 |
| 11/127/37 | T5_T4_3_1 | 119.409 | 98.202 | 202.693 | 48 | 28.844 | 121.294 | 58.660 |
| 28/64/24 | T1 | 153.263 | 105.395 | 201.426 | 0 | 36.853 | 201.426 | 63.810 |
| 28/64/24 | T5_T1 | 132.737 | 89.876 | 197.277 | 60 | 29.379 | 102.248 | 57.370 |
| 28/64/24 | T4_3_1 | 176.983 | 136.589 | 209.343 | 0 | 38.048 | 209.343 | 61.743 |
| 28/64/24 | T5_T4_3_1 | 151.583 | 115.460 | 206.686 | 48 | 29.834 | 135.340 | 57.771 |

### Same-table resource checks

Ten complete 15-loader circuits were emitted on the nearest-grid tables above. The progressive locks are separate numerical experiments. Each transition that changes the tying mask pays its actual bridge cost. These are exact constructions using the local general compiler. Long-bank leader optimization may improve them. [All per-batch counts](results/actual_chains.csv)

| Shape | Topology | Stage | CCX/pass | Conditional M | e₁ | e₂ | λ_eff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28/64/24 | T2 | 2 | 5141 | 310.066 | 51.268 | 548.257 | 105.779 |
| 28/64/24 | T3 | 2 | 3753 | 258.987 | 78.612 | 1031.172 | 155.684 |
| 28/64/24 | T4_5_3 | 2 | 5411 | 320.003 | 67.246 | 1001.425 | 147.259 |
| 28/64/24 | T5_T1 | 6 | 5171 | 311.171 | 48.571 | 197.277 | 65.563 |
| 28/64/24 | T5_T4_3_1 | 6 | 6762 | 369.721 | 49.644 | 206.686 | 64.434 |
| 11/127/37 | T2 | 2 | 3723 | 263.964 | 51.087 | 490.853 | 106.026 |
| 11/127/37 | T3 | 2 | 3028 | 237.539 | 72.085 | 913.100 | 165.998 |
| 11/127/37 | T4_5_3 | 2 | 3989 | 274.077 | 58.622 | 813.871 | 142.975 |
| 11/127/37 | T5_T1 | 6 | 3730 | 264.230 | 39.567 | 199.087 | 68.187 |
| 11/127/37 | T5_T4_3_1 | 6 | 4774 | 303.924 | 42.187 | 202.693 | 68.104 |

## 6. Replay and scope

The [replay manifest](results/all_traces.csv) contains **1,368 traces**, **4,214,534 address-directions**, **153,156 HMR events** and **8,208/8,208 detected faults**. The verifier applies the same gates to each legal predecessor and successor, compares all address and word bits, checks clean scratch and cancels each independent HMR phase coefficient. Each trace received four appended faults on word, address, scratch and conditional phase plus one real CCX deletion and one real CZ deletion. This establishes reachable-state transitions and detection of those six mutations. It makes no claim about arbitrary incoming words or every possible fault. Both five-lane trees and their clustered variants passed the 32 sign assignments with no payload edits on the test set. Maximum width was 128. See [audit](audit.json).

The native Windows workers set CUDA visibility to an empty string and BLAS/OpenMP threads to one. The OS working-set hard ceiling was 444 MiB. The observed peak was 465,575,936 bytes. One unused generic 3+8 search was stopped by its own PID at that resident peak. Its private committed bytes reached 632,197,120. The requested RSS metric excludes nonresident committed memory. A bounded folded solver completed the comparison. No release binaries, salts, WSL or upload were involved.

## 7. Reproduction

Use a fresh copy under the same sota_strike parent. CPU scripts resolve their own directory and use python -B. Each native child has one compute thread. Preserve the existing proof files for comparison.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
python -B prepare80.py
python -B build.py
python -B cost80.py
python -B cartesian.py R11B,B28 T1,T4_3_1,T2,T3,T4_4_1,T4_5_1,T4_3_3,T4_4_3,T4_5_3,T5_T1,T5_T2,T5_T3,T5_T4_3_1,T5_T4_4_1,T5_T4_5_1,T5_T4_3_3,T5_T4_4_3,T5_T4_5_3 8,16
python -B refine80.py T5_T1,T5_T4_3_1,T1,T4_3_1 R11B,B28 16,32,48,64
python -B measure.py
python -B lock80.py
python -B compress80.py
python -B shapefloors.py
python -B strict_leaders.py
python -B strict47.py
python -B fold80.py
python -B audit_strict.py
python -B frontier.py tie
python -B frontier.py fuse
python -B partial80.py
python -B six80.py
python -B actual80.py
python -B chains80.py
python -B anchor80.py
python -B tests80.py
python -B tables80.py
python -B replay80.py
python -B manifest80.py
python -B report80.py
python -B audit80.py
~~~

Existing run ledgers allow resumption. For a full rebuild use empty inputs, cache, proof, results and chem directories. The official files remain external and read-only. Source and checkpoint hashes are in [source hashes](source_hashes.json) and [warm start hashes](results/warm_sources.json). The portable training interface is [v7_tools80.py](v7_tools80.py).
