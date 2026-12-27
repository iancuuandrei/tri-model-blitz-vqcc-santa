# DQI #66 · S1 at 889 qubits

**The patch removes 409 raw Toffoli-like gates.** The matched S1 replay saved **408.941288 charged T per shot**. The requested 800-T emission threshold and 304.332B target were missed. No KMB or KMX was generated, no native or Google qualification ran, and nothing was uploaded. #55-Clean remains the measured reference. The candidate score is unknown.

| Isolated raw S1 | #55-Clean | #66 | Saved |
|---|---:|---:|---:|
| Extraction with forward gauge | 55,498 | 55,213 | 285 |
| Extraction return | 60,111 | 59,987 | 124 |
| Total | 115,609 | 115,200 | 409 |
| Peak qubits | 889 | 889 | 0 |

The return itself got cheaper, but forward improved more. The static return premium grew from 4,613 to 4,774. The 4,520 figure in the brief is a charged difference on #55's sampled inputs. The 14 closed second reciprocals still cost 3,718 T. There are six at 265 and eight at 266.

## Arithmetic and exact charges

| Changed work | Original | Replacement | Sites | Saved |
|---|---:|---:|---:|---:|
| Four-step hoist | 2,100 | 2,058 | 2 | 84 |
| Forward aligned exit and flip | 471 | 444 | 9 | 243 |
| Return phase and exit, nodes 7–8 | 302 | 293 | 2 | 18 |
| Return phase and exit, nodes 9–16 | 302 | 294 | 8 | 64 |

**Hoist.** The last forward use of the slope turns its register into M(3), then H(3). Measure T(3) and reuse its register for T(0). For a quadratic over characteristic two, T(3) = T(0) + T(1) + T(2). The three live samples pay the sign of the measured T(3) and the product sign involving P(3). Copy M(0) into the vacated carry before restoring B and reconstruct the slope once. This replaces two in-place temporary products with one slope reconstruction. Each direction uses 14 × 99 + 16 × 42 = 2,058 T at Q = 888. The terminal zero-point update and the existing four-step skip are preserved.

**Forward chart.** Let K = F[θ] with F = GF(4096), θ² = θ + δ and δ = 2048. Write u = a + bθ and d = c + fθ. The chart adds L(√(ud)) to e. Its one-dimensional image over F gives a fixed axis h and a projection P(v) = p·v₀ + q·v₁ with L(√v) = h√P(v). The projection is determined by the two images at 1 and θ. Then

    x = q·c + (δ·p + q)·f
    y = p·c + q·f
    (a + εx)(b + εy) = ab + εP(ud),   ε² = 0
    N(u) = a² + ab + δb²

The d-coordinate map is invertible, checked at every site. A generator t of cubic degree over GF(16) lifts to t + ε with minimal polynomial of degree six. Eleven GF(16) evaluations interpolate the product of two polynomials of degree at most five. Nine binary products per evaluation give 99 gates for both outputs. XOR the square terms into the norm, project the upper result directly into the dirty e register and undo the d-coordinate change. The original boundary and norm cost 84 + 42. The saving is 27 per site. The potential is symmetric in u and d, so moving it after the first-slot swap is exact including on a zero input. Node 16 retains its existing fused forward implementation.

**Return chart.** The quotient masks must see the unshifted e. Compute the norm with its phase correction, invert in place while retaining the six-bit child, and pay the 70-term numerator phase plus the source or scalar mask. Measure the inverted norm. Reconstruct the original norm jointly with the chart correction, repay the measured norm from that norm and child, then settle the child and erase the norm. This runs before undoing the symmetric swap. At nodes 7–8, 25 helpers permit the existing transformed-place inverse to leave its child live. Elsewhere 24 permit the ordinary retained-child schedule. The full charge is 42 + (63 or 64) + 70 + 99 + 15 + 4. The last 19 are guarded by a fresh child mask. Replacing the standalone endpoint plus 218-T stream saves 9 or 8 at each site. The phase6 implementation inside inverse_closed is unchanged.

## Measurements and limitations

- The raw gate emitter ran through an independent CPU bit-sliced interpreter of the S1 builder operations. It implements HMR as a fresh mask, sign accumulation and zero reset. It checks scratch release and AND cleanup and counts only all-quantum Toffoli-like gates. No binary was used as an input. The counts agree exactly with both archived raw S1 stages.
- All 576 binary basis pairs of the dual tensor passed. Each of the ten chart maps also matched all 576 mixed basis products. Each of 19 changed forward or return calls passed 50,512 register fixtures, including 66 zero denominators per call. Values, spectator registers, scratch, and the residual phase after charging the specified records matched. Two omitted-payment controls failed on 515 and 470 of 1,024 phases.
- Each hoist direction passed 50,160 physical fixtures. An independent dirty-register trial passed 50,064 more. The hoist itself had no value, scratch, or phase discrepancies, including on the singular fixtures.
- Physical fixtures use 10,032 error patterns at each weight 31 through 35. Distinct nonzero positions and amplitudes produce 70 power sums. Horner evaluation supplies the confluent geometry. Of 50,160 fixtures, 50,000 are randomized and 160 force the initial source or the next pivot to zero or to a one-bit offset. Seed 668895 fixes the inputs. The independent measurement stream starts at seed 668952 for the round trips.
- The S1 round trip supplies the recorded final prefix flag and synthetic zero-witness debts across the external terminal boundary. It omits synthesis, conversion, scan and the real terminal. The slots and measurement streams are local to the test. The complete prefix and restored data hashes agree across the two versions.
- **Both versions had zero errors on all 50,120 nonsingular cases.** Of 40 deliberately singular cases, both returned wrong values on the same 20 inputs. Nine of those also had a residual phase. There were no residual phases on correct values and no scratch failures. These are inherited first-pivot failures. No universal end-to-end zero-error claim is made. The known archived native miss and historical weight-31 miss were not replayed through a complete decoder.
- Matched raw S1 charged means were 115,516.275319 and 115,107.334031. The difference from the static saving reflects classically guarded gates and different mask consumption. These are local measurements, separate from the archived three official draws. Recorded working-set peaks for the paired runs were about 101 MB. Execution was CPU-only with numerical library thread caps set to one.

## Width and alternatives

The two gate inventories contain every raw T in order. Each row points to an enclosing call in the matching windows CSV. Parent calls include child costs. Summing only depth zero recovers the raw totals. The hexadecimal field is a free-wire bitmap with bit zero for q840, through q888. IDs belong to the isolated allocator. Live data, including dirty spectators, is excluded from that bitmap. The physical allocator in a full build can permute IDs. Forward node 3 and return node 2 include the common hoist. The return gauge belongs to the terminal in #55 and is excluded here.

| Call family | Live on entry | Peak | Consequence |
|---|---:|---:|---|
| Released-carry inverse, nodes 0–2 | 840 | 888 | 48 helpers fit |
| Hoist | 864 | 888 | A known-one carry supplies another 24 clean bits internally |
| Aligned forward dual flip | 864 | 889 | 25 helpers |
| Second closed inverse, nodes 3–8 | 864 | 889 | 13 helpers after allocating the norm |
| Second closed inverse, nodes 9–16 | 865 | 889 | 12 helpers after allocating the norm |
| Retained-child return, nodes 7–8 | 864 | 889 | Transformed place fits |
| Retained-child return, nodes 9–16 | 865 | 889 | The same 25-helper recipe would reach 890 |

**Six and seven.** The independent five-half-step and six-half-step recurrences matched 50,016 inputs each at all 14 or 13 relevant locations and at zero. Both give a degree-five polynomial after clearing denominators. For the sixth step set s = √A₃,₁, otherwise s = 0. With p,A,B,C,D the first five linear heads and X the B radical, the recurrence used by blocks.py is

    L = X₂(D) + s D
    M = q₂ (√C₁ + s) + C L
    K = q₂ X₁(B) + q₁ L + B M
    T = q₁ q₂ √A₁ + q₁ M + A K
    H = q₁ q₂ X₀(p) + q₀ K + p T

At a target point the raw derivative increment is (T + H·Y)/(q₁ q₂). The dense linear evaluation on arbitrary six coefficients has binary rank 72 for both schedules. All 210 and 195 pairs of interpolation columns respectively have rank 24. A schedule storing six independently readable samples entirely outside the heads would need 840 + 72 = 912 qubits. Q = 889 leaves 49 such wires even after releasing a carry. A packed schedule would have to encode at least 23 bits in existing data or avoid simultaneous readout. At node 3 the next carry is variable. A seven-step proposal must also pay for that carry or change the schedule. The rank calculation does not exclude nonlinear or in-place alternatives.

The actual three-pair six-point emitter passed 50,064 checks at Q = 888 but costs 5,964 T per direction. It repeats 3 × 14 extension products and pays 43 scalar products. Even allowing 4 × 87 + 10 × 67 + 42 = 1,060 T of subsequent savings makes it 2,804 T worse per direction than #55. This is a cost for that emitter. It does not bound all possible six-step designs. An additional separate block on top of the intact hoist was screened over all 16,383 and 8,191 nonempty location subsets. For six steps the best one-pass variable credit is −12. For seven it is +566 before setup, carry, and cleanup, falling to −27 with two passes. The full replacement rows in block_screen.json deliberately omit carry and chart movement and use assumed interpolation costs. They are sensitivity calculations only.

**Reset and reciprocal.** The direct extension of the short-pivot recurrence for h = 2a−1 old steps has h−1 interior products before a free last phase and h on reconstruction in the tested cost model. Even granting six deleted extension products and 58 T of wider-inverse credit, the node-3 model is 239 T over and the excess grows. This prices a specific separate forward/rebuild path. It excludes no shared nonlinear encoding. The derivative can vary freely at a fixed nonzero pivot. The subfield alone realizes all 4,096 norm values, so the two denominators cannot generally be identified. The wide 48-helper implementation would reach 912 or 913 if the active carry remained live. The 21-helper phase plus a 12-bit norm would reach 897 or 898. No credit was taken for a batched inverse. All 13 distinct jb186 parameter pairs and all ten endpoint product lists have full linear span rank in their own fixed 186- or 84-product bases. Deleting a product and remapping just the remaining linear outputs fails in those bases. The dual fusion changes the underlying product basis.

## Full-circuit ledger and package

**Symbolic raw T = 326,127** with the other #55 stages unchanged. Reusing the 340 non-S1 lowerings and granting no old hoist cache credit gives **325,787 static T**. Both pairs of previous cache placements touch the rewritten hoist. If four equivalent credits recur, the figure becomes 325,783. No new cache search was performed. Classical-bit high water and postpass survival are unmeasured.

At Q = 889, holding #55's other guard means and zero-error repetition factor fixed, the no-cache projection is **325,538.067581 mean T and 306.486981465B**. With all four credits it is 306.483215553B. The conservative case still needs more than 2,288.934 additional mean T to pass 304.332B. These projections do not predict a new hash-seeded draw or its error penalty.

- s1_patch.diff applies at the root of #55-Clean source.zip. A fresh extraction passed the forward check, application, reverse check, all 539 source digests and a byte comparison of all 540 files against s1_generator.zip. The Apache-2.0 license and attribution chain are included.
- For a fusion build the arithmetic changes are in hoist5.py, s1_dual.py, lift64.py, return_pass.py, stack/code/component.py, stack/code/confluent_ext.py and the carry_flip.py under stack/fixed_input/runs/20261119T020200Z-return-payments. Candidate-only accounting and manifest changes must be reconciled with the other stages. The prefix rewrite follows #55's existing node-16 rewrite and asserts its anchors. Changes to the price of an aligned step, a multiplier, the terminal skip, or postpass placements warrant a new combined count.
- For a fresh isolated replay, unpack s1_audit.zip into a short empty path and run `python -B replay66.py` with Python 3.13, NumPy and Git available. It reconstructs the parent from the reverse patch, unpacks the immutable nested sources locally, and emits only audit evidence. The `--smoke` mode runs 512 round trips per version. A fresh kit extraction passed both smoke runs. The large emission and qualification workflow inherited from #55 was never invoked.
- RESULTS.json contains the stage ledger, hashes, sample statistics and resource observations. The audit archive includes the two source traces, call and gate inventories, regression scripts, projection ledger and all receipts.

| Artifact | SHA-256 |
|---|---|
| #55 parent source.zip | `78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387` |
| s1_patch.diff | `94b693ec856941ef4f0004126b8f6b6e76205de7cf5458a9c9150ccb2124b7b3` |
| s1_generator.zip | `a03e964bfa1b62e442b3b839bfc46529693aebec517d5f871179d647c1b48b9c` |

