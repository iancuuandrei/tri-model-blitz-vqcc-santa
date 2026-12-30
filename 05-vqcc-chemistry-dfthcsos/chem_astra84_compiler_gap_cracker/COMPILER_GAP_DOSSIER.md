# CPU compiler study 84

**Best emitted pass • f10_sweep10 • 3,996 CCX • 274,279,553.92 modeled.** This beats the supplied certified #77 score by 2,628,404.67. Both new archives have exhaustive reachable-state proofs. Neither has a new official certification. Zero verifier salts ran.

| Table and compiler | Pass CCX | Walk Toffoli | Score | Evidence |
|---|---:|---:|---:|---|
| #77 original | 4,066 | 14,571 | 276,907,958.59 | Existing certification, local replay |
| #77 same words, two new followers | 4,048 | 14,535 | 276,223,812.92 | Symbolic |
| #78 f10, first M8 fold schedule | 4,031 | 14,501 | 275,609,993.17 | Symbolic |
| #78 f10, final | **3,996** | **14,431** | **274,279,553.92** | Symbolic |

The final f10 circuit costs 284 for B0, 273 each for B1–3 and B9, and 262 each for B4–8 and B10–14. All 15 fit at 128 qubits, with J = 5, seven-bit words, 11 selection bits and 82 scratch. The pass has 1,806 HMRs. The unmodified SpinFreeData_V1 model gives 335 + 4,154 + 1,950 = 6,439 nonloader Toffolis and 118 + 287 = 405 total qubits. The score is 46.9290739708963 × (6,439 + 2 × 3,996) × 405. These are best-found schedules.

**Provenance.** The supplied #77 directory contains release/submission.npz in place of input_table_77.npz. Its hash matches the release manifest. I used the exact published #78 eight-row gauge and matched its post-sign word hash a0fc1726047db5366204dde1733497146a7bc68922b3d85c1727bbc4964513ac. The maximum orbital deviation after aligning signs was 7.77e−16. I reused the hash-matched post-sign chemistry receipt, including errors 19.723908864 and 19.945672581 mHa. The compiler changes no post-sign words. No new chemistry evaluation ran.

## 1 • Which controls are free

On all 1,473 addresses the exact payload nullity is **zero** on #77 B12/B14, all ten f10 followers and all twelve f12 followers. The high-only and low-only delta nullities are also zero. The additive delta nullity is seven on #77 and six on #78. Those are relations on the mixed tensor after removing both axes. The five physical sign checks are separate. See census.json for every 30-bit basis. Replanting #77's gauge on f10 loses nine of its ten width-24 followers. It was excluded from the final pass.

Let x and y be the reachable payloads, w = u·x and d = u·(x ⊕ y). A net controlled update F is direction-safe on this orbit exactly when F(a,w) = F(a,w ⊕ d) and the update realizes the required delta. This condition applies to the combined update, including any cancellations. A single target fanout S controlled by c(a)w therefore requires S c(a)d(a) = 0. A nonzero pure-low delta forbids unmasked use wherever that bit flips. The mask 1 ⊕ d works even for separable d. A syndrome updated along the way must be evaluated at the correct circuit point. Phase and scratch still need independent proof.

I emitted w(1 ⊕ d) for real separable checks with low ANF degree at most two. The circuit accumulates d on one scratch via linear fanout, uses the masked parity at the end and repairs its measurement with live high products and low CZs. Removing the mask would disagree on 728 addresses for f10 B14. Masked totals were 252/253 on #77 B12/B14 and 284 on both #78 B14s. A pure-low synthetic example with d = a0 passed at 259, with 736 unsafe addresses for unmasked use. Direct mixed sign-gauge CX into an active column gave 279 on f10 B14, equal to the corresponding untreated three-group circuit. No natural payload saving appeared in these tests.

**A useful mixed sign control exists on f10.** After exposing word[6] ⊕ word[5], each lane is p(h) ⊕ a3 z(h), with z the XOR of its two eight-row cofactors. I first generate a high basis complementary to the five p columns while retaining all five z. Five CCX expose p and five restore the actual gauge. The single-row tail has a3 = 0. The final 90 high-side CCX include 80 high products and all ten conversions. This works directly on the published f10 table.

### Training contract for #83

Choose a common full-rank binary P with 30 − m rows over the **post-sign** payload ordered by bit 6j + b for b = 0…5. For every endpoint in a run, including the leader before the first follower, impose P x_k(a) = H(⌊a/16⌋) with exactly the same H across adjacent batches. Equivalently train x_k = R H ⊕ N t_k with PR = I and columns of N a basis of ker P. Hold the five sign checks fixed over 16-row banks as well. Choose H so that the constant, seven high address bits, five gauges and H have rank 13 + r over the 92 complete banks. Set H at bank 92 too. Recheck after every tree, order and sign transformation. For full quadratic erasure also check rank 93 for the span of these columns and their products on all 93 high rows. See plant84.validate_training and training_contract.json.

| m | r | Matched CCX off → on | High off → on | Writes | Width on |
|---:|---:|---:|---:|---:|---:|
| 16 | 14 | 204 → 186 | 84 → 66 | 109 | 118 |
| 18 | 12 | 218 → 202 | 84 → 68 | 123 | 120 |
| 20 | 10 | 229 → 219 | 80 → 70 | 138 | 120 |
| 22 | 8 | 238 → 230 | 80 → 72 | 147 | 122 |
| 24 | 6 | 252 → 246 | 80 → 74 | 161 | 124 |

These are synthetic paired ablations on identical endpoints and write decompositions. At m = 20 the separate 8+7 decomposition gives 232 → 218. All enabled cases achieved quadratic rank 93. The leader, chemistry feasibility and total score of a newly trained chain remain unmeasured.

## 2 • Arbitrary fanout and bounds

The original source already searches arbitrary output masks. All 96 #77 B1 writes touch 8–23 payload targets and all 158 B14 writes touch 7–22, confirmed from CX brackets. The new C++20 search instead changes the low subspaces. It enumerates the 155 binary planes in each five-dimensional group, restricts their fanout kernels by a beam search with a Walsh transform, then solves the high coefficients exactly. Shared high functions stay available as linear combinations of the same cache.

For #77 the ANF groups are {1,2,3,7,11}, {4,8,12,13,14}, {5,6,9,10,15}, where an integer denotes a monomial support mask. Each 115-column block fits a 102-dimensional span using **51 writes**. Three groups cost **153**, down from 158. The first two need three low scratch each. In the last group we emit all writes avoiding a chosen monomial before forming it. The high capacity changes from 92 to 91 to 90, adding only one high product after the initial 79. Both followers cost **11 + 80 + 153 = 244**.

At m = 24, two 107-dimensional spans each have 53 pairs and an unpaired direction. A binary linear solve chooses a common output mask for those two directions, with the second low vector restricted to public bits. One shared CCX replaces both singles. The last group uses 54 pairs. After delaying one monomial, f10 costs **11 + 80 + 10 + 161 = 262**. B14 went from 266 to 265 by M8 scheduling, then 264 by gauge conversion, 263 by joining singles and 262 by delaying the low product.

**Bounds apply to separated bilinear writes.** They do not prove global circuit optimality.

* #77 B1 at M8 has high flattening rank 183. At 92 writes, paired columns could enlarge that row space by at most one dimension. Every full binary plane in such an extension must intersect the row space. Exhaustion of 1,041 internal rank-one vectors and 65,583 distinct incident planes found zero internal planes and at most two in any one extension. A singleton would leave no extension. Hence **93 ≤ W ≤ 96** on these actual words. The new native search found 97, so the 96-write reference remains best.
* For each fixed five-column #77 block the flattening rank is 91. With 47 writes the quotient dimension could be at most three. It contains at most seven points and seven lines. Exhaustive intersection tests show at most one distinct full plane per projected point and four per projected line, with no plane inside the row space. Thus at most 35 full planes and at most 47 + 35 = 82 span dimensions, a contradiction. See incidence.json for the 72,385 binary systems per block. **144 ≤ W ≤ 153** for this disjoint grouping. Crossing groups changes the model.
* In the f10 M8 unfolding the row space contains all 168 dimensions of the 7 × 24 active block and one extra matrix of quotient rank r = 5 or 6. This follows from rank 169 and the observed half-bit residual. At least r independent external output masks are required. Select r writes with those independent projected masks. Their nonzero low spaces inject into the quotient, so none of their dimensions counts toward the 168-dimensional kernel. The other writes contribute at most two dimensions each. Thus **W ≥ 84 + r**, attained on all ten M8 folds, including 90 at B14.
* For a uniform dense H × L × m tensor the number of distinct nonzero write atoms is (2^m − 1)(2^H − 1)(2^L − 1)[1 + (2^H − 2)(2^L − 2)/6]. Repeated atoms cancel. Summing unordered subsets through W gives a rigorous counting bound. For 183 × 7 × 30, the fraction with W ≤ 95 is at most 2^−220. For 91 × 5 × 23 the fraction with W ≤ 50 is at most 2^−65. For unrestricted 91 × 15 × 23 the generic bound is only 139. These are distributional statements. See bounds.json.

## 3 • Address splits and audit

| Emitted chart | #77 B1 | #77 B14 |
|---|---:|---:|
| Reference | 273 | 253 |
| 3+1+7, 8 and 7 low directions | 307 | 255 |
| 2+2+7, 6, 6 and 3 directions | 308 | 256 |
| M12 using bits 0,1,9,10 | 337 | 339 |
| M12 using bits 7,8,9,10 | 338 | 376 |
| Three groups of five, best tested | 293 | 244 |

M12 uses the missing high selector state 11, giving a 3 × 4 low grid with 128 high rows and no adder. The first B1 chart costs 7 low, 181 high and 149 writes. The cache fits 83 high columns. Recomputations erase the nominal advantage. The last B14 M12 chart uses direct pairing because the search pool was too large. No tested leader broke 265 and no tested real width-23 follower broke 240. This finite search excludes no other address partitions.

**Reproduction.** Run native Windows Python with -B and NumPy. build84.py and buildscan84.py compile the single-worker C++20 libraries. The unchanged local #77 DLL provides steering. rebuild84.py re-emits both selected families from their saved plane decompositions, retaining #77's 13 original leaders. pack84.py verifies the reopened archives. replay84.py independently checks the experiment files in proof. bounds84.py and incidence84.py reproduce the finite bounds. audit.json covers the mandatory files, ZIPs, receipts, hashes and process measurements. The separate audit.sha256 covers the manifest itself. Only the reachable forward and reverse states are asserted. The test suite is finite, and every HMR outcome coefficient is checked symbolically on every legal address.
