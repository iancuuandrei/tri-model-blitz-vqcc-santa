# V7-APEX | FeMoCo compiler and tree experiments

**Decision.** Use the sign-safe tree before locking the integer words. Track both output rank and low-mode rank after the sign rewrite. Do a matched short lock before committing to a long training run. No new chemistry-passing table or certified score came out of this CPU study.

The strongest circuit proof is **158 CCX** at A = 1,219, J = 6, m = 14. An exact-width **128-qubit** example uses **168 CCX** at A = 1,346, J = 5, m = 14. Both rely on projected transitions. The strongest result on the tree side is structural. All **75 edges** keep their six payload bits for all five-lane sign assignments. All **14 transitions** can therefore carry checks. I imposed checks on 13 transitions at once and checked the result after the rewrite.

## Evidence at a glance

| Test | Result | Scope |
|---|---:|---|
| 4 address counts × 9 widths × 2 batch sizes × 2 splits | 144 emitted and verified loaders | Projected source order, 423,216 address-directions |
| Additional low-rank address layouts | 65 emitted and verified loaders | 186,836 address-directions, layout selected separately per transition |
| Saved gate traces | 35 replayed, 140/140 deliberate faults rejected | FWD, REV, zero scratch, unchanged selection and every HMR phase coefficient on 99,442 address-directions |
| Full projected passes, including padding | J = 6 cheaper in 18/20 | Same m per loader at fixed λ_eff = 46.93. At A = 1,473, m = 18 and 22 favor J = 5 |
| Original #74 2×7 table | k = 12 and 14 retain m = 23 on M16 | 286 and 287 CCX here. M32 restores rank 30 and costs 464 and 465 |
| New fully protected tree, 11/127/37 | 13/13 checks survive at each r = 6, 8, 10 | All three projected tables fail chemistry |
| Unmodified chemistry evaluation | 5 passing inherited controls, no new pass | 37 main records, 8 conditional cost tests and 4 prototype embeddings |

The supplied 277.678M reference remains the comparison point. I made no KMB release, ran no verifier salts, and performed no upload. All scores below are conditional resource calculations. They use the official preparation formulas, a declared normalization, and actual constructed CCX counts. None is a score of a new valid table.

## 1. What changes the compiler cost

Use Dₖ = Bₖ XOR Bₖ₋₁ on payload bits after the gauge rewrite, B₋₁ = 0. For a = Mh + l define

    X(h,l) = D(h,l) XOR D(h,0) XOR D(0,l) XOR D(0,0).

The two useful dimensions are m, the rank of the output unfolding, and L, the rank of the low-index unfolding. The high basis must also fit or be scheduled. Two matrices with the same A, J and m can lead to different write counts. For A = 1,219, J = 5, m = 14, the source-order circuit costs 176. With one, two and three eliminated low directions the counts are 173, 166 and 159. The upper bounds in [ccx_frontier.csv](ccx_frontier.csv) are exact counts of circuits we built. No proof of a global CCX minimum is implied.

### Measured follower frontier

Each entry is the best individual construction observed across the two radix choices, original order and successful local layouts. A different loader may prefer a different row order. See [the full measurements](results/constructive.csv), [ordered layouts](results/packed.csv) and [three-check layouts](results/quad.csv).

| A | J | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,219 | 5 | **159** | 178 | 189 | 212 | 224 | 238 | 250 | 262 | 278 |
| 1,219 | 6 | **158** | 177 | 189 | 211 | 224 | 237 | 249 | 264 | 276 |
| 1,346 | 5 | **168** | 188 | 201 | 222 | 236 | 249 | 262 | 281 | 294 |
| 1,346 | 6 | **173** | 200 | 212 | 240 | 253 | 272 | 287 | 299 | 321 |
| 1,473 | 5 | 184 | 208 | 226 | 251 | 269 | 282 | 304 | 317 | 342 |
| 1,473 | 6 | 195 | 230 | 242 | 279 | 292 | 319 | 333 | 353 | 379 |
| 1,840 | 5 | 255 | 301 | 321 | 350 | 377 | 394 | 425 | 448 | 471 |
| 1,840 | 6 | 268 | 301 | 327 | 352 | 376 | 400 | 425 | 449 | 473 |

**How the fixtures were made.** The inputs are #74's 11/127/37 control and #60's 28/63/24 tight table. The first 1,219 or 1,346 rows correspond to 76 one-body rows and nine or ten intact 127-row groups. At k = 13 for J = 5 and k = 11 for J = 6, keep the first m real low-six-bit transition columns and freeze the others to the predecessor. Recompute the zero-amplitude mask on the resulting chart. In the source-order sweep only dead fan locations and invalid tail cells are free. Every edited legal word is checked against the dead mask. The fixture construction changes the chemistry. The [full embeddings](prototype_chem.csv) measure the failure. For example, the 168-CCX circuit has e₂ = 2,785.045 mHa when embedded in the truncated 10/127/37 table. Even without truncation the 184-CCX projection at A = 1,473 has e₂ = 1,968.346 mHa.

**Why 5+6 did not win at A = 1,473.** For p low address bits, M = 2ᵖ and H = ceil(A/M), the permanent mixed-write basis costs M − 1 − p low products and H − 1 − (11 − p) − J high products when J independent pure-high gauges are available. At M32, J = 5, these are 26 and 35. They fit in 82 scratch qubits, leaving 21 after both bases are ready. The 47 banks did stay resident. The m = 22 fixture took 291 output writes, so the total was **352**. M16 needed 274 in source order and 269 with one low check. M32 had zero evictions throughout the follower sweep. The real #74 releases also show that a check trained on 16-row banks need not survive the 32-row layout. See [released-table counts](results/released_loaders.csv).

### How the three low checks work

Within every full 16-row bank, choose three disjoint four-element subsets of low indices, 3–6, 7–10 and 11–14. Find a row assignment such that the four selected D values XOR to zero for each subset. Each subset has even size, so the additive high part cancels. Its pure low contribution is the same at every bank, including bank zero. The same three linear combinations of X therefore vanish. The first three positions remain outside the checks, which handles the short tails at A = 1,219, 1,346 and 1,473. The low rank falls from at most 15 to at most 12. This is a different implementation of peeling from the earlier mixed-high selector method. It needs no selector gates.

[quad.py](quad.py) handles straddling groups first, then packs disjoint four-sums inside each original group. [pack.cpp](pack.cpp) searches additional 4/6/8-element XOR subsets by meet in the middle. It honors the one-body and per-ρ assignment blocks. The 63-row case prices signs at the destination bank. A missing ordered count means that search failed within its budget. It is not an impossibility result. A production permutation must also carry the corresponding W rows.

For a rank-one pair, (f(h) XOR z(l))(g(h) XOR y(l)) contributes fy XOR gz plus pure fg and yz. XOR away the latter from the linear finish. This gives six writes for a rank-12 output. [planes.cpp](planes.cpp) also reuses earlier products by solving for low null directions over GF(2), permits masked edits, and pairs odd ranks when the residuals share two independent low directions. The in-place fanout uses a target as the pivot. High-basis changes preserve the intersection with the next write block. Each evicted function gets a quadratic phase witness in an immutable set of anchor wires. [synth.py](synth.py) emits the gates and independently propagates measurement signs as symbolic truth tables.

For A = 1,346 and J = 5, the proof has 11 low products, 73 high products including two cache replacements, and 84 write products. [The 168-CCX gate trace](circuits/quad_1346_5_14.json.gz) has uncompressed SHA-256 `43eb91a0c7c0bc785005d91b3c4437ff9338ba7963de33c3616560ae3d08592d`. Its [input and output words](circuits/quad_1346_5_14.npz) have no dead edits. [The 158-CCX trace](circuits/quad_1219_6_14.json.gz) has SHA-256 `c8bd11887ab53da053dc4480aaeab7e5f4e3eb98cc84449e2518dc9ed9a1cf3b`. [The replay ledger](results/prototype_replay.csv) gives every saved trace and width.

### Price the entire pass

The [one-order replay](results/shared_order.csv) exposes the main limitation. At A = 1,219 and J = 5 the optimized transition costs 159. The other 13 cost 179–180. The same physical order must serve the whole chain. Multiplying 159 by 15 would overstate the saving.

[pass_comparison.csv](pass_comparison.csv) uses one layout per chain. Each batch is a fixed dense GF(2) embedding of m source bits split across two lane groups, with the six-lane padded tail set to zero. This is a separate rank-controlled experiment. It does not use a different local order for every loader. The first loader produces all gauge labels, and the final J = 6 loader clears the three padded sign labels. All 15 or 13 loaders were synthesized. All measurements include the extra seven persistent qubits for J = 6. The width comparison gives J = 6 fewer active bits per pass. It does not equalize chemical expressivity.

| A | m | J5 CCX | J6 CCX | J5 model M | J6 model M |
|---:|---:|---:|---:|---:|---:|
| 1,219 | 14 | 2,682 | 2,327 | 224.012 | 214.156 |
| 1,219 | 22 | 3,530 | 3,081 | 256.248 | 243.314 |
| 1,346 | 22 | 3,731 | 3,515 | 268.051 | 264.331 |
| 1,473 | 18 | 3,670 | 3,611 | 261.893 | 264.138 |
| 1,473 | 22 | 4,231 | 4,150 | 283.218 | 284.981 |
| 1,840 | 22 | 5,826 | 5,069 | 320.974 | 298.528 |

The score model assumes shapes 9/127/45, 10/127/43, 11/127/37 and 28/63/24 respectively. Those are cost assumptions. In particular, the first two are not the actual shapes of the chemical truncation test.

## 2. A sign certificate for all 14 transitions

The main files [tree_max_followers.npy](tree_max_followers.npy) and [tree_min_q.npy](tree_min_q.npy) are signed little-endian int64 arrays of shape (75,2) for 11/127/37. Other shapes have their own files in [trees](trees). Every file keeps physical orbital 0 as the root. The traversal emits parents first and never permutes the FCIDUMP axes. For J = 5 use the canonical signed chart q ∈ [−32,31] mod 128, including the negative representation of a quarter turn.

Run the #61 rewrite in reverse order. At edge k = (p,c), let s[p],s[c] denote signs arriving from the two outgoing branches. The new angle before changing bit 6 is q times (−1)^(s[p] XOR s[c]). Equal incoming signs leave q unchanged. Since bit 6 equals bit 5, the subsequent change is exactly Gₖ mod ₅. In five-bit mask notation, both input masks must match, then the merged mask is

    mask[p] ← mask[p] XOR (1 << (k mod 5)).

Initially every leaf has mask zero. [full_colors.py](full_colors.py) reverses the construction, repeatedly joining two equal-mask subtrees. Ten merges of zero masks followed by five equal-color merges consume 15 vertices and return zero masks. Three repetitions leave 31 vertices. Ten further merges give 11 zero masks and two of each unit color. A memoized search closes the remaining 20 merges to one root. The search in [trees.cpp](trees.cpp) exchanges compatible subtrees, preserving this certificate.

Thus all 75 edges are immune for every assignment of the five labels, even on dead branches and at q = −32. This reaches the maximum possible number of protected transitions. The proof is for the five-lane schedule. Reordering edges freely or regrouping into six lanes requires recertification. Independent replay tested all 32 sign assignments with every signed word value in every slot and extreme branches. Maximum signed-vector discrepancy across the four trees was 6.67 × 10⁻¹⁶ or less.

**A protected slot is not a cheap slot by itself.** With ordinary rounding every adjacent transition on both main trees had m = 30. [chem.py](chem.py) imposes one full-rank syndrome P across the 14 batches from k = 1 through 14. Each syndrome equals a common per-address label XOR a learned per-batch high-bank label. The common term cancels on transitions k = 2 through 14. A 64-choice trellis kernel from #74 computes minimum local costs within its window, expanding if necessary. Alternating row and bank updates are heuristic. All requested ranks are measured on every legal address after the actual sign transformation.

| Shape and tree | Surviving transitions at r = 6 / 8 / 10 | e₂ at r = 6 / 8 / 10, mHa |
|---|---:|---:|
| 11/127/37 minimum observed error | 0 / 0 / 0 | 245.415 / 257.733 / 300.877 |
| 11/127/37 protected | **13 / 13 / 13** | 249.872 / 262.971 / 299.640 |
| 28/63/24 minimum observed error | 3 / 3 / 3 | 251.367 / 270.543 / 314.950 |
| 28/63/24 protected | **13 / 13 / 13** | 252.330 / 275.517 / 319.457 |

For the protected 11/127/37 tree the corresponding e₁ values were 429.587, 612.157 and 957.919 mHa. All failed. Complete M16 passes for those three exact trellis tables used **4,670 / 4,372 / 4,191 CCX**. See [the full traces ledger](results/full_trellis.csv) and [all chemistry records](chemistry.csv).

[partition.py](partition.py) optimizes the summed leader curvature over topological orders preserving each node's lane. Its subset DP maximizes the prefix weight, then verifies a completing suffix. This is an exact optimum for that restricted scheduling problem. With two leaders on R11B the mean leader stiffness is 7.628 times the follower mean, equivalent to a 2.762 ratio in RMS tangent scale. Three leaders give 6.651 times and 2.579 in RMS. The balanced tree also concentrates stiffness, so a large ratio alone does not demonstrate a new chemistry gain. See [partition.csv](partition.csv) for the other shapes and [the 12-follower order](trees/R11B_prefix3.npy).

## 3. Quantization on fixed physical inputs

I used the 55,500-step gap-corrected continuous U, W and offset checkpoints. The release archives store vectors decoded from already trained integer words and were checked separately. For each comparison, keep W and offsets fixed, recompute the ideal one-body eigensystem from the decoded two-body factors, then round the one-body angles on the same tree. No refit or GPU lock is included. The initial corrected continuous e₂ is 13.050067 mHa for 11/127/37 and 11.845399 mHa for 28/63/24.

| Shape | Tree | e₁ mHa | e₂ mHa | Extra mHa | Δ vs balanced | Δ vs skew |
|---|---|---:|---:|---:|---:|---:|
| 11/127/37 | Balanced | 111.669 | 287.599 | 287.302 | 0 | −8.954 |
| 11/127/37 | #74 skew | 115.031 | 296.544 | 296.256 | +8.954 | 0 |
| 11/127/37 | Minimum observed | 115.974 | **231.888** | 231.520 | −55.782 | −64.736 |
| 11/127/37 | Protected | 114.703 | 237.076 | 236.716 | −50.586 | −59.540 |
| 28/63/24 | Balanced | 107.813 | 262.449 | 262.181 | 0 | +1.945 |
| 28/63/24 | #74 method on B28 | 124.157 | 260.506 | 260.237 | −1.945 | 0 |
| 28/63/24 | Minimum observed | 116.724 | **226.126** | 225.815 | −36.366 | −34.422 |
| 28/63/24 | Protected | 113.434 | 231.873 | 231.570 | −30.611 | −28.666 |

Extra = √max(0,e₂² − e_continuous²). The measured extra reduction exceeds 2 mHa **only in the direct rounding experiment**. The previously trained 11/127/37 and 28/63/24 controls have e₂ = 19.8661 and 19.0091 mHa. This work does not establish a 2 mHa gain after comparable SHL320, focused relocking and offset refitting. Comparing a nearest-rounded candidate against the earlier post-lock score would conflate two different procedures.

The search tested five unconstrained and five sign-constrained annealing runs per shape, 11,000 proposals each, then ranked by the packed full residual and performed a greedy local tree interchange sweep. The selected minima were evaluated by unmodified `dfthc_math.evaluate_dfthc_angle_words`. They are the best trees observed here. Global optimality is unknown. [tree_metrics.csv](tree_metrics.csv) also covers #74's 11/111/37 and 14/95/31 checkpoints. [MATH.md](MATH.md) derives and checks the exact full-tensor expectation under two explicit noise laws.

## 4. A concrete experiment for V7

Start from 11/127/37, J = 5, brot = 7 and [the protected tree](tree_max_followers.npy). Keep the original raw data and weight fitting. Leave the first two batches unconstrained for the first feasibility experiment. Compare balanced, #74 skewed and protected from the same checkpoint using the same continuous steps, locking budget and post-fit. Measure the errors with fixed shifts. The matched 2 mHa trained-improvement threshold is e₂ ≤ 18.4051 mHa at the R11B corrected continuous baseline, with e₁ ≤ 20 mHa and the other verifier gates required. This would be new evidence. It has not been achieved here.

1. Before locking, measure both modes at M16 and M32 using [v7_tools.py](v7_tools.py). During the lock progressively add adjacent checks at r = 6, then 8 and 10 only if chemistry stays viable. Use a single address order and carry every b permutation through W.
2. The controlled M32 test must additionally constrain **low rank**. Model the mixed payload as `X_k(h,l) = B_k F_k(h) φ_k(l)` over GF(2), with B an output embedding of width m, F an m × L binary matrix per bank and φ an L-component low code. Retain pure row and column terms. Alternate updates of F, common row labels and rounding decisions during training. Score all affected transitions after any edit. Reject changes that damage previously locked checks. This is a proposed training objective, not a trained model.
3. At λ_eff = 46.93, R11B needs ≤2,567 CCX for <220M and ≤1,910 for <195M. A measured 386-CCX full first loader leaves 1,524 for 14 followers. M32 uses 61 stored products each. This leaves 670 writes across all 14, or ≤47 per identical-width follower. With even m and a common L-dimensional low span, pairing the low directions bounds writes by mL/2. Test m = 14, L = 6 before targeting higher widths. This scenario uses one leader. A second full leader would have to be charged separately.
4. Stop the architecture claim unless the same table passes the full chemistry and the full loader replay. On B28 the comparable cost threshold is 2,384 CCX. The measured first loader of 494 leaves 135 CCX per follower, so its 72-product basis permits 63 writes each.

[conditional_passes.csv](conditional_passes.csv) shows why the second rank matters. At A = 1,473, m = 14, L = 7 gave 1,926 CCX and a 195.597M cost model. L = 6 gave **1,828 CCX and 191.872M**. At A = 1,840, m = 18, L = 6 gave 2,258 CCX and a 190.366M model. These count witnesses globally project the mixed component using low monomials and a fixed output embedding. Their physical errors invalidate the modeled scores. For example, the 1,828-CCX table had e₂ = 9,445.086 mHa and actual λ_eff = 425.947. The projection is a falsification test for post-hoc compression. It supplies no justification for assuming training can absorb that constraint.

For reproduction and the exact boundary between measured and hypothetical results, see [RUN.md](RUN.md), [source hashes](source_hashes.json) and [the verifier receipts](results).
