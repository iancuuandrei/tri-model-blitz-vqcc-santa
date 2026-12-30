<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10 #150 · FeMoCo76o113e leader experiments

**Keep #148 at 255,449,772.34824422 and 3,596 CCX/pass.** Its unchanged 15 loaders reproduced 7,192 Toffolis per round trip. No tested replacement reduced the cost on those words. The public target of 243.73M comes from the brief. The gap is 11.720M, or 309 whole CCX at fixed λ and resource overhead. Even removing 30 CCX from each of eight leaders would save only 9.125M and would require preserving all seven existing followers.

**The new rank-26 demonstration passed the unmodified Google verifier at 277916496.81285006**, with 4,095 CCX/pass and 94,272 shots. That is 22466724.464605838 points above #148. B11 costs 266 CCX. The other fourteen batches are dense. Its two errors are 19.603075 and 19.190799 mHa, λ_eff is 47.538176126, gap is 3.96461354 Ha, and the walk uses 14,435 Toffolis and 405 total qubits, including a loader capped at 128. See [official receipt](family_150.json), [complete local family](rank26_demo/) and [B11 proof](proofs/act_mix_top_11_26.json). Submission digest `153140429dd6d89e0016fffac50b37a3d07ab8d0906545e4c5c96218f8fdf395`.

## What to use

- **GO for training** with [tree_stiffpack.npy](tree_stiffpack.npy), [candidate_stiffpack.npz](candidate_stiffpack.npz) and [reordered_mapping.json](reordered_mapping.json). The primary seed uses 11/127/35 with exact commuting order, a car5 quadratic sign gauge and the original weights. Its λ_eff is 46.98329959. Use the paired candidate as supplied. For the unmodified raw angle gauge, use [topo_35.npz](chem/topo_35.npz). The equivalent 37-copy seed is [topo_car5_37.npz](chem/topo_car5_37.npz).
- **GO for the compiler** on L12 and L13 independent leaders. **KILL L14 alone** as a cost strategy here. **REVISE chemistry** before targeting many leaders at once. The B13 experiments imposing simple terminal parity repairs on 35 all exceeded both limits.
- **GO for rank 26 with low and high address corrections** as a warm start on 35. **REVISE rank 24**. **KILL direct hard copying without angle training** on either fixed base. No chemistry pass for a modified #148 was found.
- **GO for two-plane split circuits at 4 or 2 low values. KILL naive snapping and the single-plane route for a 20-CCX goal.** Two restricted bits per angle save 25 or 30 CCX at A=1473. They still fail the tested chemistry projections.
- **GO for rolling B0 on other shapes. KILL that port as a way to improve the seven #148 dense transitions.** The controls and four low gates already leave little slack. Prices below are measured upper bounds on achievable cost. No global optimum is asserted.

## Verified one-way prices

All entries are exact CCX counts. Each has a KMB, endpoints and receipt in [the ledger](price_table_softleader_v150.json). L counts nonconstant local ANF masks in a 16-row bank, so L15 is unrestricted. Rank m is the dimension over GF(2) of the mixed tensor after removing pure-bank and pure-row terms. The 30 independent bits are five sets of bits 0 through 5. Bit 6 is always present, with bit 6 XOR bit 5 fixed by the common sign gauge.

| L / m | 1311 | 1406 | 1408 | 1473 | 1501 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15 / 30 | 252 | 263 | 262 | 270 | 277 |
| 15 / 28 | 244 | 256 | 256 | 268 | 272 |
| 15 / 26 | 238 | 254 | 255 | 266 | 271 |
| 15 / 24 | 236 | 248 | 248 | 254 | 261 |
| 15 / 22 | 227 | 233 | 233 | 239 | 247 |
| 14 / 30 | 259 | 264 | 263 | 275 | 278 |
| 14 / 28 | 244 | 256 | 256 | 265 | 272 |
| 14 / 26 | 242 | 248 | 248 | 252 | 262 |
| 14 / 24 | 230 | 237 | 237 | 243 | 253 |
| 14 / 22 | 218 | 228 | 229 | 233 | 242 |
| 13 / 30 | 251 | 257 | 257 | 261 | 269 |
| 13 / 28 | 239 | 245 | 246 | 251 | 257 |
| 13 / 26 | 228 | 234 | 234 | 238 | 246 |
| 13 / 24 | 217 | 226 | 226 | 234 | 241 |
| 13 / 22 | 209 | 215 | 215 | 222 | 228 |
| 12 / 30 | 236 | 242 | 242 | 246 | 253 |
| 12 / 28 | 225 | 231 | 232 | 237 | 244 |
| 12 / 26 | 215 | 221 | 221 | 225 | 235 |
| 12 / 24 | 206 | 213 | 213 | 219 | 225 |
| 12 / 22 | 197 | 203 | 203 | 209 | 215 |

For m30, each endpoint is independently generated in the same absolute low space. No angle data plane is copied. Both endpoints use the same five sign functions. A transition from a generic, unrestricted predecessor into a low-L leader need not have low-L XOR. The strict from-zero test below removes the predecessor and the five planted controls entirely. The full-L reference in the grid also competes with the reverified #143 dense fixture. For lower m the stated low-L restriction is on the **transition** and the lowest 30−m planes are shared. Each number is the least measured circuit for that cell. Seeds and available schedules affect near-ties.

At A=1473, independent L12, L13 and L14 cost 246, 261 and 275, saving 24, 9 and −5. The corresponding savings at 1408 are 20, 5 and −1, and at 1311 they are 16, 1 and −7. At full L, sharing 4, 6 or 8 planes at 1473 gives 266, 254 or 239 CCX. L12 improves these to 225, 219 and 209.

### Strict zero to absolute leader

| L | 1311 | 1406 | 1408 | 1473 | 1501 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15 | 286 | 297 | 297 | 318 | 328 |
| 14 | 274 | 284 | 285 | 305 | 315 |
| 13 | 256 | 264 | 264 | 281 | 289 |
| 12 | 241 | 249 | 249 | 265 | 273 |

These are the dedicated 4|7 schedules. Use the separately tested cache89 B0 prices for full-L deployment. For example, at 1473 a strict L12 load takes 265, versus 278 for the #148 full-L B0. They have different words.

### Bit-plane split

Here L counts distinct local values **including the constant**, as in the split request. For each endpoint independently, restrict bit 0 or bits 0–1 to the upper log2(L) local selection bits. No LSB is zeroed. All other independent bit columns have local binary rank 16. The generator asserts the intended ranks on both endpoints and their XOR. The one-bit case has 25 independent full columns. The two-bit case has 20. Both also carry five sign bits.

| Restricted bits | Values per 16 | 1408 CCX | Saved | 1473 CCX | Saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 8 | 265 | -3 | 273 | -3 |
| 5 | 4 | 259 | 3 | 267 | 3 |
| 5 | 2 | 255 | 7 | 262 | 8 |
| 10 | 8 | 251 | 11 | 259 | 11 |
| 10 | 4 | 237 | 25 | 245 | 25 |
| 10 | 2 | 231 | 31 | 240 | 30 |

The L12 independent circuit at 1473 used three groups of four masks and required 79 high, 8 low and 159 write gates. The L13 circuit used groups of five, four and four masks with 79 high, 9 low and 173 write gates. See [L12](proofs/bal0_1473_12_30.json) and [L13](proofs/bal0_1473_13_30.json).

The 4|7 prototype isolates the restricted output columns before the three dense five-mask covers. For 1473 and two LSBs at L2 it used 81 high, 11 low and 148 write gates. The 3|8 version identifies equal low bases across output columns and pairs odd-length lists across outputs. Full-width MSBs dominate the one-bit variant. With two restricted bits the 4|7 path pays fewer writes and wins at L4 and L2. B13 with L4 and two bits on 35 measured 142.431/44.392 mHa after refit. Even the least disruptive B13 case tested, one bit at L8, measured 52.747/23.161. All 12 isolated and whole-table split tests failed. Multiplying a leader saving by 15 would double count already compressed followers.

### #148 protection across address counts

| A | #143 B0 | Four anchors at cut 19 | Best port | Saved |
|---|---:|---:|---:|---:|
| 1311 | 262 | 262 | 259 | 3 |
| 1406 | 272 | 274 | 271 | 1 |
| 1408 | 273 | 273 | 272 | 1 |
| 1501 | 288 | 287 | 286 | 2 |

The control used the #143 seed-1400 B0 words with the same quadratic gauge as its table. The #148 release retained 4 early anchors and protected 6 quadratic combinations modulo pending requests from release 48. Its 278 comprises 4 low, 178 high and 96 writes. The first unported attempt on other shapes called a lift with no post-extension and failed. [roll150.py](roll150.py) uses identity there. The second sweep kept four anchors and six directions with the shape-dependent cut, seed 1210, lock gap 25 and zero allowed CCZ. It changes several search settings together. Savings on that sweep cannot be assigned solely to protection.

Fresh #148 searches on B0/1/2/3/6/9/11/13 obtained 279/272/272/274/272/271/272/271. Replaying the release gave 278/270/270/270/270/270/270/270. The seven followers are four 225s and three 176s. Each 270 schedule already has a natural cost budget of 4 low products, 170 high directions and 96 writes. Rolling protection addresses stalls and erasure overhead. It provides no new write decomposition. [Original-family replay](family_148.json) used four 16-shot passes and matched the original word hash.

## Chemistry and softness

All errors are mHa. Both limits are 20. The raw reference SHA-256 is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. The unmodified evaluator confirmed 17.828345/17.201343 for 35, 16.914995/15.961994 for 37 and 19.992571/19.973208 for #148. The reference error pairs and successful reparameterizations appear in [official chemistry checks](chem/oracle_35.json) and [rank-26 checks](chem/oracle_tune_mix_top_11_26.json).

### Literal copying after W and H2_I refit

| Leader | m | 35 e1 / e2 | #148 e1 / e2 |
| --- | ---: | ---: | ---: |
| B6 | 26 | 87.123 / 29.669 | 266.447 / 68.282 |
| B9 | 26 | 86.717 / 32.747 | 166.212 / 43.860 |
| B11 | 26 | 177.431 / 41.437 | 120.106 / 38.365 |
| B13 | 26 | 66.897 / 25.035 | 125.907 / 39.768 |
| All four | 26 | 224.605 / 58.445 | 349.973 / 94.711 |
| B6 | 24 | 142.764 / 42.569 | 327.648 / 85.890 |
| B9 | 24 | 125.651 / 41.248 | 203.635 / 58.626 |
| B11 | 24 | 212.222 / 52.461 | 168.709 / 48.788 |
| B13 | 24 | 101.145 / 33.143 | 197.200 / 60.604 |
| All four | 24 | 300.464 / 79.602 | 472.922 / 128.329 |

On #148, the update propagates through the current follower group by the same XOR so every interior transition remains identical. The uncompressed 35 test edits only the specified leader. The comparison covers different numerical starting points. The tougher cases have very little margin.

Two-sided fitting chooses a per-row common low-bit residue on the adjacent batches, weighting changes by the nonnegative part of trace curvature e1/14 + e2. On #148 it preserves the interior XORs on both sides. Zero of 24 literal two-sided trials passed. The successful relaxation allows each constrained difference to equal a free bank bit XOR a free local-row bit. For each binary plane, enumerate 2^15 row patterns modulo complementation and choose each bank bit optimally. For two bits, alternate conditional solves. This retains mixed rank m while allowing the low bits to differ. The successful B11 case constrains bit 0 in lanes 0, 1, 2 and 4, changing 2,591 words across B10 and B11. Its target diagonal and fitted words are recorded in [the mixed fit](chem/mix_top_11_26.json). The initial sequential fit reached 22.514831/17.328361. A joint correction at penalty 0.2 brought it inside both limits. The B11 circuit costs 81 high + 11 low + 174 writes.

The paired and mixed experiments include 48 verified real transitions on the original 35, reordered 35 and #148 bases. #148 B6/9/11/13 still failed on every chemistry test. These are bounded searches. They do not prove that more flexible retraining cannot pass. All reported chemistry perturbations, including rejected fits, are in [results.json](results.json). An early offset pilot in files named bias omitted the offset during decoding. It was excluded and rerun as mixed.py with an equality assertion against the optimized offset.

## Exact stiffness and tree results

The reported per-edge quantities are Hessian traces across independent row angles, and, separately, common-angle second derivatives where all 1,473 rows move together. The trace is the appropriate local second-order sensitivity for independent unbiased rounding. Values are in Ha²/rad² with weights fixed. The eigenvector assignment is held on the local smooth branch. The [35](chem/stiff_35.json) and [37](chem/stiff_37.json) tables give all 75 edges, and the corresponding diag NPZs store all row derivatives.

For an edge, differentiate its rotation and propagate through its descendants. On that subtree the second derivative of u is −u and is zero elsewhere. For each i, use Zᵢ = uᵢuᵢᵀ, Fᵢ = Zᵢ′ and Gᵢ = Zᵢ″ in the isometric packed symmetric basis. With X = wᵀZ and E = XᵀX − Y, exact two-body curvature is 2‖X′ᵀX + XᵀX′‖² + 4〈XE,X″〉 + 4〈X′E,X′〉. For one-body residual R, use 2(‖R′‖² + 〈R,R″〉). In the matched H1 eigenbasis, λᵢ″ = H″ᵢᵢ + 2Σⱼ≠ᵢ H′ᵢⱼ²/(λᵢ−λⱼ). This includes residual curvature and eigenvalue response. Fourth-order centered differences on edges 0, 25 and 74 checked common and individual row cases on both inputs. Maximum error scaled by max(0.001, |analytic|) was 5.0×10⁻⁸ across the 18 checks.

The previous event on the parent wire is the sole immediate predecessor of a split. The resulting binary dependency tree admits an exact dynamic program over downward-closed prefixes of size 25. For each node combine its child cost tables by size, allowing size zero, and retain the maximum prefix sum. On both bases the unconstrained 25 highest e2 trace values already form a legal prefix. The checked permutations preserve the reconstructed vectors bit for bit, giving 0.000000 mHa change.

| Base | Tail trace e2 before → after | e2 reduction | e1 reduction | Sum reduction |
|---|---|---:|---:|---:|
| 35 | 245.961927 → 201.998391 | 17.8741% | 11.0229% | 11.4489% |
| 37 | 239.535116 → 205.149961 | 14.3550% | 9.3463% | 9.6564% |

Common-angle motion has a different optimum. The independent-error ordering increases common e2 tail sensitivity by 2.387% and 6.068%. Optimizing common e2 itself reduces it by 10.137% and 8.455%. All six objectives and permutations are in the mapping. Stiffness shifts do not directly predict finite, correlated bit flips.

### Changing the spanning tree

| Chart | 35 e1 / e2 | 37 e1 / e2 |
|---|---|---|
| Commuting, snapped and refitted | 17.575908 / 17.064969 | 16.694825 / 15.823699 |
| New representatives, snapped and refitted | 17.575658 / 17.064969 | 16.694818 / 15.823699 |
| Changed partition, snapped before refit | 101.097934 / 28.899554 | 83.645054 / 26.919749 |
| Changed partition, snapped and refitted | 34.835896 / 19.619644 | 32.587709 / 17.615589 |

Rebuilding the binary partition with different orbital representatives changed 43 and 42 undirected edges. Full inversion and 7-bit snapping preserved normalized vectors up to sign within 7.8×10⁻¹⁶. Recomputed e2 trace tail reductions after refit were 17.8790% and 14.3570%. All 25 stiffest remained in the prefix. The representative change preserves the underlying partition. To probe a genuinely different partition, the control also reattached the final nonroot leaf to its grandparent in the child-sorted chart. Continuous inversion passed to 10⁻¹², but the snapped refits failed e1. Its post-refit e2 reductions were 17.4303% and 14.4037%. This is a local topology probe. No exhaustive search across spanning trees is claimed.

The first refit minimizes the raw two-body residual by L-BFGS in whitened group coordinates using K = ZZᵀ and T = ZYZᵀ. A separate damped Gauss–Newton fit adjusts the native identity offsets with exact reassignment on each trial. The joint correction uses a minimum projected-penalty weight direction per group, maintaining the native offsets and updating stored H2_I accordingly. All trials are rescored against raw integrals. The best exact chart preserves the original 35 λ_eff of 46.98330 before refit. The new representative refit raises λ_eff to 48.19654. For this reason the default handoff uses the lossless chart and original weights.

## Verification and reproduction

- 377 KMB receipts, 373 distinct SHA-256 values, 34,636,864 address shots per direction across single-loader tests, 64 per address per direction. All 377 have zero word, phase, scratch and selection errors, zero Z_POW, zero CCZ_IF, at most 128 loader qubits, and 11 rejected symbolic mutations each, 4,147 total.
- 330 trajectory tests used native Windows Kickmix with actual endpoints in both directions. 31 strict and 16 sign tests also invoked official word recovery. A trajectory proof applies to its specified endpoints. The two full-family checks are separate. See [release replay](family_148.json) and [new official verifier result](family_150.json).
- Peak worker RSS was **218013696 bytes**, sampled from Windows PeakWorkingSetSize. Each Python worker had a hard working-set maximum and logged its own high-water counter in [logs/peak.jsonl](logs/peak.jsonl). CPU only, one BLAS/OpenMP thread per worker. No GPU libraries, external PID control, WSL or uploads.
- [sources.json](sources.json) pins the local Apache-2.0 references. [ledger.py](ledger.py) checks KMB and endpoint hashes, shots, mutations and errors. The full price ledger includes all trials, including weaker exploratory covers. Early d3 tests used the initial grouped basis. dc and su3 used corrected independent searches and canonical low bases. Compiler search is heuristic.
- To replay on this host from this directory, set CUDA_VISIBLE_DEVICES empty, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1, and RSS143 to 218000000. Run Python with -B and assertions enabled. Use `python -B ledger.py`, `python -B family.py` and `python -B pass150.py` for serialized circuit checks. Run `python -B oracle.py 35 37 148 topo_car5_35 new_reparam_35 tune_mix_top_11_26` for unmodified raw chemistry. The packed research path starts with raw.py, stiff.py 35 37, trees.py and reparam.py 35 37. The successful relaxed fit uses mixed.py mix_top_11_26 and tune.py mix_top_11_26. Existing receipts are preserved by the search runners, so use a separate clean copy to rerun searches. For a fresh endpoint replay run `python -B recheck.py winners` or name specific circuit IDs. Running without arguments replays every entry. The checksum manifest describes the delivered snapshot.


