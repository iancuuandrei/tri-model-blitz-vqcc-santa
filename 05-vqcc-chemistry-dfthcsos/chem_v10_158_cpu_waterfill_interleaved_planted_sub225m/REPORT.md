<!-- SPDX-License-Identifier: Apache-2.0 -->
# V10-TITAN 158 · Water filling and the cost of freezing a lane

**KILL for this direct recipe.** The most favorable fixed-model relaxation still rules out a 1.3× improvement over Schur-ordered P11 on each original tree. The largest P7/P9/P11 gain in any of the four reported model comparisons against the measured #156 order is 1.522×. It includes reordering and falls short of 1.8×. No new table passed raw chemistry. No A100 job or best.zip was triggered. There is no verified competition score below 230M or improvement over #148.

**Resource exception.** Three aborted chemistry processes peaked at 248,000,512 bytes. A nested import of guard131 had replaced the requested 210 MB or 145 MB Windows limit with 248 MB. The first compiler processes were also exposed to this reset but stayed below 133 MB. Their limits were reset in place. The local adapter now aliases the dependency before import and checks the effective hard maximum with GetProcessWorkingSetSizeEx. All affected chemistry fits were discarded and rerun. Every saved circuit was replayed again in a separate process with the corrected guard. The original failures remain in logs/peak.jsonl. This run cannot claim all-attempt compliance.

Peak RSS for retained work was **185,020,416 bytes** per process. Workers used CPU only, one numerical thread each, no torch, no GPU access, no remote sync or submission. All outputs are local.

**VERIFIED separately.** All three original bases passed. All 120 new raw evaluations failed. Best new minimax e1 / e2 was **25.9826 / 23.1106 mHa** (11_127_37_round3). Best multi-batch was **49.4710 / 51.2855 mHa** (11_127_37_S2_I). The 192 follower and 26 support circuits use deterministic test endpoints.

## Schur model and a schedule-independent lower bound

The original 7-bit tables and the six #156 diagonal files are read-only inputs. The three continuous sources are #156's local relaxations of the winners. These are H2 fits. They carry no fresh independent H1 pass. For each group write K = (UUᵀ)² elementwise, g² = diag(W(WᵀKW)Wᵀ), and zⱼ = 2(uᵢ·uⱼ)(vᵢ·uⱼ) for edge tangent vᵢ. The zero-ridge weight-eliminated diagonal is

    hᵢ = 2 g²ᵢ [2 (‖vᵢ‖² ‖uᵢ‖² + (uᵢ·vᵢ)²) − zᵀ K⁻¹ z].
    Bfixed = 10⁶ (π/64)² Σ hᵢ 4^pᵢ / 12. B7 uses p = 0 everywhere.

Recomputing the full diagonal from forward tangents on two reordered charts per input gives max |Δh| below 1.63e−14. Every baseline matches #156 within 1e−10 in ratio. The hybrid measure gives p=0 edges their Bennett term. For p>0 it uses the minimum weighted squared tick error over the 64 legal signed ticks grouped by residue, preserving the original bank indexing including the 76 H1 addresses. Independent minima choose H separately per endpoint. Shared minima sum all same-lane costs before choosing a common lift. The two-body metric assigns zero weight to H1. Actual finite-data sums are also recorded. The fixed, hybrid and pure finite-data quantities describe different noise assumptions. None is a final FCIDUMP error.

For each edge let s be its sum of h normalized by the total. Ignoring topology and per-batch quotas, the lightest 5P edges can absorb the entire suffix budget by the rearrangement inequality. The j-th bit on one edge adds 3s·4^j for j from 0 to 5. All increments on that edge are ordered, so taking the cheapest required increments globally solves the relaxed integer problem exactly. This gives a **lower bound** on every legal fixed-model cost on the same tree. A p=6 lane multiplies its term by 4,096. Even the softest leaves are too stiff to justify this.

Relaxed P11, independent fixed B/B7. The extreme profile uses 00055, 00266 and 00466 in successive tiers. The best listed profile is the minimum over the three prescribed profile ladders and evaluated orderings. The integer DP column optimizes each evaluated ordering. The last column gives the maximum gain over #156 Schur ordering allowed even without topology or per-batch constraints.

| Shape | #156 measured | Schur order | Extreme | Best listed | Integer DP | Optimistic floor | Gain ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11/127/37 | 8.84607 | 6.93232 | 81.91331 | 28.80798 | 6.66597 | 6.41202 | 1.0811× |
| 11/127/35 | 9.28225 | 6.82065 | 85.20050 | 29.97871 | 6.61543 | 6.29389 | 1.0837× |
| 12/111/35 | 6.42478 | 6.42471 | 78.55772 | 27.24178 | 6.20028 | 5.91881 | 1.0855× |

**Best ratios by objective** on the original trees. Each cell gives independent fixed / shared fixed / optimized independent hybrid / optimized shared hybrid. Different entries can use different orders and width vectors. Full witnesses, measured controls, profiles, and DP results reside in runs/*.json, indexed with hashes in waterfill_analysis.json.

| Input | B7 (mHa²) | P7 | P9 | P11 |
|---|---:|---|---|---|
| 11/127/37 7bit | 43803.51 | 2.631 / 2.971 / 1.426 / 2.006 | 3.606 / 4.010 / 1.687 / 2.610 | 6.716 / 7.866 / 2.439 / 4.765 |
| 11/127/37 continuous | 43906.94 | 2.624 / 2.963 / 1.420 / 1.972 | 3.617 / 4.020 / 1.653 / 2.567 | 6.666 / 7.847 / 2.425 / 4.689 |
| 11/127/35 7bit | 43044.79 | 2.618 / 2.952 / 1.397 / 1.865 | 3.577 / 3.957 / 1.596 / 2.394 | 6.654 / 7.747 / 2.330 / 4.426 |
| 11/127/35 continuous | 43248.60 | 2.605 / 2.937 / 1.390 / 1.852 | 3.558 / 3.936 / 1.586 / 2.368 | 6.615 / 7.701 / 2.311 / 4.396 |
| 12/111/35 7bit | 61127.51 | 2.506 / 2.823 / 1.383 / 1.897 | 3.393 / 3.746 / 1.641 / 2.467 | 6.223 / 7.261 / 2.318 / 4.534 |
| 12/111/35 continuous | 61514.60 | 2.495 / 2.809 / 1.381 / 1.900 | 3.378 / 3.728 / 1.643 / 2.448 | 6.200 / 7.232 / 2.305 / 4.379 |

### Topology, alternative tree and integer DP

The parent of a split is the last split that touched its incoming wire. Tracking both outgoing wires preserves all dependencies. The scheduler tries reverse leaf removal and Schur prefix packing followed by strictly improving legal transpositions. The mild variant reserves five soft legal terminal positions. All parent margins are positive. Before the carrier gauge, every permutation reproduced the vector bit for bit in FP64. After gauge alignment the maximum component difference was 8.89e−16 or less. The entrywise projector bound was below 1.78e−15. This is 0.000000 mHa at the requested precision. The permutation search is heuristic.

A terminal split consumes two final output wires, giving a sharp upper bound of 38. Pairing orbitals in mass order and combining pairs by a Huffman tree reaches that bound. The new chart is exact before rounding. Its finite 7-bit requantization penalty is large, even before planting. The table compares relaxed inputs.

| Shape | Original terminal splits | New terminal splits in B4–B14 | New best fixed P11 | Requantization proxy (mHa²) |
|---|---:|---:|---:|---:|
| 11/127/37 | 32 | 38 | 12.7347 | 40656.58 |
| 11/127/35 | 31 | 38 | 12.7885 | 43914.93 |
| 12/111/35 | 32 | 36 | 12.9209 | 52615.58 |

For a fixed order the DP starts at cost zero and zero used bits. At each lane it tries every feasible exponent, adds the exact lane cost, and retains the minimum for each new sum. For the shared #156 ladder the state is a vector of used bits, one per distinct tier. A lane action is a nondecreasing exponent history. Counts are identical inside a tier, so monotonicity forces the same widths throughout that tier. A common residue lift has already been minimized in each action. This proves optimality within the specified layout and contract. The independent model also records unconstrained per-batch minima. For actual independent transitions the compatible DP adds the same endpoint lookahead as in shared mode while keeping H independent. In this way the target mixed rank is available at tier boundaries.

### What the rank identity actually says

For two endpoints with the same carrier, each lane has six interior directions. If both endpoints plant the same p, at most 6−p survive the mixed high/low projection. The sum m is the generic attainable rank. Universal equality is false. Taking identical endpoints gives zero. Taking zero residues at both endpoints keeps mixed rank 16 in the witness but produces only five independent high controls modulo constants and the seven address bits.

For differing widths only the intersection of the prefixes cancels in the mixed projection. Shared H contributes 5 + Σ min(p_prev,p_next) invariant high controls when the corresponding bank vectors are linearly independent. Shared residues alone do not require monotonicity. The #156 one-step lookahead **does** need componentwise nesting to obtain every intended incoming rank at the stated endpoint budgets. A general schedule can instead hold the union of both incident requirements. For the tested m20 to m16 change without lookahead, the result was m20 and 15 high controls. Crossing 00266 and 01166 gave m17 and 18 controls despite both having a nominal m16 budget.

All eleven requested profiles passed generic rank tests at all four L values and both contracts. The signed grid had to be corrected for p=6. For H in 0..31 its only valid tick is H, otherwise it is H−64. The old constant bounds gave H−64 for every H. Exhaustive signed-tick checks and a second bounded floor/ceil implementation agree. See crosschecks.json and waterfill_analysis.json.

## VERIFIED circuit prices

The four emitted width vectors are 00055, 00266, 00466 and 00666. For each address count and m a strict initializer starts an eight-transition chain. Each L15/L14/L13/L12 series runs with shared and then independent H. The omitted ANF masks are empty, {15}, {14,15} and {9,11,13}. The generator solves each missing coefficient at the corresponding occupied pivot. This preserves the carrier and planted bits. Partial banks have no fabricated rows.

Unmodified recover_words_from_circuits checked 218 circuits at 64 shots per address per direction, with 19,320,704 address shots each way across the loaders. The initial check used four seeds of 16 shots. A second check read each saved KMB and used one fresh batch of 64 shots. Peak circuit width 128, zero errors in all four channels, zero Z_POW, 2,616 rejected symbolic mutations (12 per circuit). The checks cover concrete endpoints.

In each cell the prices are ordered by L15 / L14 / L13 / L12. S and I stand for shared and independent. All #156 shared L15 m20/m16/m14 and L12 m16 reference prices are reproduced at A=1408 and A=1473.

| A | Contract | m20 | m16 | m14 | m12 |
|---:|---|---|---|---|---|
| 1219 | S | 200 / 193 / 183 / 170 | 170 / 162 / 154 / 144 | 153 / 146 / 138 / 131 | 137 / 131 / 126 / 119 |
| 1219 | I | 210 / 203 / 193 / 180 | 184 / 176 / 168 / 158 | 169 / 162 / 154 / 147 | 155 / 149 / 144 / 137 |
| 1311 | S | 205 / 198 / 188 / 175 | 175 / 167 / 159 / 149 | 159 / 152 / 146 / 139 | 144 / 138 / 132 / 125 |
| 1311 | I | 215 / 208 / 198 / 185 | 189 / 181 / 173 / 163 | 175 / 168 / 162 / 155 | 162 / 156 / 150 / 143 |
| 1406 | S | 211 / 204 / 194 / 181 | 181 / 173 / 165 / 157 | 165 / 158 / 152 / 144 | 150 / 144 / 137 / 131 |
| 1406 | I | 221 / 214 / 204 / 191 | 195 / 187 / 179 / 171 | 181 / 174 / 170 / 161 | 172 / 165 / 156 / 149 |
| 1408 | S | 211 / 204 / 194 / 181 | 181 / 173 / 165 / 157 | 165 / 158 / 152 / 145 | 150 / 144 / 138 / 131 |
| 1408 | I | 221 / 214 / 204 / 191 | 195 / 187 / 179 / 171 | 181 / 174 / 170 / 161 | 172 / 165 / 156 / 149 |
| 1473 | S | 217 / 208 / 198 / 185 | 185 / 177 / 171 / 162 | 171 / 163 / 156 / 149 | 154 / 148 / 142 / 135 |
| 1473 | I | 230 / 221 / 210 / 197 | 203 / 194 / 186 / 179 | 191 / 184 / 178 / 167 | 180 / 173 / 160 / 153 |
| 1501 | S | 219 / 210 / 200 / 187 | 187 / 179 / 173 / 164 | 173 / 165 / 158 / 151 | 156 / 150 / 144 / 137 |
| 1501 | I | 238 / 228 / 217 / 201 | 207 / 198 / 192 / 183 | 196 / 190 / 182 / 171 | 184 / 176 / 162 / 155 |

## PROJECTED walk costs in millions

The unmodified heuristic_costs provides T and the persistent and temporary resource totals. The score is (T+2P) Q λ_eff with Q=405 here. P includes B0, every dense leader, the first planted batch as a dense transition and the priced internal followers. P7 uses 4×20 and 3×16, P9 uses 5×20 and 4×16, P11 uses 4×20, 4×16 and 3×14. P11x replaces the 14s with 12s. L refers to all internal followers in these columns. The file projected_walk.json also lists P7/P9, last-three-only L12, every independent scenario and lambda thresholds.

The three base lambdas come from this run's raw replay. The 15/95/29 value is the lower of #147's two passing controls. The other three use the #153 scenario value 46.94. Dense costs use #156 assumptions at 1408/1473, #143 table values at 1406/1501 and this run's two generic controls at 1219. The loader family, dense pricing and unchanged lambda are conditional. No chemistry fit below enforces L14/L13/L12. Even L15 has no new passing chemistry.

| Shape | B0 / dense | λ_eff | P11 I15 | S15 | S14 | S13 | S12 | P11x S12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 11/127/37 | 278 / 270 | 46.952190 | 253.0030 | 246.4997 | 243.3431 | 240.4908 | 236.8398 | 235.2424 |
| 11/127/35 | 278 / 270 | 46.983300 | 249.4792 | 242.9715 | 239.8129 | 236.9586 | 233.3052 | 231.7068 |
| 12/111/35 | 273 / 262 | 46.998537 | 242.0035 | 236.9022 | 234.0851 | 231.0396 | 227.5373 | 225.9384 |
| 12/111/33 | 273 / 262 | 46.940000 | 238.1470 | 233.0522 | 230.2386 | 227.1969 | 223.6989 | 222.1020 |
| 14/95/31 | 272 / 263 | 46.940000 | 235.0483 | 229.9534 | 227.1398 | 224.0981 | 220.4861 | 219.0033 |
| 15/95/29 | 288 / 278 | 46.946760 | 243.5812 | 235.7476 | 232.5914 | 229.7394 | 226.0888 | 224.4917 |
| 9/127/48 | 281 / 276 | 46.940000 | 250.4470 | 245.3521 | 242.5385 | 239.2687 | 235.4665 | 234.0978 |

## Raw FCIDUMP chemistry

The packed solver uses exact rank-two H2 residual updates for shortlisted one-word edits. The derivative ranks candidates among every free column, including B0–B3. Every accepted move reduces the actual H2 norm at fixed W, checked against a complete residual rebuild. H1 uses solve_one, reprojects its proposed rows to the grid, pins the 64–79 bank to H2's residues, and keeps the lower-error locked proposal or warm start. Subsequent polish_one and absorb_one protect the planted words. Coupled CPU fits use the #147 W and offset solver with H2_I = o + ΣW. Normal trials use 16 then 20 coupled iterations, with 70 then 140 on the deeper B14 m20 control. These are local searches.

The first sweep ranked transition-compatible DP schedules by finite-data H2 cost, with Schur ordering allowed. The second sweep chose among the four interleaved orders alone. Each covered four single batches and six multi-batch suffixes for all three shapes. Both contracts were tested on the multi-batch cases. Single batches have only one H choice and were evaluated once. Additional trials forced the first listed profile at each m. The final leaf study used separate W-only optimization and three coupled repair rounds.

The 108 regular and forced trials accepted 4,263 H2 one-word moves, including 2,505 in B0–B3. There were 372 actual internal transition checks and 0 rank exceptions. Individual receipts, exact moves and protected widths are in chem_strike_v158.json.

**Interleaved sweep** with raw e1 / e2 in mHa. I and S refer to the dither contract.

| Suffix | 11/127/37 | 11/127/35 | 12/111/35 |
|---|---:|---:|---:|
| B14m20_I | 38.7395 / 37.0171 | 40.2859 / 34.9138 | 56.4066 / 52.5712 |
| B14m16_I | 58.0283 / 57.1987 | 53.8760 / 50.6810 | 102.4892 / 99.4060 |
| B14m14_I | 75.4068 / 79.9034 | 87.6029 / 81.7206 | 107.2677 / 130.4574 |
| B14m12_I | 111.3295 / 108.3458 | 132.7671 / 108.2062 | 109.1841 / 166.4066 |
| S2_I | 49.9857 / 54.3329 | 66.7173 / 59.0537 | 69.7014 / 74.7616 |
| S2_S | 56.5550 / 62.3280 | 64.9354 / 66.9230 | 76.3117 / 80.1087 |
| S3_I | 64.1335 / 71.3592 | 77.5020 / 80.9096 | 101.2291 / 125.5707 |
| S3_S | 83.1431 / 91.0430 | 88.4189 / 93.4053 | 102.8339 / 125.1896 |
| S5_I | 91.9990 / 105.5540 | 92.5565 / 101.6371 | 95.9813 / 132.4763 |
| S5_S | 120.7368 / 142.3157 | 124.6394 / 139.3686 | 119.7008 / 162.4393 |
| P7_I | 198.4372 / 223.3801 | 152.8546 / 177.5678 | 188.7406 / 259.8451 |
| P7_S | 201.8545 / 252.1899 | 224.2340 / 257.4537 | 240.4776 / 348.8883 |
| P9_I | 202.5656 / 255.0236 | 195.6457 / 221.2125 | 219.2477 / 326.0728 |
| P9_S | 263.6823 / 343.6573 | 256.6055 / 331.5331 | 296.5346 / 439.8188 |
| P11_I | 365.5775 / 428.1622 | 335.4349 / 359.9827 | 533.6105 / 540.5329 |
| P11_S | 445.7873 / 521.9064 | 420.7371 / 498.1342 | 520.6171 / 811.0213 |

S2/S3/S5 mean the final two, three or five batches at m20. The following **forced** B14 profiles deliberately spend heavily on terminal lanes.

| m | 11/127/37 | 11/127/35 | 12/111/35 |
|---|---:|---:|---:|
| 20 | 131.7949 / 133.5224 | 121.4290 / 218.2795 | 311.9265 / 579.9939 |
| 16 | 848.7731 / 1294.7529 | 320.4389 / 960.9158 | 3306.8437 / 5289.2343 |
| 14 | 252.8357 / 610.3573 | 1220.0288 / 2146.0239 | 953.9324 / 2888.7072 |
| 12 | 1131.9068 / 2123.6979 | 1278.9957 / 2205.6940 | 1336.6990 / 3067.0107 |

**Exact terminal subset search.** The alternative B14 DP may skip any terminal edge or take it at p=0..6. It tracks selected count and total planted bits, minimizing the independent finite-data H2 objective over all five-terminal choices. A terminal split has no later descendant to change its signed tick when changing lanes. All three global optima in this restricted class chose 22222. Matched W fits use #156's 80 + 320 W and 18 + 48 offset iterations. Then solve_one, protected repair, absorb_one and three coupled rounds use 100, 110 and 160 iterations at increasing H1 weights. The #156 11/127/37 reference gave 89.688971 / 27.282397 mHa.

| Base | Matched W | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|---:|
| 11/127/37 | 82.8359 / 24.5509 | 35.2927 / 23.3650 | 29.1113 / 23.1725 | 25.9826 / 23.1106 |
| 11/127/35 | 90.6172 / 26.8918 | 32.4526 / 25.0091 | 32.1252 / 24.0528 | 26.0217 / 24.1201 |
| 12/111/35 | 99.2338 / 31.3322 | 37.4642 / 28.1525 | 31.4810 / 27.4394 | 29.3814 / 27.3872 |

The unmodified raw_check.run accepted all original controls and rejected every candidate. Both errors must be at most 20.0 mHa, E_gap must exceed 3.914898, Lambda must exceed 49 and the gap must be in domain. Input FCIDUMP SHA-256 is e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd. These failures rule out this direct recipe on the tested inputs. They do not prove that training a new continuously optimized tree is infeasible.

## Reproduction

Run in this directory with the sibling Apache chemistry sources and installed Windows Kickmix. Use Python with -B and assertions enabled. The working-set guard, thread limits, local temp paths and GPU import block are in guard143.py and common150.py. The steps below use one worker at a time. Cached artifacts are hash checked by the ledger. For a fresh measurement use a separate empty sibling workspace with the scripts, LICENSE, NOTICE and the three packed files chem/raw.npz, chem/raw.json and chem/eri.npy.

~~~powershell
python -B analysis158.py
python -B summary.py
python -B bounds.py
python -B validation.py
python -B emit.py 1219 1311 1406 1408 1473 1501
python -B dense.py
python -B recheck.py
python -B strike.py
python -B inter.py 11_127_37 11_127_35 12_111_35
python -B replay.py
python -B inventory.py
python -B extreme.py
python -B leaf.py
python -B ledger.py
python -B chart.py
python -B report.py
~~~

The ledger pins upstream source hashes in results.json. The proof and fixture directories retain circuit bytes, inputs, seeds, method metadata and negative tests. The SHA256SUMS.txt manifest covers the retained files except itself. The chart in comparison.html is self-contained.
