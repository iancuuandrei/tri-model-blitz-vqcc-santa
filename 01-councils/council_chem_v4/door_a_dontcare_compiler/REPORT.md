<!-- SPDX-License-Identifier: Apache-2.0 -->
# D-CHEM-0040 · Physical bit completion on FeMoCo

**VERIFIED · NO-GO for the 170 CCX gate in this search.** The three requested compilers reached a lowest chemistry-passing leader cost of **272 CCX**. At the 170 budget even the best of five weighted probes had refitted e2 **40.008 mHa**. With the supplementary M8 decoder the best single loader used **260 CCX**. The all-batch run cost **4,186 CCX/pass** with frozen e1 / e2 **17.704258 / 17.512326 mHa**. The observations support stopping this particular route before spending GPU credits. They give no general impossibility result.

Across all 662,850 active bits the largest sampled five-of-five e2 pass at 19.5 mHa was **14% frozen and 14% refitted**. Adding the 20 mHa e1 requirement reduced the joint frozen boundary to **8%**. The thresholds refer to this nested ordering, a one-percentage-point grid and the recorded draws. An unrestricted maximum over arbitrary completions would be ill-defined because retaining the original bits is always a completion.

**PROJECTED · score arithmetic.** With the original #98 effective λ 46.950140786, Q = 405 and 6,439 non-loader Toffolis, a strict sub-200M pass has room for 2,039 CCX, or 135.93 on average. Fifteen 170-CCX loaders would give 219.412M. The requested single-leader threshold is a research gate. No new official score was produced.

## VERIFIED · Inputs and numerical agreement

| Input | e1 / e2 (mHa) | λ_eff | Decoded U | Original Windows CPU metrics |
|---|---|---|---|---|
| joint0_1.npz | 15.892539 / 17.420036 | 46.9501407864 | bit-exact | bit-exact |
| submission.npz | 19.961023 / 19.996646 | 46.9457686618 | bit-exact | bit-exact |

**CERTIFIED · supplied #100 only.** Its historical three-salt result is 3,603 CCX/pass and 259,432,880.4229087. Both supplied tables reproduced their Windows CPU metrics exactly with NumPy 2.5.5. Relative to the archived #100 WSL salt, the absolute numerical differences were 2.43e-14 and 3.47e-15 mHa. No WSL run was performed. The cold table's remaining squared e2 margin is 96.54234 mHa² at 20 mHa and 76.79234 mHa² at 19.5 mHa.

Input SHA-256 checks precede table loading. The unmodified official reader parses the raw packaged FCIDUMP with float32 two-electron storage. A local file-backed float64 expansion limits memory during calls to unmodified dfthc_math.evaluate_dfthc_angle_words. The verifier's fixed shifts override the NPZ shifts. The reference cache can be rebuilt with the base stage. All paths and SHA-256 values are in receipt.json.

| Input | SHA-256 |
|---|---|
| joint0_1.npz | `cc2b3222cff149f381699ee5c2395b902ff137e365c7cb2e22d5b5dae7ad8fbf` |
| submission.npz | `5556476401824e1a440e97cc3e8c0da11ebdc7808955be4f6a6d89624369d292` |
| FeMoCo76o113e.fcidump | `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd` |
| FeMoCo76o113e.fixed_shifts.npz | `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87` |
| dfthc_math.py | `ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8` |
| reference.py | `a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39` |
| verify.py | `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` |
| SCHEMA.json | `d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6` |

## VERIFIED · Physical sensitivities and masks

Angles are θ = πq/64. A literal XOR of bit b produces (1−2q_b)2ᵇ ticks. On both actual tables, g = q₆ XOR q₅ varies by address bank and lane but stays fixed across batches and within every 16-address bank. It is not uniformly zero. We preserve g when writing six-bit payloads, so a change of b=5 also toggles b=6. That gives ±96 ticks, congruent to ∓32 modulo 128. For a word to release b=5 we check both the literal ±32 flip and the entire gauge-preserving set. Decoding always uses raw seven-bit little-endian words. Binary payloads are table coordinates. Reflected Gray and folded signed coordinates were inverted before evaluating physical changes. Conventional five-bit absolute magnitude cannot represent −32. Folded sign uses |n|−1 on the negative branch. All three coordinates permute the same unrestricted low-bit prefixes. The literal sign check makes the binary selection marginally more conservative.

For one changed split, u′ = u + (cos δ − 1)r + sin δ s, where r is the terminal contribution of the rotated subtree and s its quarter-turn. With isometric packed projectors, let d = P(u′) − P(u), a = Yᵀwᵢ, μ = ‖wᵢ‖² and E = YᵀY − M. Replacing the row changes E by adᵀ + daᵀ + μddᵀ. The exact squared-error change in Ha² is

    4 aᵀEd + 2μ dᵀEd + 2‖a‖²‖d‖² + 2(aᵀd)²
      + 4μ(aᵀd)‖d‖² + μ²‖d‖⁴.

Four trigonometric coefficients suffice for d. The first 76 rows use the matched one-body eigenvalues. Shortest alternating paths certify an unchanged assignment. Potential changes use a fresh Hungarian solve. These finite differences keep all other words and weights fixed. Multiple edits interact. Every final chemistry test re-evaluates the complete table, including the two-body contribution to h1_prime.

The all-tick array in work/ticks.npy contains 75 × 1,473 × 128 changes in mHa² indexed by angle, address and relative tick modulo 128. 3,735 single-word cases changed the one-body assignment. The nine direct official spot checks had maximum absolute disagreement 3.93e-10 mHa². stiffness.npz includes signed ±1 changes, literal flips, sign-preserving flips, prefix costs, masks and interval radii.

Rank prefixes by the worst isolated squared-error increase over all assignments of the released low bits in that word. Scale one-body charges by the ratio of per-row squared-error budgets to 19.5 mHa. Break ties in row-major order. Separately compute the largest symmetric modular interval in which every tick passes the same cutoff. A prefix of b bits requires at most 2ᵇ−1 ticks of allowance before the sign chart changes. This is a local check. The next section quantifies the aggregate error.

| Batch | Mask-30 % | Mask-45 % | Mask-54 % |
|---|---|---|---|
| B0 | 6.866 | 12.614 | 17.174 |
| B1 | 16.058 | 27.386 | 35.490 |
| B2 | 14.813 | 27.042 | 35.657 |
| B3 | 29.278 | 44.954 | 54.481 |
| B4 | 21.928 | 36.359 | 45.870 |
| B5 | 24.974 | 40.213 | 50.111 |
| B6 | 40.566 | 57.167 | 66.060 |
| B7 | 34.315 | 50.801 | 60.570 |
| B8 | 35.266 | 52.014 | 61.697 |
| B9 | 29.502 | 45.429 | 55.155 |
| B10 | 34.254 | 51.021 | 60.876 |
| B11 | 36.970 | 53.474 | 62.749 |
| B12 | 41.919 | 58.900 | 67.837 |
| B13 | 40.398 | 57.812 | 67.350 |
| B14 | 42.892 | 59.814 | 68.923 |

| Mask | Fully free words | Symmetric interval low bits % | Radii ≥1 / 2 / 4 / 8 / 16 / 32 / 64 ticks |
|---|---|---|---|
| 30 | 8417 | 27.056 | 72991 / 57785 / 40165 / 24267 / 13728 / 9208 / 8040 |
| 45 | 15079 | 41.207 | 88108 / 77953 / 64045 / 47134 / 30425 / 18186 / 13702 |
| 54 | 23575 | 50.086 | 93712 / 85987 / 75079 / 60199 / 43200 / 28332 / 21248 |

## VERIFIED · Random completion and exact conditional refits

Each row below covers five independent PCG64 draws. In a single-batch trial all other batches are untouched. The full trial randomizes all 15 together. Each line uses one table-wide cutoff. All 150 metric records are direct official calls. The 54% estimate in D-CHEM-0039 came from ideal allocation on the different 28/63/24 state. It cannot be transferred directly to physical bit randomization here.

The first pass freezes both weights and native identity offsets. The refit whitens each block's projector span, subtracts the other ten blocks, diagonalizes the projected residual and keeps the largest 37 nonnegative eigenvalues. This is the exact conditional Frobenius minimizer for one PSD block. Each new copy basis is aligned to the original by orthogonal Procrustes. Three Gauss–Seidel sweeps are made, with native identity offsets fixed and H2_I re-encoded. The cumulative decrease is checked against the official squared errors. No global optimum or gap retraction is assumed. The receipt includes e1, e2, λ, gap and effective λ for both modes.

| Mask | Scope | Frozen e1 | Frozen e2 | Refit e1 | Refit e2 |
|---|---|---|---|---|---|
| 30 | B1 | 47.337–49.327 | 19.723–19.935 | 45.594–47.360 | 19.491–19.677 |
| 30 | B6 | 56.177–60.240 | 20.636–20.956 | 53.697–56.879 | 20.301–20.600 |
| 30 | B13 | 58.018–63.140 | 20.915–21.254 | 54.415–58.948 | 20.528–20.846 |
| 30 | B14 | 60.174–62.582 | 21.075–21.262 | 57.061–59.643 | 20.697–20.884 |
| 30 | All | 206.522–212.859 | 45.654–46.445 | 193.093–199.276 | 43.615–44.418 |
| 45 | B1 | 134.195–139.853 | 33.161–33.671 | 123.250–129.522 | 31.627–32.048 |
| 45 | B6 | 149.773–161.632 | 35.026–36.234 | 138.475–148.951 | 33.470–34.434 |
| 45 | B13 | 152.286–157.726 | 35.363–36.459 | 139.382–145.664 | 33.496–34.645 |
| 45 | B14 | 147.423–154.944 | 34.847–35.596 | 136.589–145.067 | 33.294–33.912 |
| 45 | All | 577.932–627.111 | 115.640–117.220 | 522.161–547.028 | 107.049–109.243 |
| 54 | B1 | 236.802–248.065 | 51.463–52.797 | 212.829–226.569 | 47.962–49.288 |
| 54 | B6 | 248.915–258.345 | 52.729–55.134 | 226.321–237.338 | 49.395–51.676 |
| 54 | B13 | 248.236–263.062 | 54.001–55.701 | 221.632–236.054 | 50.111–51.902 |
| 54 | B14 | 247.549–267.323 | 53.341–55.734 | 229.699–245.052 | 49.957–52.281 |
| 54 | All | 1009.272–1147.586 | 192.940–196.538 | 894.160–962.010 | 176.130–179.202 |

### Five-draw e2 boundary by scope

For each scope, rank only that scope's entries and use common random numbers across trial percentages. A packed Frobenius scan brackets the boundary. All five draws at the chosen point and a failing witness one point higher are checked using unmodified dfthc_math in each mode. These 72 additional calls are in exact_boundary. Maximum here means the largest observed all-five pass in the bracketed search. The joint frozen column includes e1 ≤20 and e2 ≤19.5 using the same seeds and the exact packed metric. The bracket is empirical and can move under a different mask, seed, refit or grid. All ten full-table frozen records at the joint 8% and 9% cutoffs were also rechecked directly with unmodified dfthc_math.

| Scope | Frozen % (bits) | Worst e2 | Next fail | Refit % (bits) | Worst e2 | Next fail | Joint frozen |
|---|---|---|---|---|---|---|---|
| B1 | 15% (6,628) | 19.2467 | 19.7482 | 15% (6,628) | 19.0486 | 19.5074 | 8% |
| B6 | 36% (15,908) | 19.4406 | 19.6998 | 36% (15,908) | 19.2241 | 19.5131 | 20% |
| B11 | 32% (14,141) | 19.3296 | 19.6131 | 33% (14,583) | 19.3400 | 19.6430 | 17% |
| B13 | 35% (15,466) | 19.4735 | 19.7246 | 36% (15,908) | 19.4225 | 19.6622 | 18% |
| B14 | 37% (16,350) | 19.3260 | 19.5211 | 38% (16,792) | 19.3866 | 19.5563 | 21% |
| All | 14% (92,799) | 19.2040 | 19.8031 | 14% (92,799) | 19.0490 | 19.6100 | 8% |

## VERIFIED · What the three compilers achieved

One row per physical batch. Entries in the first three columns are the lowest measured costs among the selected chemistry-passing witnesses in those families. The extra M=8 run uses the #100 CPU scheduler with a separate weighted completion or re-encodes the same M=16 result. The gap must strictly exceed 3.914898 Ha and Λ must exceed 49 Ha. A frozen or refitted pass must satisfy both error limits in that same evaluation.

| Batch | M16 | M32 CP | Templates | Extra M8 | M8 frozen e1 / e2 | M8 refit e1 / e2 | M8 passes |
|---|---|---|---|---|---|---|---|
| B1 | 305 | 963 | 1026 | 278 | 19.715009 / 17.617056 | 19.933624 / 17.512239 | refit |
| B6 | 274 | 876 | 1026 | 261 | 19.955824 / 17.650014 | 19.990301 / 17.536759 | frozen + refit |
| B11 | 288 | 903 | 1026 | 268 | 19.557941 / 17.588131 | 19.477983 / 17.474306 | refit |
| B13 | 272 | 886 | 1026 | 260 | 19.672712 / 17.606855 | 19.802362 / 17.503497 | frozen + refit |
| B14 | 280 | 876 | 1026 | 267 | 19.729953 / 17.586226 | 19.628923 / 17.469720 | frozen + refit |

The best supplementary schedule was **B13 at 260 CCX**. For B1, M=8 re-encoded the M=16 candidate. For each of the other four batches, low truth functions in a 7 × 30 dictionary were paired before the high functions were streamed. The read-only native library comes from #98. Its C++ source has the same digest as the #100 solver. Costs include all basis turnover, singleton completion and phase repair. These results refer to joint0_1. The #100 costs refer to a different table, tree and coded follower structure.

| Batch | Method | Mask | CCX | Edited bits | Frozen e1 / e2 | Refit e1 / e2 | Pass mode |
|---|---|---|---|---|---|---|---|
| B1 | M16 | weighted | 305 | 1026 | 19.715009 / 17.617056 | 19.933624 / 17.512239 | refit |
| B1 | M32 | safe130 | 963 | 1863 | 18.437444 / 17.547451 | 18.829531 / 17.451143 | frozen + refit |
| B1 | templates | safe130 | 1026 | 902 | 15.971992 / 17.424279 | 16.508771 / 17.331027 | frozen + refit |
| B6 | M16 | weighted | 274 | 3632 | 19.869021 / 17.643724 | 20.004803 / 17.535900 | frozen |
| B6 | M32 | safe130 | 876 | 3937 | 17.888345 / 17.521992 | 18.289331 / 17.426402 | frozen + refit |
| B6 | templates | safe130 | 1026 | 1258 | 16.029833 / 17.425073 | 16.577507 / 17.331852 | frozen + refit |
| B11 | M16 | weighted | 288 | 2495 | 19.848854 / 17.605796 | 19.805870 / 17.493847 | frozen + refit |
| B11 | M32 | safe130 | 903 | 3564 | 17.908097 / 17.528293 | 18.293289 / 17.431097 | frozen + refit |
| B11 | templates | safe130 | 1026 | 971 | 15.914038 / 17.421093 | 16.465204 / 17.327812 | frozen + refit |
| B13 | M16 | weighted | 272 | 3851 | 19.565011 / 17.615692 | 19.837331 / 17.512377 | frozen + refit |
| B13 | M32 | safe130 | 886 | 3764 | 17.772346 / 17.521660 | 18.187631 / 17.424677 | frozen + refit |
| B13 | templates | safe130 | 1026 | 854 | 15.956059 / 17.423296 | 16.507173 / 17.329951 | refit |
| B14 | M16 | weighted | 280 | 3198 | 19.832062 / 17.603308 | 19.902258 / 17.488903 | refit |
| B14 | M32 | safe130 | 876 | 4088 | 17.859726 / 17.519101 | 18.292673 / 17.423042 | refit |
| B14 | templates | safe130 | 1026 | 1079 | 15.953713 / 17.423330 | 16.525824 / 17.330097 | frozen + refit |

### M=16 paired products

The observed system has 92 complete banks and a singleton at 1472. A full high basis has 93 functions. The constant, seven high address bits and five independent exposed parity controls leave 80 ANDs. The favorable 79-gate count from #100 uses a special tail interpolation. This search explicitly pays for the 93rd function. At Q=128 the last two scratch wires generate the low basis in stages, including one recomputation, for 12 CCX.

A pair implements (p ⊕ G)(q ⊕ F) = pF ⊕ qG ⊕ pq ⊕ FG, with the two pure corrections applied by linear fanout when their bases are live. Each pair shares one output mask. The dictionary uses independent columns, including anchors from the stiffest banks. Elimination of observed constraints in increasing pivot order leaves a common low offset across all 92 banks. Descending residual elimination finds the shortest prefix of that fixed dictionary that works with one shared offset. Unused pairs are removed. A second search enforces constraints by decreasing local priority and solves several write budgets. This is a fixed-dictionary method. Its minima apply only to the searched space.

The priority adds 0.68 times the squared isolated change of h1_prime to the two-body charge. This extra ranking weight is a heuristic. The safe130 mask charges at most 130 mHa² in summed per-bit priorities. It is screened by full chemistry. Weighting handles the fact that editing any two-body vector changes the one-body target through the native offsets. The one-body mask also guards every word with a possible assignment change by its worst error over all 128 ticks. This affects 171 words. The corrected per-tick arrays and the conservative priorities are both preserved. A direct regression check confirmed identical calibrated masks and candidate tables after correcting an indexing bug in the one-body reassignment calculation.

| Batch | Mask | Free % | Inconsistent L6 / 8 / 12 / 15 | m bounds | Writes | CCX | Packed e1 / e2 |
|---|---|---|---|---|---|---|---|
| B1 | 30 | 16.06 | 2462 / 2366 / 1742 / 0 | 30–30 | 222 | 314 | 49.24 / 19.83 |
| B1 | 45 | 27.39 | 2144 / 2011 / 1377 / 0 | 30–30 | 199 | 291 | 133.93 / 32.92 |
| B1 | 54 | 35.49 | 1890 / 1755 / 1142 / 0 | 30–30 | 224 | 316 | 248.76 / 53.42 |
| B6 | 30 | 40.57 | 1735 / 1589 / 978 / 0 | 25–30 | 195 | 287 | 59.05 / 21.02 |
| B6 | 45 | 57.17 | 1190 / 1054 / 564 / 0 | 2–30 | 151 | 243 | 154.90 / 35.04 |
| B6 | 54 | 66.06 | 902 / 785 / 405 / 0 | 0–30 | 134 | 226 | 253.79 / 52.51 |
| B11 | 30 | 36.97 | 1875 / 1740 / 1019 / 0 | 29–30 | 202 | 294 | 59.99 / 21.05 |
| B11 | 45 | 53.47 | 1351 / 1195 / 571 / 0 | 14–30 | 159 | 251 | 151.13 / 35.12 |
| B11 | 54 | 62.75 | 1029 / 894 / 397 / 0 | 6–30 | 131 | 223 | 267.66 / 54.59 |
| B13 | 30 | 40.40 | 1752 / 1632 / 944 / 0 | 20–30 | 172 | 264 | 60.55 / 20.95 |
| B13 | 45 | 57.81 | 1176 / 1039 / 511 / 0 | 9–30 | 115 | 207 | 152.83 / 35.24 |
| B13 | 54 | 67.35 | 854 / 715 / 311 / 0 | 4–30 | 95 | 187 | 259.12 / 54.74 |
| B14 | 30 | 42.89 | 1668 / 1534 / 897 / 0 | 24–30 | 191 | 283 | 61.80 / 21.22 |
| B14 | 45 | 59.81 | 1134 / 975 / 491 / 0 | 8–30 | 170 | 262 | 145.53 / 35.54 |
| B14 | 54 | 68.92 | 797 / 684 / 314 / 0 | 1–30 | 142 | 234 | 255.93 / 54.53 |

The obstruction count is out of 2,760 bank/output columns, in the nested low ANF chart shown in logical.py. Each obstruction is a failed GF(2) consistency test on observed entries. The L12 chart omits 9, 11 and 13. Testing L15 also tests the full monomial union of the 5+5+5 construction. The width-constrained emitter stages pairs across six groups. It does not claim the specialized 5+5+5 scheduling bound. The m lower bound uses fully observed 2 × 2 XOR differences. The upper endpoint is the mixed output dimension of the completion. A zero lower bound is uninformative. Tables in this section labeled packed are search screens. Only the stored gate traces carry replay status.

### M=32 dual-unary CP and compatible templates

At A=1,473 there are 47 high values. The #87 count of 53 assumes A=1,219 and five high-only signs. At this address count 61 would require five independent high-only signs on the M32 chart. The actual bank-16 signs vary across the two halves of a 32-row block. This emitter uses 40 high and 26 low ANDs. It pays 66 + R, with **R ≤104** required to reach 170.

Each CP candidate alternates exact conditional Hamming-gain updates on high, low and output vectors. Unspecified entries carry zero weight. After 0, 16, 64, 104 or 117 peeled terms, per-output masked row-span factorization completes the residual. The curve at 109 terms is also recorded. A plateau for this heuristic cannot establish a CP-rank lower bound.

For templates, vertices are incompatible if they disagree on a jointly specified bit. Every listed clique has been checked pairwise. Greedy compatible merging supplies the upper bound. A clique larger than 256 rules out 128 and 256 exact classes even when coloring is not solved to optimality. Independent checks use both y and the actual transition Δ. For capped codebooks, the circuit synthesizes the class map via binary factorizations of its indicators or their fused output slices and adds a separate rank-one residual repair. The address register never arrives as a free class label.

| Batch | Mask | CP terms | CP CCX | Wrong care bits at 104 | y classes | Δ classes | 128 / 256 CCX |
|---|---|---|---|---|---|---|---|
| B1 | 30 | 834 | 900 | 12767 | 1375–1376 | 1381–1381 | 1985 / 1977 |
| B1 | 45 | 737 | 803 | 10788 | 1320–1320 | 1337–1337 | 1967 / 1936 |
| B1 | 54 | 678 | 744 | 9363 | 1228–1228 | 1223–1226 | 1935 / 1912 |
| B6 | 30 | 624 | 690 | 8268 | 1041–1071 | 1071–1082 | 1924 / 1895 |
| B6 | 45 | 489 | 555 | 5317 | 555–644 | 614–663 | 1775 / 1666 |
| B6 | 54 | 418 | 484 | 3746 | 381–485 | 406–496 | 1617 / 1423 |
| B11 | 30 | 672 | 738 | 8931 | 1162–1162 | 1160–1160 | 1951 / 1944 |
| B11 | 45 | 531 | 597 | 5948 | 806–812 | 792–800 | 1849 / 1783 |
| B11 | 54 | 456 | 522 | 4260 | 630–636 | 627–631 | 1745 / 1628 |
| B13 | 30 | 619 | 685 | 8298 | 1121–1136 | 1137–1143 | 1908 / 1883 |
| B13 | 45 | 472 | 538 | 5367 | 631–660 | 657–673 | 1721 / 1612 |
| B13 | 54 | 398 | 464 | 3638 | 402–426 | 411–434 | 1560 / 1333 |
| B14 | 30 | 608 | 674 | 7693 | 1015–1015 | 1040–1040 | 1919 / 1881 |
| B14 | 45 | 475 | 541 | 4848 | 671–676 | 687–691 | 1771 / 1701 |
| B14 | 54 | 397 | 463 | 3289 | 509–514 | 496–505 | 1585 / 1445 |

### Explicit chemical failures

| Batch | Mask | CCX | Q | Frozen e1 / e2 | Refit e1 / e2 | Pass mode |
|---|---|---|---|---|---|---|
| B1 | weighted | 170 | 128 | 1286.535544 / 233.756391 | 931.206112 / 194.318369 | fail |
| B6 | weighted | 170 | 128 | 512.250955 / 89.638367 | 240.403347 / 57.213887 | fail |
| B11 | weighted | 170 | 128 | 363.666374 / 79.977864 | 304.610749 / 67.162973 | fail |
| B13 | weighted | 170 | 128 | 174.826923 / 43.031822 | 158.563020 / 40.007714 | fail |
| B13 | 45 | 207 | 128 | 152.825597 / 35.243795 | 139.359962 / 33.490919 | fail |
| B13 | 54 | 187 | 128 | 259.121577 / 54.743030 | 234.193954 / 51.328361 | fail |
| B14 | weighted | 170 | 128 | 257.028531 / 58.386424 | 207.471327 / 48.956914 | fail |

Weighted probes force the write budget, so they can sacrifice high-priority bits outside the three calibrated masks. They show what this particular 170-CCX circuit costs chemically. The 45 and 54 controls are genuine fixed-mask completions. No search acceptance uses a linearized error.

## VERIFIED · Transition coupling and complete passes

| M16 leader | CCX | Next before | Next fixed y | Next completed | Next words edited | Packed pair e1 / e2 |
|---|---|---|---|---|---|---|
| B1 | 305 | 317 | 317 | 315 | 821 | 21.8570 / 17.7466 |
| B6 | 274 | 317 | 317 | 309 | 1880 | 21.5205 / 17.7472 |
| B11 | 288 | 317 | 317 | 296 | 2430 | 21.5138 / 17.7086 |
| B13 | 272 | 317 | 317 | 308 | 2466 | 21.1959 / 17.7147 |

Both neighboring deltas are recomputed. The first two successor columns use the same fixed M16 dictionary without any freedom in the next physical word. The third may change that word using its own safe130 mask. The pair screens keep all weights frozen. Any such edit before B14 also changes the following delta. The terminal batch has no outgoing transition. The full passes below price every transition directly.

| Run | Released bits | Changed bits | Active CCX | CCX/pass | Frozen e1 / e2 | Refit e1 / e2 | Pass mode |
|---|---|---|---|---|---|---|---|
| three | 18066 | 8957 | 948 | 4721 | 17.516942 / 17.502057 | 17.961755 / 17.406453 | refit |
| full | 54710 | 27376 | 4720 | 4720 | 17.704258 / 17.512326 | 18.037661 / 17.416897 | frozen + refit |

**three** B0 through B14 costs were 286, 317, 317, 317, 317, 317, 317, 317, 317, 317, 317, 317, 317, 316, 315.

**full** B0 through B14 costs were 285, 317, 317, 317, 317, 317, 317, 317, 317, 317, 317, 316, 317, 316, 316.

The ≤200 trigger was not met. Both scaling tests were nevertheless run as controls. The first permits changes in B12–B14 only. The second permits changes throughout. The shared priority budget is 105 mHa². B0 uses the M8 scheduler on the starting table or a CP-completed payload. B1–B14 use the paired dictionary with the actual previous endpoint. Adjacent endpoint hashes agree, including the zero-to-B0 boundary. The 15 measured costs include unchanged transitions and the reverse walk uses the same involutions in opposite batch order. No claim is made that the dense control schedule is the best full-pass compiler.

**Supplementary full-pass compilation · 4,186 CCX/pass.** Recompiling the same 15 completed physical batches using M8 where cheaper gave costs 285, 279, 279, 279, 278, 278, 279, 279, 278, 277, 279, 279, 279, 279, 279. Each input and output digest was checked against the first full sequence. The chemistry is unchanged. This costs +583 CCX relative to #100 on its different numerical table. Neither chain undercuts #100.

**PROJECTED ·** The lower-cost full sequence would score 281.641M frozen and 288.618M refitted under the supplied Q and non-loader count. Refitting decreases e2 but can raise the effective λ.

## VERIFIED · Replay, scope and artifacts

The archive contains **90 logical circuits**, 265,140 directed address checks and 540 rejected injected faults. Maximum loader width was 128. There were zero word, address, scratch or phase failures and zero Z_POW operations. Each fresh HMR outcome has an independent phase coefficient. Its CZ_IF repairs must cancel pointwise on every address and both endpoints. No public wire is measured. The predicate is a reachable-pair involution, including the word controls provided by the sign parities. It does not establish a full-XOR contract for arbitrary incoming words.

Each gzip JSONL line stores an id, batch index, both uint8 endpoint matrices in C-order hex and the complete ordered operations. Wires 0–10 are selection, 11–45 hold five little-endian seven-bit words and 46–127 are scratch. X, CX and CCX put the target last. HMR carries scratch wire and outcome index. CZ_IF carries two wires and an outcome index. The negative tests append an address, word or scratch X and separately remove one effective CX, CCX or CZ_IF. The final archive is read back in a second simulator with separate forward and reverse runs. Seven initial smoke tests are archived as logical controls only. Additional emitter controls may duplicate a measured endpoint under a different schedule.

Peak Python working set was **620,007,424 bytes**. The private guard was adjusted to allow check.py in its own root and to set a hard working-set bound below 650 MB. It binds a single logical CPU with a serialized mutex. The first stages used CPU 0 and later runs used CPU 24 to avoid contention. Every heavy invocation used isolated Python with bytecode disabled. No WSL, GPU, packet build or upload occurred. The workspace includes the Apache-2.0 code, LICENSE and NOTICE. Third-party dependencies and official inputs remain at their original read-only locations.

Archive SHA-256 is `f8a03c4ed41abf6302a5a6d15744ca60e7019366c126408d0ec8dbd1feac280c`. The schema check for D-CHEM-0040 passed using Draft 2020-12. receipt.json binds the inputs, raw errors, seeds, fitted-weight digests, graph witnesses, traces and pass costs. Rebuild under Windows PowerShell from this directory using the pinned Python installation and the #98 numerical environment already present on the host.

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
python -I -B guard.py check.py
```

To rerun only the stored circuit proofs and all fault checks, keep the same environment variables and run `python -I -B guard.py check.py replay`.
