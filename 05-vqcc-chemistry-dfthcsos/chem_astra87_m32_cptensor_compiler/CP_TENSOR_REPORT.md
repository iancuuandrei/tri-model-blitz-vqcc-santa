# FeMoCo CP tensor compiler · experiment 87

**NO-GO for production V8-OMEGA.** The dual basis fits and the five-sign saving is real on the constrained orbit. Chemistry passed in **0 of 280** frozen fits. The lowest observed maximum error was **150.6268 mHa** in 37_1_full30_183 against a 20 mHa limit. The bounded joint fits also missed. Keep the 3,996 CCX reference. Nothing here supersedes its certification.

[All 280 runs](equal_ccx_showdown.csv) · [Interactive comparison](showdown.html) · [Receipts and projections](RESULTS.json) · [Training contract](V8_CP_INTEGRATION_SPEC.md) · [Reproduction](REPLAY87.md)

## Compiler proof

For A addresses and M=32, h ranges over H=ceil(A/32) consecutive values below 48. High bits 4 and 5 cannot both be one. The constant and six bits have dimension seven. A proper subspace containing them cannot be closed under multiplication, since their Boolean algebra separates every row. Adjoining one independent product at each step therefore reaches dimension H in H−7 CCX. Each AND can introduce at most one independent function in a materialized linear basis, giving the matching bound for this construction. Five independent invariant signs reduce the bill by five. The low basis similarly needs 32−6 products. There are no evictions.

| A | H | High CCX full / signs | Full basis | With signs | Peak Q full / signs |
|---:|---:|---:|---:|---:|---:|
| 1473 | 47 | 40 / 35 | 66 | 61 | 115 / 110 |
| 1346 | 43 | 36 / 31 | 62 | 57 | 111 / 106 |
| 1219 | 39 | 32 / 27 | 58 | 53 | 107 / 102 |

Each high or low offset uses X and CX. A rectangle XORs high and low forms into two clean wires, ANDs into a third, fans out, measures that product and cancels its phase with a conditional CZ before reversing the parities. The cost is one CCX. The shear is an invertible CNOT network targeting low selection only, undone at exit. Full35 is an unrestricted XOR. Full30 exposes bit 6 XOR bit 5 in each lane. These five high-only checks must agree at both endpoints. All 35 physical wires can change but only 30 independent bits remain. An empty leader pays the full basis. L counts **nonconstant** low features. For L=6, 8, 10, 12, 16 the M32 low bill is 1, 3, 5, 7, 11 CCX.

**Two-product writes.** With a common output mask, (f XOR b)(g XOR a) gives fa XOR gb plus fg and ab. Correct those two axis terms by CX. The M16 groups are {1,2,3,7,11}, {4,8,12,13,14} and {5,6,9,10,15}, indexed by ANF mask. For the restricted L12 schedule the paired forms are (1,3), (2,7), (4,12), (8,13), (5,9), (6,10). Nine low products include the 14 correction. For L6 the pairs are (1,3), (4,12), (2,8) and the extra correction is 10. Two low scratch suffice. With r independent planted checks, the M16 basis bill is H16−8−5−r plus those low products. For A=1473 the full m=16,L12 planted schedule costs 66+9+96=171 and m=22,L6 costs 72+3+66=141. These are schedule counts under the stated constraints. They do not prove global minima.

**Depth two.** For independent h₀,h₁,h₂ and l₀,l₁, keep x=h₀l₀ and y=h₁l₁, then output x, y, (x XOR y)h₂ using three ANDs. In the mixed tensor the three output slices are independent. Every linear combination involving the last slice has matrix rank two, since h₀h₂ and h₁h₂ stay independent modulo h₀,h₁. Only the first two slices give rank-one directions. A three-atom decomposition would need three independent internal rank-one slices. Four suffice by expansion. The legal domain contains the required complete subcube at every A. This saves one CCX on the fixture. No corresponding saving is established on a real table.

All 42 dual, 12 hybrid and six depth-comparison traces passed. A further 24 connected synthetic passes each start at zero and span all 15 loaders. Every emitted text circuit was parsed and replayed over both directions, with a separate symbolic coefficient for every fresh HMR outcome. Measurement outcomes only control phase. Zero final coefficients prove cancellation on every branch. Mutation rejection was 120/120 per A, **360/360** total, including 105 tail-only gate faults and 135 missing phase repairs. See [fixtures](compiler_proofs.json), [connected chains](chain_proofs.json) and [example KMX](example_m32.kmx).

## Certified words kept exactly

| Release and transition | M32 CP terms | M32 CCX | Paired M32 | M16 5+5+5 | Prior target |
|---|---:|---:|---:|---:|---:|
| #77 B14 | 750 | 816 | 456 | 275 | 244 |
| #86 B4 | 750 | 816 | 456 | 293 | 262 |
| #86 B5–8, B10–14 | 780 | 846 | 471 | 293 | 262 |

Both releases were hash-checked and rescored. Unchanged angle words imply **0.000 mHa** change. Eight M32 shears including identity were searched with output-slice and low-slice matrix factorizations. A second pass pairs common masks. For M16 the 92 complete banks use 79 high products, with one final extension to fix the singleton tail. The eight-row sign chart on #86 needs ten extra conversions. The simple 5+5+5 construction missed the earlier optimized write counts. These are upper bounds. The measured high unfolding lower bound on #77 B14 is only 45 for the identity chart. The experiments do not establish CP rank above 200. [Per-loader proofs](lossless.json)

## Frozen chemistry

- The 11/127/42 base reproduced **16.5946 / 17.3044 mHa** with λ_eff 46.934764595.
- The 11/127/37 base reproduced **19.6466 / 18.9678 mHa** with λ_eff 46.934851107.

Every cell uses the unmodified official angle-word evaluator, checked raw FCIDUMP and fixed shifts. Both errors must be at most 20 mHa, Λ above 49 and 3.914898 < E_gap ≤ 2Λ. The CSV separates the optional λ_eff target of 46.94. Each base retains its own tree. The #79 comparison tree was pinned separately. Pairing disjoint terminal edges by small joint stiffness preserves the rooted topology. For each bank size and depth, five assignment evaluations include four within-rho Hungarian updates. All methods with the same M share that chart. Reordered controls reproduced base errors to 1e−10 Ha. The M16/M32 gauge-only audit preserved orbitals up to signs to within 1e−12.

H uses incoming parent amplitude squared times (π/64)², weighted by twice the matched eigenvalue squared for one-body rows. For two-body rows the weight is four times the squared frame sensitivity plus twice the squared offset contraction. The CP solver compares ten shear candidates per transition, fits free offsets, seeds a rectangle at a costly residual and alternately minimizes low, high and lane masks. A Walsh transform solves the restricted low update. The primary sweep prices adjacent endpoints and finishes with an exact common-anchor solve across the chain. It freezes W and offsets except for carrying the row permutation. This simplification is especially poor on long chains.

The fresh M16 comparison uses the #85 dimensions and cost points, with coordinate output masks and a restricted L12 monomial code. Its 183-point schedule keeps 94 writes with two directions omitted in the last pair. The L6 schedule uses 17, 22 or 29 columns. The planted variant forces low payload bits to a high-bank residue shared by all endpoints, with m of 11, 13, 16 or 18. These restrictions differ from the dense P search and extensive recovery of #85. No historical run is counted in the 280. Exact per-loader costs, including dropped zero terms, are in the CSV.

Across 40 matched budget cells, the smallest maximum error was obtained by L12 in 4, L8 in 2, M16 in 8, full30 in 19, full35 in 3, plant16 in 4. These are comparisons among misses.

**Larger of the two errors at the 183 CCX ceiling, mHa**

| Copies | Locks | Full35 | Full30 | L6 | L8 | L12 | M16 | Planted |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1 | 186.43 | 181.01 | 273.23 | 252.39 | 234.77 | 217.38 | 1,291.90 |
| 42 | 2 | 2,519.46 | 2,606.45 | 2,960.53 | 3,291.16 | 3,061.05 | 2,283.51 | 2,690.68 |
| 42 | 4 | 4,181.21 | 4,169.64 | 4,486.09 | 4,716.06 | 4,796.43 | 4,384.21 | 5,017.14 |
| 42 | 8 | 17,209.25 | 17,762.21 | 18,319.09 | 18,082.99 | 18,058.86 | 17,542.40 | 19,192.15 |
| 42 | 14 | 42,865.88 | 45,096.22 | 44,356.67 | 46,987.50 | 45,389.75 | 41,901.03 | 41,300.12 |
| 37 | 1 | 151.69 | 150.63 | 213.31 | 201.68 | 182.31 | 177.76 | 991.33 |
| 37 | 2 | 3,344.68 | 3,133.23 | 3,809.55 | 4,432.75 | 4,662.57 | 2,965.03 | 3,332.08 |
| 37 | 4 | 6,226.34 | 5,736.50 | 6,689.79 | 7,894.11 | 6,915.05 | 6,091.22 | 6,278.72 |
| 37 | 8 | 16,477.15 | 17,498.78 | 17,597.30 | 19,299.44 | 17,396.62 | 15,358.89 | 16,693.10 |
| 37 | 14 | 45,318.30 | 44,188.81 | 45,759.47 | 46,183.56 | 45,620.64 | 45,589.87 | 46,195.73 |

## Additional recovery and controls

Full30 was also refined by conditional whole-path XOR minimization, exact within-rho destination assignment for disjoint terminal edges and a coupled L-BFGS fit of W and offsets. The fit uses the packed shifted Gram and spectral one-body derivatives, with a soft gap term. All entries below are fresh official evaluations. T uses the pre-lock terminal order from #85. H is the weighted proxy in squared units.

| Case | H before → after | Before W fit, e₁ / e₂ | After W fit, e₁ / e₂ | Iterations |
|---|---:|---:|---:|---:|
| 37_1_149 | 0.029465 → 0.015759 | 125.5945 / 30.9634 | 121.2687 / 31.0063 | 18 |
| 37_1_183 | 0.022222 → 0.013177 | 113.2775 / 29.5111 | 103.5513 / 29.4220 | 64 |
| 37_1_183_T | 0.028986 → 0.013846 | 114.6003 / 29.1695 | 103.5892 / 29.0163 | 64 |
| 37_2_183 | 10.522 → 0.17066 | 433.4786 / 86.6126 | 389.1206 / 85.1391 | 26 |
| 37_4_183 | 18.958 → 1.6464 | 1488.8901 / 267.6890 | 1386.4017 / 267.3746 | 8 |
| 42_1_149 | 0.044318 → 0.024662 | 150.9709 / 34.6787 | 136.1509 / 34.5566 | 64 |
| 42_1_183 | 0.034442 → 0.02033 | 138.2026 / 31.8954 | 126.0063 / 31.6989 | 64 |
| 42_1_183_T | 0.043992 → 0.022454 | 151.5258 / 32.3588 | 135.4884 / 32.4765 | 64 |
| 42_2_183 | 5.0755 → 0.19882 | 463.0452 / 92.1545 | 408.8591 / 90.9142 | 35 |
| 42_4_183 | 10.82 → 1.8308 | 1616.7082 / 264.1416 | 1564.6767 / 269.3423 | 5 |

The first 42-copy fit checked W and offset directional derivatives by finite differences. Maximum absolute discrepancy was below 3.0e−10. The following fits hit an abnormal line-search stop and retain their last returned iterate — 37_1_149, 37_2_183, 37_4_183, 42_4_183. A discarded initial pilot had an unstable gap-normalization update. Its log is isolated under pilot and excluded from every comparison.

| Re-evaluated #85 table | CCX per lock | e₁ / e₂ in mHa | Gate |
|---|---:|---:|---|
| T_37_1_30_6 | 173 | 16.0320 / 19.7338 | Pass |
| T_37_2_30_6 | 173 | 67.8322 / 61.2094 | Miss |
| T_42_1_22_6 | 149 | 17.0125 / 19.6947 | Pass |
| T_42_4_30_6 | 173 | 241.1873 / 147.9711 | Miss |
| T_42_8_30_6 | 173 | 671.2995 / 289.4455 | Miss |
| V9_42_2_16_12 | 183 | 19.6570 / 19.9926 | Pass |

These previously trained controls were separately hash-matched, replayed and scored. Their different training history prevents attributing the difference to the compiler alone. No SHL320 training or GPU extrapolation from the frozen errors was performed.

## Full-pass score projections

The unmodified SpinFreeData_V1 reference gives Q=405, T_nl=6,439 and 274,279,553.92 at 3,996 CCX. For each hypothetical row below the multiplier is exactly Q × (T_nl + 2 × pass CCX). Multiply by the eventual λ_eff. We use the #86 value 46.929073970896 for 11/127/37 and an assumed 46.94 for the other shapes. The synthetic **gate counts** were replayed. The corresponding chemistry is unmeasured.

| Shape | Q | T_nl | CCX each | Pass CCX | Score multiplier | Conditional score |
|---|---:|---:|---:|---:|---:|---:|
| 11/127/37 | 405 | 6,439 | 135 | 2,025 | 4,248,045 | 199,356,818.04 |
| 11/127/37 | 405 | 6,439 | 149 | 2,235 | 4,418,145 | 207,339,453.52 |
| 11/127/37 | 405 | 6,439 | 170 | 2,550 | 4,673,295 | 219,313,406.74 |
| 11/127/37 | 405 | 6,439 | 183 | 2,745 | 4,831,245 | 226,725,853.98 |
| 10/127/43 | 405 | 6,641 | 135 | 2,025 | 4,329,855 | 203,243,393.70 |
| 10/127/43 | 405 | 6,641 | 149 | 2,235 | 4,499,955 | 211,227,887.70 |
| 10/127/43 | 405 | 6,641 | 170 | 2,550 | 4,755,105 | 223,204,628.70 |
| 10/127/43 | 405 | 6,641 | 183 | 2,745 | 4,913,055 | 230,618,801.70 |
| 9/127/45 | 405 | 6,422 | 135 | 2,025 | 4,241,160 | 199,080,050.40 |
| 9/127/45 | 405 | 6,422 | 149 | 2,235 | 4,411,260 | 207,064,544.40 |
| 9/127/45 | 405 | 6,422 | 170 | 2,550 | 4,666,410 | 219,041,285.40 |
| 9/127/45 | 405 | 6,422 | 183 | 2,745 | 4,824,360 | 226,455,458.40 |

At equal per-loader cost the controlled chain spends five fewer rank terms on the leader. At equal rank the leader costs five more CCX. RESULTS.json includes the uniform-rank 70, 90 and 110 calculations. Neither projection licenses replacing a loader in an existing trained chain without recompiling the changed endpoints.

## Training integration

The [trainer package](v8_cp_plugin.zip) exposes the full30 projection, which won 19 of 40 cost cells, and the unconstrained full35 operator. The hard suffix projection and serialization were exercised on all three address counts. Ten CPU PyTorch tests across two domains and five lock depths matched the analytic gradient exactly. The largest loss difference against NumPy was below 6e−11. This checks functional behavior only. GPU execution and SHL320 convergence are unmeasured.

## Audit

The 1,624 frozen suffix loaders passed 4,784,304 directional address checks. Largest width 128, largest wire or bit ID 182, 221,363 HMR outcomes. There were zero word, selector, scratch or phase failures and zero Z_POW. Of those loaders, 81 were below budget and 0 above. Maximum absolute discrepancy was 1 CCX.

Native Windows only, at most two single-thread CPU workers. Peak worker RSS was 306,024,448 bytes. The sum of the primary and secondary high-water limits observed was at most 338,034,688 bytes. No GPU execution, WSL, Kaggle upload, verifier changes, remaining worker or scratch KMB. This is branch-symbolic Kickmix text replay and official math evaluation. No native simulator run or new salted certification was performed.

New sources are Apache-2.0. All numerical inputs are the named cold releases or the official reference. The study does not retrain their initial factorizations. File hashes are in SHA256SUMS.txt.
