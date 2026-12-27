# FeMoCo76o113e full-XOR compiler

The admitted build uses **3,448 CCX per pass** and scores **252,764,310.22857869**. It saves six of the 56 gates between the supplied 3,454 and 3,398 references. It remains 50 above 3,398 and 198 above 3,250. No leaderboard submission was made. These are bounded searches and establish no global optimum.

For the measured 405 total qubits and effective lambda 46.862097009445804, the score for C gates per pass is 405 × 46.862097009445804 × (6,422 + 2C). At 3,250 this is 245,248,567.11. The largest integer count that meets 245 million is 3,243, scoring 244,982,859.02.

## What changed

The baseline was regenerated from the numerical control with the earlier self-contained compiler. The original address order was retained throughout. The 4+7 subtotal fell from 2,239 to 2,234 and the 3+8 subtotal from 1,215 to 1,214. A first complete pass at 3,449 also passed the three salts. A second search paired a new 3+8 construction with a fresh solution for its right neighbor.

| Loader | Split | Baseline | Selected | Saved | 5+6 test |
|---:|:---:|---:|---:|---:|---:|
| 0 | 3+8 | 243 | 243 | 0 | 538 |
| 1 | 3+8 | 243 | 243 | 0 | 538 |
| 2 | 4+7 | 227 | 226 | 1 | 461 |
| 3 | 4+7 | 221 | 220 | 1 | 463 |
| 4 | 4+7 | 227 | 227 | 0 | 463 |
| 5 | 3+8 | 243 | 243 | 0 | 534 |
| 6 | 4+7 | 227 | 227 | 0 | 463 |
| 7 | 3+8 | 243 | 243 | 0 | 538 |
| 8 | 4+7 | 226 | 224 | 2 | 462 |
| 9 | 4+7 | 221 | 221 | 0 | 463 |
| 10 | 4+7 | 222 | 222 | 0 | 462 |
| 11 | 3+8 | 243 | 242 | 1 | 538 |
| 12 | 4+7 | 226 | 225 | 1 | 463 |
| 13 | 4+7 | 221 | 221 | 0 | 462 |
| 14 | 4+7 | 221 | 221 | 0 | 463 |
| Total | | 3,454 | 3,448 | 6 | 7311 |

All 15 of the alternative 5+6 circuits were serialized and symbolically checked against the selected table. The construction uses a 32 by 39 rectangle with a rank completion of the partial row. It builds 26 nonlinear low functions and 32 nonlinear high functions and pairs the remaining factors per independent output fan. It uses 105 qubits. No loader improved with that implementation.

## 4+7 search

For each loader, XOR the current five words with their predecessors, taking a zero predecessor in the first batch. Regard the 35 result bits as functions of the high bank h and the low index l. Subtract the row and column through zero. This removes every pure high or pure low function and gives a 15 by 75 mixed matrix per output on the complete banks.

Over GF(2), (y(l) + g(h))(z(l) + f(h)) contributes yf + zg to the mixed matrix. The pure terms yz and gf are accounted for separately. A multi-output fan uses one clean product wire, CNOTs to the targets and an HMR whose sign is repaired before the controls are restored. No incoming word serves as a control.

The compiler determines the mixed output quotient and partial-bank parity from the table. The seven high address bits and the observed coordinates at low values 0, 1 and 2 constrain an annihilator. A sampled annihilator with the final bit set fixes the high extension. Including the reference bank corresponds to a 77-bit even parity vector. The cache and all product operands are regenerated for this parity. No precomputed subspace or high vector is included in the source.

In sieve.cc and sieve.py, a common low contraction is imposed on all or a subset of the output columns. The variables are the fan coefficients of earlier products and admissible dead-cell changes. For a partially completed block, the solver reduces a further contraction modulo the already spanned high rows. It solves the resulting small binary system, finds a low-plane cover with the native Walsh search, lifts it and rechecks the full equations and high parity. The compiler also tests the earlier quotient ladder and retains a cheaper solution when available. It still constructs the 4+7 blocks in stages. A global optimizer for arbitrary simultaneous changes to both row spaces remains open.

The largest 4+7 saving is on loader 8. Its four groups use 38, 37, 36 and 34 products. Loader 3 uses 38, 38, 36 and 29. All selected 4+7 circuits pay 79 cache products.

## Two useful restrictions on further savings

For each of the ten selected tables, the concatenation of the mixed matrices spans all 75 high coordinates and all 15 low coordinates on the complete banks. Any construction in which each mixed factor comes from separate low and high linear caches must supply at least 75 − 7 = 68 nonlinear high and 15 − 4 = 11 nonlinear low directions over its lifetime. Each independent new product can add at most one dimension. This bounds the selected tables in that model. A different completion, mixed cache or address factorization can change the premise.

A second check tests the whole set of selected low factors and output fanouts together. Write D for the matrix whose two columns per product are its low vectors tensored with its output fan. For complete banks h and g, the low difference of their XOR cancels every pure contribution. It must equal D times a vector of high coefficient differences, plus any permissible dead-cell corrections. The test allows arbitrary edits on all seven bits of each affected word if either adjacent angle is dead, even when those edits would violate a neighboring loader. This relaxes the synthesis constraints.

The checker computes a particular solution and the kernel projected onto the coordinates of D. If one of a product's two coordinates is one in the solution and zero in every projected kernel vector, that product cannot be deleted while the other low factors and fans stay fixed. All **1,444 of 1,444** products have such witnesses. Only 3 to 6 bank pairs per loader were needed. The witness records and checker are in evidence.zip. The check consumes only the compiler's freshly generated internal plans after synthesis. It never feeds data back to the search. It does not exclude exchanging products or changing the dictionary.

## 3+8 improvement on loader 11

This branch holds the first 11 deltas fixed. Four other 3+8 loaders still use 143 high products, four nonlinear low functions and 96 pairs each. In a separate screen, three Walsh searches per loader at 20 dual checks retained at most 32, 28, 28, 28, 31 candidate planes for loaders 0, 1, 5, 7 and 11 respectively. Each count was below the 95 independent pairs a 190-feature cover would need. That limited screen does not prove a lower bound.

1. The input to the improved branch is a fresh preliminary synthesis. Freeze the sparsest word in loader 11, both low bits in every word and the entire five-bit bank algebra. This leaves 19 independent checks from which to draw three. For every other word, require its available cell edits to span all 21 constraints, seven low differences for each check. Solve bits 2 through 5 linearly and couple the sign bit to bit 5. The accepted trial changes 81 dead cells at this stage. Mixed high rank falls from 151 to 148.
2. Select 97 pairs with 194 feature columns of rank 193. Let d be their single binary dependency. Once the mixed rows have a particular high-coefficient solution, adding d times an arbitrary bit q(h) for each bank leaves them unchanged. For the two factors a and b of a product, their pure high term changes by q times (d₁b + d₂a + d₁d₂), since q² = q. Hence the pure-output corrections are linear in q. Three new checks plus the partial-bank check give 4 × (30 + 1) = 124 equations, including preservation of each high check. The accepted system has rank 124.
3. The prefix uses 28 pairs. The five-bit bank algebra is narrowed by five directions, retaining seven initial products. The scheduling code carries four nonlinear low components alongside the high rows. It drops a pure high pivot when the register is full and tracks the high offsets XORed into low wires. A protected low quadratic permits the cubic wire to be erased exactly. The final high subspace is checked for a valid sequence of measurement repairs. The unrestricted high rank of 140 after the eight address bits becomes **141 actual high products**. With 97 pairs and four low products the result is **242 CCX** at 128 qubits. The reduced rank alone would have overstated the gain.
4. An initial right-hand fit cost 226 on loader 12 and absorbed the saving. A second low-contraction search restored 225, with both later loaders at 221. The full-pass reduction from the preliminary result is one. The final table has 1,982 changes after the sign gauge and all of them are on the 2,315 dead cells. No other numerical array changed. The maximum change in a decoded row up to global sign is 5.83 × 10⁻¹⁶.

## Verification and reproducibility

The serialized circuits are checked on all 1,219 contractual addresses with 35 independent incoming Boolean symbols. Every selection bit returns, every scratch bit is zero, every output is the incoming symbol XOR the requested delta, and the sign coefficient of each of the 3,397 independent HMR outcomes vanishes identically. There are zero word controls and zero Z_POW operations. No phase statement is made on the unspecified addresses. The maximum width is 128, including 82 scratch qubits. The full scored width is 405 and the total Toffoli count is 13,318.

The second interpreter rejected 16 mutations per loader, including a cancelling word-control pair and deletion of a consequential phase correction. The cached-prefix version and a separate replay from instruction zero agreed on all 240 rejections.

The unmodified Google CLI used a hash-checked copy of its official files, serial runs restricted to CPUs 0 and 1 and one OpenMP and BLAS thread. The three receipts have the same submission digest. The before and after file manifests match. Error 1 is 0.019999999989600694 Ha and error 2 is 0.019999993924079123 Ha. The first margin is very small, so numerical portability outside the tested stack is unverified.

| Salt | Shots | Peak RSS in KiB | Score |
|---|---:|---:|---:|
| ds47-a-a33f7692 | 78,016 | 959,884 | 252,764,310.22857869 |
| ds47-b-10c57c45 | 78,016 | 959,300 | 252,764,310.22857869 |
| ds47-c-e702483b | 78,016 | 959,800 | 252,764,310.22857869 |

A fresh extraction of source.zip reproduced all 16 members and the entire best.zip archive byte for byte. The compiler process tree ran in a Windows job with a 2 GiB limit for each process. Its recorded maximum per-process commit was 224,522,240 bytes. The separate Linux RSS receipts use GNU time. The Windows build uses the native x64 Python/NumPy and AVX-512 MinGW toolchain described in README.md.

The general branch independently compiled the inherited quantized test fixture at 4,080 CCX. It also compiled a synthetic full-entropy angle table with the exact 9 by 127 by 45 weight shape at 4681 CCX and 127 qubits, preserving all input arrays. Both passed all 15 symbolic checks. These are compiler tests with no chemistry score. For an independent raw-FCIDUMP workflow, supply its numerical NPZ after fitting and quantization, including integer angle_words of shape (1219,75) and tree_edges of shape (75,2). The compiler does not fit molecular integrals.

## Provenance and files

The inherited guarded.npz control has SHA-256 aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8. Upstream notes attribute the seed to Ertuğrul Özer v15 via James Barlow's dataset, with local weight and offset adjustments. There is no independent FCIDUMP-only reconstruction of that numerical control here. Synthesis is CPU-only and self-contained. Only the mathematical description of the donor's cache parameterization was inspected. No donor plan, netlist, exported subspace file or private calibration was consumed. The supplied 3,398 value is a comparison reference. Its exact internal cost allocation was not independently recovered.

The Apache-2.0 source and attribution files are in source.zip. See README.md for the clean build and comparison commands. The submission archive is best.zip. The internal build name in the receipts is hybrid. The source and submission SHA-256 values follow.

- Source c8b13e257d5f133aaf7480e50f85b08995649c389449142e5c3b33fa2f2a1ab3
- Submission 239413e6154062644b2bf675bcb746316b5e8034bd2baf50413d8bfa8ceabd15

The independent evidence bundle contains the proof records, hash manifests, mutation results, solver diagnostics and all three verifier logs. To replay the fixed-dictionary diagnostic, copy jointcheck.py from evidence.zip into the compiler extraction after the build and run python jointcheck.py hybrid/submission.npz work_hybrid/joined diagnostic.json. No artifact was uploaded.
