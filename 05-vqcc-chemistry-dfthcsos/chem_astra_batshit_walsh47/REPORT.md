# FeMoCo76o113e Walsh full-XOR result

**3,483 CCX per pass and 254,092,850.6787965 on the unmodified local Google verifier.** The requested score and gate targets were missed. The five 3+8 loaders use 1,217 CCX and the ten 4+7 loaders use 2,266. The latter are 98 above the supplied exp-f229 subtotal of 2,168 and 166 above 2,100. No competitor was replayed. A previously reported score is not a measurement of this package.

The only synthesis data is the guarded Apache-2.0 numerical factorization with SHA-256 aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8. Its quantized angle words and Givens tree have the prior numerical provenance documented in NOTICE. The compiler creates all 15 loaders. No external circuit, external plan, reconstructed netlist subspace, trained plan weights or precomputed loader controls enter the build. The prior 3+8 solver was adapted from local Apache-2.0 source. The raw numerical factorization was not retrained. Local verification does not decide competition eligibility. No upload was made.

## Measured gates

| k | Split | Cache CCX | Output CCX | Total | Q | Modified cells |
|---:|:---:|---:|---:|---:|---:|---:|
| 0 | 3+8 | 147 | 98 | 245 | 128 | 0 |
| 1 | 3+8 | 147 | 96 | 243 | 128 | 0 |
| 2 | 4+7 | 79 | 148 | 227 | 126 | 184 |
| 3 | 4+7 | 79 | 146 | 225 | 126 | 199 |
| 4 | 4+7 | 79 | 149 | 228 | 126 | 92 |
| 5 | 3+8 | 147 | 96 | 243 | 128 | 0 |
| 6 | 4+7 | 79 | 149 | 228 | 126 | 91 |
| 7 | 3+8 | 147 | 96 | 243 | 128 | 0 |
| 8 | 4+7 | 79 | 148 | 227 | 126 | 303 |
| 9 | 4+7 | 79 | 147 | 226 | 126 | 173 |
| 10 | 4+7 | 79 | 148 | 227 | 126 | 94 |
| 11 | 3+8 | 147 | 96 | 243 | 128 | 0 |
| 12 | 4+7 | 79 | 148 | 227 | 126 | 210 |
| 13 | 4+7 | 79 | 146 | 225 | 126 | 189 |
| 14 | 4+7 | 79 | 147 | 226 | 126 | 210 |
| **All** | | **1,525** | **1,958** | **3,483** | **128 max** | **1,745** |

The effective lambda is 46.862097009445804. At 405 total qubits and 6,422 fixed Toffolis the score is 405 × 46.862097009445804 × (6,422 + 2C). Each CCX/pass is worth 37,958.29858 points. C = 3,310 gives 247,526,065.02. The strict cutoff below 247M is **3,296**, requiring another **187 CCX/pass**. Holding the five generic loaders fixed would leave 2,079 CCX for the other ten.

## Why the direct generalization stalls

Write a = 16h + l. Banks 0 through 75 are complete. Bank 76 has only l = 0, 1, 2. On the 75 non-reference complete banks, remove the pure row and column of every output. The ten coded loaders have 23 or 24 independent mixed outputs. Their row space S has dimension 75 inside a space of dimension 15r. The five remaining loaders have r = 30 at this split.

For a nonzero output fan c and a low plane spanned by y,z, both c tensor y and c tensor z must survive. The whole-loader diagnostic enumerates compatible fans per nonzero low direction, joins on the fan and counts only canonical pairs. A new equation has two syndrome bits a,b. The survival indicator is

    (1 + (-1)^a + (-1)^b + (-1)^(a xor b)) / 4.

A Walsh transform over each panel of 19 candidate directions picks the nonzero combination retaining the most planes. The result in global47.json is a rank screen. Full feature rank alone does not certify a disjoint paired basis, a schedule, the last bank or an admitted circuit.

On the raw table, a single deterministic search per loader reached full feature rank through 22 equations on eight coded loaders, 21 on loaders 10 and 14, and 25 on each of the five generic loaders. For example, loader 2 retained 275 planes with rank 338 at 22 equations. The next step left 103 planes of rank 206, short of the required 337. At the last full-rank step, spanning those 338 features would need at least 169 products. Loader 2 took 148 output products after grouping and completion. This experiment measures the selected path. Other relation spaces can give different results.

There is an exact check on why sampling many random relations is ineffective. The code tests all 32,767 nonzero low vectors per loader for a nonzero fan with c tensor y in S. None exists. Thus the two linear forms for each plane are independent on the full annihilator of dimension D = 15r − 75. If d independent equations are selected uniformly, the expected surviving plane count is

    (2^r − 1) × 178,940,587 × (2^(D−d) − 1)(2^(D−d) − 2) / ((2^D − 1)(2^D − 2)).

This counts planes over GF(2), each having six ordered bases. With 79 cache products and a representative allowance of 131 output products, d would have to reach at least 15r − 262. The expectation is 1.60 × 10^-35 for r = 23 and 2.99 × 10^-44 for r = 24. This is a statement about a uniformly random subspace of the raw tensor. It gives no impossibility bound for a structured search, edited table, joint address function, or a different decomposition.

## What the grouped compiler achieves

The compiler uses five or six output coordinates at a time. It constructs the 11 nonlinear low monomials and 68 high products. The high space has one missing parity, fixed jointly against the two known partial-bank columns, high-only responses and address bits. For each fan the first transform ranks changes of the low kernel by how many disjoint pairs they admit. It agrees with direct elimination on 2,004 nonzero syndromes across 28 test cases. The native paired-basis search checks linear independence. A second transform ranks all low projections by availability of earlier product contributions and zero-amplitude cells. Exact GF(2) solves impose the low and high contractions. On selected blocks the last output pays for a further high relation.

The low product yz belongs to the four-bit function algebra. The high product gh must be accounted for at the missing parity. Basis transvections repaired the initial discrepancy on 36 blocks. Two odd-dimensional blocks used a free dependent feature and the identity x squared equals x. The final linear solve accounts for both self terms on every actual word bit. A triangular basis of surviving quadratic signs erases all scratch by HMR with conditional corrections.

An independent check in rank_audit.py reconstructs mixed block residuals from the text of the deserialized KMBs. It checks that every control separates into a high and a low function. A product can then add at most two directions to the mixed row space. For fixed residual rows of rank R the number of products is at least ceil(R/2).

| Fixed residual rank | Blocks | Minimum per block | Actual per block |
|---:|---:|---:|---:|
| 75 | 20 | 38 | 38 |
| 74 | 5 | 37 | 37 |
| 72 | 10 | 36 | 36 |
| 70 | 3 | 35 | 35 |
| 65 | 2 | 33 | 33 |

All 40 chosen blocks attain the sum of those bounds, 1,476. Together with 790 cache products that is 2,266. This bound applies only to the same residuals and block allocation. To reach the requested score the compiler would need to change the residual spaces themselves, reuse products across block boundaries, or use a different cache. A stronger matching algorithm alone cannot close this gap.

## Split tests and completion

The independent raw-table sweep reconstructed the 35-bit table in 45 cases. Each run checked both pure self terms and every valid mixed cell. With all functions kept resident the 3+8 count was 3,617 CCX and 195 qubits, which exceeds the width limit. The 4+7 count was 3,674 CCX and 127 qubits. The tested 5+6 decomposition with pairs of output bits used 6,270 CCX and 105 qubits. These are counts for the tested stationary decompositions, not global minima or three additional verified packages. See counts.csv and splits.json.

The numerical seed contains 2,315 cells with zero incoming amplitude. An independent integer tree recursion found 1,745 changed words and zero live edits. All other numerical arrays were identical. The largest change in the decoded floating-point orbital amplitudes was 3.43 × 10^-16 or less. All neighboring XOR deltas were rebuilt after edits, including generic loaders 5, 7 and 11. The two measured errors are 19.99999998960034 and 19.999993924079126 mHa. The one-body margin is small, so an untested numerical stack may differ.

## Verification and reproduction

* The serializer proved every reloaded loader on all 1,219 addresses and 35 independent incoming input variables. There were zero word controls, zero target-to-target CX operations, zero Z_POW, 3,460 measurement bits per pass and zero residual phase coefficients. Scratch returned to zero and selection was restored. Invalid addresses 1219 through 2047 are outside the contract.
* A native Windows AVX-512 checker verified the decoded serialized circuits through all 15 forward and all 15 reverse stages. Forbidding word controls keeps the coefficient of every incoming variable invariant. All 240 in-memory negative controls were rejected, 16 per loader.
* The original dfthcsos verifier with SHA-256 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d passed the default salt, fe76-source-xor-a and fe76-source-xor-b. All gave the same digest and score. Each used 78,016 shots, for 234,048 total. The WSL runs were serial, with CPU affinity limited to two, one BLAS thread and a 3 GiB virtual address limit. This verifier has no threads argument. Peak RSS was 952,340 KiB. See verify.resources.
* The archive family.zip contains the 16 chemistry files under dfthcsos/. Its SHA-256 is 7dac7529782b466face50107a4a2945f1a319b8291c3b11c237501f22f332ae4. The source-only archive has SHA-256 772de38cfdc9b848629d77336cd69a38b931e0eb1bfebe90bb80313fc6ee29df. The reproduction instructions are in its README.md. Only the original family was submitted to the local three-salt check.
* The separate evidence bundle provides machine-readable receipts and the post-build diagnostics. With those diagnostic scripts beside an extracted and built compiler, run native.py global47, then global47.py, audit_run.py and rank_audit.py under native Windows. The whole-loader experiment is a diagnostic only and never feeds the compiler. See source_manifest.json for the exact build allowlist.

## Fresh build check

The stand-alone Windows rebuild started from a clean extraction of all 44 files in source.zip. All 15 generated plans matched, followed by identical hashes for the 15 serialized circuits and submission.npz. The complete compressed family.zip also matched byte for byte. Both native AVX-512 checks produced the same result. See replay/rebuild.json for all member hashes.
