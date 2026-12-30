<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo76o113e · V10 #169

**GO for the Windows-verified release.** The unmodified dfthcsos verifier returned **255,031,532.0422488** for [best.zip](best.zip), down **190,109.23** from #167. The 15 loaders use **3,585 CCX/pass**. Four m20 loaders saved one each and B14 saved one. All dense loaders retained their original costs. The requested 255/205/166 thresholds for B1, m20 and m16 remain open.

| Receipt | Value |
|---|---|
| Input #167 SHA-256 | 40b3185bba9fa406604bd2e413740b66f0e360d35f870de9843de81e210c40e3 |
| Release ZIP SHA-256 | aff922213b53d11914fd8e12baf98420b6d0ce60524bd0d33467708afe4c9ca5 |
| Official submission digest | 2af4f115a4f86d83bdfe9665111e8243669b338c71f7f8f4b2eaea7dfc61dc55 |
| Verification | Windows PASS, salt v169-extracted-certification, 64 shots/address, 94,272 shots |
| T, Q, effective lambda | 13,415 · 405 · 46.940550616777564 |
| Angle qubits | 11 selection + 35 persistent + 82 temporary = 128 |
| Cost by loader B0 through B14 | 278, 270, 270, 270, 224, 224, 270, 224, 224, 270, 174, 270, 174, 270, 173 |
| Chemistry errors | 19.992571450494 and 19.973208314255 mHa |
| Delta versus #167 salt0 | +2.290e-13 and −3.123e-14 mHa, both 0.000000 mHa at six decimals |
| Peak Windows working set | 220,004,352 bytes in the official verifier |

[Official receipt](official.json) · [Hashes](SHA256SUMS.txt) · [Results and bounds](results.json) · [CLI family receipt](cli_full/compile_manifest.json) · [Peak log](logs/peak.jsonl)

## What changed

**GO · joint odd-dimensional covers.** For B4/B5/B7/B8 we used the exact Givens liveness pass and #166's bank-local simultaneous lane edits. We edited the preceding word group for B4/B7 and the following group for B5/B8. This confines the secondary changes to dense B3/B6/B9. B14 also changes B13. The full table changes 589 of 6,658 dead cells. The mask and carrier parities are invariant, and the maximum normalized U change is 2.350511476078475e-16. Unrelated factor arrays compare equal.

The mixed tensor of each m20 loader has 15 low monomials. Each five-monomial block has 100 coordinates. After the edits, P/Q/R nullities are 17/15/16, 13/15/14, 18/18/17 and 17/16/15 respectively. In [joint.py](joint.py), 11 dual checks on P and Q leave an 89-dimensional space in each. We select 44 independent pairs and one single vector in each space. The single vectors have a common output fanout s and use only linear address bits. One shared gate writes both terms. Specifically (F XOR b)(G XOR a) contributes Fa XOR Gb, with FG and ab absorbed by the pure high and low tables. The R block uses 45 pairs. The count is 79 high + 11 low + 44 + 44 + 1 + 45 = 224. No refill or conditional CCZ was needed. [ordering169.py](ordering169.py) orders dense writes using the kernel of the high controls to preserve enough independent directions for eviction. It kept the revised B6 and B9 at 270.

**GO · exact P66/Q66 refit for B14.** [match169.py](match169.py) varies a small bank, projects the remaining bank generators against the locked P and Q row spaces, and jointly solves affine GF(2) constraints. A fit at the same mixed rank changed which paired bases were available. B14 now uses 79 high + 8 low + 43 + 43 = 173. [exact169.py](exact169.py) tested 512 choices at banks 4 and 58 with five other P rows free. Of those choices 97 admitted a paired P basis and 415 did not. This test is necessary for the complete two-block fit. It does not by itself guarantee simultaneous Q feasibility.

## Exact restricted floors

[The fixed-block proof](floor66.json) applies to the **final endpoints**, canonical P66/Q66 groups, separate complete decoders, and paired writes confined to one group. For P, rank 86 forces at least 43 writes. At exactly 43 every write must have rank two and its two vectors must lie in the prescribed row space. Enumerating all 651 low two-planes and their admissible nonzero fanouts gives B10 only 42 candidates spanning 79 dimensions. B12 has 45 spanning 86 dimensions, but none of the 990 ways to omit two pairs leaves a basis. For B14, 43 independent pairs exist.

For Q, rank 83 would require at least 41 rank-two writes if only 42 gates were available. The gate span must fit in an 84-dimensional extension of the 83-dimensional space in 96 coordinates. [floor169.py](floor169.py) exhausts all 8,191 possible extensions. For each low plane (a,b), the syndromes of a tensor s and b tensor s must lie in the same one-dimensional subspace. Thus one of a, b or a XOR b has zero syndrome. We enumerate these three kernels and count the resulting planes per extension. The largest counts were only 12, 11 and 12. Hence Q needs at least 43 writes. The verified [B10](bench/fixed_B10.json), [B12](bench/fixed_B12.json) and [B14](bench/matched_B14.json) constructions attain the resulting **174, 174, 173** floors. A similar enumeration for B5 P found at most 24 planes where 43 would be needed for 44 writes. See [floor5.json](floor5.json).

These proofs leave cross-block writes, new coordinates, other dead-cell assignments and arbitrary AND circuits open. We did not establish the unrestricted optima.

## Verified compiler benchmarks

All costs below come from emitted KMB files. Each saved benchmark has its own JSON receipt, input endpoints and circuit in [bench](bench). Each passed 64 shots per address per direction, at most 128 qubits, zero selection/word/phase/scratch errors, zero Z_POW and at least 11 rejected symbolic mutations. For trajectory loaders the standalone simulator starts at the actual two endpoints. The full release was additionally checked by official recovery from zero. The CLI reproduced the release byte for byte and independently recovered the entire table.

| A | B0 | Dense B1 | m18 fixture | m18 qubits | Input for B1 |
|---:|---:|---:|---:|---:|---|
| 1,219 | 251 | 241 | 185 | 125 | 9/127/48 |
| 1,297 | — | 250 | 198 | 125 | #167 prefix |
| 1,408 | 273 | 264 | 209 | 128 | 12/111/35 |
| 1,473 | 278 | 270 | 216 | 128 | #167 |
| 1,501 | 286 | 278 | 224 | 128 | 15/95/29 |

The three other passing bases were tested at B0/B1. The 1,297-row prefix is a loader fixture. Only #167 was fully rescored. The m18 column uses reproducible synthetic car5_quad pairs from make_pure_l15_pair with seed 1690+A. No live job result was used. The smaller cases benefited from [peel169.py](peel169.py) with two peeled rows at 1,219 and zero at 1,297. A [fresh uncached CLI fixture](fresh18/compile_manifest.json) at 1,219 with seed 172901 passed at 184 CCX and Q=124. The prices depend on the pair.

**KILL for these schedules.** [fold169.py](fold169.py) and [stream169.py](stream169.py) solve a global quotient-folded output cover and evict high directions as the low ANF tree grows. On B1 the four slices use 53+53+45+44 writes, but 40 refills bring the total to 325. At 1,219 the dense cover costs 268. Direct folded costs on B4/B5/B7/B8 are 248/248/248/249, and B10/B12/B14 cost 188/192/191. The unmodified peel path has insufficient scratch at 1,473 with only five high carriers. [Two-level in-place XOR factoring](xor169.py) reduced B1 instructions from 61,288 to 47,516 and B4 from 45,943 to 37,633 without changing CCX. Recanonicalizing to car5_quad and using 274 available B0 dead cells gave 284 CCX in the bounded B0 test. Recanonicalization alone raised every follower's mixed rank to 30. It was excluded from the release.

| Shared product cascade on B1 | Expected CCX | Observed mean | Q |
|---|---:|---:|---:|
| [2/2/7](bench/tri227_B1.json) | 627 | 627 | 126 |
| [3/2/6](bench/tri3_B1.json) | 615.5 | 615.499401 | 118 |
| [2/3/6](bench/tri2_B1.json) | 507.5 | 507.500992 | 122 |

[tri227.py](tri227.py) tiles the high ANF basis in two blocks. [tri169.py](tri169.py) reuses the inner product pool across output bits. The two 6-high variants evict a quadratic before cleaning a dependent cubic. HMR then requires one conditional CCZ with probability one half. Ordinary quadratic HMR uses only conditional Clifford corrections. All release loaders have deterministic costs. The shared cascades work, but the cost of constructing their inner products rules them out here.

## Counting and live space

[The audit](audit169.py) restricts to complete banks, ignores partial rows for the lower bound and assumes a complete high decoder and an active low decoder. For b low address bits, H = floor(A / 2^b), h = H−1, L active low dimensions and m output dimensions, a single paired write contributes a nonzero output fanout times a rank-one or rank-two h by L matrix. The number of distinct mixed writes is

    D = (2^m−1)(2^h−1)(2^L−1)[1 + (2^h−2)(2^L−2)/6].

The division by six removes the invertible changes of a two-vector basis. Addition is XOR, so duplicates cancel and order is immaterial. The least n with sum of binomial(D,i) from i=0 to n at least 2^(h L m) is a **worst-case counting lower bound** on universal coverage. This sharpens the raw parameter count. It cannot certify the minimum for a particular table. A separate instance bound in results.json takes the maximum of the output rank and the two other unfolding ranks divided by two and rounded up, then adds decoder costs.

| A | Dense 3/8 count | Dense 4/7 count | Dense 5/6 count | 4/7 m18 count | 4/7 excess wires |
|---:|---:|---:|---:|---:|---:|
| 1,219 | 236 | 242 | 277 | 181 | 0 |
| 1,297 | 247 | 250 | 285 | 187 | 0 |
| 1,408 | 262 | 260 | 300 | 196 | 4 |
| 1,473 | 270 | 266 | 308 | 201 | 8 |
| 1,501 | 273 | 267 | 308 | 202 | 9 |

The table includes H−(1+11−b+c) high and L−b low products. We credit c=5 high carriers for 3/8 and 4/7 dense transitions and c=0 at 5/6. At 1,473 the corresponding 4/7 universal counts are 212 for L15 m20 and 169 for L12 m16. With the constant and seven high address bits plus five invariant controls, 92 full banks require 79 new high wires. L15 requires 11 low wires and L12 requires eight. The excess over 82 is eight and five respectively. The 1,473-row B0 has zero incoming carriers. The 1,024-address scratch budget is 128−10−35=83, versus 82 on all five measured sizes. Excess live wires force scheduling changes but need not incur one extra CCX per wire. The winning schedules release low groups and use HMR. In the 3/8 dense case the complete-bank decoder costs 170 high and four low gates, and 96 paired writes give 270. Claims about arbitrary multi-stage circuits would require a different proof.

## Reproduction and limits

Run from the #169 directory in Windows PowerShell with the same local Apache compiler dependencies and official Windows Kickmix installation. The compiler retains the #166 flags. It uses exact endpoint and hash checks for local memoized circuits. Its default verification checks each emitted circuit. The CLI's optional official check runs on the emitted directory. [release169.py](release169.py) instead checks the extracted deterministic ZIP, as used for this release.

    python -B v10_compiler_v169.py --input ..\chem_v10_167_certify_166_255m22_allgreen\release\best.zip --out replay --fast --emit-zip replay.zip
    python -B release169.py
    python -B audit169.py

To reconstruct the intermediate files independently, run search.py, joint.py, match169.py, dense169.py and extra169.py with the original benchmark receipts available. The first unmodified-order B6 search exhausted five seeds. The replacement dependency ordering generated the successful order_B6 and order_B9 artifacts. The initial cascade draft failed symbolic validation and was corrected to normalize the high coefficients at bank zero. Only passing artifacts enter results.json. The family check also passed without conditional Toffolis. All benchmark claims use saved circuits. Negative tests are symbolic, while the positive tests run native Kickmix.

The release is Windows-verified only. No competition upload, remote training, WSL run or external file change was performed. [guard166.py](guard166.py) is the local guard adapted for this workspace. It sets CPU-only variables before scientific imports, disables bytecode, enforces the 220,000,000-byte Windows hard working-set setting, and records the peak at process exit. The largest observed peak is under 240 MB. See [process receipts](logs/peak.jsonl).
