<!-- SPDX-License-Identifier: Apache-2.0 -->
# Chemistry #155 | FeMoCo76o113e B1 circuit synthesis

**REVISE. Best new B1 circuit is 270 CCX at 128 qubits.** Its nonlinear change of address coordinates costs no additional CCX and ties #148. The 1,408-row prefix reaches 262. Neither result qualifies for a replacement release. No new chemistry score, full numerical verification, or best.zip is claimed. The 44-gate difference from 226 is an arithmetic difference to a counting estimate, with no demonstrated saving.

The most useful result for further synthesis is an exact restriction on edits. Within the paired-write model, saving two writes on B1 requires changing at least **89 of 96** low-plane and output-fanout pairs. A second certificate rules out **every partition of the 15 fixed 4-bit ANF monomials into disjoint groups of size ≤4**. B1 requires at least **275 CCX** under those assumptions. The proofs below leave general non-separable synthesis open.

| Method | Decision | Scope |
|---|---|---|
| Karatsuba | KILL local merging | All 96 original writes already have mixed rank two. Replacing up to 78 of them cannot save even one paired write. |
| 2 by 3 by 6 trilinear | KILL direct construction | Exact 614 in the specified scalar model. A separate 314 floor excludes the unshared three-factor CP construction with the declared decoders. Arbitrary shared intermediates remain open. |
| 4 by 7 grouping | KILL fixed groups of at most four | 204 verified writes and 294 total. Unrestricted mixing across all 15 masks remains open. |
| Non-separable MC | REVISE | Cubic change of coordinates reaches 270. One terminal multiplication layer above degree-four address features cannot realize B1. The tested two-cut architecture requires at least 320. |

## Input, contract and verification

All 15 source KMBs were read from the pinned #148 release archive. The unmodified Windows function dfthcsos.scoreinfra.circuits.recover_words_from_circuits returned exactly the stored 1,473 by 75 table on 64 shots per address, forward and reverse, at 7,192 total Toffolis per round trip. [The recovered table](angles.npy) contains all endpoints. [Baseline receipt](baseline.json) records seed 155148, all hashes, gate counts and the verifier identity. The comparison at 1,408 addresses is the first 1,408 rows of this table. It is a compiler benchmark, not an independently fitted 12/111/35 chemistry instance.

- Input ZIP SHA-256 is a8f13645d39f68d8d6ed7f0a90e0c00762c923272acabcabf00d90827cef0166.
- Unchanged numerical NPZ SHA-256 is 6660cf1c3a64d7f344c47a9956a09e4af5541077c9e28619c6c7dd23c6d917a7.
- Recovered uint8 table SHA-256 is a59f5f3f858b404e4f29ee8cc154f0e7dd2790397bc41f361b0e50274dcf9192.

Each row below links to an individual receipt. Every candidate was decoded and reserialized, checked symbolically in both directions including every HMR phase coefficient, and run in the official recovery function with the original B0 prefix and 10 angles. Every positive run used native Windows Kickmix with 64 shots at every address. Each passed with **zero selection, word, phase or scratch errors and zero Z_POW**. The round-trip count includes B0, so B1 costs half that count minus 278. Each retained KMB also passed a negative suite of 13 native reversible or phase faults on the valid prefix at one shot per address and 12 symbolic gate deletions on the forward endpoint. The JSON files preserve seeds, reasons, deleted operations and KMB digests. The 14 receipts include the source control and both versions of the 2 by 3 by 6 loader, for 1,294,848 B1 trajectories per direction, 182 native faults and 168 symbolic deletions.

| A | B1 circuit | CCX | Q | HMR | Shots each way | Prefix round trip |
|---:|---|---:|---:|---:|---:|---:|
|1473|[Source control](artifacts/inherited_B1.json)|270|128|174|94272|1096|
|1473|[Cubic shear](artifacts/nonlinear_B1_128.json)|270|128|174|94272|1096|
|1473|[Grouped 4 by 7](artifacts/groups47_B1_1473.json)|294|128|90|94272|1144|
|1473|[1 by 3 by 7](artifacts/tri137_B1_1473.json)|383|128|143|94272|1322|
|1473|[2 by 2 by 7](artifacts/tri227_B1_1473.json)|411|128|171|94272|1378|
|1473|[2 by 3 by 6 with tail extension](artifacts/tri236_lift_B1_1473.json)|614|91|134|94272|1784|
|1473|[2 by 3 by 6 with full decoder](artifacts/tri236_B1_1473.json)|615|92|135|94272|1786|
|1473|[1 by 2 by 8](artifacts/tri128_B1_1473.json)|638|112|278|94272|1832|
|1408|[Cubic shear](artifacts/nonlinear_fast_B1_1408.json)|262|128|166|90112|1080|
|1408|[Grouped 4 by 7](artifacts/groups47_B1_1408.json)|290|128|86|90112|1136|
|1408|[1 by 3 by 7](artifacts/tri137_B1_1408.json)|349|126|109|90112|1254|
|1408|[2 by 2 by 7](artifacts/tri227_B1_1408.json)|407|124|167|90112|1370|
|1408|[2 by 3 by 6](artifacts/tri236_B1_1408.json)|612|89|132|90112|1780|
|1408|[1 by 2 by 8](artifacts/tri128_B1_1408.json)|629|112|269|90112|1814|

**Carrier limitation.** The five values word[j,5] XOR word[j,6] are invariant on the two B1 endpoints and constant in every 16-address bank. B0 prepares them. The 270/262 circuits, grouped 4 by 7 and 7-high trilinear circuits use them as controls. A separate symbolic test from zero directly into B1 fails for these circuits, including the original B1. For example, the new 270 circuit has a nonzero first HMR phase coefficient on 712 such addresses. These circuits satisfy the tested reachable transitions. They do not implement a general arbitrary-word XOR oracle. The 2 by 3 by 6 and 1 by 2 by 8 emitters only touch word controls in two inverse sign-basis changes and implement unconditional XOR. Zero incremental change to recovered angle words is exact. No molecular error in mHa was re-estimated.

## 1. Why the extra Karatsuba merge fails locally

[A direct schedule audit](audit.json) regenerated B1, B2, B3, B6, B9, B11 and B13 byte for byte from the matching Apache schedules. Each has 4 low products, 170 high products and 96 output products. A write with controls F(h) XOR u(l) and G(h) XOR v(l) contributes Fv XOR Gu plus FG and uv. All 672 writes have mixed rank two. FG and uv are accounted for by linear fanout from the constructed bases. The identity works and has already been applied throughout.

Restrict to 184 complete eight-row banks, difference from bank 0 and low point 0, and flatten the mixed coefficients as 183 by 210. Write T = C B. C contains the two normalized high vectors per write, B the two low-mask times fanout rows per write. B has row rank 192. C has rank 183. Retain the low planes and fanouts of all but r writes, allowing the retained high coefficients to change freely. Quotient the 210-dimensional space by the retained rows of B. The residual rank is exactly the rank of the 2r corresponding columns of C because B is independent. Replacing r by r−s paired writes requires nullity at least 2s on those columns.

The relation space of C has dimension nine. [All 511 nonzero relations and all pairs](distance.json) were checked for their support counted in whole writes. For savings of 2–4, [the complementary calculation](weights.json) enumerated spans of the paired coordinate functionals on the relation space. A retained set admits 2s independent relations vanishing on it iff those functionals have rank at most 9−2s. Growing each span by one pair and deduplicating equal spans is exhaustive by monotonicity of rank. The largest retained set for B1 at s=2 has seven writes. These are necessary changes, with no sufficiency claim.

| Leader | Changes for −1 | For −2 | For −3 | For −4 |
|---|---:|---:|---:|---:|
|B1|79|89|93|96|
|B2|77|89|94|96|
|B3|79|90|93|95|
|B6|78|90|93|95|
|B9|80|90|93|96|
|B11|79|90|94|95|
|B13|77|90|93|96|

The proof permits new paired writes with arbitrary fanout and low plane. It does not cover a gate with an arbitrary mixed intermediate as control, a different cut, or a write that also becomes a decoder feature.

## 2. Trilinear circuits and bounds

[The emitter](tri.py) expands the low selector bits in algebraic normal form (ANF). For each output and each selector monomial z, compute a scalar P(h,m) with paired high and middle products, then add zP to that output. The constant selector goes directly to the target. For a nonconstant selector the clean accumulator is measured after use, and every accumulated product contributes a conditional CZ after linear basis changes. Each HMR phase therefore cancels on every branch. The address and middle operands have to remain available for those corrections.

The following floors assume separate complete high, middle and low decoders, allowing the terminal bank to be dependent, and the five free carrier functions only where used by these emitters. Let H be the complete bank count, M and L the numbers of middle and low values. Decoder cost is H minus free high dimension, plus M−1−log₂M and L−1−log₂L. The 2 by 3 by 6 decoder ignores the carriers because they vary inside a 32-row bank.

For the scalar architecture with no product sharing across outputs or selector coefficients, each H-by-M mixed matrix of rank r requires at least ceil(r/2) paired products and every nonconstant selector requires a final AND. All matrices reached full middle rank in both fixtures. This gives the direct floors below. For an unshared CP sum U(h)V(m)W(l) with arbitrary output fanouts, each genuinely mixed term costs two ANDs. Its rank is one in either of the two indicated flattenings after removing constant coordinates. For the shared linear intermediate model, take the rank of the h,m versus l,output unfolding including the constant selector, then add half the corresponding nonconstant-selector rank rounded up for paired terminal products. This last bound assumes separate stages and single scalar intermediate signals feeding linear combinations. The observed ranks and hypotheses can be checked in [audit.py](audit.py).

| Split | Scalar floor / verified at 1473 | Scalar floor / verified at 1408 | Unshared CP floor at 1473 | Shared-stage floor at 1473 |
|---|---:|---:|---:|---:|
|2 by 3 by 6|614 / 614|612 / 612|314|209|
|2 by 2 by 7|411 / 411|407 / 407|261|246|
|1 by 3 by 7|353 / 383|349 / 349|265|158|
|1 by 2 by 8|321 / 638|313 / 629|351|246|

For 2 by 3 by 6, 120 scalar matrices have rank seven. The lifted circuit pays 39 high, four middle, one low, 480 middle-high products and 90 final gates. Rank 135 of the h,l versus m,output unfolding yields the independent 44 + 2 × 135 = 314 CP floor. For 1 by 3 by 7 the 1,473-row instance splits its middle products over two groups for space. The 1 by 2 by 8 circuit tiles 64, 64 and 57 high banks and repeats the middle and final operations. The 46 complete banks plus a singleton in 2 by 3 by 6 explain the one-gate terminal saving. Shared, unrestricted trilinear networks remain unresolved.

## 3. Grouped 4 by 7

The complete-bank B1 tensor has 91 high contrasts, 15 low masks and 30 outputs. The seven high bits, constant and five carriers span 13 high functions. [The decoder](emit.py) constructs 79 more to span the 92 complete banks. One functional extends all of them to the singleton, satisfying the 30 residual quadratic equations. This leaves three scratch wires for low masks at any instant. [The plane search](math155.py) uses monomial groups {1,3,12,15}, {2,5,7,13}, {4,10,11,14}, {8,9,6}. A mask is a bit set of factors. Each group uses a common subspace of the right kernel to build paired fanouts. Their costs are 53 + 53 + 53 + 45 = 204, saving 21 writes against 225. With 11 low products, B1 costs 294.

**Certificate for arbitrary disjoint groupings of these monomials with maximum size four.** For any four positions let U be the row space in 4 by 30 matrices. Across all 1,365 choices its dimension is 91 at 1,473 and 87 at 1,408. Suppose w=(dim U + 1)/2 paired writes suffice. The span of their two-dimensional fanout planes contains U with at most one extra dimension. Each plane intersects U in a rank-one vector. More formally, take the direct sum of the planes before mapping into the tensor space. Their dimensions sum to at least 2w−1. If all are full and the map is injective, the intersections give at least w independent rank-one vectors in U. One dimension of deficiency can decrease this lower bound by at most one. A rank-one write or a dependent plane does not avoid the bound w−1.

For each of 15 nonzero low directions a, compute the dimension of U intersected with a times the entire output space, by projecting modulo a and subtracting ranks. The sum bounds the dimension of the span of all rank-one vectors in U. [Exhaustive maxima](distance.json) are only 30 and 7, below 45 and 43 respectively. Thus every four-mask group needs at least 47 or 45 writes. Three-mask ranks have minima 88 and 85 over all 455 choices. Removing a position loses at most 30 ranks. A singleton has only one mixed column per write. The resulting valid costs for sizes one through four are (28,29,44,47) and (25,28,43,45). The minimum partition recurrence over 15 positions gives at least 185 and 178 writes. Adding 90 or 86 decoder gates gives **275 and 264**. This assumes separate pure bases, fixed ANF coordinates and one group per paired write. Global changes of basis, overlapping groups and unrestricted tensor rank are outside the certificate.

## 4. Mixed features and multiple partitions

[The long circuit](mixed.py) and [the short circuit](fastmix.py) replace address bit 3 by bit 3 XOR (bit 0 AND bit 1 AND bit 2) during high decoding. The existing low cubic supplies the control, so two CXs implement and undo the transformation. It preserves the terminal address and the carriers. Products of this coordinate with independent high bits include degree-four mixed terms. The transformed truth table is synthesized afresh. For 1,408, the scheduler searches for a set of 38 final pairs admitting quadratic cleanup and delays their emission until the earlier requests finish. It eliminates the need to keep separate early quadratic anchors. Both circuits still admit a separated description in the transformed coordinates.

[The cut enumeration](cuts.json) tested 15 nonzero pairing directions inside a 16-address block and all 128 orientations fixing its origin, per leader and size. Every one of 26,880 mixed matrices had maximal high rank, 183 or 175. These shears cannot reduce the high basis count in that model. A different plane search could still change the write cost.

For B1, the first 15 output bits and last 15 were assigned distinct high parities of the bottom four address bits. For each of 210 ordered choices, use a shared pool for both lifted high coefficient spaces and both complete low bases. Their joint rank modulo all free inputs costs at least 214 products. Each output half needs at least ceil(105/2)=53 dedicated paired writes. The total floors were 320 for 70 assignments and 323 for 140 assignments at each size. This excludes the tested two-cut formula when terminal gates are separate from the shared pool and writes serve one half. It leaves other output bases and cross-half nonlinear reuse open.

The valid address prefix is a Boolean downset, so ANF coefficients indexed by valid masks are fixed regardless of padding. At 1,473, 16 output coordinates have degree ten and 14 have degree nine. The rank of the degree-above-eight part is 14. Even every address monomial of degree at most four followed by one multiplication layer has degree at most eight. Including carriers changes that argument. A degree-four polynomial in the address and the five carriers still has a constant coefficient on the product of all four low bits, since the carriers depend only on high bits. The observed nonconstant coefficient span has rank 30. Deeper arbitrary mixed circuits are open.

## 5. Counting limits and reproducibility

The earlier 184 and 226 figures count parameter choices for generic tables. Subtracting log₂(t!) from a topologically ordered AND program requires a symmetry argument that fails for a dependency chain. A fixed live-wire count also omits possible choices of which spans to keep or erase. Neither count establishes B1's complexity. For a conservative unrestricted count with 16 fixed inputs, gate i starting at zero can use at most 1 + (2^d−1)(2^d−2)/6 choices modulo the prior span, d=16+i. This counts two-dimensional subspaces and a redundant gate. Allow 30(17+t) final linear coefficients. At least 182 gates are needed to cover all 1,473-row truth tables by this count. This is a covering bound only.

For a fixed cut with h high contrasts and L nonconstant low masks, the number of nonzero rank-one or rank-two mixed matrices with a nonzero output fanout is bounded by

    N = (2^30−1) (2^h−1) (2^L−1) [1 + (2^h−2)(2^L−2)/6].

Here the XOR summands commute. The count through w writes is at most the sum of binomial(N,i) for i=0..w. At 1,473, 95 writes cover at most 2^−220.49 of all 3 by 8 mixed tensors and 174 writes cover at most 2^−340.89 of all 4 by 7 tensors. The first covering thresholds are 96 and 176. At 1,408 they are 96 and 174. No randomness assumption on the actual molecular tables is made.

All code uses Apache-2.0 or the supplied Apache dependencies with retained [notices](NOTICE). Native Windows CPython 3.13 only. Before loading numerical or native modules [guard.py](guard.py) sets the single-thread CPU environment, disables GPU visibility, directs temporary files here and requests a hard maximum working set of 226,000,000 bytes. Windows peak working set was **226,000,896 bytes** per highest worker, under the decimal 240 MB cap. [Per-process records](rss.jsonl) include exploratory and failed runs. No GPU library, external process control, WSL, guarded input or upload was used.

Run the commands below from this directory in order, preserving the local #148 source, DLLs and official Windows verifier. The mixed compiler can replay saved successful search offsets. [The in-memory rebuild](replay.json) reproduced all 13 new KMBs byte for byte and matched the control to the archive. The trilinear script skips existing receipts, so the final consolidation independently decodes and proves all saved circuits. [Results](results.json) include dependency pins, detailed receipts and the partition recurrence. [Checksums](SHA256SUMS.txt) cover every other file in the directory.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
foreach ($file in 'verify.py','math155.py','emit.py','tri.py','mixed.py','fastmix.py','audit.py','distance.py','weights.py','cuts.py','replay.py','seal.py') {
    python -B -u $file
    if ($LASTEXITCODE -ne 0) { throw $file }
}
~~~
