<!-- SPDX-License-Identifier: Apache-2.0 -->
# D-CHEM-0038 · Aceleași cuvinte, cinci CCX economisite pe trecere

**VERIFIED · 3,598 CCX/pass.** B0 drops from 281 to 280. B10, B12 and B14 all reach 176, saving another four gates. **B1 stays at 270.** The 230 target and the secondary threshold below 265 both remain open. No competition binaries, WSL, GPU, chemistry optimization or uploads were used.

**CERTIFIED · supplied reference only.** Astra 100 passed three official salts at 259,432,880.4229087 with 3,603 CCX/pass. Its numerical input and all physical words stay fixed.

**PROJECTED · 259,242,750.06.** Holding the supplied effective λ and total Q fixed gives 46.94576866177339 × 405 × (6,439 + 2 × 3,598). The projected gain is 190,130.36 points. There is no new official score.

| Attack | Verdict | What the tests established |
|---|---|---|
| 1 · Coordinate changes | **GO** on L=12. **NO-GO** for preserving m=20 on B4 with a nonconstant translation. | Mixed output dimension stays at 16 for B10 and B12, while the two six-term ranks can drop to 89. Every nonconstant bank translation raises B4 to at least 27 output dimensions. |
| 2 · Leaders and feedback | **GO** for B0 phase repair. **REVISE** for B1. | The best B0 uses six early anchors and five selected later. The fixed-chart B1 bound is 267 and the best verified construction is 270. |
| 3 · Reachable involutions | **NO-GO** for savings in the tested circuits. | A genuine nonlinear word conjugation works at 297. Early erasure costs 270.5 with one conditional CCZ or 271 with two conditional CCXs. |
| 4 · Shorter shapes | **GO** for the measured fixtures. **REVISE** on a new numerical table. | The 1,346 and 1,219 fixtures include B0, B1 and all seven followers at both lengths. Exact new-table costs depend on its ranks and schedule. |

## VERIFIED · Gate results

| A | B0 | B1 | B4 / B5 / B7 / B8 | B10 / B12 / B14 |
|---:|---:|---:|---:|---:|
| 1,473 | 180 + 4 + 96 = **280** | 170 + 4 + 96 = **270** | 79 + 11 + 135 = **225** | 79 + 8 + 89 = **176** |
| 1,346 | 179 + 4 + 96 = **279** | 156 + 4 + 96 = **256** | 72 + 11 + 134 = **217** | 72 + 8 + 86 = **166** |
| 1,219 | 162 + 4 + 96 = **262** | 140 + 4 + 96 = **240** | 64 + 11 + 134 = **209** | 64 + 8 + 86 = **158** |

The terms are high products, low products and paired writes. Full-pass costs in batch order are **280, 270, 270, 270, 225, 225, 270, 225, 225, 270, 176, 270, 176, 270, 176**. The eight leaders cost 2,170 in total. The five-gate improvement is 0.139% of the reference pass. All 15 traces were regenerated and verified on the same adjacent word boundaries. Width stays within 128 ANGLE qubits.

For the shorter shapes, selector a uses exactly row a of the frozen #100 table, including the first 76 one-body addresses. The incomplete last bank has two or three legal rows. The compiler pads its invalid positions with the continuation of that same #100 bank. All masks and products are recomputed for the smaller bank count. This is a compiler experiment on prefixes. No numerical data from #101 or #102 were inspected. No shorter-shape chemistry, λ, score or complete 15-batch cost is claimed. In particular 240 at A=1,219 does not imply 240 at A=1,473.

## 1 · When a free change of address helps

Write Dₕ(l) for the adjacent 30-bit difference, Cₕ(l) = Dₕ(l) ⊕ Dₕ(0) and V = span{Cₕ(l) ⊕ C₀(l)} on 92 complete banks. A common invertible change of low coordinates induces an invertible linear map on functions modulo constants. All three full tensor flattening ranks are invariant under this common relabeling. A translation tₕ that varies by bank can change those ranks.

**Fixed-table lemma.** Any six banks with the same translation suffice to recover V on B4, B10 and B12. To check this, choose independent output coordinates for V. For every unordered pair of banks enumerate each nonzero functional annihilating the 15 differences between their respective C vectors. Of 4,186 pairs the largest multiplicity of one functional was 5, 8 and 9 respectively. A missing direction on six banks would give the same annihilator on at least 15 pairs. This is impossible. Some six banks share a translation since 92 > 5 × 16. Thus the new span contains V, even for an arbitrary table of translations. The proof covers all common invertible low charts.

In the quotient by V every Cₕ is the same function. The extra dimensions for two translations differing by r are the rank of C₀(l⊕r) ⊕ C₀(r) ⊕ C₀(l) in that quotient. All 15 nonzero r give seven extra dimensions for B4 and zero for B10/B12. Therefore the exact result for B4 is **at least 27** under any nonconstant translation and **exactly 20** under a constant one. B10/B12 have **exactly 16** under every translation. This rules out an unchanged 20-output cover at B4. It does not rule out a different, more efficient cover.

**Sampling outside the lemma.** Identity, every single-bit shear and 64 seeded random maps were evaluated per row below. Each random-table control has independent 30-bit outputs and the same gauge flags. Counts are samples, not exhaustive claims about all maps.

| Batch and split | Maps | High rank for every map | Mixed output rank histogram |
|---|---:|---:|---|
| B0 M8 | 89 | 183 | 30 × 89 |
| B1 M8 | 104 | 183 | 30 × 104 |
| B1 M16 | 113 | 91 | 30 × 113 |
| B4 M16 | 113 | 91 | 20 × 1, 27 × 48, 30 × 64 |
| B10 and B12 M16, each | 113 | 91 | 16 × 113 |

All matched random controls kept full high rank and mixed output rank 30. B0 only uses high address bits. Its initial zero word is unavailable as a clean register on the reverse boundary.

### The rank-89 construction

Shift l₀ and l₃ by parities of the seven high bits and five gauge bits. An affine offset fixes the singleton at internal low address zero. Use the same CX and X operations in reverse after cleanup. The vanishing monomial coefficients 9, 11 and 13 are preserved in these charts. The first six monomials have masks (1,2,4,3,5,7) and the other six (8,6,10,12,14,15). The two shift integers below encode additions of the linear forms l₁ and l₂ to selected basis functions of the second group.

| Batch | l₀ / l₃ masks | Two basis shifts | flip7 | Plane seed | Last fan in 16-bit coordinates | Late writes | Late ranks |
|---|---|---|---|---:|---:|---|---|
| B10 | 3 / 554 | 10 / 21 | off | 204 | 49534 | 9, 7, 29 | 85, 71 |
| B12 | 2 / 3654 | 20 / 12 | off | 204 | 18728 | 5, 12, 28 | 91, 69 |
| B14 | 7 / 3117 | 33 / 5 | on | 200 | 50709 | 4, 8, 33 | 91, 79 |

The second block changes in only one 16-column strip as the l₃ mask varies for a fixed l₀ mask. Projecting through the left kernel of the 80 fixed columns gives an exact fast rank test. The first block uses the analogous 64 + 32 split. Each of the two rank-89 blocks supplies 44 paired planes and one residual rank-one column. Solve the two dual systems for one common fanout. The residual from the first group uses a linear variable still live during the second group. One gate emits both residuals, so **44 + 44 + 1 = 89**. This attains the two-block dimension bound with only that shared residual. The #100 terminal functional interpolates the singleton. The last group uses three, then four, then five nonlinear low controls.

### Smaller shapes

The two short decoders need 85 − 13 = 72 or 77 − 13 = 64 high products. There is room for the entire high basis and five live nonlinear low controls. The measured follower widths are 123 and 115 qubits respectively. For m=20 a 90-dimensional cover and two 89-dimensional covers need 45 + 44 + 44 + 1 writes. These are cover dimensions, not necessarily the actual ranks. For L=12 each block has 96 columns. Codimension 10 gives a cover of 86 dimensions and 43 writes per block. The eight low products include the complemented cubic and its two CZ corrections. The M8 leaders use 169 or 153 high rows, with all 96 paired planes regenerated. B1 pays one extra high product beyond the full-basis cost at each length. B0 needs more cache turnover and has no free gauge.

**Reusable entry point.** `compile_shape(physical, k)` in [check.py](check.py) accepts a uint8 array with 75 columns and 1,346 or 1,219 rows, validates the gauge and returns an explicit operation list plus its cost after exhaustive simulation. Call the function from code run by the council guard. The module also pins #100 inputs for the reference experiment. The input must follow the same batch assignment and sparse chart. The saved steering offsets belong only to the pinned fixtures. New leader inputs run a fresh bounded search, which can fail or need a different seed.

For an array ending at the legal cutoff the compiler fills a partial bank without using later rows for synthesis. It extends the centered mixed difference with just the l₀ and, if present, l₁ coefficients measured at the two or three known rows. This preserves the valid rows and the absent high-degree coefficients. Four additional standalone replays verify **217 / 166** on B4 / B10 at 1,346 and **209 / 158** at 1,219 without the continuation. The shorter B0 and B1 gate counts in the main table refer to the continued fixtures. The standalone leader check only verifies plane synthesis in the automated research suite.

## 2 · Leader compilation and bounds

### A later choice of phase repair at B0

The frozen #100 prefix still uses 96 writes. During eviction let Q contain the live high columns and R the still-requested columns, both projected to the 184 complete banks. A chosen function z in span(Q,R) can be kept by protecting only its current Q component modulo R. Two choices differ by an element of span(Q) ∩ span(R), which eviction already protects. At each step the compiler resolves the component again. This is essential because the pending span shrinks.

Six early high combinations are protected. Once room opens, intersect the quadratic span of those combinations and the public high wires with span(Q,R). At the 59th release the protected rank is 55 and the live-plus-pending rank is 131. Five independent projected witnesses raise the protected rank to 60. The compiler keeps their current components as the live span changes. Final erasure is solved anew over all 185 banks. Projected membership alone would miss possible singleton phase faults. The measured result uses 78 initial and 102 streamed high products with five stalled releases and zero terminal additions. B0 reaches **280** with no conditional three-qubit gates. The change is in the phase-repair schedule. The B0 shear tests above measure rank only.

### Actual fixed-chart obstruction

At M=8 the mixed tensor of B1 flattens into a 183 × 210 matrix of rank 183. Let R be its row space. Each paired write contributes at most two vectors a⊗s and b⊗s with common binary output vector s. With at most 92 writes, the span covering R can have at most one extra dimension. Every two-dimensional plane in such a cover must intersect R. The #84 incidence method applied to these words gives the following exact counts.

| Batch | Internal rank-one points | Internal planes | Incident planes | Most planes at one nonzero quotient point |
|---|---:|---:|---:|---:|
| B0 | 1,041 | 0 | 65,583 | 2 |
| B1 | 1,049 | 0 | 66,087 | 2 |

The code solves the 27 quotient equations for each of the 127 nonzero low forms. Each internal point has 63 incident planes. With no internal plane, these incidences are unique. If a single write contributes only one dimension, at most 183 dimensions remain and all two-dimensional planes would have to be internal. Otherwise the unique extra quotient point would need many more than two planes. Hence **at least 93 writes**. Pure high history must contain 184 independent functions including the constant. With 14 free high functions on B1 or nine on B0, plus four low products, this yields **267 on B1 and 272 on B0**. The proof applies to the fixed split, a complete low basis and no mixed feedback. The optimum inside this B1 class lies between 267 and 270.

**Extension to a shared low direction.** Allow K ≥ 1 intermediates zᵢ = hᵢ(h) p(l), with a single common nonconstant low function p and each hᵢ in the high history. Later products can use arbitrary linear combinations of the zᵢ. Project low functions modulo p and constants. Terms zᵢzⱼ and zᵢ times pure high vanish in this projection because p²=p. Each remaining product can contribute at most two new high vectors besides the K original hᵢ. On B1 the projected ranks over all 127 p are 179 for 20 directions and 180 for 107. Adding the free high columns gives rank 183 for every p. Consequently the 170 high products are still mandatory. For W subsequent writes, 2W + K ≥ 179, and the total is at least 174 + K + ceil((179 − K)/2). This is **264 for K=1** and **at least 265 for K≥2**. The whole class misses 230. Multiple unrelated low functions and general nonlinear feedback remain outside this proof.
### Experimental B1 circuits

| Circuit | High | Low | Paired writes | Extra CCX | Total |
|---|---:|---:|---:|---:|---:|
| M8 reference | 170 | 4 | 96 | 0 | **270** |
| M8 shifted chart | 179 | 4 | 97 | 0 | 280 |
| M16 four blocks | 80 | 11 | 204 | 0 | 295 |
| M16 shifted chart | 80 | 11 | 204 | 0 | 295 |
| M16 shifted chart with a controlled coordinate change | 80 | 11 | 204 | 2 | 297 |
| M16 nonlinear word conjugation | 80 | 11 | 204 | 2 | 297 |
| M32 paired dual banks | 40 | 26 | 465 | 0 | 531 |
| M32 with two shared mixed controls | 40 | 26 | 465 | 2 | 533 |

M8 used shear masks (3,1024,65) with an affine correction fixing the tail. That trial paid nine stalled releases and used a smaller search than the reference. Its increase of ten gates cannot be attributed to the shear alone. M16 used (128,7,256,3). The M16 groups have 4,4,4,3 low forms and 53,53,53,45 paired writes. The full high basis pays one extra product to cover the singleton and then releases that column before low products are needed. A singleton interpolation success alone would only save one.

For the M16 feedback test a Toffoli toggles the second low coordinate by the first high bit AND the first low bit. It is reversed on exit. For M32 two clean wires hold z₀ = a₅a₀ and z₁ = a₆a₁. They toggle low coordinates 3 and 4 before the low decoder and are restored and erased by HMR with CZ phase repair. Higher-degree low products and output writes use the modified coordinates. The M32 construction pairs columns across output bits, including the odd 31st column. When both bank coordinates are free to vary, a write with forms F(h)⊕q(l) and G(h)⊕p(l) contributes Fp ⊕ Gq. Pure FG and pq are repaired by linear fanout. The construction does not use a bank-16 gauge as a bank-32 high wire. The tested nonlinear controls add two CCX in each split. No global optimum follows from those tests.

### Counting the cost of separation

These bounds concern **uniform dense tables** and fixed gauge flags. The effective inputs are the low six bits of each lane. They are separate from the exact ranks for B1 above. Use n nonconstant high coordinates on complete banks, L nonconstant low functions, 30 output bits, e independent free nonconstant high functions and d high-history dimensions. Pure-axis corrections and invalid rows are free in the bound. A full nonconstant low basis costs L − log₂(L+1). The high history costs at least d − e. Let P(r) = (2ʳ − 1)(2ʳ − 2)/6 count binary two-dimensional subspaces.

A paired write contributes a common output vector times a mixed matrix of rank at most two. The number of nonzero atoms is

```
N(d) = (2³⁰ − 1) [(2ᵈ − 1)(2ᴸ − 1) + 6 P(d) P(L)].
```

Repeated atoms cancel. The number of sums of at most W atoms is at most (W+1) N(d)ᵂ / W! for the ranges used here. If d < n sum over at most 4 × 2^((d−e)(n−d)) high subspaces containing the free directions, with one choice at either endpoint. Cap a fixed-space count at 2^(30Ld). Divide by 2^(30Ln). For fixed flags each bank translation preserves the uniform law of full tables, so the union bound also permits all high and gauge shears. A common invertible low transform is already absorbed by the unrestricted low factors.

| M | n | L | e | Full high cost on complete banks | Low cost | Generic write threshold | Sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | 183 | 7 | 13 | 170 | 4 | 96 | **270** |
| 16 | 91 | 15 | 12 | 79 | 11 | 176 | **266** |
| 32 | 45 | 31 | 6 | 39 | 26 | 242 | **307** |

With a full high history and fixed chart, the fraction covering one fewer write is below 2⁻²¹³, 2⁻¹⁰¹ and 2⁻¹⁶⁷ respectively. Allowing any d and all shears, the fractions at ≤264 total gates are below 2⁻²³⁴, 2⁻²⁸⁵ and 2⁻⁷³⁴⁶. This accounts for the gap between the broad 185 counting result and the observed M8 wall. The narrower circuit class pays for explicit coordinate functions and common-fanout matrices. The generic thresholds are necessary counts for almost all tables. They are neither witness circuits nor absolute lower bounds for the given table.

**Two layers.** Let K shared AND products use the d + L original coordinates. Products inside this first mixed layer are independent of each other. Let W output products use all d + L + K coordinates and let every intermediate also fan out linearly. Modulo available linear terms a product of two affine forms depends only on the two-dimensional span of their linear parts. A different basis changes the product by an available affine function. A repeated first-layer plane is redundant. Ordering inside each layer is immaterial. An upper bound for a single high subspace is

```
(W+1) × 2^[K(2(d+L)+30) + W(2(d+L+K)+30)] / (6^(W+K) K! W!).
```

The integer calculation sums over d and K, with W = 230 − (d−e) − low − K, and includes the shear union. At M16 **K≤34** covers less than 2⁻³³ of dense tables. At M32 **K≤65** covers less than 2⁻²². Under this model a generic attempt at 230 therefore needs at least 35 or 66 mixed intermediates respectively, or a more expressive architecture. Allowing another layer, word-dependent nonlinearities, a different split or targeted structure in the data changes the model. If all controls must be kept simultaneously, d − e + low + K ≤ 82. Summed over K and d, the corresponding fractions at 230 are below 2⁻¹⁴⁸⁰ on M16 and 2⁻⁵³⁹⁸ on M32. The two-layer construction would have to stream or replace controls, or rely on nongeneric table structure.

## 3 · Reachable involutions and conditional phase repair

For each transition the matrix of endpoint differences has one column per square-free monomial of degree at most two containing a word bit. Its 1,015 columns comprise 35 word bits, 595 pairs of word bits and 385 word-selector products. The B0 rank is 1,015. B1 and B4 have rank 945. Their kernel is exactly the five gauges, their ten pair products and 55 gauge-selector products. No extra quadratic word invariant is available there.

**Sparse exception.** B10, B12 and B14 have rank 856 and nullity 159. Across the 14 independent checks pⱼ annihilating the mixed output, the scalar deltas dⱼ depend only on the 16-row bank. Multiply each check by each of 13 high functions (one, seven address bits and the five gauges). The 93 × 182 difference matrix has rank 93. This gives 89 new invariant combinations in addition to the 70 gauge functions. Evaluating these 89 functions at the preceding endpoint and subtracting each bank's first row gives rank 89 again. No nonzero combination gives an extra pure-high control. For every one of the 8,191 nonzero affine masks the masked 14-column delta matrix still has full rank. No single masked check suffices.

**Actual nonlinear involution.** In the exposed-gauge chart V toggles wire 25 by wires 11 AND 18. Compile the XOR of V(x) and V(y), then apply V again. It maps x and y both ways. Changing input wire 11 while holding the gauge fixed changes the update on wire 25 exactly when the original lane-one low bit changes. This happens on 727 addresses. Hence the action really depends on the arriving word. It costs 297 CCX.

**Valid conditional gates.** The B1 control experiment measures the quadratic parent before its cubic child. The latter's X-basis measurement contributes m·a₀a₁a₂ to the phase exponent. A single conditional CCZ cancels it. The alternate implementation conditionally computes a₀a₁ on a clean recycled wire, conditionally applies CZ with a₂ and reverses the conditional CCX. Both CCX gates share m. They contribute one expected gate together. These tests cost **270.5** and **271** respectively. The all-zero outcome branch is possible and still must implement the word map. Counting a conditional gate at half cost does not provide a deterministic half-price write.

Throughout, no Z-basis measurement is used. Each HMR measures a classical scratch function in the X basis with reset. The untouched address and the distinct public endpoint labels keep the coherent paths orthogonal. More generally the fixed-outcome branch proof gives the same phase-free injective map times 2^(−number of HMRs/2) for every complete outcome string on the legal subspace. This proves uniform outcomes independent of the address, including arbitrary superpositions. The simulator checks every phase coefficient separately and splits on both values of the single adaptive bit where conditional CCX is used.

## Reproduction and evidence

Run from this directory using the council guard. The two private CPU solver DLLs are compiled locally when absent. The native code comes from #100 under Apache-2.0. The guard keeps compiler temporaries in this directory. The two #100 C++ kernels are read from their original location. [License](LICENSE) and [notices](NOTICE) accompany the work.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
python -I -B ..\guard.py check.py
```

Use the same command with the trailing argument `readback` to skip generation and recheck the archived traces and mathematical evidence. The [implementation](check.py) uses the [fixed schedules](parameters.json), computes the actual controls and emits only logical gates. The [compressed JSONL](circuits.jsonl.gz) stores one object with id, A, k and ops per line. A final operand on Z, CZ, CCZ, NEG or CCX_IF refers to the classical HMR index. Qubit numbers run from zero. The [index](trace_index.json) gives each line hash, decomposition, mutations and errors. The [receipt](receipt.json) pins the inputs and records counts, tests and resource measurements. The [discovery](discovery.json) passes the council JSON Schema.

**VERIFIED · 46 circuits, 127,134 directed transitions and 278 rejected mutations.** Zero selector, word, scratch or phase errors, zero Z_POW and maximum Q = 128. Mutation counts refer to distinct tests, without double counting a second replay of the same trace. For every trace the verifier injects word, scratch and phase faults, then independently removes an active CCX, CX and conditional CZ. Each adaptive variant also loses an active conditional three-qubit gate. Every required endpoint was checked, including the partial final bank. The numerical source is #100 release/submission.npz with SHA-256 `5556476401824e1a440e97cc3e8c0da11ebdc7808955be4f6a6d89624369d292`. Physical word SHA-256 is `b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd`.

The cold run took 110.954 s on one CPU core. The guard recorded 152,117,248 bytes of peak Python working set. The largest observed native compiler process peaked at 297,373,696 bytes. The sampled compiler process tree peaked at 333,635,584 bytes. All were below the requested 880,000,000-byte limit.

**Next decision.** Port the rolling phase repair and the shared rank-89 residual to a separately authorized certifier. Refit the shorter schedules on the actual word tables before using their costs. For B1, a deeper circuit needs to change how high functions are generated and reused across multiple low directions. Another fixed-chart M8 plane search alone cannot reach 265.

