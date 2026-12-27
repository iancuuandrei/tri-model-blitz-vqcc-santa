# Where the extra return gates come from

All counts below refer to the rebuilt 889-qubit parent. The primary evidence is the final post-pass opcode ledger and the per-call table in the evidence archive. A charged gate is CCX, CCZ or CSWAP on quantum operands. The mean is over the three 102,400-shot draws for this exact parent. The provided width_stages.csv reports the default draw, which differs slightly from the three-draw mean.

| Stage | Forward static | Return static | Return mean | Extra mean |
|---|---:|---:|---:|---:|
| Extraction | 56,535 | 61,662 | 61,569.194893 | 5,034.194893 |
| Terminal | 6,546 | 8,005 | 7,697.815065 | 1,151.815065 |
| Synthesis | 27,720 | 36,168 | 36,165.943099 | 8,445.943099 |

## Extraction

| Disjoint component | Forward | Return | Static difference |
|---|---:|---:|---:|
| Earlier-head queries, chart boundaries and cubic hoist | 43,776 | 43,776 | 0 |
| Initial reciprocal and 16 second-slot reciprocals | 3,264 | 4,607 | +1,343 |
| Fifteen reciprocal carries including 28 next-word scales | 8,622 | 12,207 | +3,585 |
| Last pivot with two words | 474 | 437 | −37 |
| Rebuild the carry erased at node 2 | 0 | 99 | +99 |
| Tail flags, conditional swaps and forward gauge | 399 | 536 | +137 |
| Total | 56,535 | 61,662 | +5,127 |

The common 43,776 includes 16 single steps costing 1,683, 120 old-double calls costing 39,093, eleven final chart updates costing 969 and one 2,031-gate hoist. The old-double total is 99 × 332, six × 381, four × 198, eight × 282 and three × 297. The 99 double steps use 198 aligned half-steps at 166 each. The two changes in this study cut the common subtotal to 43,644 in both directions. The original source has a per-call annotation of 342 for the unrelated synthesis closing. Its emitted cost is 340, as shown below.

The 17 forward reciprocals each cost 42 for the norm, 66 for the deferred 12-bit inverse and 84 for two half multiplications. HMR removes the old halves. The return restores their exact values and uses classically controlled Z gates to settle the forward masks. It then owes the phase of the intermediate reciprocal it has just measured. Each closed return costs 192 + 79. The 79 uses 15 norm terms, 21 for the 6-bit reciprocal, 25 paired terms, 15 to recover the norm and three for the 3-bit child. The norm calculation already incorporates the raw GF(4) correction. The 17 calls pay all 1,343 gates on these draws.

Fifteen forward carry records cost 15 × (192 + 2 × 99). The separate scale-in products add 28 × 99. On return the same 15 inversions and 58 products remain. Each return also settles one affine quotient phase, shared by up to four target masks and the old inverse. Fourteen returns cost 827 each. The remaining return costs 629 because it has no next-word pair. The extra 239 per call comprises a 42-gate norm plus a 66-gate retained-child inverse, 70 paired phase terms and 61 gates for closure. Closure costs 42 + 15 + 4 before classical guards. The mean paid for all 15 affine phases is 3,580.539268. The final pivot's return instead costs two 99-gate products plus the same 239-gate phase.

The eight 24-qubit forward swaps and their inverses cost 192 each way. The forward side adds eight zero tests of 23 and a 23-gate chart selector. Its inverse is accounted in terminal return. The return uses seven previous-flag reconstructions of 24 and eight conditional erasures of 22. These erasures charge 87.952376 on average. Together with guarded child closures, the masks reduce the static premium by 92.805107.

## Terminal

| Disjoint component | Forward static | Return static |
|---|---:|---:|
| Two passes over 33 stored heads | 5,544 | 5,544 |
| Deferred scalar scales | 420 | 252 |
| Direct scalar products including F10 | 210 | 126 |
| Scalar reciprocals | 122 | 122 |
| Word controls | 60 | 60 |
| Zero tests in the outer routine | 45 | 190 |
| Tail selection | 48 | 96 |
| Direct gates in the outer routine | 97 | 99 |
| Dependent division and two ordinary divisions | 0 | 621 |
| Nine head-ripple steps | 0 | 423 |
| Previous-flag reconstruction | 0 | 24 |
| Two guarded quotient services | 0 | 426 |
| Restore the gauge | 0 | 22 |
| Total | 6,546 | 8,005 |

Both passes use 33 × 2 × 42 per direction per pass. The two operands multiplied by the shared running numerator are independent. In the other pass the running numerator changes after the first normalization. The four products needed for a two-by-two outer product are not simultaneously available. The response to a zero head also depends on the later synthesis. The ripple moves a displaced head back through the appropriate padded slots, retaining measurement masks for later payment.

The static difference is 1,459. The two quotient services together charge exactly 124 on the parent draws, saving 302 relative to their static count. The gauge costs 17.000911 on average. The three division calls cost 620.814154 together. The resulting premium is 1,151.815065.

The incoming compiler has already replaced four F10 products with three and removed 57 terminal-return charges. The latter consist of 52 cached products, four shared controls and one early measurement. For per-call bookkeeping the product of sums occupies the first old middle slot. The second old middle slot carries the 42-gate reduction. All terminal-return reductions are attributed using operation maps.

## Synthesis

At polynomial length r from 2 through 34, the forward CRT update uses r + 2 scalar evaluations. This gives 660 × 42 = 27,720. The return needs only r scalar evaluations, giving 594 × 42 = 24,948. Each of the 33 missing head pairs is recovered by the norm-preserving division in npclose.py. The per-pair count is as follows.

| Operation | Static gates |
|---|---:|
| Conjugate product in GF(2²⁴) | 99 |
| Norm over GF(2¹²) | 42 |
| Scale the two halves by the conjugate norm | 84 |
| Child norm and reciprocal | 15 + 21 |
| Four 6-bit scales | 60 |
| Recovered child norm and guarded inverse trace | 15 + 4 |
| Total | 340 |

The return is 24,948 + 33 × 340 = 36,168. The premium is 33 × (340 − 84) = 8,448 before guards and 8,445.943099 after them. The 132 conditionally charged gates are the four trace gates per pair. The classical multipliers in the trace and the bilinear mask repayments lower to Clifford and classical operations. Counting the Python ccx or ccz spelling alone would overcharge them.

## Width and alternative kernels

The live bank consists of 840 syndrome qubits, a 24-bit projective carry and, on the tight sections, one flag. This leaves 24 clean qubits. Inversion and multiplication temporarily use the full balance. The 61-gate 12-bit deferred inverse needs 18 helpers while its 12-bit input norm remains live. The tight sites supply 12 helpers. The paired 70-gate phase is already cheaper than two separate 42-gate products and already shares norm corrections. Neither the 30-gate relative trace nor the 80-gate restricted dot produces a general full word on these inputs.

The raw allocation and the final unconditional-reset lifetime scan both reach 889 in extraction, terminal, synthesis, converter and their returns. The hoist itself peaks at 888. An exact backward comparison of CCX controls identifies 1,264 repeat candidates in the final circuit, including all 495 repeated child-norm products in synthesis return. In that stage every interval crosses a point with no idle, reset-certified scratch. The 168 extraction candidates each see one spare but every complete 42-gate group has output rank 12. This rules out caching those complete groups in that interval model. Partial caching and altered lifetimes remain open. The conservative scan treats every reference as an interval endpoint and recognizes unconditional resets. It does not prove a global width lower bound.

A direct block matrix for a prefix of m heads adds a second column of order 2m field words. At m ≥ 5 this is already at least 120 qubits when stored separately, before paying for the new block arithmetic. The previous six-point hoist schedule similarly needs nine 12-bit words, with at most 49 spare wires even when the carry is cleared. These space estimates apply to the explicit storage schedules only. A 24-bit outer product or a two-by-two 12-bit product would need independent outputs. The aligned recurrence instead requests a product and a square-twisted term and feeds its next numerator from the preceding output. See the separate fixed-span certificate for the exact limit of the current tensor dictionary.
