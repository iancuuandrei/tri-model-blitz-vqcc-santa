# Return-pass accounting at 889 qubits

This build keeps the original reversible Reed–Solomon decoder, its mask selection, its chart order and its rare exceptional cases. All costs in this note are **static** unless marked otherwise. A CCX, CCZ or CSWAP with three quantum arguments is charged. A classically conditioned operation contributes to the shot average only on active lanes. An HMR generates a classical mask and a phase debt. A mask-controlled CZ costs no Toffolis.

## Reconstructing the starting point

The supplied comparison measured a previous 332,413-gate design. The V2 parent was regenerated directly from its specialized Python emitters. Its final SHA-256 is `40d85f50b6e698d89e53ce8e4f9f5f16c10e8b88fa5b1d75995bdf4c0d31ad47`. Its three previously recorded engine draws average 329,778.18921875 charged operations and 310.478963391 billion. Those receipts do not certify a different file.

| V2 stage | Forward | Return | Difference |
|---|---:|---:|---:|
| Extraction | 56,207 | 61,408 | 5,201 |
| Terminal | 6,546 | 8,019 | 1,473 |
| Synthesis | 27,720 | 36,168 | 8,448 |
| Conversion | 42,456 | 47,755 | 5,299 |
| Sum | 132,929 | 153,350 | 20,421 |

The residual Chien scan has 44,286 conditional operations. The sum is 330,565. The measured premium in the earlier study and this static difference use different circuits and counting conventions. The difference is not a budget of independently removable gates.

The builder in `charge_trace.py` records every charged calling path before the final compiler passes. `audit_calls.py` reconciles each stage against the emitted binary, records the post-pass changes separately, then checks the sum against the final file and its hash. The line numbers refer to the supplied specialized source. Source assembled by the parent compiler with exec has a separate line numbering inside that function. The exact emitted gates determine the totals.

## Synthesis

At each of 33 slots, the update forms Y = qN + PD, with q a public irreducible quadratic and P a two-coefficient head. The forward circuit measures P after the update. At a root of q, the equation is Y = PD. Recovering P requires the quotient Y/D in the quadratic extension. Reversing the accumulation gates with P absent would use an unavailable control.

The forward product count at length r is r+2 for r from 2 through 34. This gives 660 × 42 = 27,720. The return needs 594 × 42 = 24,948 such gates. The remaining 33 calls to `stack/code/npclose.py` each cost 340. With s = D, v = Y, n = s times its conjugate, c = n times its GF(64) conjugate, and p = Y/D, the sequence is as follows.

| Operation per slot | Gates | HMR correction |
|---|---:|---|
| Replace v by the product of v and conjugate(s) | 99 | The measured original v is s times the recovered p. |
| Compute n in GF(4096) | 42 | Erase n against the original s. |
| Scale the two halves by conjugate(n) | 84 | The old halves equal n times the final halves. |
| Compute c in GF(64) | 15 | The entry masks of its inverse are paid against n. |
| Invert c with a GF(8) norm | 21 | Six norm products, three inverse gates and two six-product scales. |
| Multiply four quarters by the inverse of c | 60 | Their measured inputs equal c times the final quarters. |
| Recover c | 15 | Pay the four old quarter masks and erase c against n. |
| Pay the inverse-of-c mask with a trace | 4 | Guarded by a nonzero six-bit mask. |

The initial head mask is paid with a CZ, delayed to the head ripple on nine affected slots. There are 132 guarded gates. The 8,448 difference equals 33 × (340 − 84). The current build retains this sequence. A retained 3-bit child across quarter scaling would take 12 + 6 + 3 + 6 = 27 spare wires. Only 24 are available. The included native `trace_search.cpp` searched the fixed GF(64) trace for a three-AND prefix with a quadratic phase. It found no replacement in its enumerated family. This is a restricted search, not a global lower bound.

## One retained norm for 32 quotient phases

The new code is in `return_pass.py`. The inputs are a 24-bit source u = a + bθ and one to four words. The required phase is the sum modulo two of the bit dot products of each classical mask with its word divided by u. The caller can also supply masks of 1/u and 1/n. All inverses map zero to zero.

With θ² = θ + δ, n = a² + ab + δb². Then 1/u = (a + b + bθ)/n. The old code computes n, replaces it by 1/n, uses the inverse and then computes n again. Its 239 gates consist of 42 for n, 66 for the inverse, 70 paired phase terms and 42 + 15 + 4 for closing the inverse and its child.

The new code keeps n. Write n = l + hω in the GF(64) tower, where ω² = ω + κ. If d = 1/(l² + lh + κh²), the low, high and sum evaluations of 1/n are (l+h)d, hd and ld. A single six-bit register holds these three evaluations in succession. For products over this tower the three Karatsuba contributions x, y and z are reconstructed as (x + κy, x + z). Only the first two evaluations contribute to a direct mask on the inverse itself.

The paired GF(4) identity in `neon_kernels.py` needs a quadratic correction in the a and b inputs. The 45 norm gates supply exactly these corrections while each temporary AND is still available. Each projected inverse evaluation costs 15 gates and serves 25 mixed pair terms. In the tight version, a reversible sequence of classical-mask-controlled swaps and XORs puts the selected target parity on a target wire. A single conditional CCZ applies the phase, and the same operations in reverse restore the target and coefficients. When a 25th spare wire exists, a temporary AND and mask-controlled CZs implement this step instead.

Each projected inverse is X-measured against its two live factors before the next projection. The original n survives all three passes. Only its six-bit child is re-created for the final inverse trace. The accounting is 45 + 15 + 21 + 3 × (15 + 25) + 15 + 4 = 220. The tight peak is 12 + 6 + 6. This saves 19 at each of 32 calls. The eight interleaved converter calls that also need a full inverse to divide the next word retain the original arithmetic.

The component harness checks both mask types, all target counts, zero denominators, all-zero masks, random inputs, preserved quantum data, cleaned helpers and the phase. The negative control drops one raw correction. It is absent from the decoder.

## Extraction

| Disjoint part | Forward | Parent return | New return |
|---|---:|---:|---:|
| Old double queries and chart transitions within them | 39,040 | 39,040 | 39,040 |
| Hoist and single queries | 3,618 | 3,618 | 3,618 |
| Unfused chart endpoints | 756 | 840 | 840 |
| Initial wide reciprocal | 171 | 295 | 295 |
| Sixteen second-slot reciprocals | 3,072 | 4,336 | 4,336 |
| Fifteen reciprocal carries including 28 adjacent scales | 8,622 | 12,207 | 11,922 |
| Last pivot including forward chart fusion | 529 | 437 | 418 |
| Carry reconstruction | 0 | 99 | 99 |
| Swaps, flags and chart selection | 399 | 536 | 536 |
| Total | 56,207 | 61,408 | 61,104 |

The 295-gate wide return has two mutually exclusive 62-gate branches. Each ordinary reciprocal costs 42 + 66 + 84 = 192 in either direction. A closed reciprocal adds the 79-gate phase from `phase6.py`, comprising 15 + 21 + 25 + 15 + 3. The 15 carry returns first invert the source and restore its input mask, then multiply back 58 words at 99 each. A single affine phase per carry covers all those measured words plus the old inverse. The last pivot uses two 99-gate products and one phase. The new phase therefore saves 16 × 19. There are eight 24-wire return swaps, seven previous-flag reconstructions costing 24 each and eight conditional 22-gate erasures.

## Conversion

| Disjoint part | Forward | Parent return | New return |
|---|---:|---:|---:|
| All direct and polarized transforms plus cross terms | 22,872 | 22,872 | 22,872 |
| Shared coefficient border, 17 products and two tail products | 2,016 | 2,016 | 2,016 |
| Centre, including its scalar operations | 2,047 | 2,139 | 2,139 |
| Outer scalar operations | 185 | 336 | 336 |
| Eight occupied frames, divisors and mask closures | 12,960 | 13,792 | 13,488 |
| Eight Hermite cells including top traces | 2,376 | 6,600 | 6,600 |
| Total | 42,456 | 47,755 | 47,451 |

The common transforms comprise two 3,024-gate calls aggregated over the recursion, 2,688 + 1,344 + 672 ordinary updates, 5,520 polarized gates and 6,600 cross terms. The existing GF(16) optimization already saves 1,056 across both directions. The three-row case costs 95m + 240 versus 126m. Its saving is positive only at m ≥ 8. The remaining smaller eligible lengths are 7, 5, 3 and 1. Synthesis has one row at a time. Even with reusable input corrections the one-row version costs 45m + 80 versus 42m. The GF(4) outer-product formula 66MN + 33M + 33N on 24-bit words requires distinct simultaneous outputs. At M = 1 it costs 99N + 33, exceeding 99N for independent products.

Each frame spends 291 + 657 + 99 + 573 going forward. On return it spends 559 on two restorations and another division sharing a norm, 291 on re-entry, 297 + 220 on the three-target closure and 99 + 220 on the single-target closure. Re-entry also repays the earlier reciprocal mask. Each full division uses 99 for the conjugate product, 42 + 66 for the inverse norm and 84 for two scales. The common 559 includes two 99-gate products, a 291-gate division and a 70-gate phase. The 16 closures save 304.

The largest converter premium is in `converter.reverse_pair`. Forward computes U = su, V = sv + au and the top update in three products. Backward forms sV + aU = s²v, consumes two conjugate products, computes one shared inverse norm and scales both pairs of halves. The masks cover V, U, s²v, both scaled intermediates and the inverse norm. The per-cell return is 4 × 99 + 108 + 168 + 42 + 27 + 84 = 825. It exceeds the forward 297 by 528. The final 84 is the top trace. Keeping a full ordinary quotient throughout would conflict with the next 24-wire product.

## Terminal

Both directions traverse 33 heads twice, using 5,544 gates. The forward side also pays 420 scales, 210 other products after the F10 rewrite, 122 reciprocal gates, 60 word controls, 45 zero-test gates, 48 terminal guard gates and 97 other controls.

The new raw return uses 5,544 chain gates, 336 scales, 126 other products, 122 reciprocal gates, 240 for dependent division, 198 for ordinary division, 550 for three guarded scalar phase routines, 423 for nine ripple steps, 120 for the escrow guard, 114 zero-test gates, 42 conditional erasure gates, 24 for the previous flag, 60 word controls, 97 other controls and 22 to restore the gauge. These sum to 8,018 before the terminal compiler passes. The three scalar phases cost 124, 151 and 275 statically. Their first-nonzero mask branches are mutually exclusive inside each call. The legacy `norm_division` module loaded by the embedded v12 tree supplies the observed 240 and 198 counts. The 238 and 181 figures in the V2 variant source do not appear in the traced baseline.

The return now keeps the reconstructed C through the inverse scale and uses it directly for the inverse swap. At that point its HMR mask and the earlier Cm mask are both pending. The restored two-word zero predicate c0 equals Cm, and C = (1+s)Cm. One classically controlled Z for the first mask and a Z plus a classically controlled CZ for the second settle both. This removes two 11-gate zero tests, one 23-gate test and two control products. Erasing the prior flag by measurement replaces another 23-gate test by a 22-gate conditional erasure. Some of the former products were already candidates for the terminal compiler, so only the final binary comparison measures the net gain.

## Evidence boundaries

Three official salts and five independent engine salts use the same first three salt strings for a direct cross-check. Their overlap must not be added as independent shots. The verifier derives samples from both the salt and the circuit hash. A finite clean run cannot establish correctness on all valid inputs. The retained upstream pivot and tail conventions can produce rare failures. No file is uploaded.
