# Coupled reciprocal using a shrinking signed residue

**The in-place arithmetic passes all 3,133,452 numerical phase checks. A conventional implementation that streams its translation bits is ruled out at 58,000.** There is no emitted KMB. This study uses the fusion36 front-end word and phase mask solely as numerical interfaces. The reciprocal is new.

## Reproduction

From this directory run these in sequence. Each script sets the three numerical thread limits to one before importing NumPy. The full-domain programs batch 65,536 inputs and all files written are local.

    python -B experiment.py
    python -B online.py
    python -B domain.py
    python -B obstruction.py
    python -B blocks.py

The experiment checks the SHA-256 of the neighboring fusion36 control against 117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2. It imports the reference arithmetic for NORM, ROOT and DIV1, the observable, the signed-angle fit and the exact integer phase reference. No competing binary, salt run or remote job is used. The rank witnesses consist of 8,310 distinct legal inputs, including 1 through 132, plus a reproducibly sampled subset. The full-domain passes below use every integer.

## Initial screen

Let d = 2q+1, T = 2D+1, R = d 2^18 − T. Here D is the signed 18-bit output from the continued root with the two low scale flips already applied. R approximates 2^16 sqrt(N) for the normalized input N, including the control's three exceptional substitutions. The direct corrected numerator for the final short division is U = 2^27 T/R. This absorbs the pole without separately squaring or lifting a quotient.

I replaced T in the denominator by the midpoint of its signed bin with t fractional bits. Starting from v=T, the 19 signed updates subtract sign(v) times R_est / 2^(8+j), rounded using either the first discarded bit or the previous bit on the negative branch. Each update keeps 20−j signed bits, records its decision, and retains only the prefix of D needed for the next update. Even this optimistic model gives the following results with the unmodified final short-division arithmetic and fixed phase angles. Releasing the old prefix, sign repairs and carry workspace have no charge in these floors.

| t and rounding | Sample phase misses | Minimum live rank | Projected score floor at control phase price |
|---|---:|---:|---:|
| 4 nearest | 3,363 | 33 | 57,704 |
| 6 nearest | 319 | 35 | 58,352 |
| 7 dual | 18 | 37 | 61,268 |
| 8 dual | 1 | 38 | 63,114 |

See [screen.json](screen.json). A failed numerical profile has no score. The last column indicates the cost pressure if the error were repaired for free. This does not exclude other angle sets. The plateau for long prefixes occurs because the first shift itself discards those bits.

## A single reciprocal that consumes the root

The second design removes DIV2, FIVE, LIFT, RECOVER and the entire MAIN division. It uses r=(R−1)/2. Its high seven variable bits are q's seven variable bits, and its low 18 bits are D XOR 131071. The leading 1 is implicit. This is a free affine packing. The desired output word is approximately 2^52 / R.

Use the decreasing integer threshold

    b(p) = 8 if p < 5·2^23 else −3
    B(p) = floor((floor(2^56 / (16p − b(p))) − 1)/2)

The two roundings were selected on the small-scale cases. This simple two-region rule applies to every x. Uniform rounding to nearest fails at x=3,5,10 on the witnesses. Start at p=3·2^24, v=B(p)−r on 26 signed bits. For j from 1 through 24 do

    z = [v >= 0]
    p_new = p + (2z−1)·2^(24−j)
    v_new = (v + B(p_new) − B(p)) mod 2^(26−j), interpreted as signed

The old sign wire holds 1−z. Thus the active window shrinks at every step. The j decisions encode p exactly as 2^25 + (2·digits+1)·2^(24−j). A reverse step computes the same difference from this prefix, subtracts it modulo the narrower width, and appends the stored sign. This is an injective triangular permutation even away from the promised inputs. Numerical correctness also requires no signed overflow on the promised inputs. Finally y=p−1+[v>=0]. The last 2-bit remainder contributes a sign and one auxiliary bit. The other 24 digits are already the high output digits. No separately materialized p, original R, or independent quotient register is required.

[domain.json](domain.json) records zero phase failures, zero signed overflows, zero inverse discrepancies and zero mismatches against independent integer division. The lowest slack is **127,603,564 ticks at x=1,376,711**. The highest error/tolerance is 0.960876548. y ranges from 33,554,443 through 67,108,862. The 255 high-scale inputs have unique (q,D) pairs. The phase hash over little-endian uint64 values is cc270cdb844147555e961ee28d14680df7aeafff16c037d0374d5407bafa4051. The 33 signed angles and one T price at 230.927017281 equivalents using the measured margin. The numerical divisions defining B are a specification for the prefix logic. They are not available gates.

## Complete budget and falsification

The unchanged parts of the control cost 94.75 for normalization, 88 for ROOT and CENTRE, 321.5 for DIV1, 9 for FOLD_K and 131.5 for END including routing and local restoration. Hence the accounting scenario at Q36 is

    36 · (504.25 + 9 + 131.5 + 230.927017281 + forward + reverse + new overhead)

This leaves **735.434094** products for all new work. The original FOLD_K inverse uses carries from DIV2, and END depended on a different state. Their control prices are comparison allowances. Even allowing both for free leaves just 875.934094. The control prefix alone fixes the width at Q36. The 26 bit core plus three folded scale bits has rank 29, leaving at most seven extra independent qubits. Preserving four uncompressed scale bits would leave six. Replacing the prefix would change the budget.

For a fixed branch, take the GF(2) rank of the union of required bit columns on legal witnesses, modulo the constant. XOR operations add no new dimension. Each CCX or CSWAP can add at most one, and phase or reset operations add none. A traversal entering with any Q columns and exposing rank t therefore requires at least t−Q products. This applies to every branch that exposes those functions and also to the expected count. It allows unrelated forward and reverse circuits. It assumes basis-state arithmetic and the stated observable columns in each traversal.

The state trace alone has rank 374. Two traversals would need at least 676 products, leaving 59.43 for everything beyond this necessary bound under the control allowances. **Exposing the magnitude bits of the translation even one at a time raises rank to 563.** The 1,054 required products then cost at least **64,410.37** at Q36 including the fixed prefix and actual phase, with free routing, scale coding, ancillas and measurement repairs. With the control allowances the floor is 69,468.37. Simultaneously preparing the addend needs rank 49 at the fifth update. Increasing width cannot help the two-traversal floor near Q36, since Q·(504.25+230.927+2·max(0,563−Q)) is increasing for Q through 563 except near its upper end, and the large-width endpoint already exceeds the target. [bounds.json](bounds.json) includes the ranks at each cut. A conventional ripple exposing its magnitude word in only one traversal and the states in the other already has a floor of 62,664.37 with the control allowances.

Freezing the derivative after 9 through 14 digits gave 57 to 5,320 sampled phase errors, with overflows for the two earliest freezes. See [online_screen.json](online_screen.json).

### Can a block adder hide the translated word?

For a signed add, the incoming carry at bit i is old_i XOR new_i XOR addend_i. For a magnitude add with subtraction by complementing the target on both sides, the two frame bits cancel in this identity. Consequently observing even a subset of carries supplies the corresponding addend bits to the union span. The reverse magnitude adder can use the complementary frame, or the inverse signed add can use the opposite addend. On these witnesses both signed and magnitude carry traces below give the same ranks for widths 2 through 8. For the signed reverse bound assume the same carries are exposed as in the forward pass, for example by complementing both sides. A different signed negative-addend trace has not been tested separately.

[blocks.json](blocks.json) requires only the carries at positive multiples of the block width under both traversals, with no simultaneous visibility requirement. The rank for two-bit blocks is 474. Even with FOLD_K and END free, Q36 gives **58,002.37** at the measured phase price. For widths 4, 5 and 6, ranks are 421, 410 and 404 respectively. The corresponding floors with the control allowances are 59,244.37, 58,452.37 and 58,020.37. The six-bit case misses by less than one product and depends on the routing allowance. Width 7 first falls inside that allowance with a floor of 57,516.37 and room for just 13.43 more products. These floors provide no synthesis upper bound.

### Directly streaming the original root

A separate recurrence starts at v = (2^28 − 3R)·2^g and uses the same p updates. At step j, subtract sign(v)·round(R·2^(g−j)) in 28+g−j bits. At step 3 after choosing its direction, also add round(b·R·2^(g−28)), where b=8 for the lowest two-digit prefix 00, and −3 otherwise. This accounts for the two-region rounding. [direct_domain.json](direct_domain.json) has two failures at g=0, one at g=1 and zero at g=2 or 3. Both passing precisions give the same minimum phase slack as the threshold recurrence. These are forward-only tests of this alternative.

At g=2 the state alone peaks at rank 33. At each row, however, include just its input, output and the original root bits from the rounding position upwards. Such a row must spend at least rank(union)−36 products, even if the bits are reconstructed serially and any 36 arbitrary functions cross its start. The 24 disjoint rows sum to 697 forward products. A reverse pass exposing only the state trace needs at least 441−36=405 more. With the fixed prefix, phase and free endpoint and scale fold, the result is at least **66,138.37**. Repeating the source trace in reverse raises this to 76,650.37. See [bounds.json](bounds.json).

## What remains

The strongest unexcluded version must fuse digit selection with modular translation. A decisive next test is a seven-bit reversible update synthesized from prefix and old slice directly, hiding the internal carries, with a round-trip count across all rows within the 735.43 allowance. A design exposing ordinary separate addends cannot meet it. The thresholds are numerically evaluated here, without a gate decomposition. The encoding of scale at the endpoint, the adapted FOLD_K inverse, physical scratch for carries, depth, measurement histories and their sign repairs, and the final router remain unimplemented. All bounds assume the indicated interfaces on each branch. The results are neither a universal lower bound nor a circuit verification.
