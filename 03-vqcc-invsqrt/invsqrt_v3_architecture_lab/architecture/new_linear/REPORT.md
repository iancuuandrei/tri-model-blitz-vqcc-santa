# Linear residual reduction, m = 7

**No sub-58,000 circuit.** Two small odd-divisor passes work with 36 wires and 516.5 expected products in the reversible prototype. A folded correction passes the full 3,133,452-point numerical phase test. At its phase price there are only 122.437 products left for both the correction and scale coding if the other stages retain their control costs. The direct exact multiplier exceeds that allowance even under a favorable rank bound. These are separate measurements and a conditional budget, not a KMB score.

## Arithmetic and the boundary

Use the control normalization with n = x 4^k, q = floor(sqrt(n)/8), d = 2q+1, c = 4d, Delta = n-c². Use the same three special normalized integers 4194301, 1527887, 1600561, routed k=8 and offsets 7,4,3 eighths. Define p = −2^25 Delta/c². MAIN takes (2^27+U)2^7/d. Expanding 2^27((1−p/2^25)^(-1/2)−1) gives

    U = 2p + (3/2)p²/2^25 + (5/4)p³/2^50 + (35/32)p^4/2^75 + …

The cubic coefficient is 1.25 in these units. With an ideal real p and rounded U the proposed 2.5 misses 160,885 ordinary inputs after MAIN, versus zero for 1.25. The latter has at most 0.624 units of U error including rounding. This first check excludes x=1..3 and tests the unscaled quotient only. See first.json.

The ideal first dividend −floor(4096 Delta/d)−1 ranges from −131312 to 130943. Signed 18-bit wrapping loses 2,129 inputs including the special x=1. Use 19 bits and the true sign of Delta. At shifts 5 through −12 update the signed residual by ±d 2^i according to its sign, rounding at fractional depth f=5 with the first discarded bit. The upper sign is copied before the first row. Save each pre-update sign and the final one to encode the complemented quotient D. The two remaining low bits are measured and recomputed at the inverse boundary in seven products. DIV2 takes D directly, with no second sign copy, using shifts 8 through −9, a virtual half digit at shift −3, and a final one-bit residual repair. Its estimate of p is P+1/2. Full details are in screen.py, divider.py and pair.py.

Compress k **after** DIV2. Erase the carried k=9 flag by HMR and a conditioned CZ on k3,k0, then apply P XOR max(k−7,0) and clamp k to 7 for storage. At x=4 the raw P is 260615. Applying code 2 before DIV2 instead would increase P to 260619 and give an out-of-range U=524295 with the direct cubic. The delayed code lowers P to 260613. The 255 saturated inputs have distinct (q,P) and distinct (q mod 8,Y,R mod 4) words for the chosen folded model. This allows decoding in principle. Cheap Boolean decoders and their measurement signs remain to be synthesized.

## Measured reversible block

The module calls the unmodified local fusion36 row compiler. It starts at the 15-bit Delta and seven variable q bits, reserves four scale lines and the k=9 record, and ends with P, q, k and six spare lines. The inverse returns the active input registers with the redundant flag cleared, as required by the NORM adjoint. The control's low-digit carry shortcuts across FOLD_K are not assumed. See pair.json.

| Q36 stage | Forward | Reverse incl. residual |
| --- | ---: | ---: |
| DIV1, f=5 | 123 | 136 |
| DIV2 | 122 | 135.5 |
| Pair | 245 | 271.5 |

The 9,438 assembler operations were tested against the integer recurrence and then reversed on every x, with one sampled measurement history per x and zero final arithmetic, scratch or sign errors. This is a local block simulation. The f=4, f=6 and Q35 pairs cost 492.5, 539 and 528 respectively and were checked on the first 65,536 inputs. Only the divider pair was lowered to reversible operations. NORM, ROOT, scale folding and the endpoint were not attached.

## Precision and folding

The full fits use 33 exact integer angles (2^(28+j) plus the reported integer delta), one direct T and the normal cyclic route with its extra k=9 bit-11 toggle removed. All angular errors use signed 64-bit modular subtraction against isqrt-based reference ticks. The LP selects candidate angles. Each rounded result is checked on the entire domain, independently of optimality. No bit-0 parity tuning or complementary controls are needed.

| f | Correction | Minimum slack, ticks | Phase equivalents incl. T |
| ---: | --- | ---: | ---: |
| 4 | direct cubic | negative | fails |
| 5 | direct cubic | 81,814,799 | 233.890 |
| 6 | direct cubic | 161,383,789 | 229.362 |
| 5 | split66 | 61,368,462 | 235.812 |
| 5 | folded 661 | 21,899,754 | 242.674 |

In split66 write P+1/2 ≈ 4096a+32v, with a=2(P>>13)+1, K=(P>>6) mod 128 and v=2K−127. Keep only the cross term in the quadratic and the top part of the cubic. Replace the missing quadratic by 1/4. The correction to 2P becomes

    h = 1.25 + 3a²/4 + 5a³/65536 + 3av/256.

Ordinary rounding in split66 gives 339 duplicate U values on the entire signed 19-bit P range. To permit recovery set r=K mod 2, H=2 floor((h+1−r)/2)+r and U=2P+H. This is model 661. It is injective on all 524,288 codes, has no out-of-range or sign mismatch on reachable points, and the lift C=(U>>7)−(P>>6) lies in 0..25. Its low bit is U7 XOR U0. The whole carry is a function of seven folded high U digits, U6,U5 and this low bit, with zero conflicting addresses on all codes. Six folded digits and U6 alone with that low bit still leave nine conflicts. See fit.json and fold.json.

## Conditional whole budget

The reference KMB SHA-256 is 117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2. Keep NORM 94.75, ROOT and CENTRE 88, MAIN 415.25 and END 131.5 including routing, exceptional phases and restoration as **cost assumptions**. Add the emitted pair 516.5. This totals 1,246 before the new scale code, correction and angles. At Q36 model 661 requires correction plus scale below 122.437. Allowing 10 for scale (control 9 plus one AND for the discarded flag) leaves 112.437. Actual decoder cost, new route signs, lift, carry cleanup, physical peak and validity of the shared MAIN prefix and endpoint formulas on the new words are unverified. A projected constant charge does not certify reuse.

For the natural sequential multiplier initialize G=floor((147456+49152a²+5a³−97536a)/512)−128r+256(P mod 64). Add 3a times each bit of K at its binary shift. Then U=2P−2(P mod 64)+2(G>>8)+r. budget.py checks the identity and packs Boolean columns over 65,536 legal inputs. Each product can introduce at most one new column direction over GF(2) at a fixed measurement history. The affine inputs have rank 30 and clean outputs rank 31. If both directions expose just columns i+1..13 of G at cut i=0..7, the union including endpoints has rank 118. At least (118−30)+(118−31)=175 products are needed. Even arbitrary reverse entry lines give at least 169. With the stated controls the latter projects to 59,676.27 before any scale charge. This obstruction is restricted to that trace. Fused, differently rounded or asymmetric implementations may evade it.

## Shorter multiplier test and next step

I also rounded each of the seven addends separately to a narrower accumulator. In short.py, b is the number of retained fractional bits. Round the initial G after adding the reported offset in 1/256 units, and each controlled coefficient to multiples of 2^(8−b). Keep only b+6 low columns at each step for the rank test. One fractional bit failed the initial offset screen. For b=2,3,4,5 the selected offsets all passed all-input phase and range checks. The best **conditional lower score** came from b=3 with offset −24. The 33-angle fit leaves 29,454,430 ticks at x=1,441,137 and costs 240.698835 equivalents. The union rank is 111. Requiring the eight indicated sums in both directions costs at least 161 products with clean endpoints or 155 with arbitrary reverse lines. Even with free scale coding, the latter gives 36 × (1246 + 240.698835 + 155) = **59,101.16**. See short.json. The smaller model's full carry decoder has not been synthesized.

The next decisive test is to avoid materializing those sums. For example, try computing only the carry into the low six bits plus the final parity-coded result using a Boolean network on the six high and seven middle bits, with a different inverse. For the b=3 phase price and a ten-product scale assumption it must fit below 114.413 products including lift and cleanup. It would also need fresh upper-prefix identities, both scale decoders and an all-branch sign audit. Q35 adds 11.5 products to the divider pair alone, and no Q35 surrounding circuit was established. No full candidate, vqk test, official salts or submission.

## Reproduction

Run in this directory with the adjacent chair/fusion36 control present and NumPy and SciPy installed. All code reads only local control modules. SCREEN and FIT are numerical. DIVIDER and PAIR use the row assembler and its simulator. The reusable 94 MB cache is generated on demand. The JSON files are the captured results. The historical control ledger is ../chair/fusion_replay/output/stages.json.

    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '1'
    $env:NUMEXPR_NUM_THREADS = '1'
    $py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
    foreach ($experiment in 'screen','divider','pair','fit','fold','budget','short') {
        & $py -B "$experiment.py"
        if ($LASTEXITCODE -ne 0) { throw $experiment }
    }
