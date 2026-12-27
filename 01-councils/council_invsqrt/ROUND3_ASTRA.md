# Round 3 · Astra build decision

**Build B first, as a Q35 DD6 cubic correction kernel. Hold the full competition build.** The binary 32-rotation design passes the arithmetic test with margin **+80,705,542**. I issued and replayed the ordinary prefix, every MAIN row, scale folding and the complete binary endpoint. At their measured prices the correction must cost **under 88.729691 expected Toffolis round trip** for 55k. At 52k it gets **under 3.015405**. No tested implementation meets either limit. The prefix problem is solved in this model. The correction and the combined routing bill decide the result.

Both rival Round 2 critiques were read first. I used the negative-centre DD arithmetic with four genuine k bits through both divisions. The direct DD6 implementation below has a real folded prefix and a physical 24-wire MAIN. I also reran Neon's cut-5 words on that hardware. This isolates differences between arithmetic, gate pricing and the estimated schedules.

## 1. Comparable gate ledger

All figures are expected Toffolis, forward **plus** inverse, except for the rotation column and score. Q is the maximum available register index plus one. The two A columns of cost that depend on the selected implementation are separated below. Blank cost claims would be misleading here.

| Stage | A · DD4 sextic, Q34 | B · DD6 cubic, Q35 | B · DD6 quartic, Q35 | B · DD6 cut-5, Q35 |
|---|---:|---:|---:|---:|
| NORM | 94.25 | 94.25 | 94.25 | 94.25 |
| ROOT | 28 | 54 | 54 | 54 |
| CENTRE | 36 | 30.5 | 30.5 | 30.5 |
| DIV1 including measured-bit repair | 202.75 | 251.5 | 251.5 | 251.5 |
| DIV2 including measured-bit repair | 209.25 | 263.5 | 263.5 | 263.5 |
| **Front** | **570.25** | **693.75** | **693.75** | **693.75** |
| HO | §3 | §4 | §4 | unissued |
| 9/4 scaling | fused into HO | 0 | 0 | 0 |
| Fold k and repay | 0 | 23 | 24 | 25 |
| Head or standard prefix | 124.25 | 73.75 | 73.75 | 73.75 |
| MAIN full rows after prefix | 213.75 | 240.75 | 240.75 | 240.75 |
| MAIN tapered rows | 25.75 | 57 | 57 | 57 |
| RPS read and restore | 4 | 0 | 0 | 0 |
| Encoder | 6 conditional | 0 | 0 | 0 |
| END beyond encoder | §3 | 167 | 168 | 168 |
| **Subtotal before unpriced blocks** | **944.00** | **1,255.25** | **1,257.25** | **1,258.25** |
| Arbitrary rotations and direct Ts | 31 + 1 | 32 + 4 | 32 + 4 | 32 + 4 |
| **Rotation equivalents** | **215.799362** | **227.448881** | **225.859897** | **227.162468** |
| Minimum margin in 2⁻⁶⁴ turns | +143,974,121 | +80,705,542 | +103,198,609 | +84,362,343 |
| Worst x by slack | 1,991,767 | 438,634 | 1,748,926 | 2,623,856 |
| Score before unpriced blocks | 39,433.18 | 51,894.46 | 51,908.85 | 51,989.44 |
| **Room below 55k** | **457.848** | **88.730** | **88.319** | **86.016** |
| Room below 52k | 369.612 | 3.015 | 2.604 | 0.302 |
| Room below 48k | 251.965 | −111.270 | −111.681 | −113.984 |

Room is a strict upper limit, calculated at full precision as target/Q − fixed products − rotation equivalents. For A it covers **all** HO, scaling and END beyond the six-product local converter. For B it covers HO alone. The six-product converter assumes q mod 9 and both injection bits. The A score is conditional on generating those inputs. The B prices include real classification, rotation routing and repayment. A cheaper compatible router would increase B's allowance one-for-one.

[Gate and score arithmetic](scripts_astra/r3_report.json) · [binary blocks and all-input replays](scripts_astra/r3_binary.json) · [A suffix, B front and control](scripts_astra/r3_replay.json) · [A front](scripts_astra/r2_front_replay.json) · [rounded heads](scripts_astra/r2_head.json) · [integer angles](scripts_astra/r3_fits.json)

### Width is a schedule

| Cut | A | B |
|---|---|---|
| Before HO | k4 + v4 + P22 = 30, **4 clean** | k4 + v6 + P20 = 30, **5 clean** |
| End of either front division before short residual erasure | 32 live, **2 clean** | 32 live, **3 clean** |
| HO arithmetic construction | k4 + v4 + signed 23 = 31, **3 clean** | k4 + v6 + signed 22 = 32, **3 clean** |
| After packing | k0,k3 + v4 + signed 25 including the two k passengers = 31 | k4 + v6 + signed U21 = 31 |
| At MAIN | 2 + 4 + 26 = 32, **2 clean** | 3 + 6 + 24 = 33, **2 clean** |
| END | S lives inside the 26, both passengers overwrite remainder bits | top sign retained through END, measured before inverse MAIN |

In B, three folded k bits become available **after** HO. Assuming three through DIV1 and DIV2 grants an extra scratch wire prematurely. The measured entrance to the two B divisions is 26 then 30. Each peaks at 35. The inverse MAIN can use one more carry after the top sign measurement. The front pays 118 + 123.5 + 10 and 121 + 132.5 + 10, exactly **515** together. The A counterparts are 97 + 99.75 + 6 and 100 + 103.25 + 6.

## 2. Exact words and accuracy

Take x = 1…3,133,452. Use the official integer target and tolerance from [the verifier](D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py). The integer checks include physical signed reductions at every truncated row and the actual calibrated angles. Every retained column above had **zero phase failures and zero wraps**. The first 255 classified keys have zero aliases. The P-only inversion checks below are separate and stronger for HO.

Define Cg(p) as the integer Q10 correction for 2²⁷ times the expansion of (1−p/2²⁵)^(−1/2) after removing constant and linear terms. Use coefficients 3/8, 5/16, 35/128, 63/256, 231/1024 through the selected degree. Starting at the highest nonzero degree and descending to 2, update z = ((z·p + 2²⁴) >> 25) + coefficient·2³⁷ with initial z = 0. Apply the same rounded multiplication twice more without a coefficient. This fully specifies the integer result. [Numerical code](scripts_astra/r3_numeric.py)

**A.** Let pₕ = 4 floor(P/4) + 2 and r = (k >> 1) & 3. Use

    F(P,r) = P + ((2048 pₕ + 9 C₆(pₕ) − 4096 r + 8192) >> 14)
    M = (9 << 25) + 4 F(P,r) + r
    D = d << 19,   H = floor(576/d + 1/2),   S = [M < H D].

This fuses scaling and rounding. The signed difference from the numerator centre ranges from −8,881,932 to +9,437,182. Its 25-bit sign extension and the high constant modulo 2²⁶ are affine. All inputs satisfy |M−HD| < D. Follow 19 exact rows by three tapered rows with entering signs z₁,z₂ and carry-ins z₁, 1−z₂, d₂. Keep S. The tempting quarter decoder fails **10,900** times. RPS-2 recovers both parked bits in place, two products each way. Form Y₂ = ((H−S) << 22) + low and W = ((Y₂ << k) + 1) >> 1. The low pair injects into the balanced trits of (W >> 29) mod 9, W[2…28] gives 27 fine bits and floor(((W >> 29)+4)/9) gives the eighth-turn lift.

The raw cubic fails **1,655,227** inputs and the raw quartic **135,845** on the uncut polynomial. Their restricted angle fits have negative numerical upper bounds near −1.85·10¹³ and −6.96·10¹¹. The uncut quintic has four raw misses and passes after fitting. The chosen sextic with the two ignored low bits has **zero raw misses**, raw slack +2,071,416, fitted slack +143,974,121. This is a new correction and fit, so the former +110.4M and 217.46 charge do not apply.

**B.** The selected key is **6p332**. Use U = 2P + ((C₃(P)+512) >> 10) − 1. The −1 fixes the signed boundary. The quartic substitutes C₄. The cut-5 control substitutes the rounded pair square and higher tail from [ddho](scripts_astra/r2_make.py), also with −1. For all three, apply the Gray XOR [0,1,3,2][max(k−7,0)] to U only **after** HO. Saturate k at 7, with the original high class reversibly recovered. The selected U ranges from −1,032,384 to +1,048,575. The selected Y ranges from 33,554,447 to 67,108,863. Use centre 2²⁷, m = 6, six tapered rows with carry-ins dⱼ₋₁. The actual four-lane observable includes cyclic small-x bits. Use **[0] followed by the 32 angles in 6p332** in the [fit receipt](scripts_astra/r3_fits.json). A plain left shift has different masks.

## 3. A real four-clean DD4 squarer test

A direct large simultaneous coefficient table is unnecessary. I tested two ways to avoid it.

**First, a narrow signed parity implementation.** I transformed the fused P/8 + 9C/16 correction on the signed midpoint address into Walsh parity terms, rounded coefficients to a fixed number of fractional bits, added the passenger terms and packed nonadjacent signed digits into narrow arithmetic rows. This uses the existing virtual lowest column and measurement-aware inverse. It leaves all high P bits available as controls. I issued these gates with **exactly four clean wires at entry** and replayed both directions for every x. These are counts of the **low block alone**, with its guard repair.

| Terms in the correction | Guard precision | Output produced | Rows | Forward | Reverse | Sum |
|---|---:|---|---:|---:|---:|---:|
| Linear scale and square | 2 | two low bits + carry | 24 | 87 | 105 | 192 |
| Linear scale and sextic | 2 | two low bits + carry | 75 | 300 | 347.5 | **647.5** |
| Linear scale and square | 3 | two low bits | 32 | 90 | 139 | 229 |
| Linear scale and sextic | 3 | two low bits | 88 | 345 | 558.5 | **903.5** |

The 647.5 case would already put A at 61,448.18 before paying the upper carry propagation or END. It also incurs 1,117 phase failures with the exact polynomial's angles, and the 903.5 case incurs 85. Across the four passenger classes the approximations have 15,610 and 499 non-increasing adjacent transitions on the full signed domain. A new fit alone would not prove invertibility. The isolated lower blocks implement their own specified words correctly. Neither reproduces the passing sextic. These numbers rule out this particular synthesis strategy, without giving a general lower bound.

[Raw block issuer](scripts_astra/r3_square.py) · [gate receipts](scripts_astra/r3_square.json) · [word audit](scripts_astra/r3_report.json)

**Second, an exact in-place construction for the passing word.** F(P,r) increases by exactly one or two for each unit step over the full signed P domain, independently for each r. This settles a reversibility objection for this revised A. Midpoint evaluation before scaling removes the P-only collisions of a separately rounded correction. The two low output bits retain r. No divisor-dependent inverse is needed.

At step j keep the residual F(P)−F(child midpoint) in j+g low bits, with g=1 for A, g=2 for B. Initially A holds (P mod 4)−2 at j=2, made by affine gates. B starts with two zeros at j=0. Translate by F(child midpoint)−F(parent midpoint) modulo 2^(j+g). The consumed branch bit, complemented in offset binary, supplies the new sign. Strict monotonicity fixes that sign and a maximum step of 2^g bounds the magnitude. At the root add F(0), zero for A and −1 for B. Drop the redundant sign extension of B on the legal domain. Every transition was checked in both directions at actual width on all x. [Replay](scripts_astra/r3_centres.json)

I expanded each translation in the integer squarefree polynomial ring on the remaining address and passenger bits, checked the inverse transform, then priced controlled signed increments by descending multi-control flips with up to three shared clean ANDs. The inverse reverses the order. The result is a **constructive upper bound**, intentionally separate from an issued block. It uses no x-addressed correction or full register for a lookup output. Exact integer rounding makes the low polynomials dense. A costs **1,782,690,152** products for HO including scale. B cubic costs **230,377,280** and quartic **230,077,504**. These plainly impractical figures establish width and expose the cost of this fallback only. [Construction](scripts_astra/r3_ladder.py) · [per-level counts](scripts_astra/r3_ladder.json)

For an explicit A endpoint, stream one mask at a time by Boolean expansion, apply its rotation, measure and repair its sign. The [counted construction](scripts_astra/r2_bound.py) charges 41,731 for fine masks, 20,223 for the coarse pairs and 7,184.5 for the lift, **69,138.5 combined**. This includes the encoder, so add only 69,132.5 to the conditional ledger. Full constructive A thus scores 60,613,855,106.18. This is a width witness. A practical router would have to replace the entire expansion. With a 167-product router comparable to B, A needs HO plus scale below 290.848 at 55k or 202.612 at 52k. Even the measured low block exceeds those gates.

## 4. B has an actual standard-prefix implementation

I reused [the folded prefix and MAIN](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_wave10_m6_dd_q35/bm.py) with the matching negative-centre arithmetic, the actual 21-wire U, and classifiers regenerated in memory for each fit. The first two directions are fused, followed by three framed rows. This already handles the exceptional divisor cases on the tested words. No separate unpriced d = 147 test remains. The prefix costs **35 + 38.75**. The 15 ordinary rows cost **105 + 135.75**, the six tapered rows **27 + 30**. The cubic END splits into 10 digit preparation, 19 classification, 118 routing, 2 unclassification and 18 digit repair. For both other columns classification costs one more. The four direct Ts really occur in the gate sequence. Counting a single T at this stage undercharges by 0.75.

The range around ±160 describes the tail **after** the square. For example, P = −522,208 has a quadratic contribution near 12,191 in numerator units. The reported small table cannot supply the entire HO. A separate conventional parity-polynomial control at Q35 was issued and replayed. It uses the old 6/1/8/+1 correction and midpoint 10. Its price is 297 low + 257.75 first lift + 81.875 second lift + 14.625 top + 55.75 and 142.5 recovery = **849.5**. Its own passing endpoint needs 33 arbitrary rotations, four Ts, +4,727,439 margin, and 253.642650 rotation equivalents. The actual composition of the independently replayed blocks costs **82,613.74**. Using this correction with 32 rotations fails the restricted fit. This control demonstrates how expensive carry recovery can be. It is not the price of the new cubic.

Putting 196.1 or 279 products into the selected cubic's HO slot yields **58,757.96** or **61,659.46**. On the exact cut-5 words the same assumptions give **58,852.94** or **61,754.44**. Those are scenarios only. The difference from a 53.5k estimate is already visible in the measured non-HO ledger. At 35 wires and the cut-5 rotation charge, 53,459 with 196.1 for HO requires about 1,104.14 other products. The replay counts 1,258.25, a gap of about 154.1. A lower price needs an explicit replacement schedule.

## 5. Handoff and stop conditions

1. **Target B, key 6p332, Q35.** Preserve front settings neg=1, rule=0, f1=5, f2=2. Fix normalisation, root, centre and the two divisions at **94.25 / 54 / 30.5 / 251.5 / 263.5**. Keep the four-bit exponent. Pass P20, v6 and k4 into HO. Spend up to five clean wires at this cut.
2. **Implement only the new in-place U21 kernel first.** Require the exact cubic word above, clean scratch and a valid inverse with all phase debts paid. The first gate is **88.5 or less round trip** on a quarter-product grid. At 88.5 the score would be **54,991.96**. If HO changes a single bit, regenerate the scale classifiers, refit all angles and replay. The score cannot be carried across an untested change.
3. **Keep the measured backend** at fold 23, prefix 73.75, full 240.75, tail 57, END 167, rotation charge 227.448881. If HO costs 196.1, the other stages must save **more than 107.3703** for 55k or **more than 193.0846** for 52k. Equivalently, with the front and MAIN fixed, HO + fold + END must be below **278.729691** or **193.015405**. Those are the joint gates if the router is redesigned.
4. Proceed to full assembly and official verification only after the measured joint gate passes. No contender currently demonstrates sub-55k. DD4 remains the fallback only if a new joint scale, HO and endpoint kernel beats 457.847697 at Q34. A 369-product combined incremental kernel would give 51,979.18.

### Evidence and reproduction

Run the following sequentially from [scripts_astra](scripts_astra/) with native Python and single-threaded BLAS. The inputs are temporary local arithmetic caches. Existing experiment files were read only.

    python -B r2_make.py truth d6 d4
    python -B r3_numeric.py
    python -B r3_binary.py
    python -B r3_replay.py
    python -B r3_square.py
    python -B r3_ladder.py
    python -B r3_centres.py
    python -B r3_report.py

The gates are isolated in-memory blocks. The packed simulator checks each x with one reproducible sampled HMR plan per block. The all-input word margin is exact for the saved integer angles. The measurement checks do not prove every combination of outcomes. No WSL, full circuit file, official full-circuit verification, Kaggle submission or change to an experiment directory was made. The Round 3 receipts record process peak working sets. All were below 350 MB.
