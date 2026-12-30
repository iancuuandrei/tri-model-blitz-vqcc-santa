# Shift selectors and a direct signed-remainder phase

**No sub-58,000 candidate in either tested family.** The most generous lower bound for the second family is **58,032.21** at Q36. This is a restricted-family result, with no new KMB and no salt runs. It cannot exclude a different factorization or a joint change to the preceding arithmetic.

## Control and budget

I checked the SHA-256 of chair/fusion36 against 117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2. Its ledger gives A=1422, Q=36, 33 arbitrary rotations and one T. My numerical replay of all 3,133,452 legal inputs reproduced the 38,669,880 tick margin and hence the baseline price 238.8844426 and expected score 59,791.83993. These are control figures. The experiments use that arithmetic as an interface.

For n general rotations and margin M in ticks, the price excluding direct T is

    R(n,M) = n/4 [0.56 log2(2^64 n / (pi M)) + 5.3].

At the control price the 101.5-product routing block has to fall below 51.72667. Dropping all nine FOLD_K products would raise that budget to 60.72667. The other END costs are digit creation 7, class decoding 9.5 and digit restoration 13.5. The benchmark charges quantum products on execution regardless of how few x values satisfy a quantum control.

## 1. One bilinear layer with streamed phase digits

Grant arbitrary scale functions, arbitrary affine combinations of y and fanout via XOR for free. Each new mixed product has form f(k) times an affine form on the original data. It contributes at most one rank-one matrix indexed by scale versus data after quotienting out free functions of y or k alone. A clean product can be measured by HMR and repaired with a conditioned CZ if both factors still exist. I grant that repair and every other cleanup for free. The first test permits unlimited fanout and storage. The second limits *live mixed directions*, including any hidden in borrowed data wires.

* Legal y has full affine dimension 25 for each k from 0 to 8. Only k=9 drops to 11, on 12 rows. All bounds below omit that last class completely. The witnesses are in rank.json.
* For zero padding, any nonzero sum of the eight shifts relative to k=0 has column rank 25. This is multiplication of a degree-at-most-24 polynomial by a nonzero polynomial of degree at most eight, without truncation. Thus the product control vectors give a binary code of dimension eight and distance at least 25. The Griesmer bound is 54 products even with unlimited fanout, above the 51.73 fixed-price budget. This test assumes the same phase charge.
* Allow arbitrary padding below k. Across k=0..8 every nonempty XOR of the 18 physical selectors j=8..25 has matrix rank eight modulo free forms. I checked all 262,143 combinations. In fact the lowest included bit j gives distinct pivots j-k, with the k=0 row constant when j=25.
* If only B mixed directions survive across a cut, the preceding emitted selector already occupies one. In a block of l subsequent independent emissions, at least l-B+1 independent combinations cancel the incoming state after allowing addition of the preceding selector. All nonzero combinations have rank at least eight. Their coefficients on the newly generated rank-one terms therefore form a binary code of distance at least eight. Sum Griesmer bounds on disjoint blocks, optimizing block lengths. The first block has no incoming mixed state. For B=2 one gets 76 products just for the interior, implying 58,873.84 at fixed price or 58,549.84 even with FOLD_K free. B=3 gives 60, B=4 gives 50. These last cases require a separate construction.

The bound permits basis changes spanning those 18 interior directions. Cascaded products with mixed operands, in-place operations that store more mixed directions and selectors conveying a different real-valued basis can evade it. Two visibly free qubits alone do not prove B=2.

## 2. Remove all seven BM_TAIL steps and directly phase the signed remainder

Let d=2q+1, z=2^27+U' with the actual tapped low bit. Put v=z mod (2d)-d and H=2 floor(z/(2d))+[v>=0]. The entire domain satisfies H=y>>7. I checked v on the live source tape just before BM_TAIL on 24,096 rows, zero differences. Keep 26 physical high selectors for H shifted by k+7 in positions 7..32, with zero padding, plus the direct top angles. Test both dyadic high coefficients and the corresponding fitted fusion36 coefficients. The new low phase may use **any parity of q and v**, selected differently per k, with arbitrary q,k-only bias and signs. At k=1 I even permit independent angle choices. A joint nonlinear selector or a low term depending on additional H bits is outside this test.

Use k=1 and -256<=v<=255. The signed ten-bit v has two identical top bits here. The nine independent bits t=v mod 512 and seven q bits give 65,536 cells, 65,514 occupied by 524,399 legal rows. Intersect their exact tick intervals [L,U] after subtracting the high contribution. No interpolation at the 22 missing cells is needed.

For each q choose t_i(q)=a_i dot q XOR c_i and also its complement. Summing the pair differences over all 128 q cancels every even-weight t parity and the bias. An odd-weight parity with masks b on t and h on q also cancels unless XOR of a_i over b equals h. To avoid s such equalities, select a_i from i=8 down to 0. Each equality forbids at most one mask when its last variable is assigned. Taking the first legal mask in a prescribed per-bit ordering gives zero-based ranks p_i with sum at most s. All 512 polarities c preserve the cancellations and at most 44 hit holes.

Consequently any s-rotation solution requires a rank tuple for which every hole-free polarity satisfies

    sum_q [ L(q,t(q)) - U(q,511 XOR t(q)) ] <= -256 M.

This is also valid modulo a turn. Free direct T, Clifford and HMR signs give multiples of 2^61 ticks. Each occupied endpoint has absolute value below 2^39, so the sum over 256 endpoints cannot reach a nonzero such multiple.

dual.py ranks masks by absolute Walsh correlation with a linear reference. search.cpp minimizes the maximum witness over tuples of total rank <=s. Its exact pruning adds the minimum remaining correlation cost from a small dynamic program to the pointwise minimum residual given the high bits. A high polarity used for pruning excludes every possible missing completion. At leaves it tests all allowed polarities. budget.py independently rechecks every reported extremal tuple and its 512 polarities. The signed witness is positive through s=25 for both high bases. At s=26, M is at most 32,956,615 dyadic or 33,684,036 fitted. For s>=32 the minimum occupied half-width alone suffices.

### Full circuit floor

Delete END (131.5), BM_TAIL (35 forward + 40.75 reverse) and FOLD_K (9) entirely from the control. That leaves 1205.75 products in the unchanged prefix and its adjoint. Give the new block the physical cut, H, v and every q,k-dependent Boolean function for free. Differencing within (q,k) groups, adding the 26 high selectors increases GF(2) rank from 27 to 51. A fixed measurement transcript needs at least 24 products to expose them as wires. CCX or CSWAP can add at most one new direction, while XOR, measurements and phase signs add none. The 51 witness pairs and full budget are in budget.json.

| High basis | Low fine count | Total fine | Phase lower bound | Q36 score floor |
|---|---:|---:|---:|---:|
| Dyadic | 26 | 52 | 382.4851 | 58,040.46 |
| Fitted | 26 | 52 | 382.2558 | 58,032.21 |
| Fitted | 27 | 53 | 389.4970 | 58,292.89 |
| Fitted | 28 | 54 | 387.0610 | 58,205.19 |
| Fitted | >=32 | >=58 | 397.1920 | 58,569.91 |

The minimum over all counts is 36 times (1229.75 + 382.2558203). Keeping the ledger charges for digits, class, FOLD_K and one T raises the fitted floor to 59,445.21. The lower bound grants free fanout, scratch, low routing, exceptional corrections outside the witness subset, inverse rewiring and HMR sign repayment. No admissible extra rotations are omitted from the lower-bound calculation. No actual reversible schedule for the replacement was assumed. A changed adjoint that saves work inside the retained prefix would change the budget.

### Reproduction and next test

Run this in PowerShell in this directory with the sibling fusion36 source and its vendor folder available. Python requires NumPy and g++ must be on PATH.

    .\run.ps1 -Python D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe

rank.json and cut.json capture the first test and full control check. dyadic.csv and fitted.csv record the integer searches, including nonfeasible supports. budget.json contains both scores and rank witnesses. The CSV margin column uses integer division toward zero on negative entries. A positive witness sum alone excludes those entries.

The next test worth trying is a shared nonlinear selector coupling a leading H digit with the signed remainder, allowing a coarse rotation to carry part of the low correction. This breaks the parity cancellation argument. It must still repay the high selector and its measurement sign at Q36. No gain from that untested change is counted.
