# DQI #67 implementation notes

## The two terminal quotient phases

The forward seed has two scale groups, called F4 and F8 in the reference. On return F8 and the earlier reverse F10 operation use the same field word. The old code first forms u = inv0(z), measures z and scales two pairs of words at different times by u. Each pair pays 59 T for a quotient phase whenever its measurement masks are nonzero. An additional 27 T branch handles an all-zero set of numerator masks with a nonzero inverse mask. The F4 return has one four-word group and its own fallback.

Write K = GF(4096), k = GF(64), and let a bar denote the quadratic conjugation of K over k. Put n = z·bar(z). Then

    z = bar(u) n
    N(u) = inv0(n)
    n = inv0(N(u)).

All three identities hold at zero. The terminal scale operation needs z to be a unit when it destroys an arbitrary target. The tests include the admitted zero case with zero targets. Every recovery of an inverse sign uses the zero-safe identities above.

The 22 free qubits at the first return are just enough. Keep n and four linear coordinates Lz. At the second return the same method fits with one extra qubit to spare.

1. Compute the existing norm and five raw coordinates with 15 products. The existing reduced17 produces v = inv0(n) with 11 added wires. The norm, raw bits and expansion together use 22.
2. Write the twelve output directions in the basis starting with the five raw columns. Process the native 25 product terms in order 0 through 9, then 11, 12, 10, 13, 14 and 15 through 24. After twelve products the raw and accumulated columns have rank ten. The remaining source controls also span ten of the twelve original coordinates. The two missing affine output components lie in that same ten-dimensional space. The plan checks each of these containments over GF(2).
3. Measure the two unused input coordinates and use the freed wires for the last two accumulators. The second group of thirteen products completes u. Erase v using N(u) and pay the two old signs by z = bar(u) n. Retire six further z coordinates in the same way. The ten retained wires leave twelve for a scale. No old coordinate is interpreted as clean before measurement.
4. Let G be four independent columns from two GF(4) places among the two 15-term component products for bar(u) n. Choose L from the ten surviving coordinates with LG = I. Then z = G Lz + (I + GL) bar(u) n. Six product columns vanish under this projection. For each of the remaining 24 columns, one temporary AND controls the binary phase from all current target words together. The coefficients are classical functions of their HMR masks. Del-AND repays the temporary. The four live linear terms cost zero T. Every consumed word w has become w·u, so its original measurement phase is paid by z·(w·u).
5. Measure the four retained coordinates and pay them using u,n. Measure n in the tower basis. Compute N(u) in 15 T, use the existing masked four-T inverse trace, and erase N(u) against u. This last phase has exact mean 3.9375 T for a fresh six-bit mask.

The F8/F10 arithmetic excluding swaps costs 57 + 168 + 2·24 + 15 + 4 = 292 static T. The F4 arithmetic costs 268. Their mean charges are 291.9375 and 267.9375 T. The old static charges were 370 and 311. Their combined expected saving is just over 67 T. The all-zero fallback branches are rare and contribute almost no mean. The replacement makes no change to the standalone six-bit inverse.

## Escrow, class bits and ripple

For the selected reverse escrow, let A be (D0 + D1, D2 + 2048 D1) and let X,Y be heads 17 and 19. The old transformation when selected is (A,X,Y) ↦ (X,A+X+Y,A+X). The three controlled shears A += Y, X += A, (A,Y) += (X,X) implement it in 72 T. Conjugate the last write by a CNOT from A to Y. Use the same linear fanout principle on the terminal class correction. Adding h·D2 to D1 and h·2048·D2 to D0 costs 12 T in each direction.

On return, compute z18 before the class flags. Compute s0 = [d0 = 0] once, then h = s0 AND [d1 = 0]. The escrow leaves both d words intact. Keep z18 through the dependent division and the seven swaps preceding slot 17. The later head-18 test becomes a wire reuse, including payment of the forward mask. The final slot 15 retains the original ladder. A 20-helper ladder forms two disjoint three-literal products, removes the two internal pairs, then tests the remaining 20 factors. Each stored triple is X-measured and its sign is paid by a CCZ only on outcome one. The cost is 23 unconditional plus two conditional T. An exhaustive 2^24-input simulation includes dirty target bits.

## Joint S2 experiments

For consecutive slots of one quadratic f = x² + x + κ, use A = fN + PD and Y = fD + QA. The two input heads are affine over GF(4096). Lowercase variables are values at the selected root. A prime is the formal derivative, so f' = 1. In the native quadratic basis the high half of q is Q'. Thus

    y = q a
    d = Y' + q A' + Q' a
    n = N(a), g = y bar(a)
    B = n Y' + g A' + high(g) a = n d
    h = N(B), t = inv0(n h)
    q = g h t, p = a bar(B) n² t.

The two heads now use one base-field reciprocal. The script pair67_trial.py evaluates both actual polynomial steps and their derivatives on the 16 scheduled repeated nodes. The 65,536 test inputs have nonzero denominators. A separate chart maps d to inv0(bar(d)) and a to bar(d) a, with N(d) as the common scale. Both round trips work. Of the 65,536 pairs only one has equal denominators and 17 have equal norms. The high field coordinate is essential. For an invertible linear fractional change with nonzero denominator slope c, the new denominator vanishes at p = d0/c. The script checks all 4,095 possible nonzero slopes with normalized constant d0 = 1. A zero constant moves the pole to the permitted zero head.

The explicit paired schedule pays 99, 42, 267, 42, 42, 57, 42, 84, 42, 99 and 84 for its successive operations. This is 900 T even granting free cleanup, beside the unchanged off-root interpolation work. Storing n, g and B in separate temporary registers costs 60 wires at an entry of 865, before the reciprocal. The 925 figure applies to that schedule. In-place recoding would need a different schedule. An ordinary batch of k independent twelve-bit reciprocals pays 57 + 3·42·(k−1) against 57k with these kernels. It also needs the later denominator, which depends on the earlier returned head. None of these comparisons bounds arbitrary joint nonlinear algorithms.

## Shared-scalar terminal products

For the two simultaneous updates at a terminal evaluation, consider an 11-term bilinear algorithm for multiplying two GF(8) elements by a common GF(8) element. Each nonzero scalar slice is an invertible six-by-six matrix. The seven slice weights therefore total at least 42 and exactly 44 with 11 terms. Their parities form a linear function, with either zero or four odd weights. This forces six weights of six and one of eight. Rotate the exceptional scalar to 4 by field scaling. Inverting the binary incidence sums gives multiplicity one on scalar masks 1,2,3 and two on masks 4,5,6,7.

Let I,T,Z act by 1,2,4. The three pairs (1,5), (2,6), (3,7) have rank-three sums X,Y,R because X+R = I and Y+R = T. The first equation makes R a projection with image V and kernel U. The second makes R T^−1 R = R, hence U = (I+T^−1)V. The direct sum excludes a GF(8) line for V. Choose two GF(8)-independent vectors in V as the module basis. This leaves 15 binary subspaces to examine, of which six meet the direct-sum condition. Each rank-three sum splits into rank one and rank two in 28 ways. Enumerating all 131,712 normalized splits leaves residual rank at least four for the last two products. This excludes 11 in the stated shared-scalar bilinear model only. The original implementation uses two six-term products per GF(8) place.

## Reproduction and merging

The core diff is relative to the root of #55-Clean source.zip. It adds terminal67.py and test_terminal67.py and touches the terminal, the ripple handoff in confluent_ext.py and the component census. The separate standalone_accounting.diff updates only the single-candidate metadata and the regression list, including SOURCES.sha256. Apply that companion only on an otherwise unchanged #55 plus the core diff. A combined build must recompute its own manifest, resource assertions, binary digest and expected operation counts. The old rebuild.ps1 compares final bytes to the immutable #55 digest. It remains a baseline reproduction check. No candidate binary digest was manufactured.

The arithmetic expects the #55 GF64 lift and field representation, 22 temporary qubits for F8 and the original physical head order at the ripple. In a combined branch reconcile the phase17 census by subtracting three old terminal calls and the legacy ripple22 census by subtracting eight calls. Narrow reciprocal calls are unchanged. The two direct uses of reduced17 replace two dispatcher calls. The new terminal raw costs are 6,377 and 7,268. Reprice the terminal postpasses on the merged layout. This work has no edits to the S1 cells, synthesis arithmetic, converter or scan.

The scripts in the workspace operate on src/ and patched/ expanded with provision.py from the supplied archive. The repeatable run uses replay67.sh inside WSL with the specified Python and official data directory. It only uses the unmodified simulator and local arithmetic source. The raw full runs stream the physical gates and check syndromes, scratch, classical masks and the exact MBUC phase. Simulator-private del-AND masks are placed above the persistent register range. No wire-count claim for a serialized classical register file is inferred from this diagnostic layout. The 51,200-shot checks omit converter and scan to isolate the key round trip. They test HMR phase zero independently of classical MBUC data.
