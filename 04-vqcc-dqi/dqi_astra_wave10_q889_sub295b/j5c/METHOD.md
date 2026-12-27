# DQI source notes

This compiler combines the low-space return arithmetic with the fused first converter cell and the terminal zero-point hoist. The converter keeps seven regular cell replacements. The other cell consumes the live ratio before that ratio is restored and settles its two changed measurement masks against actual products in the return pass. The terminal hoist replaces three 42-gate contributions in each direction with one 42-gate contribution in the corresponding extractor. A shared two-scalar border over five linear and three quadratic places costs 1,173 gates in each direction. The classical comparator retains the XOR until the swap decision. Its output order and tie rule are unchanged.

The exact production costs are recalculated by audit_calls.py and reconciled with the final binary. The stage markers assign the new hoist product to extraction. A comparison of only the two terminal rows overstates the saving by 84. The level-zero fusion reduces the post-pass converter by 405. Moving the terminal products saves 168 across both directions. The mixed border saves 90 across both directions. Together these remove 663 static gates from the 329,927-gate starting point before any scan changes.

## Why the return consumes a quotient

The incoming polynomial satisfies Y = qN + PD, where q is an irreducible quadratic and P is linear. At a root alpha, the two-component head is P(alpha) = Y(alpha) / D(alpha) in GF(2^24). A scalar inverse on 12 bits covers one subfield. All 24 output bits are needed by the next point products, and the same head is used again by the terminal and extraction returns. A classically selected phase can settle the old measurement without changing Y(alpha). That would leave the wrong control word.

The component harness measures the distinction. A 59-gate scalar inverse with a free masked product phase and a 27-gate inverse cleanup uses 86 static gates and 24 helpers. On the full extension, the 220-gate phase preserves the product. In 24,576 round trips it settled every phase and failed to restore 24,570 values. The ordinary 360-gate reversal and the deployed 340-gate reversal restore every tested value and phase using 24 helpers. Keeping an extra three-bit child reduces the latter to 339 gates but needs 27 helpers at the quarter products. The corresponding decoder peak would be 892. These experiments include the zero-source and zero-target extension. A nonzero target with a zero source cannot in general be restored.

Each deployed closing pays 99 gates for the conjugate product, 42 for the norm, 84 for two conjugate scales, 15 for the subfield norm, 21 for its inverse, 60 for four quarter scales and 15 for the recovered subfield norm. A four-gate phase applies unless the measured six-bit mask is zero. The static total is 340. The 33 closings cost 11,220 static gates. There are also 594 ordinary 42-gate point products in the return. Forward synthesis has 660 such products, so the static premium is 8,448. The nominal 11,220 is not a set of independently removable phase corrections.

A single nonzero GF(4096) projective scale cannot normalize all extension-field pivots. For example, take D = 1 + theta and P = theta. None of the 4,095 possible nonzero base-field scales turns PD into P. At a repeated root, consecutive denominators can be D and 1. The next denominator generally depends on the just-recovered polynomial. Even when two base-field inverse requests are simultaneously available, ordinary batching uses 59 + 3 times 42 gates against two independent 59-gate inversions before any cleanup. These examples exclude those particular substitutions. They do not prove a global lower bound.

## Bounded searches

The routine half_search.py keeps the standard first GF(8) half scale. It enumerates all 1,395 possible three-dimensional binary projections of the old six-bit input that could be retained. The other signals are the scaled first half and the reciprocal norm. Of the 512 injective choices, 64 support quadratic expressions for the required remaining half. For each of those, the sum of the minimum half-ranks of the seven nonzero output polar forms exceeds 20. A single AND adds at most one to each of the four output combinations that use it, so five ANDs cannot suffice in this restricted second layer.

The independent layout_cut.py checks all 1,024 subsets of the final ten products of the supplied 19-AND inverse. The fixed schedule that first makes the norm and inverts its three bits has a cut rank of 15, with 12 wires available. This rank counts linear combinations of remaining controls, partial outputs and the retained child on all 64 inputs. Changing the factorization or recomputing signals could change this constraint. The archived experiments make no claim of general optimality.


## Trace checks on the Chien scan

The streaming trace scanner uses 14 parity accumulators alongside the 10-qubit ladder. The polynomial D cubed has degree at most 105. Each chosen relation is checked by computing the sums of powers from 0 through 105 over its support. At the endpoint the accumulated trace and four local products give the fifth product required by the zero test. A total of 227 checks touch 4,024 of the 4,026 cells. The static saving is 227. A touched point with a zero mask still pays for five first-layer products, so the exact charged saving is 227 minus five times the number of such points on that shot. The other cells retain the original mask guard.


## Direct observation

The stock simulator captured the 33 actual head restorations on 4,608 fixed-weight shots. The separate scalar-gauge audit tests collinearity in the quadratic extension. In 119,296 nonzero cases a base-field scale mapped the product to the restored head in only 29. Of 57,344 adjacent same-root pairs with both pivots nonzero, exactly 17 were base-field multiples and none had equal pivots. These are counts from the diagnostic distribution. See SERVICE_BOUND.md for the restrictions of the independent 206-gate bound.
