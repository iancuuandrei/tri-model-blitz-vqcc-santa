# Why the correction matters more than one rotation

The lowest rotation can be dropped on a different arithmetic word. In this experiment a fifth-order correction reaches **224.5459001 rotation equivalents with 32 arbitrary rotations**. This figure prices the phase rotations only. The circuit still needs a practical reversible implementation of that correction and the associated scale storage.

## Three full-domain angle checks

The margin is the least remaining phase tolerance in units of 2⁻⁶⁴ turn. The feasible margins in the first and third rows come from exact evaluation of integer angles. The second row evaluates the best rounded trial from a failing LP. Upper bounds are computed with rational arithmetic from explicitly weighted input constraints.

| Word and controls | Observed integer margin | Local LP upper bound | Rotation equivalents |
|---|---:|---:|---:|
| Emitted Δ/d word, 33 | 48,661,761 | 48,661,762.139 | 237.102551 |
| Same word without the lowest control, 32 | −57,713,194 | −57,713,191.092 | infeasible |
| Fifth-order arithmetic word, 32 | 108,335,955 | 108,335,957.458 | 224.545900 |

[33-control dual](analysis/dual_encoded33.json) · [32-control exclusion](analysis/dual_encoded32.json) · [Dense correction dual](analysis/dual_dense32.json) · [Checker](dual_audit.py)

For each row x, let e(x) be the signed error of the reference vector, a(x) its binary rotation masks and τ(x) its tolerance. Any improvement δ in the same choice of phase wrap must obey

    t + s(x) a(x) · δ ≤ τ(x) − s(x) e(x)

for both signs. The checker selects s(x) = sign(e(x)) on a small active set. Rational weights w(x) ≥ 0 sum to one and satisfy Σ w(x)s(x)a(x) = 0. Multiplying and adding the inequalities therefore bounds t by the exact weighted average of the recorded slacks. The negative bound for the 32-control deletion uses 26 witnesses. It excludes refitting this fixed set of controls in the stated local phase chart. It says nothing about different arithmetic, masks or other phase wraps.

## Denser arithmetic

Let z = P/2²⁵. The best tested polynomial with all quotient bits retained sets

    C = round(2²⁷ · (3z²/8 + 5z³/16 + 35z⁴/128 + 63z⁵/256) + 3)
    U = 2P + C.

The rounded map is strictly increasing on the complete signed 19-bit P range. Its values on legal x fit the required signed 20-bit field. The independent [integer audit](src/angle_audit.py) evaluates the dyadic polynomial using integer numerators, then checks the 32 finite angle words against all legal x. The maximum observed error fraction is 0.9970358711 at x=905. The smallest absolute slack occurs at x=1,818,153. The [isolated gate test](src/phase32.py) checks all 3,133,452 words through the actual four-lane router with randomized HMR and dirty-wire values. It restores every input wire and leaves no measurement sign. The isolated router costs 179 expected Toffolis and one direct T, in addition to the rotation charge.

[Search results with angle vectors](work/precision5.json) · [Integer audit](work/exact_phase.json) · [Gate test](work/lane32.json)

The fifth-order test uses the arithmetic model to prepare Y and k. It omits a reversible producer of U and its inverse. In particular it does not pay for moving scale information through that alternate transform. The full circuits in this release use the tested 33-angle variant. Simply saving the difference in rotation charges would change the Q36 cost by about 452 points, far less than the measured deficit.

## Rechecking the earlier 32-angle proposal

The S=(16,15) paired model at five guard positions, with scale steering and the two cyclic low groups, achieves a margin of 61,920,263 at offset zero in the all-input check without a free intercept. This costs 228.161388 rotation equivalents. Leaving the low positions zero with the same steering fails. Four guard positions also fail on this cyclic basis at the tested offsets. The results are conditional on the precise signal convention in [rotated.py](src/rotated.py). They neither reproduce nor disprove a different circuit with other masks.

[Five positions](work/rotated5_1.json) · [Four positions](work/rotated4_1.json) · [Zero low positions](work/dense5_1.json)

