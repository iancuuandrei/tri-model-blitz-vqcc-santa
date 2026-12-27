# Exact angle bound for the 33 fixed signals

The optimized circuit reaches **43,395,661 integer phase units of worst-case slack**. This is the largest possible integer margin when the 33 observed Boolean rotation inputs are fixed, including complements, with arbitrary angle choices, a free input-independent offset, and arbitrary extra integer multiples of one T step on each input. Within that model, all 33 fine rotations are necessary.

This result leaves open a circuit that computes different Boolean functions. It gives no minimum qubit count and no lower bound for a different arithmetic architecture.

## How the circuit realizes the offset

All quantities here use 2^-64 turns. Write M = 2^64 and D = M/8 = 2^61. One T gate contributes D on a set bit, and an S gate contributes 2D. Let a_j(x) be the value of the jth fine-rotation input on the zero measurement branch. The original V155 angles are u_j. The measured control keeps these angles.

The new emitter surrounds each fine rotation by a pair of X gates. For a fitted signed angle v_j the contribution is v_j(1 − a_j). It also applies S to a scratch wire prepared as one, restores that wire immediately, and replaces the existing T on bit p with inverse T on 1 − p. Their combined contribution is

    2D − D(1 − p) = D + Dp.

After subtracting the original direct T, the effective phase in the original coordinates is

    c + Σ_j w_j a_j(x),      w_j = −v_j,      c = D + Σ_j v_j.

For the released integer angles c is **97,426,580** units, about 5.2815 × 10^-12 turns. No extra fine rotation or direct T gate is needed. The change costs 71 elementary operations including the X pairs. It improves slack by 11.54%, reducing the synthesis charge from 238.593733 to 237.865949 Toffoli equivalents. The separate direct T adds 0.25 in both circuits.

[The angle table](analysis/polished.json) records the signed angles, the adjustments from nearest-integer rounding and the realized offset. [The emitter](oriented.py) writes exact dyadic decimals. The continuous search first reached an integer margin of 43,395,660. The final mixed-integer step allowed a change of at most one unit per angle. It used the 31 rows close enough to bind and rechecked all 3,133,452 legal inputs.

## Why modular phase does not evade the bound

Use the zero-outcome transcript, a necessary case for a circuit correct on all measurement outcomes. Let e_x and e'_x be the signed errors of the control and a hypothetical candidate, with integer tolerance T_x. For a feasible candidate, both errors lie in [−T_x,T_x]. Write A for the binary matrix with rows (a_1(x), …, a_33(x), 1). The extra column allows an arbitrary constant. A complemented bit can always be written as one minus the original bit, with its constant contribution included in that column.

For some vector Δ of effective angle changes, including the offset,

    A_x Δ ≡ e'_x − e_x   (mod D).

The congruence uses D instead of M because T and Clifford phases are integer multiples of D. It allows arbitrary such shifts separately on each input, making the bound stronger. To justify a single linear system without guessing the number of phase wraps, [unwrap_bias.json](analysis/unwrap_bias.json) gives 34 legal inputs I and an integer matrix B with B A_I = identity. The independently checked maximum absolute coefficient of B is 28. Set

    δ = B (e'_I − e_I).

Since B is integral, δ ≡ Δ modulo D coordinate by coordinate. Also

    Σ_j |δ_j| ≤ Σ_ji |B_ji| (T_i + |e_i|) = 6,669,379,487,010.

For every legal x the quantity A_x δ − (e'_x − e_x) is a multiple of D, and its magnitude is bounded by

    6,669,379,487,010 + 2^41 = 8,868,402,742,562 < D/2.

Here max_x T_x = 2^40. The multiple must be zero. Thus every feasible candidate has a representative in the ordinary, unwrapped linear system. The same calculation without the extra column uses a 33 by 33 integer inverse and gives 4,093,341,322,622 as the corresponding bound.

## Exact upper bound

For every sign s in {−1,+1} and legal input x, a margin m must satisfy

    m + s A_x δ ≤ T_x − s e_x.

HiGHS identifies a small candidate set of tight rows. Rational elimination computes integer weights λ_i ≥ 0 that cancel every free angle, so Σ_i λ_i s_i A_i = 0. Summing these inequalities bounds the margin by the exact rational number

    m ≤ Σ_i λ_i (T_i − s_i e_i) / Σ_i λ_i.

[The free-offset certificate](analysis/bias_certificate.json) gives **196,503,801,293,355 / 4,528,190 = 43,395,661.68675674…**. The official arithmetic uses integer phase units. The highest possible integer margin is 43,395,661, realized by the calibrated circuit. With no free offset the original orientation reaches the floor of 713,252,231,999,900 / 18,332,334, or 38,906,787 units.

## Why a direct 32-rotation refit fails

Every original coefficient satisfies 0 < u_j < D. Removing a fine rotation or turning it into a T or Clifford phase forces its effective coefficient onto the grid D times an integer. In the unwrapped linear system, fix coefficient j at zero and again at D, leaving the other 32 coefficients and the constant completely free. For each of those two restrictions, subtract the fixed contribution s a_j(x)(fixed − u_j) from the right-hand side and repeat the rational weighting argument.

All 66 restricted upper bounds are negative. The largest floor is −53,484,274. These two grid points bracket the feasible original coefficient. Convexity rules out any more distant grid point as well. If a more distant point were feasible, its line segment to the control would contain one of the excluded endpoints at nonnegative slack.

The result also excludes deleting multiple columns from this basis. An arbitrary new nonlinear mask, a new routing network, a different arithmetic circuit or measurement-dependent changes outside this model remain possible.

## Independent check

Run the following command at the package root with Python and NumPy.

```bash
python -B verify_math.py
```

The checker reads the hash-pinned integer-bitset simulator from the source-only archive. It imports neither the solver nor QHDL. It recomputes the target and tolerance with integer square roots, verifies restoration and scratch, and confirms the 33 complements and phase offset across all 3,133,452 inputs. It then verifies both integer inverses, all 134 rational witnesses and the attained integer margins. The recorded result is [independent_proof.json](analysis/independent_proof.json).

The unmodified Google verifier remains the scoring authority. Its measurement trials complement the exact optimization argument above.
