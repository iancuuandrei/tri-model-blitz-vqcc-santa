# Optimal integer margin for this circuit's 33 rotation signals

The Q36 generator attains **62,523,662 units of 2⁻⁶⁴ turns** of minimum absolute slack. A rational upper bound of **133,274,063,867,181 / 2,131,578** has exactly that floor. This is a result for the 33 fixed Boolean observations in this generator, allowing arbitrary complements, arbitrary integer angles, a free constant phase and even an arbitrary T-grid shift per input. It does not bound the best possible result of changing the arithmetic or the routing.

## Construction

Set M = 2⁶⁴ and D = M/8. The 26 low weights before fitting are 2^(28+j) for j from 0 to 25. Seven high weights are 2^(54+j) − 2^(28+j) for j from 0 to 6. The subtraction prevents counting the low copy of a bit twice when it has wrapped around the ring. There are also three high positions with a direct T and Clifford phases.

Number the fine signals by these weights, independently of the order of the routing walk. Let a_j be the original signal, and w_j the fitted coefficient. Complement all but indices 0, 1, 2 and 7. A complemented signal contributes −w_j(1−a_j). Apply S to the constant one, and invert T on the complement of the original T control p. Their phase is 2D − D(1−p) = D + Dp. The total phase relative to the original direct T is then

    Σ_j w_j a_j + D − Σ_{j complemented} w_j.

The last two terms realize **9,305,530 units** of free bias. The corresponding charge for 33 fine rotations is **235.43189559466822 Toffoli equivalents**, with 0.25 more for the single direct T. The same orientation implements both widths. The uncomplemented baseline's margin was 62,487,110. The calibrated gain is small at this precision. The previous Q39 optimum does not transfer to this set of features.

The baseline and the signed orientation are recorded in [the reference fit](analysis/angles_0132n.json) and [the final coefficients](analysis/oriented135.json). The search compares the free-offset minimax fit to attainable complement sums, then refits in each selected orientation. The proof below applies independently of how those orientations were selected.

## Why wrapping cannot improve the bound

Use the zero-outcome transcript, which a correct implementation must handle. The phase check is in integer units. For each legal input x let e_x be its signed error and T_x its tolerance, computed with integer square roots. The design matrix A contains the 33 positive-orientation Boolean observations and one constant column. A candidate with the same basis satisfies

    A_x Δ ≡ e'_x − e_x  (mod D).

The modulus allows every input to receive an arbitrary multiple of one T step. The [certificate](analysis/angle_certificate.json) contains 34 legal observations I and an integer matrix B such that B A_I = identity. The largest absolute entry of B is 11. Multiplying the congruence by B shows that the integer vector δ = B(e'_I − e_I) represents Δ modulo D. For any feasible candidate,

    Σ_j |δ_j| ≤ Σ_{ji} |B_ji| · (T_i + |e_i|) = 999,546,772,400.

Here max_x T_x = 2⁴⁰. Therefore |A_x δ − (e'_x − e_x)| is bounded by 999,546,772,400 + 2⁴¹, strictly less than D/2. Being a multiple of D, it vanishes. A single ordinary linear system suffices for all feasible integer coefficients.

## Exact witness

For each sign σ in {−1,+1} and input x the margin m must obey

    m + σ A_x δ ≤ T_x − σ e_x.

The file lists triples (x, σ, λ) with strictly positive integer weights whose weighted sum cancels every free column including the constant. Summing the inequalities gives the stated rational upper bound. Integer feasibility at its floor is checked on every x. The report's optimizing input is 2,736. The worst relative error occurs at a different input because T_x depends on x.

Removing a rotation from this basis requires its coefficient to lie on the grid D times an integer. The original positive coefficients lie strictly between 0 and D. The 66 additional witnesses fix each coefficient at each adjacent grid point, leaving the others free. Their largest upper floor is −21,856,809. A farther feasible grid point would imply a feasible adjacent one by convexity along the segment from the present feasible coefficients. Consequently all 33 fine rotations are necessary in this basis.

## Recheck

Run `python -B certificate.py` against the generated Q36 text. It checks the integer inverse and the rational witnesses directly on their input rows. The [check report](analysis/angle_proof_check.json) covers 67 witnesses with 533 distinct supporting inputs. Running `python -B certificate.py --build` also simulates the full domain and reconstructs the witnesses with HiGHS. The fusion build preserves the parent generator's 33 numerical observations. Its witness coefficients were retained, checked against the new circuit and bound to the new instruction positions and digest. The certificate pertains only to the continued-root variant.

