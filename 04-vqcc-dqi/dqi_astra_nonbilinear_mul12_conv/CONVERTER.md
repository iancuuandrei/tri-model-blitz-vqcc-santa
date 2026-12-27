# Converter accounting and algebra

The source compiler exposes a 36-word locator D and a 35-word numerator N. With 12-bit words this is 852 wires. The other 13 live wires bring the input to 865. Every stage in this study uses at most the original 24 temporary qubits. Q remains 889.

The arithmetic uses the polynomial basis of K with modulus 0x1053 and the quadratic extension \(L=K[\theta]/(\theta^2+\theta+2048)\). Let D be written \(B(X)^2+XA(X)^2\); \(D'=A^2\). The odd derivative formula is already a free binary-linear extraction and square root. The packed solve constructs the scan numerator C satisfying \(A^2 C=P^2 N\bmod D\), with P the product of the public quadratic places. The conversion and inverse must also restore all scratch and the phases of all measurements.

## Ordered gate ledger

The complete ordered ledgers are in ops70.csv for the reference and ops67.csv for this build. Each row records a half-open interval of nonlinear-gate ordinals, first and last actual KMB opcodes, CCX, CCZ, guarded and static counts. Slot and operation names are reconstructed from the selected generator schedule. The checks reconcile every row with the physical opcode and condition streams. The compiler trace in events.json records call paths and live widths *before* the 312-T replacement of the eight forward terminal jets. The source hooks give 42,768 and 47,755 raw Toffolis. Forward jets drop from 336 to 297 per cell. The 47 further static savings in the inherited lowering occur in terminal_return, outside this converter.

| Section | Reference forward | New forward | Reference return | New return |
|---|---:|---:|---:|---:|
| Border including q and the last two products | 2,201 | 2,156 | 2,352 | 2,307 |
| Degree 17 | 6,717 | 6,717 | 6,821 | 6,821 |
| Degree 15 | 6,107 | 6,107 | 6,211 | 6,211 |
| Degree 13 | 5,497 | 5,497 | 5,601 | 5,601 |
| Degree 11 | 4,887 | 4,887 | 4,991 | 4,991 |
| Degree 9 | 4,254 | 4,254 | 4,358 | 4,358 |
| Degree 7 | 3,558 | 3,558 | 3,662 | 3,662 |
| Degree 5 | 2,856 | 2,856 | 2,960 | 2,960 |
| Degree 3 | 1,956 | 1,956 | 2,060 | 2,060 |
| Centre including scalar | 2,047 | 2,047 | 2,139 | 2,139 |
| Eight terminal jets | 2,376 | 2,376 | 6,600 | 6,600 |
| **Total** | **42,456** | **42,411** | **47,755** | **47,710** |

The 822 conditional return gates consist of two 151-gate scalar branches, 16 guarded 19-gate child repayments and eight 27-gate inverse phases. A measured AND with both controls still present needs an outcome-conditioned Clifford CZ correction and costs zero *additional* Toffolis. A quotient or reciprocal phase may require nonlinear gates when the erased value cannot be reconstructed by a quadratic expression. The actual charged figures come from separate guard programs extracted from the two compiled circuits. Their hashes agree stage by stage. The files charges70.csv and charges67.csv give integer gate-shot counts for each mathematical operation on each of the three draws. The measured mean over the 307,200 shots accompanies each row.

## Per-frame identities

For degree n, write \(m=n-2=2d+1\) and \(p=X^2+X+\delta\). One step deflates
\[
r=(A\bmod p)/(B\bmod p),\qquad C=(A+rB)/p,\qquad
q=(B\bmod p)/(C\bmod p),\qquad E=(B+qC)/p.
\]
At the same place two right-hand sides use \(h=Y/C\bmod p\) and lower to \((Y+hC)/p\). This explains why the three reductions of E and the two payloads admit a common multiplicand. The forward and reverse passes have the same polynomial cost

\[
2(42)(m+1)+42m+\min(126m,95m+240)+
 2\,{\bf1}_{d>0}\bigl(99+\min(99d,42(2d+1))\bigr).
\]

The first term reduces C and restores it. The next two terms perform the one-way E update and the joint three-row update in opposite directions. The last term interpolates across the remaining residues. Two independent outputs each need one extension product with q. For each interpolation the baseline already takes the cheaper direct extension products for d=1,2 and the common rank-one matrix pencil for d=3 through 7. Both directions and both payloads together charge 13,200 here.

A direct division uses a 99-T adjoint, a 42-T norm, a 66-T narrow K reciprocal and two 42-T scales. At the second pivot all three words share the same 108-T norm and reciprocal. The non-polynomial forward costs per level are 291, 657, 99 and 573, totaling 1,620. The return costs 559, 291, 536 and 338, totaling 1,724. Those last two blocks include inverse-mask repayments after the old quotient has disappeared. One cannot charge a free HMR removal for a value no longer available as a quadratic in live wires.

At the centre each pair of right-hand sides uses a 154-T outer product and two 42-T sigma updates per frame. The leading scalar costs 143 forward and 235 static on return. For the terminal jets, \(U=su,\ V=sv+au\) implies \(sV+aU=s^2v\). The return already shares one reciprocal between the divisions by s and its square. The cost of each jet is \(198+198+108+168+42+27+84=825\). This includes both top trace products and a guarded inverse phase.

## Tested substitutions

* **Magnitudes and Frobenius.** A legal single error of magnitude 2 at position zero gives \(S_1=2,S_2=2,S_1^2=4\). Squaring also squares the error magnitudes. Thus binary odd-syndrome reconstruction and unweighted Newton sums do not apply. Frobenius and subfield basis changes remain free. The companion \((ab)^2\) costs no additional Toffoli. The existing \((ab,a^2 b)\) witness costs 62. These functions differ on arbitrary values.
* **Simultaneous inversion.** Two fresh K reciprocals cost 118 gates. Recovering two inverses by three 42-T multiplications and one 59-T reciprocal costs 185 even before storage or cleanup. At the recursive pivots the second denominator also depends on the first quotient. Equal denominators and the square-related terminal pair are already batched.
* **Trace restrictions.** The binary trace is bit 11. Clearing it on both arguments changes \(2048\cdot1+0\cdot0\) from 2048 to 0. The relative trace of 1 down to GF64 is 0. The 80-T projected dot and 30-T trace product therefore cannot replace the full products on the live unrestricted words. In particular the top trace is from L to K and uses two independent K components. A projection from K to GF64 drops required bits.
* **The mixed pencil.** For the same evaluation order as the reference, the rank of the concatenated unary output ANFs bounds the number of ANDs required for a separate cancellation table. All 20 triples of quadratic places, in one root orientation with t=2, were tested on both sides. At m=9,11,13,15, the minimum dimensions are 94,96,96,96. Even a table achieving each dimension would charge 1,110, 1,300, 1,484 and 1,668, respectively. Existing costs are 1,095, 1,285, 1,475 and 1,665. The measured rank bounds concern the separate-row cancellation strategy, not an unrestricted joint decomposition. The existing five GF16 places are retained there.
* **Only the paired border changes.** The two scalar corrections can be shared across the full seventeen-column border, with no pencil orbit. Both occurrences are matched in the local Apache-licensed compiler output using every operand of the old circuit, under one bijection per occurrence. Each change removes 45 unconditional CCX and 41,740 CX. No HMR, reset, predicate, register or mask is changed.

The 78,000-T converter target is still open. No cost is credited to a proposal outside the compiled circuit. These checks do not exclude alternative recurrences, alternative arithmetic over other towers, untested weight sets, or a full nonbilinear multiplier of cost below 42.
