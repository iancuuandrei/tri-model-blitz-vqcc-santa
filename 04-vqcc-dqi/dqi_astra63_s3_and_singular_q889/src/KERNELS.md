# Reversible reciprocal kernels for the 889-qubit DQI circuit

This distribution starts from the source archive with SHA-256 bbdf6669480f3d0598711ab3cb34d77efe8c9527bd897b15bd84229e283ca53d. The base emitted 327,918 static three-qubit gates. The replacement emits 327,673, with unchanged width. All counts below use one unit per CCX, CCZ or quantum CSWAP. A conditioned CZ acting on two qubits is free in this metric.

## Six available work qubits

Write x = a + hb over GF(8) with h² = h + 5. The small field uses t³ = t + 1 and the six-bit polynomial basis uses modulus 0x43. Put N = a² + ab + 5 b² and w = inv0(N). Then inv0(x) has coordinates ((a+b)w,bw). The identity also holds at zero.

For two GF(8) elements treated as quadratic polynomials, reconstruct the degree-four product from 0, 1, infinity and the irreducible place t²+t+1. A polynomial in the kernel would have degree at most three and at least four roots counted by degree. The three binary multiplication masks are 1, 7, 4 and their field-valued output weights are 2, 5, 4. At the degree-two place the two projections are 5, 6, with weights 6, 7.

In the local GF(4) place, first change (A,B) to (A,αA+B), with α²=α+1. The five-product identity from neon_kernels.py and its output change now put the residual quadratic entirely in the first half. With L_j the binary parity of x under mask j, the residual bit is

    r = L_5 L_51 + L_6 L_46.

The two corrected scale outputs also need the identical binary linear column list (1,6,7) applied separately to a and b. The six norm products were selected by enumerating the six-product spans of N and retaining one that contains r modulo linear functions. In packed notation (left mask, right mask, output mask) they are

    (3,29,15)  (5,43,9)  (7,56,5)  (6,51,14)  (1,8,2)  (4,32,4).

The linear input columns (15,2,14,5,2,3) complete N + 8r. The norm uses a four-qubit register. Invert its three low bits in place using three Toffolis. During this step the deferred call retains the existing fused zero-predicate hook, which may allocate one additional qubit. The later retained-child call has no zero-predicate obligation. It uses the original three-bit inversion directly.

Allocate two further clean wires and join them to r. Five scale products into this register consume all remaining uses of a. Record the three old a bits by HMR after an exchange. The resulting three clean wires hold the second output. The six remaining products can read b and w and update both halves. In particular two of the mixed products also toggle the first half. Exchange the second output with b and HMR the old b. A CNOT layer adds the high half to the low half. These are the exact LO and HI lists in inverse20.py. The cost is 6 + 3 + 5 + 6 = 20, including cleanup. The input masks are repaid from the unchanged parent halves or an input copy. The child w equals the norm of the answer and erases by HMR with linear and quadratic phases. When explicitly retained, it pays the inverse mask in phase6.py before its three-bit inversion and final norm erasure. This reduces the whole quotient-phase cost from 79 to 77. No additional qubits or phase corrections remain outstanding.

## Retiring the retained child with two Toffolis

At the end of fourteen quotient phases and two terminal operations the live child is the reciprocal of the three-bit norm of the six-bit parent. The parent is still intact. Normally three transpositions restore the norm and a quadratic HMR payment erases it. The first two transpositions are unchanged. In the linear chart of the last transposition, the third step is a Toffoli with possibly negated controls. Let the input wires be t, u and v. Measure t into m first. The sign m·t becomes m·(t + (u+e)(v+f)) by applying CZ on the two offset controls conditioned on m. Here e and f are the known offsets of that transposition. The constant offset on t cancels before and after the transposition. Restore and measure the control wires. The three recorded masks now act exactly as if the last Toffoli had happened. Transpose the linear chart onto the masks and pay the quadratic norm against the parent. There are two CCX and no other charged operation. The last measurement never feeds a later value computation. This optimization is confined to the final erasure. The inverse value path still pays all three transpositions.

## Ten available qubits in an intermediate build

The 19-AND formula comes from the existing gf64_layout.json. The change is its reversible schedule. In the coordinate system of inverse19.geometry, only product indices 8 and 3 consume any auxiliary raw-coordinate inputs. Evaluate product 8 into one extra bit. Raw coordinate 3 now has no remaining linear or nonlinear use. Its HMR phase is a sum of six known quadratic functions of the intact input. Reuse its wire for product 3. The raw register and extra bit now represent (R0,R1,R2,P3,R4,R5,P8). The six columns of the original reconstruction together with the new products give the seven output masks 13, 51, 41, 55, 1, 2, 37. Completing those six rows with the R0 functional gives an invertible seven-wire CNOT network. Measure R0 with its own quadratic correction. Finish the remaining eight products and the original linear maps. The workspace holds six raw qubits, three reciprocal-norm bits and one temporary. The original source-preserving version required 13 qubits in addition to the source.

## A 13-wire GF(4096) reciprocal

Twenty-eight calls have thirteen available work bits when starting the twelve-bit inversion. For these, lift64.py uses the same local GF(4) change of variables at one of the five evaluation places of the GF(64) product. Choose the place by minimizing the sum of the three output-mask Hamming weights. Let A0,A1,B0,B1 be the local bits and A2=A0+A1, B2=B0+B1. Replace the three ordinary products by

    X0 = A0(B0+A1)
    X1 = A1(B1+A0)
    X2 = A2(B2+A0).

The two product coefficients become X0+X1 and X1+X2+A0. The additional bit r=X0+X1+X2+A1 equals the off-diagonal term of (A,αA+B). This follows by expanding the three products and using the Boolean relation A0²=A0. The six norm bits and r use seven wires and the child uses another six. After inverting the child, extend the raw bit to the first output register and apply the two mixed products for that half. Exchange and measure it before the other three mixed products. The four unmodified places still cost three ANDs per half. The total is 15 + 20 + 14 + 15 = 64. The parent masks are in exactly the original tower coordinates. The reciprocal-norm erase uses the two final output halves. All 4,096 inputs are checked by test_lift64.py.

## A phase-correct schedule with 17 physical wires

The eight finishing products and six norm factors come from the Wave 10 17-gate formula. Reordering the eight products as 5, 3, 4, 7, 6, 2, 1, 0 allows a source-preserving schedule. Each live row is represented by its 64-bit truth table. Just after a product, retain a basis of the source rows, all controls of future products and the partial outputs. The latter are the desired outputs XOR the contributions of future products. The retained dimensions starting before the first product are 15, 16, 16, 16, 16, 16, 15, 13 and 12. Each new product initially lands in one clean bit. No more than 17 physical bits are needed. The last 12 rows are exactly the input and answer in the tower chart.

To uncompute a complement, build a flag starting with the required span. At each step intersect the current post-product space with the span of the flag's rows and all their pairwise products. Append an independent row from the intersection and record its expression. Each measured row, in reverse order, is now a linear plus quadratic function of the remaining wires. A CNOT basis change and a measurement followed by conditional Z and CZ therefore retire it exactly. The degree of this function in the original inputs is immaterial. The implementation in reduced17.py computes all the expressions by elimination and checks the invertibility of each basis change. Omitting these phase corrections leaves all values correct and produces 444 phase errors on 1,024 seeded shots. The independent KMX replay checks every input and every measurement coefficient. Six extra measurements implement the deferred interface. The source-preserving schedule needs 11 extra wires including the six-bit output. The original uses 13 extra wires. Neither fits the 12-total-wire sites.

## Installation and tests

The production dispatch is installed after the parent hooks in stack/code/component.py. Of 175 deferred calls, 135 have six work qubits, 36 have seven and four have eleven or twelve. The first 171 use 20 gates, including the 28 integrated directly by lift64.py. The new raw bit uses the seventh free qubit at those 28 calls. The last four use the rescheduled 17-gate formula. All 14 retained-child calls in phase6.py use 20. The eleven already-wide inversions keep their existing 17-gate arithmetic. The counted saving is 185 + 4×4 + 28 + 16 = 245 static gates. Fourteen retained-child erasures are in the phase paths and two more are in terminal return. The 32 streamed quotient phases cost 219 each after this change. Each of the 33 synthesis closings now adds 339 gates to its point products. Some operations have classical guards, so the executed mean can differ from the static count.

The build runs test_inverse20.py and test_reduced17.py on both standalone and quadratic-parent paths. test_fused.py covers every six-bit input and both incoming zero-mask bits. test_phase77.py covers every denominator with sampled numerator and mask pairs. test_stream.py exercises the wide and narrow phase paths, including a negative control. The isolated arithmetic witnesses do not remove the inherited decoder's rare exceptional inputs. Full draw receipts are sampled evidence.
