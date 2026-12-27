# Mixed-place polarization in the DQI field

The base field is \(K=\mathbb F_2[X]/(X^{12}+X^6+X^4+X+1)\). A gate in the algebraic counts below means an AND of binary linear forms XORed into any output mask. Reversible realization uses one CCX conjugated by CNOTs. The phase convention and the input polynomial are those of benchmark II. The implementation uses no approximation.

## 25 cross ANDs, 17 ANDs on each argument

Take \(w\) to be the smaller root of \(w^2+w+1=0\) in K and write an input in the binary basis \(t^i,wt^i\), \(0\le i<6\), with \(t=X\). Each operand is a polynomial of degree at most five over \(\mathbb F_4\). The product has degree at most ten. Evaluate at all four finite rational points, infinity (the top coefficient), and three distinct degree-two places. In the 0x13 representation of \(\mathbb F_{16}\) the implementation sends \(w\) to 6 and uses the roots 2, 4 and 8. Their orbits under the fourth power are disjoint.

The finite moduli have total degree ten. A degree-ten difference with zero top coefficient and all those zeros is identically zero. Thus the product in these coordinates determines the required K product by a binary linear map. The code solves the 144 basis products and requires rank 22 in the 22 coordinate bits. Every local projection into K is computed with those solved columns.

In a local field the contribution of mixed controls \((a(x)+b(y))(c(x)+d(y))\) is the desired cross matrix plus a pure-x and a pure-y quadratic. The GF4 local construction needs two mixed gates and one correction on each side. The Apache-licensed GF16 leaf from the supplied source needs five mixed gates and four corrections on each side. The correction span is obtained from the alternating matrices \(ac^T+ca^T\) and \(bd^T+db^T\). The generator finds decomposable bases, then restores the Boolean diagonal with CNOTs. Both local truth tables are verified in full.

Consequently the mixed cost is \(5(2)+3(5)=25\) and each unary cost is \(5(1)+3(4)=17\). A full standalone multiplication by this formula takes 59 ANDs. The direct 42-AND circuit is still cheaper there. The improvement is useful for the whole matrix of products \(x_i y_j\), which costs \(25MN+17M+17N\) when the output words are distinct from the controls.

For two scalars and seventeen other words, the total is \(67(17)+34=1,173\) instead of \(70(17)+28=1,218\). The same change applies on the way back. To distribute a product across dirty targets, choose one target pivot, XOR that pivot into every other target bit in the output mask, apply the CCX on the pivot, and reverse those CNOTs. Every original target contribution is restored. The two control parities are exposed by invertible row operations and restored as well. There is no auxiliary wire, measurement, random bit or phase operation in this kernel. All nonlinear terms reverse exactly, including on entangled inputs by linearity of the resulting permutation.

The exact checks include all monomials of degree at most two on the 24 control bits, a full independent polynomial long-division check on all 16,777,216 input pairs, and the complete 636-wire forward and reverse Boolean normal forms. The normal-form interpreter rejects any nonlinear CCX control. Thus it cannot silently truncate a higher degree. The product and its reversal preserve all input wires and arbitrary initial target contents up to the requested XOR.

## Why these two unary corrections cannot each cost 16 in one nonlinear layer

For either correction, the 4,095 nonzero output masks give the same distribution of alternating ranks. It has four masks of rank 4, thirty of rank 6, 308 of rank 8, 1,603 of rank 10 and 2,150 of rank 12. The output dimension is twelve.

Suppose 16 quadratic gates suffice. A representation using fewer gates could be padded with zero-weight gates. Map an output mask to the vector of the gates it selects. This gives a binary linear code of length 16 and dimension 12. A product of two linear forms has alternating rank at most two. Therefore this code has no word of weight one, at most four words of weight two, and at most 34 nonzero words of weight at most three.

A four-row parity-check matrix must consequently have 16 nonzero columns drawn from 15 labels. Equal-column pairs give all weight-two words. Unordered triples of distinct labels \(a,b,a+b\) contribute the product of their three multiplicities to the number of weight-three words. The bound on pairs forces at least 12 distinct columns and excludes multiplicity four. Enumeration of the 273,225 possible multiplicity vectors gives the following minima.

| Distinct labels | Histograms | Minimum number of words of weights 2 and 3 combined |
|---:|---:|---:|
| 12 | 225,225 | 36 |
| 13 | 46,410 | 41 |
| 14 | 1,575 | 42 |
| 15 | 15 | 43 |

Each exceeds 34. An independent CaDiCaL encoding uses multiplicities and cardinality constraints. Up to changing the basis of the four parity equations, the missing sets are the empty set, a singleton, a pair, a dependent triple, or an independent triple. All five are unsatisfiable. This lower bound concerns the two particular unary corrections and a single nonlinear layer. Other polarizations and deeper circuits remain open.

## A general lower bound of 22 for the polarized cross-rank

Every nonzero binary functional on field multiplication gives an invertible 12 by 12 binary bilinear form. Indeed for nonzero \(x\), the map \(y\mapsto xy\) is onto. A mixed gate contributes a matrix of rank at most two. The gate-selection code would therefore have dimension 12 and distance at least six. A length shorter than 21 may be padded to 21.

Suppose a binary [21,12,at least 6] code exists. Puncture any coordinate and append a parity coordinate. The new code has the same dimension, even weights, and distance at least six. Distance at least seven is impossible by disjoint radius-three Hamming balls. Fix a word with support of size six and project off that support. The kernel consists of zero and the chosen word. For any nonzero residual word of weight \(j\), one lift has at most three positions in the deleted part, so \(j\ge3\). The [15,11,3] residual has all fifteen distinct nonzero four-bit columns in its parity-check matrix.

The lift of a residual word is a six-bit vector modulo complementation. The quotient has dimension five. Choose the representative with final bit zero. Its fifth bit is determined by the residual parity and the first four bits. The first four bits form a linear map on the residual code. Extend the map to all fifteen coordinate labels. Adding any linear combination of the four check rows does not change it on the code, so the four coordinate labels 1, 2, 4 and 8 can be set to zero.

Each line \(a,b,a+b\) is a residual weight-three word. Its lift must have exactly three ones, forcing the four free bits of its label sum to have weight two or three. Two distinct lines sharing a point give a residual weight-four word. Their lift labels must differ, since the deleted six bits must contribute at least two in both representatives. The 35 line constraints and 315 incident pairs are inconsistent. The full CaDiCaL run without a line-color symmetry assumption and the version fixing two colors both report UNSAT. This proves \(R_{\rm pol}\ge22\). A separate enumeration gives a binary [22,12,6] code using a lifted extended Hamming code, so this code-distance argument by itself stops at 22.

## Direct searches and their limits

The AVX-512 walk stores projected 12 by 12 matrices for polarization and 24 by 24 alternating matrices for genuine mixed multiplication. It checks all tensor coefficients every 10,000 attempts, at completion and when recording improvements. A plus move on projected matrices chooses a column from one block and a row from the other. Their outer product fits both blocks. For the alternating walk the corresponding update is the wedge of two support vectors. Adding this common matrix to both blocks and creating a third with the XOR of their output weights preserves the sum.

The fixed-span runs cover all 33,554,431 nonempty sums of the 25 mixed matrices and all 131,071 nonempty sums of the 17 unary gates. There are 30 and 20 nonzero low-rank combinations, respectively. All 8,191 and 31 hyperplanes containing the desired output subspaces fail to span the targets using low-rank elements. This is a fixed-span certificate. The unrestricted finite walks and conflict-limited SAT queries supply no global impossibility result.

The depth-two encoding starts with the three rational-zero-place Karatsuba products over GF4. Two CNOTs convert the third to the off-diagonal sum. For the 38 subsequent gates, both inputs may use all primary inputs and all three temporary outputs. The solver equates the full square-free ANF after factoring out the primary inputs and available first-layer functions. Its constraints include degrees three and four. The fresh first-layer values could be erased by HMR with exact classically conditioned CZ corrections on the unchanged inputs. No solution was admitted from a timeout.

## Squaring orbits

The output weights form a multiset in K. Suppose it is invariant under squaring. Proper subfields lie in the sum of GF64 and GF16, of binary dimension eight, so at least one full orbit of length 12 must occur. There are 351 nonzero orbits, including 335 of length 12. The enumeration takes one such orbit and fills the remainder with all multisets of orbits, avoiding a double count when there are two full orbits. A minimum-weight test on one representative per trace-mask orbit is exact since squaring permutes the weights. Every one of the 48,240 multisets at length 22 and 62,310 at length 23 fails distance six. This restriction is on the output weights only.

For length 24 the same test leaves 14,592 of 167,165 multisets. A further necessary condition comes from a mask \(\mu\) selecting exactly six blocks. With the nondegenerate field trace pairing write their maps as \(U_i V_i\) with two columns and two rows per block. The matrix \(\sum U_i V_i\) is multiplication by \(\mu\) and has rank twelve. Consequently the concatenation of the columns and the stack of the rows are both invertible, giving
\[
V_j M_{\mu^{-1}} U_i=\delta_{ij}I_2 .
\]
For each fixed i, the reciprocal masks that select i must satisfy a common linear equation with right-hand side 1, and an independent one with right-hand side 0. Their binary linear span has dimension at most eleven. Testing for consistency and then this dimension leaves 4,860 and 4,329 respectively.

For the remaining tests assume additionally that the blocks on a full orbit are related by Frobenius conjugation. A nonzero first column \(\alpha\) of the representative must admit a trace row taking value 1 on every \(\alpha/\mu\) through that term and 0 on every \(\alpha^{2^i}/\mu\) through a different selected term in that orbit. The second row annihilates this entire system, requiring rank at most eleven. Test every \(\alpha\ne0\) and require all three nonzero columns of a two-dimensional space to survive. Exactly 128 pairs of regular orbits remain, all with no masks of weight six.

As a first test, restrict the blocks to be GF4-linear under the trace-pairing identification. For all 128 pairs one orbit is a binary basis. Its dual mask \(\mu\) selecting only its first coordinate determines one map A once a representative B from the other orbit is fixed. Write \(B(x)=a\,\mathrm{Tr}_{K/4}(b x)\). The six coefficients of its linearized polynomial are \(a b^{4^j}\). Each coefficient is mapped by the binary sum of the Frobenius powers selected on the second orbit. Add \(\mu\) to coefficient zero to get A. Its successive coefficient ratios must be fourth powers of the preceding ratio, with the initial ratio a cube. Testing the \(4095\times1365\) nonzero choices per pair modulo the GF4 scaling gives 715,478,400 tests and zero matches.

## Exact lift of arbitrary binary blocks in two orbit families

The following finite test removes the GF4-linearity hypothesis. Let \(F(x)=x^2\). For a binary bilinear form A define \(TA(x,y)=A(F^{-1}x,F^{-1}y)\). In the second family replace T everywhere by \(TA(x,y)=A(F^{-1}y,F^{-1}x)\). Each term consists of a weight w and a binary matrix of rank at most two. The tested families are multisets stable under \((w,A)\mapsto(w^2,TA)\), with the same choice of T for the entire multiset.

The enumeration of length-24 output multisets already forces two full orbits. Under the second action, at an odd shift the rows and columns exchange roles. For a selected term and its selected odd shift i in a weight-six word, any column \(\alpha\) of the first term must satisfy \(\mathrm{Tr}(\alpha\alpha^{2^i}/\mu)=0\), by the same inverse-matrix identity. Even shifts retain the earlier linear equations. These necessary tests leave 766 output pairs for the exchanged action. The 128 ordinary pairs can also be generated independently as the two regular orbits with distance at least seven. The ordinary and exchanged tests both start with the entire multiset enumeration.

For representatives A and B, take a mask \(\mu\) and define g and h to be the twelve bits \(\mathrm{Tr}(\mu w^{2^i})\) for the corresponding weights. A necessary equation is

\[
 S_\mu(x,y)=\mathrm{Tr}(\mu xy)=g(T)A(x,y)+h(T)B(x,y).
\]

One orbit is a basis in the 128 ordinary and 240 exchanged pairs. Choose its dual mask, so \(g=1\). In the remaining 526 exchanged pairs neither orbit is a basis. Use \(\mu=54\cdot130\) in the polynomial basis. Every chosen mask has twelve independent conjugates, which the independent checker verifies again on each complete candidate.

Write K in the basis \((E,\theta E)\), where E is the six conjugates of 130 and \(\theta=54\) satisfies \(\theta^{64}=\theta+1\). Restricting x and y to the subfield GF64 leaves the upper left 6 by 6 block of each form. The action there is cyclic rotation of both axes, with transposition on odd shifts for the exchanged action. Reduce g and h modulo \(t^6+1\). There are exactly \(1+63^2+651\cdot63\cdot62=2,546,776\) binary matrices of rank at most two in this block. For rank two, enumerate each column plane by its unique ordered basis \(u<v<u+v\) using binary XOR for addition, then choose its two independent row vectors.

When \(g=1\), every restricted B uniquely determines the restricted A. For the other pairs the reduced masks, up to rotating the representatives, have the four forms (3,7), (23,7), (5,7) and (15,7). An exact sorted join of the full two matrix lists gives 12, 0, 27 and 6 pairs respectively. All surviving restricted matrices in all cases have rank exactly two.

Write a surviving block as \(A_{00}=UV^T\) of rank two. Its upper right block has columns in the span of U, leaving twelve binary coefficients. The transposed lower left block has columns in the span of V, leaving another twelve. The same holds for B. Because the subfield is invariant under F, the two mixed-block equations do not involve either bottom right block. They are solved by binary elimination, with the entire affine nullspace enumerated. The ordinary action separates the two equations. The exchanged action couples them. In either case the unique bottom right completion follows from the rank bound. Each lower row is the same linear combination of the upper rows on both halves. This is well-defined because the left halves already have rank two.

| Action and masks | Output pairs | Restricted pairs with multiplicity | Full candidates after mixed blocks | Exact products |
|---|---:|---:|---:|---:|
| Ordinary | 128 | 7,616 | 2 | 0 |
| Exchanged, one normal orbit available | 240 | 16,920 | 9 | 0 |
| Exchanged, neither orbit normal | 526 | 3,420 | 12 | 0 |

The lift recovered all 514 planted positive controls. The 23 possible completions are archived with their matrices. An independent checker reconstructed each complete field-valued tensor on all 144 basis products using polynomial field arithmetic. Twenty-two failed 36 products each, one failed 30, and every discrepancy was in the bottom right block. No such block was used in the decoder.

This rules out a 24-term solution in either of those two simultaneous orbit families, including arbitrary binary rank-two blocks. The 22 and 23 exclusions only assume stability of the output weights. None of these exclusions forces a general asymmetric formula to respect a Frobenius symmetry. The unrestricted bounds remain \(22\le R_{\rm pol}\le25\).
