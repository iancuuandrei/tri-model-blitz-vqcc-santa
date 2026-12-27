# Exact shared zero tests and bounds on the field kernels

All algebra below uses characteristic two. The zero-predicate circuit accepts arbitrary coefficients, including the zero polynomial. It assumes neither distinct roots nor any distribution on the input. All input bit operations before the ANDs are linear or affine over GF(2). The complete decoder has a separate, distributional qualification requirement.

## 1. A 32,891-AND circuit for the full vector of zero indicators

The simple geometric construction below costs 34,557 ANDs. A second choice of the six coordinate maps, with frequency-by-frequency elimination, reduces that to **32,891 ANDs**, averaging 8.032 per position. Both counts refer to the full binary output vector with unrestricted width.

Use the field F of 4,096 elements with modulus 0x1053. Write α for the residue of X, N = 4,095 and γ = α^315. The generator checks that α has order N. The element γ has order 13, and 4 has order six modulo 13. Thus the first six powers of γ form an F₄-basis of F. The nondegenerate relative trace pairing implies that six simultaneous equations

    u_r(v) = Tr(F/F₄)(γ^r v) = 0,     r = 0,...,5

are equivalent to v = 0. The supplied program checks the claim at every field element as well. If u = a + bω in F₄ with ω² = ω + 1 and a,b binary, its norm u³ = a + b + ab costs one AND. Put q_r(i) = u_r(D(α^i))³. For every position the desired indicator is the product of the six complemented q bits, costing five additional ANDs. The key is to avoid computing each q independently.

### Frequency support and recovery across the six rows

Use the character basis α^(ik) of functions on the nonzero field elements. Every exponent k is taken modulo N. Expanding u³ = u·u² gives a sum over even s and odd t from 0 through 11 and over coefficient indices a,b from 0 through 35. Each term is

    D_a^(2^s) D_b^(2^t) · α^{i(a·2^s + b·2^t)} · (γ^{2^s + 2^t})^r.

For a fixed k, collect in S_k every distinct residue h = 2^s + 2^t modulo 13 which occurs at that frequency. Then the k-th spectral component as r varies is a linear combination of geometric sequences with bases γ^h for h in S_k. Define m_k = min(6, |S_k|). There is no assumption of independence between different coefficients of D. The support bound alone suffices.

For row r and frequency k with m_k ≤ r, reduce Z^r modulo the product of (Z + γ^h) for h in S_k. The remainder gives a known linear combination of earlier rows at this frequency. Empty sets have zero remainder. At all other frequencies choose the zero combination. Subtract the known part. The residual row has support in K_r = {k such that m_k > r}. Its first |K_r| consecutive samples determine the whole row. In particular, if

    P_r(Z) = product over k in K_r of (Z + α^k) = Z^d + sum_{j<d} p_j Z^j,

the residual sequence satisfies s_(i+d) = sum_{j<d} p_j s_(i+j). This is forward substitution, with no nonlinear operation in the extension of a row.

Doubling k interchanges the parity of the two twists. Interchanging their names and a,b shows S_(2k) = 2 S_k modulo 13, including wraparound because 2^12 ≡ 1 modulo N and modulo 13. The characteristic polynomials therefore have binary coefficients. The interpolation transfer coefficients at 2k are the squares of those at k. An inverse cyclic Fourier transform of these coefficients is also binary, since squaring permutes its summands and N = 1 in the field. Thus the runtime filters and recurrences need only binary XORs. The descriptions of field operations in the generator are compile-time calculations.

The exact enumeration in spectral.cpp gives the following counts.

| m_k | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frequencies | 321 | 660 | 678 | 436 | 441 | 360 | 1,199 |

The six sample lengths are 3,774, 3,114, 2,436, 2,000, 1,559 and 1,199. They sum to 14,082. The final products cost 5 × 4,095 = 20,475. This proves an upper bound of **34,557** instead of 45,045 for the unrestricted binary circuit, or 8.439 ANDs per point. It gives no matching lower bound. It also refutes the claim that 11 per position is information-theoretically necessary on this subspace.

### Reducing the pair count to 12,416

Use the six trace coordinates Tr(F/F₄)(β_r v) with β_r = α^b_r and

    b = (0, 273, 91, 364, 182, 728).

Write t = α^91. It has order 45 and t³ has order 15, so t³ generates F₁₆ over F₄. Also t has degree three over F₁₆ because 16 has order three modulo 45. The six coordinates use (1,t³), t(1,t³), t²(1,t⁶). Each pair in parentheses is an F₄-basis of F₁₆, proving independence of the six trace masks.

At frequency k form a six-row matrix B_k. For every attainable pair of twists s,t as in the expansion above, place the column (β_r^(2^s+2^t))_r in B_k. No reduction of the exponent modulo 13 is used here. Every possible spectral coefficient vector at k lies in the column span of B_k. Scan rows in order. When a row is dependent on earlier rows, express it uniquely using the earlier independent rows. Otherwise predict zero and mark k for sampling on this row. A prediction with no earlier independent rows is zero. The first six-row example above is the special case of a Vandermonde matrix.

Doubling k squares every entry up to a permutation of columns. It preserves the independent row indices and squares the unique prediction coefficients. Consequently the same binary filter and recurrence construction applies. The generator verifies each dependent-row equation in the extension field, verifies all Frobenius identities, and checks that every generated tap and filter coefficient is binary.

| Rank of B_k | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frequencies | 321 | 760 | 750 | 564 | 667 | 402 | 631 |

The independent row counts are 3,774, 3,014, 2,264, 1,637, 1,096 and 631. The calculation is **12,416 + 5 × 4,095 = 32,891**. The second construction saves 12,154 ANDs versus independent tests. The search examined 2,553 valid candidates counting repeats, including choices in the order-45 group and a separate family with constrained 33rd powers. It was not exhaustive over bases. The executable checks all 4,096 coordinate inputs and 262,080 complete indicator values, in addition to the matrix certificates.

### Reading the generated circuit

Run spectral.cpp as documented in README.md. For each of the six steps of spectral_xor_circuit.json, the two masks in forms are dot products against the twelve bits of D(α^i), least significant bit first. For each earlier row j, XOR its bits at indices (i+s) mod N for the listed shifts s in cyclic_filters[j]. XOR these contributions to get the predicted bit. For i below sample_count, XOR the prediction with a+b+ab to initialize the residual. Extend the residual using the recurrence above and XOR the predictions back. Finally AND the six complemented reconstructed bits at each position. The C++ test executes these binary operations on 64 packed instances and separately checks every reconstruction and every output against the direct definition. It counts only the circuit path. A reference comparison is outside that count.

The optimized_xor_circuit.json file uses the same convention. A masked phase can also consume the six bits with four pair-combining CCX and a final CCZ against the selected value parity. The initially computed quadratic bits may be erased by HMR and classical-control CZ corrections once the linear work has been undone. This observation does not give a feasible narrow schedule. Keeping 12,416 sampled bits live already exceeds the entire width target. The unrestricted construction has no official score.

## 2. Why several small-coset shortcuts fail

Any k ≤ 36 distinct evaluations are jointly surjective by polynomial interpolation. In an XOR/AND circuit producing the k indicators, append k−1 ANDs to multiply the outputs. The resulting Boolean function has degree 12k, since a change to independent evaluation coordinates is linear and invertible after extending the coordinates to a basis. A circuit with m ANDs has degree at most m+1. One proof replaces the first AND by a fresh variable. Restoring it increases the square-free degree of any monomial by at most one. Induct on m. Hence the original circuit needs at least 11k ANDs, and equality is achieved independently. This bound applies to each isolated 16-point group and to the compiler's isolated 32-point groups. It is not a direct-sum theorem across all groups.

A stronger obstruction concerns sharing just the first quadratic bit. At each point x let two independent binary forms on D(x) be Tr(a_x D(x)) and Tr(b_x D(x)). In the mixed Frobenius component with twists 0 and 5, their product has coefficient

    (a_x b_x^32 + b_x a_x^32) x^(i+32j)

on D_i D_j^32. The parenthesis is nonzero because the fixed field of the fifth Frobenius is GF(2). Polynomial functions of the coefficients in this expansion have individual exponents below 4,096, so these coefficient comparisons are legitimate, including i = j. The exponents i + 32j for 0 ≤ i,j ≤ 35 cover every integer from 0 through 1,155. A Vandermonde minor proves independence modulo affine terms for **one such quadratic per point on any set of at most 1,156 distinct points**. This rules out a particular first-layer sharing strategy even on 64 points. It does not rule out sharing a combination of several quadratic bits per point. The narrow circuit does exactly that.

## 3. Narrow compiler implementation

Take C(v) = Tr(F/GF(2))(v³). Its polar form has rank ten. The radical is the solution set of v² + v^2048 = 0, equivalently v⁴ = v. The four radical elements constitute F₄. Binary symplectic elimination therefore gives five independent pairs of forms. Extend those forms to a basis with two more linear forms. With chart coordinates w, define p_j = (1+w_(2j))(1+w_(2j+1)) for j = 0,...,4. The exhaustive chart check proves

    C(v) + 1 = p_0 + ... + p_4 + parity(w & 191).

For D of degree at most 35, D³ has degree at most 105. Any binary vector c satisfying

    sum_x c_x x^e = 0 in F,   0 ≤ e ≤ 105

gives sum_x c_x (C(D(x))+1) = 0. The constant term cancels by the e = 0 check. Build columns of the 106 field powers, in the actual FFT order x = 70,...,4095. Binary elimination retains late pivots to find short intervals. The planner uses at most fourteen active accumulators and directly verifies all power sums for every accepted relation. It finds 227 usable relations. No optimality claim is needed for the selection heuristic.

For an ordinary checked point, update the outgoing parities using the five computed products and the affine correction. At the final point of a relation the incoming parity already equals C(D(x))+1. Add the correction and the first four products to recover the fifth product. Use that wire for the zero test and then erase it using the local two controls. The relation was proved before this HMR. Each HMR measures an AND in the X basis and the conditional CZ cancels its phase. The measured bit carries no test outcome. Other live parities can receive this point before erasure. No measured locator or root predicate controls the algorithm.

There are 4,024 touched cells, two untouched cells and 69 fixed omissions. Each touched cell pays five unconditional CCX, except for one saving at each of the 227 endpoints. A nonzero mask pays five further CCX and a final CCZ. The two untouched cells cost 11 only for nonzero masks. With z_t and z_u the zero-mask counts at touched and untouched cells, respectively, the exact charge is

    T_scan = 44,059 − 6 z_t − 11 z_u.

The same masks would cost 44,286 − 11(z_t + z_u) for the parent. The saving is therefore 227 − 5 z_t. The first reciprocal in the combined compiler additionally uses the existing Wave 2 deferred-carry schedule. Its phase handling is unchanged. The scan enters at 865 qubits and uses fourteen parity plus ten ladder wires. Even with zero parity accumulators that particular ladder would reach 875. The other stages also allocate full 24-bit temporaries at 865 live qubits. This is a restriction of the present schedule, not a proof of a minimum decoder width.

### Classical comparator compaction

The final pass shortens 137,025 unsigned 12-bit compare-and-exchanges by 24 classical instructions each. In each bit put v = a XOR b. Update g to a when v = 1 and otherwise keep g. Scanning low to high yields the strict greater-than decision. Retain v. If g is set, XOR v into a. The current a now holds the lower word. XOR that a into v to obtain the higher word, including the tie case. The pass proves the local truth tables, checks each source operation and every classical operand against the source network, and confirms equality of all quantum streams after writing. It removes 3,288,600 operations and changes no Toffoli counts. The new file hash necessitates fresh verification draws.

## 4. Polarized rank and the distinction from a gate count

A term (a·x + b·y)(c·x + d·y) w has cross matrix adᵀ + cbᵀ of rank at most two, and pure corrections (a·x)(c·x)w and (b·y)(d·y)w. A nonzero binary contraction of field multiplication has full matrix rank n, because multiplying by a nonzero x is bijective. Therefore contracting the output labels of r terms gives an injective binary code of dimension n, length r, distance at least ceil(n/2). At n=6 and r=9 its 64 radius-one balls would require 640 words in a space of size 512. Equivalently a parity check matrix would need nine distinct nonzero three-bit columns. Shorter lengths are also impossible. The independent CaDiCaL pigeonhole encoding verifies the obstruction.

GF(64) has degree three over GF(4). Multiply quadratics over GF(4) at its four finite points and infinity. Each of the five values needs only two polarized products. For example, with ω² = ω+1 the two coordinate cross parts of the product of a+bω and c+dω are those of (a+d)(b+c) and (a+c+d)(b+d). Interpolation and reduction are binary-linear, giving ten. The lower bound proves **exact polarized cross-rank 10**. For one unamortized field product the pure corrections still have to be paid.

The supplied GF(16) seed weights give a five-term SAT witness. Lifting through degree three and six gives 25 and 55 terms. Repeating the 12-bit witness on y and y² gives 50 for the Wronskian cross part. Its nonzero trace contraction has rank at least eleven, since y ↦ a y + b y² has kernel of size at most two. The code argument still gives distance six for the 24-dimensional contraction space. The reported code bounds use both Griesmer and the elementary disjoint-ball bound after puncturing up to d−1 coordinates. The remaining intervals are [21,25], [46,55] and [35,50], respectively. These are bounds from this work, without claims of literature priority. The two pure Wronskian correction spaces have dimensions 12 and 24. This particular 50-term kernel cannot beat 62 by appending an independent pure correction stage. Changing the decomposition remains open.

For unreduced binary polynomial products, evaluate at zero, one, infinity, one degree-two place, two degree-three places and three degree-four places. These 23 coordinates determine a degree-at-most-22 product. Four additional degree-six places supply 47 coordinates for length 24 inputs. The polarized counts are 28 and 68. The same counts apply to full square Hankel and Toeplitz matrix-vector products with a 2n−1 bit diagonal input. At a residue field let E be the evaluation map, W the recombination and G the Gram matrix for the low bit of the field product. This pairing is nondegenerate. A diagonal-vector input h gives the local factor G⁻¹ Wᵀ h. Recombine its product with the evaluated vector via Eᵀ G. This identity transposes the whole field multiplication without assuming an arbitrary rank-two binary dyad stays rank two under a tensor-axis swap. Reversing the vector swaps Hankel and Toeplitz indexing. The scripts check all basis pairs.

The direct SAT attempts leave smaller ranks open. The single GF(4) correction leaf of the inherited reciprocal is an exception. With arbitrary affine terms and every a_i b_j product free, the map (a,b,g) ↦ (ag,bg) needs at least five products in a single quadratic layer. Four projected products would have to be a basis of the four-dimensional requested space. Each nonzero contraction has cross rank two against g. A single such product would have two independent g forms, forcing a g₀g₁ term which cannot be removed by the allowed free terms. Exhaustive enumeration, a separate SAT encoding and the five-product witness verify this local claim. The unrestricted 58- and 170-AND inverse searches returned UNKNOWN. No global optimum is asserted for inversion.
