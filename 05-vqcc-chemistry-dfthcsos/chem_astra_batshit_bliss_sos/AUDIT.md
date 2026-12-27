# What Google scores on FeMoCo76o113e

The raw Hamiltonian and symmetry operator are fixed. The largest possible improvement to the guarded table's effective normalization is below 0.163 percent, even if all of its angles and dimensions change. The two requested thresholds therefore require a lower gate count, fewer charged qubits or both. This limit follows directly from the implemented normalization and gap.

## Proof of the normalization bound

Write \(o_{rc}\) for the identity offset called uppercase \(W\) in Google's equations. The NPZ field named W stores the lowercase \(w_{rbc}\). Define

\[
b_{rc}=o_{rc}+\sum_j w_{rjc},\quad
a_{rc}=|b_{rc}|+\sum_j|w_{rjc}|,\quad
D=E_{\rm core}-E_{\rm upper}-113\beta_1 .
\]

The checked FCIDUMP gives \(E_{\rm core}=-21021.2140122\). The packaged upper energy is \(-22140.27335\). The fixed shift gives \(\beta_1=4.955104996915907\) and \(D=559.1324731485038\) Ha. With \(d\) denoting the eigenvalues of the shifted one-body matrix and \(g=E_{\rm gap}\), the two equations implemented in scoreinfra/dfthc_math.py give

\[
2\Lambda-g=D+2\sum_i \max(d_i,0)+\tfrac12\sum_{rc}(a_{rc}^2-o_{rc}^2).
\]

The last two terms are nonnegative. In particular \(|o|=|b-\sum_j w_j|\le |b|+\sum_j |w_j|=a\) separately in every copy. This identity rules out a second branch near \(g=2\Lambda\) as well as a large gain from decreasing \(\Lambda\) alone. For any legitimate real factorization with \(g>3.914898\),

\[
\lambda_{\rm eff}=\sqrt{g(2\Lambda-g)}>\sqrt{3.914898 D}=46.78617959252637,
\qquad \Lambda>(D+3.914898)/2=281.5236855742519 .
\]

These are bounds in real arithmetic using the verifier constants. They are not interval certificates for every floating-point operation. The implementation also checks the radicand with 100-digit decimal arithmetic. The guarded value is 46.8620970094458. Its positive eigenvalue sum is 0.90795692127 Ha, its triangle-inequality slack is 0.00009961328 Ha and its gap is already within about \(5\times10^{-8}\) Ha of the floor. No 42–45 result is possible under these equations. Improving the SOS lower energy bound means raising \(E_{\rm SOS}\), which lowers the gap. At fixed \(\Lambda\) the derivative of \(\lambda_{\rm eff}\) with respect to the gap is \((\Lambda-g)/\lambda_{\rm eff}\), positive in the measured regime.

At the original shape, 405 charged qubits and 6,422 heuristic Toffolis, even the bound permits at most 3,227 CCX per pass below 243,996,000 and 2,462 below 215,000,000. With the actual guarded normalization those ceilings are 3,217 and 2,453. Using the more precise 243,995,920 target reduces the guarded limit to 3,216. The bound does not establish a lower limit on the full score across all shapes.

## An independent check of the nuclear-norm idea

For fixed decoded X and fixed offsets, replacing each coefficient L1 norm by the true nuclear norm of X gives a lower bound on the two-body charge. The columns of w need to share a basis and the eigenvectors need not be encodable on the current grid, so this relaxation need not be attainable. Direct eigendecomposition of all 405 guarded factors gives a relaxed charge of 268.5424958413656 Ha. The actual charge is 268.5425456466442 Ha. Even recovering this difference in full would save only 0.000004161 in effective normalization, about **22.51 score units** at the control's resources. The offset-only lower bound for this charge is 268.5424958400052 Ha. Orthogonal copy rotations preserve that bound as well as the gap and one-body charge.

The spectral relaxation gives 56.9073065147 Ha for the guarded factors. It ignores most of the eigenvalues and cannot be substituted into the verifier's L1 formula. The two relaxations quantify why substituting operator norms in an optimizer does not confer the same improvement on the score. The eigenvalue checks are in norms.json.

## Audit of verify.py

The source checksum is 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d. The following ranges cover the entire file. The imported calculations are described separately below. The per-line index in lines.tsv binds each line to its section and source hash.

| Lines | Behavior and consequence |
|---|---|
| 1–76 | Public contract, formulas and examples. The numeric comparisons are implemented later. |
| 77–118 | Imports local scoreinfra and pins the supplied system, upper energy, shift loader and simulator. |
| 119–143 | Both limits are 0.020 Ha. Lambda must exceed 49 and the gap must exceed 3.914898. The width cap is 128 and the alias precision is 10. |
| 144–168 | Load w from W. Subtract the sum over b from H2_I to get o. Expand S in float32 then cast to float64. Compute beta as H1_I minus half the trace of S. |
| 169–199 | The reference sets N. The address count is N plus R times B, independent of C. |
| 200–230 | Validate the five arrays and N=76. Replace H1_I and Hsym_lower with the packaged arrays before converting to native coordinates. Hash-check and read the FCIDUMP. A submitted BLISS scalar, quadratic number shift, matrix times number shift, alternative electron count or upper energy has no input channel. |
| 231–262 | Resolve tree_edges from the supplied integer matrix or the directory's submission.npz. The number of rows and rooted tree order are checked again by the decoder. |
| 263–360 | The extensive docstring and the call on lines 357–360 identify the real inputs. The recovered words determine every vector. Only w, o, fixed S and beta, reference integrals, recovered precision, tree and fixed upper energy enter evaluate_dfthc_angle_words. |
| 361–381 | Reject missing, nonfinite or equal-to-floor Lambda and gap. Both errors use inclusive upper bounds. Also require gap_in_domain and finite lambda_eff. |
| 382–416 | Read common selection width and word registers. Loader width is the maximum across the family. Temporary space equals width minus selection minus J times brot. The per-pass CCX count is half the simulated total. |
| 417–469 | Build SpinFreeData_V1 with the submitted positive dimensions and recovered precision. Add outer, inner and Givens counts. Add persistent qubits and share the larger temporary requirement. |
| 470–517 | Add both loader traversals to the heuristic. Add J times brot persistent qubits and charge the maximum temporary requirement across all three stages. Selection is already included by preparation. |
| 518–555 | Reject accuracy, domain, floor or width violations. Valid score is lambda_eff times total Toffolis times total qubits. |
| 556–603 | Load a canonical KMB family, hash the full submission and derive the salted seed. Recover the words, compute their metrics and cost, report A times shots_per_address. |
| 604–676 | Resolve the default NPZ, read all inputs, run the evaluator, raise on rejection, return status and all diagnostic counts. Reaction depth and operation count do not multiply the score. |
| 677–716 | CLI parses files, optional tree, format, shots, salt and seed. Failures produce JSON and exit 1. No --threads option exists. The runs here use CPU affinity and bounded numerical-library threads with the default 64 shots. |
| 717–744 | Public symbols and CLI entry point. No additional numerical choices. |

## Imported mathematics and input contracts

**Reference data.** In scoreinfra/reference.py lines 48–125, SHA-256 and size are checked against the packaged 128,128,348-byte FCIDUMP and the shift's separate digest. Lines 126–236 parse and symmetrize the integrals. The two-electron coefficients are rounded to float32 before expansion and the one-electron array remains float64. Lines 237 onward require a real finite NPZ or equivalent mapping, with no pickles or repeated ZIP entries. U has shape (R,B,76), W has shape (R,B,C), H2_I has shape (R,C), H1_I contains one value and Hsym_lower has 2,926 values. R, B and C must be positive. The U array participates in validation and hashing. Its numerical entries do not replace the two-body rows from the circuits. Extra angle_words is a convenience for replay. It does not enter the score or digest.

**Givens rotations.** In scoreinfra/dfthc_math.py lines 104–147 and 385 onward, exactly 75 ordered edges visit all vertices from root 0. A parent must already be visited and a child must be new. Each integer word lies in \([0,2^b)\), where the mathematical decoder accepts \(1\le b\le63\). Apply \(\theta=\pi\,{\rm word}/2^{b-1}\) to the parent and child in order starting at \(e_0\). The first 76 vectors are one-body rows. The remaining RB vectors are ordered by group then basis. All vectors are normalized. Nonorthogonal factors are allowed. A global orbital rotation changes the comparison basis unless it is undone in the submitted rows. Internal radius signs, whole-row signs and compatible permutations are useful exact freedoms. No changed orbital basis is applied to the reference.

**Two-body component.** Lines 61–103, 223–231 and 280–384 of dfthc_math.py build
\[
X_{rc}=\sum_j w_{rjc}u_{rj}u_{rj}^T,\quad
G={\rm tei}+(S\otimes I+I\otimes S)/2,\quad
e_2=\|\sum_{rc}X_{rc}\otimes X_{rc}-G\|_F.
\]
The lower triangle of each X defines its symmetric value. The norm is over every chemist-order entry. Our packed pair representation multiplies off-diagonals by \(\sqrt2\) on each pair index, preserving that norm. Cholesky, spectral pruning, rotated bases and nuclear penalties are optimizer choices. None replaces the residual gate. The Gram matrix has rank at most \(R\min(B,C)\) and is positive semidefinite. The sum of squares of negative target eigenvalues plus the discarded positive ones lower-bounds the squared error. The computed residual floor is 20.1873081093 mHa at rank 289 and 19.8584258132 at 290. Thus RC below 290 cannot pass within this grid. The numerical separation is much larger than roundoff. This is a necessary condition, insufficient for feasibility.

**One-body component.** Lines 148–222 and 280–384 use
\[
H={\rm oei}-\tfrac12\sum_r {\rm tei}_{prrq}-\tfrac{113}{2}S+\beta_1 I-\sum_{rc}o_{rc}X_{rc}.
\]
Match normalized one-body rows to eigenvectors of H by maximum total absolute overlap using a one-to-one assignment. The matched eigenvalues are computed from H. The residual is \(e_1=\|\sum_j d_{\pi(j)}v_jv_j^T-H\|_F\). Changes to X or o also change H. The submitted one-body words do not independently set eigenvalues or the energy. They can change the matching and e1. The accepted one-body vectors need not remain orthogonal after rounding.

**SOS and amplification.** Lines 88–100, 234–279 and 340–384 use
\[
\Lambda=\sum|d|+\tfrac14\sum a^2,\quad E_{\rm SOS}=E_{\rm core}-113\beta_1-\sum(|d|-d)-\tfrac12\|o\|^2,\quad g=E_{\rm upper}-E_{\rm SOS}.
\]
No explicit SOS term, energy or gap may be submitted. At fixed decoded vectors, the factor weights and identity offsets are genuine optimization variables. Rotating both w and o by the same orthogonal matrix within each group preserves X's Gram, the weighted contraction, both errors and the gap. The column L1 expression can change. Also \(\|X\|_*\le\sum_j|w_j|\) for unit vectors by the triangle inequality. The GPU penalty uses the squared upper bound. It is not the exact nuclear norm of X. A spectral norm alone offers still less direct control of the LCU cost.

The float64 gate initially tests \(0<g\le2\Lambda\). The Decimal computation rejects a nonpositive gap or radicand and requires math.isclose with relative tolerance \(10^{-6}\). Equality at the upper endpoint cannot yield a valid positive exact radicand with a matching zero float result. Equality at either strict floor fails. Error equality passes.

## Circuit and resource contracts

In scoreinfra/circuits.py lines 63–193, the family is contiguous from k=0, parsed as KMB or KMX. Lines 194–280 hash canonical KMB bytes followed by the NPY byte strings for U, W, H2_I, H1_I, Hsym_lower and tree_edges. Supplying a salt mixes it into the canonical digest. An explicit seed would override this, so none was used. Lines 285–366 require identical nonoverlapping quantum registers named selection and word_0 through word_(J−1), with a common nonzero word width. Lines 402 onward reject Z_POW, including conditioned variants. The number of selection qubits is exactly the bit length of A−1. Exactly \(\lceil75/J\rceil\) loaders are required. J=3,4,5,6 imply 25,19,15,13 circuits and zero padding of 0,1,0,3 word slots respectively. The forward trajectory starts at zero, checks repeated agreement, workspace, selection, phase and padding. Reverse traversal restores every preceding batch and finally clears the words. These sampled paths alone cannot certify arbitrary incoming words. The symbolic proof checks each serialized circuit for all valid addresses, all incoming target variables and independent measurement signs. Every submitted loader of these two families has zero word controls.

For scoreinfra/costs_prepare.py lines 34–61, QR minimizes \(L/2^k+M(2^k-1)\) over the nonnegative floor and ceiling near \(\tfrac12\log_2(L/M)\) and rounds the result upward. QI uses M=1. Write \(s(x)=\lceil\log_2x\rceil\), \(F=RC\), \(A_o=76+F\), \(b_1=s(A_o)+10\) and \(b_2=s(B)+11\). Lines 84–145 choose the inner QROAM power k starting at QR(FB,b2), decreasing it until
\[
s(F\lceil B/2^k\rceil)+(2^k-1)b_2<75b.
\]
The inner Toffoli routine also lowers k if the block exceeds B. The qubit routine separately starts with the temporary-space choice. This distinction matters for other ranges. For the requested grid B is always sufficiently large. With k1 selected by QR(Ao,b1), the implemented costs are

\[
\begin{aligned}
T_o &=8s(A_o)+QR(A_o,b_1)+QI(A_o)+2b_1+1,\\
T_i &=8s(B+1)+F\lceil(B+1)/2^k\rceil+2^k b_2+QR(F,B+1)+B+1+76+b_2,\\
T_G&=150(2b-1),\\
P_o&=b_1+10+s(A_o)+2,\quad P_i=s(B+1)+2+b_2+10+s(R)+2,\\
D_o&=s(A_o/2^{k_1})+2^{k_1}b_1+\max(0,s(A_o)-2),\\
D_i&=s(F\lceil(B+1)/2^k\rceil)+(2^k-1)b_2+\max(0,s(B+1)-2).
\end{aligned}
\]
Here QR and QI denote their rounded costs. The two temporary and persistent formulas follow lines 151 onward. Finally \(T=T_o+T_i+T_G+T_{\rm sim}\) and \(Q=P_o+P_i+Jb+\max(D_o,D_i,Q_{\rm loader}-s(A)-Jb)\). The simulator measures Toffoli-like gates per shot over both passes. For these fixed-cost circuits \(T_{\rm sim}=2C_{\rm pass}\).

The grid file contains 98,832 combinations. Their official heuristic charges use 386–737 total qubits for legal loader widths. The PSD rank test eliminates 24,708 combinations. The other 74,124 carry no feasibility claim. The lower-bound columns are optimistic ceilings on CCX, calculated from the exact formulas. They are not circuit measurements.

## Research and eligibility limits

[Google Research's spectral amplification paper](https://research.google/pubs/faster-electronic-structure-quantum-simulation-by-spectrum-amplification/) and [the article on simultaneous symmetry shifts and double factorization](https://pubs.acs.org/doi/abs/10.1021/acs.jctc.4c01722) motivate the experiment. The checked verifier decides which parameters can move. The [competition description](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/) treats reproducibility, licensing and documentation as separate prize conditions. Direct retrieval of [the host discussion](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/768065) failed during this study. No prize eligibility, current leaderboard position or complete three-task portfolio result is asserted.
