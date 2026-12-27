# Real FeMoCo search and compilation

All experiments start from the official FeMoCo76o113e sample. The fixed shift entries in the output come from the supplied fixed-shift file. The physical inputs and scoring functions live in the read-only competition package. Only the newly written code in this island is offered under Apache-2.0. The official assets retain their own terms.

## Quantizing the factorization

1. Read the packaged FCIDUMP through its checksum-checking loader. Work in a lower-triangular basis for symmetric orbital matrices. Diagonal elements have unit weight and off-diagonal elements have weight √2, so the Euclidean inner product of two packed matrices equals their full Frobenius inner product. The search cache holds a 2,926 by 2,926 target, with the fixed shift included. The final CLI always reads the original FCIDUMP.
2. Invert the rotations from the leaves toward orbital zero. Choose the sign of each collapsed subtree so its signed integer angle is in the half-open interval [−2^(b−2), 2^(b−2)). This makes the top two bits of each stored word equal after reduction modulo 2^b. The only possible net orientation change is a global sign on a unit vector, which preserves its outer product.
3. For each group, let A have rows equal to the packed unit-vector projectors, M = w wᵀ and X = wᵀ A. The two-body residual in this basis is F = Σ Xᵀ X − target. To control rounding noise, take derivatives of ‖F − F₀‖² where F₀ is the residual of the unrounded sample. Its derivative in A is 4 M A (F − F₀). Pull the gradient back through the projectors, then through the ordered Givens rotations in reverse order. Scale each angular coordinate by its incoming squared amplitude and the squared norm of the corresponding row of M A. Propose random subsets of single-step integer changes. Keep an iterate only if the full ‖F‖ improves. The winning 10-bit run took 20 iterations followed by 75 more with a new deterministic generator seed. The two-body residual went from 0.04001462 to 0.01908695 Ha before copy truncation.
4. In each group diagonalize X Xᵀ and retain a common number C of eigenmodes. Align that subspace with the heavy original columns by orthogonal Procrustes. This projection can change both errors and the SOS energy. Re-evaluate the projected factors.
5. Rotate pairs of the surviving copies of the augmented matrix [wᵀ | H2_I] together. This last operation is orthogonal. It preserves Σ Xᵀ X, the one-body correction and the norm of the native offsets H2_I − Σ_b w. The quantity optimized by a pair update is the sum of squared row L1 norms. For any two columns in that pair, their cross term is proportional to the maximum of the absolute dot product and the absolute value of a sinusoid in twice the angle. Between sign crossings the term is either constant or concave. Testing all coordinate zero crossings and the current orientation suffices. The resulting sweeps optimize individual pairs, with no global optimality claim.
6. Zero retained w entries below the selected absolute threshold, correcting H2_I to keep the native offsets fixed. A one-dimensional root solve scales w to target a gap of 3.91525 Ha. This changes the Hamiltonian approximation, so it is charged to the two-body residual. Rebuild the one-body target from the final decoded two-body rows, diagonalize, and quantize its eigenvectors. Reject out-of-budget candidates.

## Geometry and rank controls

These are packed numerical screening results. Only the official CLI reports certify a circuit family.

| 11-bit control | Two-body residual in Ha |
|---|---:|
| Supplied balanced tree, direct rounding | 0.02503537 |
| Correlation minimum spanning tree | 0.03437835 |
| Balanced tree with the minimum spanning tree's breadth-first order | 0.02516872 |
| Balanced tree with orbitals ordered by weighted mass | 0.02488330 |
| Supplied tree after 20 angular descent steps | 0.01806553 |
| Remove weakest group from that iterate | 0.02963242 |
| Regress onto 59 projectors per group | 0.06114477 |

The orbital mass order improved direct rounding slightly. The long discrete run used the supplied balanced order. The screen does not establish which ordering would win after independent long runs. The 10-bit search retained C = 31. The tested C = 30 fit gave about 0.020108 Ha with the same weight cutoff and failed the two-body gate. See [geometry.json](runs/geometry.json), [the 10-bit search](runs/best10.npz.json) and [the 11-bit search](runs/best.npz.json). The outer search's projected scores use a five-word differential cost model for ranking within a fixed precision. Final costs use the emitted circuits.

## Four-address XOR loader

The four-lane version uses three 10-bit words per batch. For each of 994 high addresses h, let A, B, C and D be the target differences at addresses 4h through 4h + 3. If x is the lowest address bit and y is the next one, the result is

```text
A XOR x (A XOR B) XOR y (A XOR C) XOR xy (A XOR B XOR C XOR D).
```

In the 27-dimensional affine basis for each word triple, this requires 81 difference bits. The tree touches 12 selection wires, 30 word wires, 80 clean difference wires and six tree wires. After the tree returns its wires, recover the last difference with a quadratic polynomial of the 10 high bits and the 80 loaded bits. The solution uses 11 products of linear parities on each of the 25 real tables. One more AND provides xy. Insert each of the 81 controlled differences into its public pivot. Correct the HMR phases on h using 26 low monomials and 30 high-tree Toffolis. This totals 1,024 tree Toffolis + 11 products + 1 conjunction + 81 controlled updates + 56 phase corrections = **1,173 Toffolis per circuit**. The public targets retain their incoming XOR state for arbitrary inputs. See [four_lane.py](four_lane.py) and [the compiler log](runs/four.log).

## Six-word XOR loader

For each address, split its 75 words into batches of six and pad the last batch with zeros. Let F be the current batch XOR the previous batch, with zero used before the first batch. For address 2h + l, the desired reversible oracle XORs

```text
F(2h) XOR l · D(h),     D(h) = F(2h) XOR F(2h + 1).
```

All calculations use the entire real table of 1,988 address pairs. Gaussian elimination of the affine column space of D leaves 54 independent bits. Reconstruction CNOTs are conjugated around the update, so the word registers can enter in an arbitrary state.

- The tree writes the even row straight into the public target, plus 49 independent difference bits into a clean lane. It recomputes two high prefix flags around each lower subtree and toggles the last split directly with a multi-target Toffoli. Peak live wires during the tree are 12 selection + 60 target + 49 lane + 7 tree = 128. Identical subtrees are merged when present. The dense final tables produced zero such prunes. Local PMH-style elimination groups identical column patterns when two conjugating CNOTs cost less than the removed toggles.
- Recover the other five differences as Boolean degree-two polynomials of 66 features. The features are the 11 high address bits, 49 loaded differences and six additional products. Solve each polynomial on **all** address pairs. Symplectic elimination of its alternating quadratic matrix gives products of linear parities. The diagonal terms reduce to linear terms over GF(2). The same scratch wire is used for each polynomial, copied to its target under the low selection bit and measured by HMR. Live wires are 12 + 60 + 49 + 6 + 1 = 128.
- After the 49 stored difference bits are measured, the phase to cancel is the dot product of all 54 measurement outcomes with the exact difference row. Apply a GF(2) subset transform to five low bits of h. The 26 nonlinear monomials cost 26 temporary ANDs. A unary traversal of 63 upper blocks costs 61 more. Measurement-conditioned Z and CZ operations correct the phase. The measured difference table depends only on h and can be uncomputed with 87 Toffolis. This is a Berry-style phase unlookup.
- The separate clean two-swap SelectSwap and plain unary modes provide real-table comparisons. On the first four-word sample batch the two-swap mode used 2,184 Toffolis, the pair-difference mode 2,113 and the plain unary mode 3,974. See [arbitrary-target checks](runs/compiler.log). Those measurements cover one sample batch and do not give a family score.

Every emitted family is checked for the absence of Z_POW. The official 64-shot command checks the forward and reverse circuits on all addresses. Sampling cannot guarantee correctness of every possible measurement record. The benchmark score is a resource estimate, and the coefficient residuals do not certify an end-to-end many-electron energy error.

## Code map

- [model.py](model.py), [refine.py](refine.py), [rotation.py](rotation.py) and [outer.py](outer.py) implement the numerical search.
- [screen.py](screen.py) and [probe.py](probe.py) reproduce geometry, rank and precision controls.
- [qroam.py](qroam.py) implements the common compiler, the two-swap version, the differential version and phase unlookup. [quadratic.py](quadratic.py) implements the interpolation and the six-word backend. [four_lane.py](four_lane.py) uses the same interpolation for four-address blocks.
- [compile_family.py](compile_family.py) writes circuits and their per-batch statistics. [check_compiler.py](check_compiler.py) exercises arbitrary target bits in kickmix.
- [replay.py](replay.py) replays the winning settings. [finalize.sh](finalize.sh) stages a complete family and runs the unmodified CLI. [audit.py](audit.py) cross-checks both canonical digests and creates the result manifest.
