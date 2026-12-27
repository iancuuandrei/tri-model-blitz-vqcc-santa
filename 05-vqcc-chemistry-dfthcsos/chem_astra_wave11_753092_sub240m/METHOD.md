# Wave 11 • Sequential FeMoCo ANGLE synthesis

Both local releases passed the unmodified official verifier with all three salts and rebuilt byte for byte. Both requested performance targets remain open. No Kaggle upload, remote evaluation or GPU work was performed.

| Table | Prior local CCX/pass | Wave 11 CCX/pass | Saved | Loader width | Charged qubits | Charged Toffolis | Official cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Guarded, (9,127,45), b=7, J=5 | 3,398 | 3,386 | 12 | 127 | 405 | 13,194 | 250,410,931.70424822 |
| All-green #37, (9,129,46), b=8, J=6 | 4,485 | 4,097 | 388 | 128 | 436 | 15,437 | 316,501,090.1913581 |

Guarded trails the supplied public 3,210 reference by 176 CCX and misses 3,150 by 236. It saves 59 relative to the 3,445 local #42 full-XOR build. The all-green release lowers the supplied #42 cost by 16,005,914.15 and misses 310M by 6,501,090.19. It would take 98 further CCX savings to get below 4,000. The comparisons use the supplied baselines and the local #42 method report. No public binary was run or inspected.

At fixed normalization and dimensions the guarded cost is 405 × 46.862103744172565 × (6,422 + 2c), where c is CCX per pass. The all-green cost is 436 × 47.02467653245807 × (7,243 + 2c). These imply maxima of 3,111 for guarded below 240M and 3,938 for all-green below 310M. A 3,150 guarded circuit at this normalization would cost 241.45M.

## Inputs and licensing

The sole numerical seeds in the source archives are the assigned guarded.npz and the numerical submission.npz member of the #37 release, renamed green.npz. The latter already contains the trained #37 parameters and quantized table. Its raw FCIDUMP provenance is inherited from #37. The rebuild starts there, reads the official reference integrals and fixed shifts for a fresh constrained refit, and synthesizes all circuits. It does not repeat the preceding #37 training. Guarded has external numerical ancestry through Ertuğrul Özer v15 and the James Barlow distribution. See its provenance record. It has no raw-only claim.

New work is Apache-2.0. These are source builds that adapt local #42 solvers and utilities. The new lowering, numerical model, proof and six-word streaming algorithm are in the source archives. Each carries LICENSE, NOTICE, inherited credit files and SPDX headers. Competition data retain their own terms. There is no imported KMB, fitted subspace, spaces.json, external gate list or optimized coefficient checkpoint in either build archive. The expected digests are read for comparison only.

The local copies of [kirilltym's explanation](https://www.kaggle.com/code/kirilltym/quantum-circuits-exact-gauge-5-word-qrom) and [goodpjw2008's refit](https://www.kaggle.com/code/goodpjw2008/qcc-past-the-one-norm-kink-lb-33-9682) were used for concepts. The former credits Syed Asad Ali as original public circuit builder. No code, fitted matrices or circuit bytes from those notebooks enter this build. The sequential input convention is the one described in [host discussion 753092](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/753092) as supplied in the brief and reflected in the local official verifier.

## Contract and the actual sign freedom

A loader sees each legal address with either the previous word batch or the next one. The first previous state is zero. Each circuit has to exchange the two states, preserve selection, and restore clean scratch and zero phase. The three unused slots of the final six-word batch are zero. No claim is made for other incoming words or unused addresses.

A local pi shift on an internal edge flips a subtree. It need not negate the entire orbital. Flipping only the sign bit at edge index 1 failed the signed-vector comparison on all 1,219 guarded and all 1,237 all-green rows. The diagnostic makes no numerical changes to the releases.

For a prescribed top-bit XOR, propagate signs up the Givens tree in reverse edge order. If daughter signs are p and c, first replace the angle t by (-1)^(p XOR c) t modulo a full turn. Choose f as the XOR of its two leading bits and the desired bit. Toggle the half-turn bit by f and carry p XOR f toward the parent. Substitution into sine and cosine verifies both child signs. The surviving root sign cancels from the projector. The integer LSB stays unchanged, while several other bits may move.

The guarded input already encodes address products with masks 3, 5, 6, 9 and 10 on all 15 batches. The proposed extra six or seven invariant lower bits do not occur. On each of the ten 4+7 transitions every individual LSB changes at 594 to 650 addresses across the tested columns. The bitplane delta does have zero mixed rank. Subtracting the row and column through the origin makes an additive h-only plus l-only function disappear. That property permits cheap fan-out and does not permit reading the raw LSB as a common control. The full delta ranks are 35 at batch zero and 30 on every following batch.

The alternative gauges were decoded and tested using a shared 4+7 diagnostic on complete banks. The numbers below are sums of mixed output ranks, not gate counts. In particular the 4+7 diagnostic is a different partition from the all-green circuit's 3+8 computation.

| Requested gauge | Guarded | All-green |
|---|---:|---:|
| Low quadratic products | 385 | 507 |
| Cubic and quartic monomials | 399 | 509 |
| Single low-code indicators | 399 | 507 |
| Dense three-bit-low bank functions | 404 | 516 |
| Zero top-bit XOR | 399 | 507 |

The higher-degree changes on guarded preserve projectors but lose lower-bit relations. The guarded release retains the existing five low products. The largest absolute projector component difference after the actual edits was 3.52e-16 on guarded and 9.44e-16 on all-green. This is floating-point readback of an integer sign or zero-parent transformation. The separate continuous-weight refit does change the chemical metrics.

## Guarded synthesis

| Batch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CCX | 245 | 240 | 220 | 215 | 222 | 240 | 222 | 240 | 219 | 216 | 216 | 240 | 219 | 216 | 216 |

The guarded generator starts with the original numerical gauge. The zero-parent mask is computed by exact integer sine and cosine zero tests. Only 1,945 of 2,315 zero-parent cells changed. There were no live edits. Every adjacent delta is solved against the edited table. The gauge extraction uses two CNOTs into each clean temporary and the same two CNOTs at exit. A preloaded scratch copy remains unchanged during all data writes. Both endpoint encodings have the same top-bit XOR. This removes five low products in each of ten 4+7 circuits and three in each of four 3+8 followers. The first loader pays its own initialization. The 62 removed products refer to this run's unshortened decompositions. Differences in the numerical gauge and the joint fits explain the different comparison with #42.

For the 4+7 split a product (y(l) XOR g(h)) AND (z(l) XOR f(h)) contributes yf XOR zg to the mixed matrix. The two remaining pure terms are included in the affine correction. Stages of five or six output coordinates share fans, earlier products and admissible cell edits through binary elimination. The factored high basis starts from the 3- and 4-bit subalgebras, uses 68 high products and satisfies the partial-bank check. The ten loaders together cost 2,181. The remaining five use a 3+8 quotient, a narrowed bank scaffold and live-basis exchange. They cost 1,205. Their physical control forms and HMR repairs are synthesized anew.

### Four-indicator test

For a fixed write A AND B, shifting its controls by u and v on a group changes its value there by Bu XOR Av XOR uv. A direct displacement on that group can absorb uv. The diagnostic builds the linear map on four disjoint groups of eleven banks at low code 15. All forty group maps have full row rank, either 253 or 264. A separate deletion test computes the rank of the writes modulo the cache on the complementary addresses. Each of the 16 single-code omissions and the joint omission of codes 6, 7 and 15 left all 141 to 148 writes independent on each applicable loader. Every write has nonempty fan-out. Thus preserving these outside control products and changing only their fans, affine offsets and on-group controls cannot delete a write. This explains why the tested grouping did not pay for itself. The public mixed high-basis redesign was not reproduced. The test imposes no bound on a different global basis. The release contains no extra group CCX.

## Six-word synthesis

| Batch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CCX | 328 | 313 | 313 | 314 | 315 | 314 | 314 | 313 | 314 | 313 | 313 | 313 | 320 |

The input has six zero sign bits and three identically zero parity combinations of the six LSBs. Those combinations involve slots (0,1,2,3), (1,2,4) and (0,2,5). A reversible change of coordinates exposes three clean work wires. The reverse tree transformation replaces the sign coordinates with one low product a0 AND a1 and five dense, deterministic 155-bank functions, generated from seed 7087. Their XOR with the penultimate word bits exposes the controls. The first circuit writes all six. Middle circuits retain them. The last retains three and clears the three padded slots. In total 59,267 angle cells changed including 679 zero-parent cells, and 621 decoded rows acquired an overall minus sign. No extra dead-cell optimization is claimed on this path.

A seven-coordinate low derivative times 39 independent outputs gives 273 feature coordinates. A Walsh-guided search chooses 22 dual restrictions. Each batch covers the needed subspace with 125 paired planes and a singleton, spanning 251 coordinates. The singleton has one vanishing low component. It still costs one CCX. The mixed-identity check reconstructs every bank. Each multi-target write conjugates a CCX by CNOTs on its fan, so it needs no reserved product wire.

The live basis grows by ANDs steered toward successively shorter prefixes of future high demands. At saturation the compiler removes a direction that preserves the longest feasible sequence of later demands. Three low monomial wires may acquire bank-dependent offsets in this exchange. Control synthesis compensates the offsets and the measurement phase repair explicitly includes them. The remaining low quadratic stays available for cubic erasure. In the first tested version the final erasure incorrectly reset this retained control. Exact readback rejected that build. The shipped code only resets the corresponding scratch wire when the first batch actually creates one.

| Six-word CCX source | Count |
|---|---:|
| Paired and singleton output writes | 1,638 |
| Initial high directions | 896 |
| High directions created on demand | 1,514 |
| Extra high directions for final erasure | 9 |
| Low products | 40 |
| Total | 4,097 |

A six-dense-bank prototype without the planted low product used 4,110 CCX and passed local symbolic checks. It is an intermediate experiment only. The selected run also changed the cover and prefix effort, so the 13-gate difference is a combined change. Only the two release archives were submitted to the local official verifier.

### A limit of this fixed schedule

For this exact ordered set of controls, let P be the rank of all prefix controls plus the explicitly initialized low basis modulo the permanent selection, invariant gauges and constant. Let S be the corresponding suffix rank without charging the initialized lows a second time. At each cut at most 72 dynamic directions fit after excluding the independent data targets and protected state. Each new non-output AND creates at most one direction. With ephemeral output writes, at least P + max(0, S - 72) other ANDs are needed. Maximizing over the cuts, adding 126 writes per batch and summing gives 4,016. This calculation uses the valid-domain truth tables in cover_audit.py. It rules out reaching 4,000 by rescheduling cache creation alone while keeping that control order, protected state and initialization. It does not bound an alternative order, factorization, use of data controls or gauge.

## Continuous optimization and numerical checks

The reference reader checks the official FCIDUMP and fixed shift digests. The refit uses packed, multiplicity-scaled symmetric coordinates and analytic derivatives. Anchor the two-body residual at the initial table. For each block set D = W Wᵀ - W₀ W₀ᵀ and let K be the squared orbital overlap matrix. The squared error change is the inner product of D with K D K plus twice its inner product with the projected original residual. This avoids subtracting two large reference norms. One-body gradients use matched eigenvalues and the exact assignment at every evaluation.

Both paths ran 80, 100 and 120 reduced L-BFGS iterations at smoothing parameters 1e-6, 2e-7 and 3e-8, followed by 180 orthant-wise iterations on the exact one-norm. The smooth scalar penalty was sqrt(w² + eps²) - eps. Trial points were restored to the constraints and rejected on assignment changes. Exact-zero entries remained fixed during orthant restoration. Guarded had three near-tied alternative assignments with margins below 1e-7. The refit used their analytic eigenvector sensitivities to target positive overlap margins of 1e-4. On #37 a trial toward the full error limits changed assignment. The selected run instead kept the starting residuals and moved the gap inside the allowed region.

| Metric | Guarded | All-green |
|---|---:|---:|
| Initial effective normalization | 46.862097009450 | 47.038225122088 |
| Verified effective normalization | 46.862103744173 | 47.024676532458 |
| One-body error, mHa | 19.9998200000 | 18.2283422993 |
| Two-body error, mHa | 19.9998200000 | 19.9255583878 |
| Gap, Ha | 3.91489815000023 | 3.91489815000023 |
| Exact zeros in refitted coordinates | 8,008 | 6,503 |

Guarded paid about 0.000006735 in effective normalization to meet the stricter error margins. Its savings came from circuit synthesis. The six-word normalization decreased by about 0.013549. The exact best feasible point was retained within each trajectory.

## Admission and evidence

The independent reader parses the serialized v2 packet stream, restricts the opcode set to X, CX, CCX, HMR and conditional Z, CZ, NEG, and checks register layouts and wire ranges. One bit-sliced calculation places both incoming states on all legal addresses. Measurement j records a new independent phase coefficient equal to the removed truth table. Each controlled phase toggles precisely that coefficient. Classical outcomes never drive data gates in this instruction subset. Thus all coefficients vanishing is sufficient for every measurement history, including arbitrary simultaneous choices. The proof compares final addresses, words and clean scratch directly. There are zero Z_POW gates.

| Result | Guarded | All-green |
|---|---:|---:|
| Addresses | 1,219 | 1,237 |
| Forward plus reverse transitions | 36,570 | 32,162 |
| HMR outcomes per pass | 1,463 | 2,459 |
| Independent address, direction and phase checks | 3,566,794 | 6,083,566 |
| Fixed mutations rejected | 300 / 300 | 260 / 260 |
| Native clean build peak job commit, bytes | 509313024 | 508997632 |

The source checker records its own set of consequential deletions. The independent fixed test suite selects twenty cases per loader from the intact baseline trace before any mutation is run. It deletes five nonzero guarded phase repairs and five active data CCXs, corrupts five gauge extractions or empty inputs, and damages address restoration in five ways. No failed mutation was filtered out of the fixed suite. Results are in fixed.json. Copies of the auxiliary audit scripts in evidence.zip run from the rebuilt source directory.

The unmodified Google verify.py SHA-256 was 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d. Its CLI has no thread-count option. The WSL Ubuntu launcher accepts --threads 2, pins two CPUs, sets library limits of two, disables GPU access and caps the process address space at 3 GiB. Guarded used CPUs 0 and 1 and all-green used 18 and 19. Each salt used the default 64 shots per address, without seed overrides. Pre- and post-run manifests agree for both the official package and the submissions.

| Salt | Guarded shots | Peak KiB | All-green shots | Peak KiB |
|---|---:|---:|---:|---:|
| Empty | 78,016 | 951,924 | 79,168 | 955,616 |
| wave11-sg-A | 78,016 | 951,112 | 79,168 | 956,660 |
| wave11-sg-B | 78,016 | 950,756 | 79,168 | 955,460 |
| Total shots | 234,048 | | 237,504 | |

Every salt returned PASS and the same score within its family. These are local official verifier results. No live leaderboard score is claimed.

## Reproduction and identities

Each source.zip contains its own README, the single numerical seed, native C++20 sources, Python drivers, official hash manifest, licenses and notices. Extract to an empty Windows directory. With the tested project layout run the commands below. The cold rebuild refits the numerical data, compiles all loaders, performs symbolic admission and compares each member and the complete ZIP against the expected hashes. The measured cold builds used Python 3.13.7, NumPy 2.4.4, SciPy 1.18.1, MinGW-w64 g++ 13.2.0 and native AVX-512. The 2 GiB bound applies to each Windows build tree. Floating-point trajectories and compiler results on different software or CPUs have not been tested.

    python -B -u bounded.py rebuild.py
    wsl.exe -d Ubuntu -- bash certify.sh --threads 2 best

| Identity | Guarded | All-green |
|---|---|---|
| Input SHA-256 | aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8 | 64d8531b609450ea6e8b29f83d1ab34db7f3777827614357141fedccd7c59bec |
| Source ZIP SHA-256 | 5255aa58476aac9535bce4bc9dbaa35f3434d22055d6e885b8a4ccc3f0031f54 | 881683feefd26b7b3819a2dbd244047c5cf2464f3278a1801d920b982362f8ff |
| Best ZIP SHA-256 | aae492b8c64a1c6dd86802f799bd9a0320e44cb96c3ed3d7d931c3adac65f50f | e707f9ac5c3e6045c98abe40a1e1972be9e2ca2456bda5f7c0ba664369efc4eb |
| Official submission digest | 4b485365960ca8bb60747fe38cfd26cc714b2cd0da19f148198377050301360d | c4234f17c71cba45ee3441a90a6878954615875feb8975f7c2f8c6168b91d9d6 |

The two best.zip archives are byte-identical to their clean rebuilds, including all 16 and 14 members. Each evidence.zip includes the salted JSON, run metadata, seed calculations, pre/post manifests, resource logs, proof, mutations, gauge experiments, numerical trajectory, build log and checksums. Per-release and root SHA256SUMS.txt files bind the delivered artifacts.
