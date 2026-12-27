# FeMoCo76o113e full-XOR compiler results

**255,914,849.01052374 with 3,531 CCX per pass.** Google's unmodified local dfthcsos verifier returned PASS on all three salts. The improvement over the supplied certified family is 20 CCX per pass and 759,165.97 score points. Neither requested threshold was reached. No submission was uploaded.

The run uses 76 orbitals, shape (9,127,45), five seven-bit words per batch and 1,219 contractual addresses. The 15 serialized loaders have 662,008 operations, maximum width 128 and reaction depth 1,704. The score uses Q = 405, the 6,422 heuristic Toffolis and 7,062 loader Toffolis across both traversals.

## Deliverables

* [best.zip](best.zip) has the lowest verified cost. The original weights, offsets, U and tree are unchanged. Of the 91,425 angle words, 386 differ from the supplied certified family. Each changed entry occurs at a zero incoming tree amplitude. Decoded vectors changed by at most 3.29 × 10⁻¹⁶ in one component.
* [fixed.zip](fixed.zip) is the strict compiler-only control. Its submission.npz matches the original certified file byte for byte. It passed a separate 234,048 shots across three salts at 3,534 CCX per pass and 256,028,723.9062567. [Fixed-family evidence](fixed.receipt.json) identifies the files and salts.
* [RESULTS.json](RESULTS.json) contains the cross-checked ledger, numerical metrics, per-loader counts, profile experiments and remaining gaps. [SHA256SUMS.txt](SHA256SUMS.txt) binds the deliverables and the extracted best family.
* [source.zip](source.zip) contains Apache-2.0 source, uncompiled classical plans, the supplied numerical input and verification records. No circuit binary, compiled executable, GPU checkpoint from a failed fit, official data or verifier is included. See [NOTICE](NOTICE) for attribution and [provenance.json](provenance.json) for the numerical source lineage.

## Admission

| Salt | Shots | Score | Status |
|---|---:|---:|---|
| Empty string | 78,016 | 255,914,849.01052374 | PASS |
| fe76-source-xor-a | 78,016 | 255,914,849.01052374 | PASS |
| fe76-source-xor-b | 78,016 | 255,914,849.01052374 | PASS |

All 234,048 shots used the same [canonical submission digest](best.receipt.json). The [verifier log](best.verify.log) and [input manifest](official-inputs.json) identify Google's verify.py by SHA-256 `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`. The WSL wrapper copies the original files unchanged into a private, process-scoped tmpfs under the run directory and compares the bytes. The independent [kickmix-engine run](best.engine.log) used a local copy of the warm FCIDUMP cache and matched both digest and score. Its shots are excluded from the three-salt total.

The one-body error was 19.999999989600514 mHa and the two-body error was 19.99999392407913 mHa. λ_eff was 46.862097009445804, Λ was 282.43169232694913 and E_gap was 3.9148980495810974 Ha. The one-body margin is only 1.04 × 10⁻¹¹ Ha. Numerical portability to another LAPACK build is untested.

The [proof](best.proof.json) rereads the serialized KMBs. Each state value carries 1,219 truth-table bits and 35 independent incoming-word coefficients. No word qubit controls any operation. Every address is restored, the 35 words' bits receive their specified XOR, and scratch ends at zero. Each HMR result is a separate formal variable. Its coefficient is the measured truth table XOR all corresponding sign corrections and must vanish at every contractual address. All 3,478 coefficients vanished. The whitelist excludes Z_POW and unsupported instructions. Addresses 1,219–2,047 are outside the contract. The [six negative controls](best.negative.json) were rejected. The [qhdl audit](best.qhdl.json) found no further static Toffoli savings and checked equivalence and the full-XOR proof after recolouring.

## What changed

| Loader | Supplied | Selected | Saved | Construction |
|---:|---:|---:|---:|---|
| 0 | 260 | 256 | 4 | 3+8 encoded basis |
| 1 | 256 | 255 | 1 | 3+8 encoded basis |
| 2 | 227 | 227 | 0 | 4+7 C-4 |
| 3 | 224 | 223 | 1 | Joint 11-row solve |
| 4 | 229 | 229 | 0 | Recompiled after loader 3 |
| 5 | 258 | 255 | 3 | 3+8 encoded basis |
| 6 | 229 | 229 | 0 | 4+7 C-4 |
| 7 | 257 | 253 | 4 | 3+8 encoded basis |
| 8 | 227 | 227 | 0 | 4+7 C-4 |
| 9 | 224 | 224 | 0 | 4+7 C-4 |
| 10 | 228 | 226 | 2 | Joint 9-row solve |
| 11 | 257 | 254 | 3 | 3+8 encoded basis |
| 12 | 227 | 227 | 0 | 4+7 C-4 |
| 13 | 224 | 223 | 1 | Joint 11-row solve |
| 14 | 224 | 223 | 1 | Recompiled after loader 13 and solved jointly |
| **Total** | **3,551** | **3,531** | **20** | |

For the five 30-output batches the program searches the order of pairs of bank controls in two binary quotient spaces. It steers a cache with products of available forms, then frees a direction while preserving as many forthcoming operand equations as possible. The terminal scratch space depends on the entire release sequence. [exacttail.cc](exacttail.cc) simulates this chronology while choosing four protected quadratic combinations. [steer.py](steer.py) finds scratch XORs in the quadratic span of the surviving controls, installs a triangular CX basis and measures in reverse. The costs of the early and terminal searches are bounded. The linear solves and checks of each returned basis are exact.

The 4+7 path uses the 68-product bank hyperplane and 11 low products. For loader 10, [lastblock.py](lastblock.py) imposes seven common row constraints, then [meet.cc](meet.cc) searches two families of modifications in the quotient left by the first three outputs. The resulting 66-dimensional space admits 33 paired products. For loaders 3, 13 and 14, [holes.py](holes.py) includes paired same-column changes of dead cells to preserve the partial-bank parity. Eleven constraints give dimension 64 and 32 products. The GF(2¹⁶) Lovász rank tests are randomized. Each extracted pairing is reconstructed and checked in GF(2). The solver does not certify global optimality over possible relation spaces. Neighbouring deltas are recompiled where necessary.

## What limits further gains

At this Q and λ_eff the strict 251,511,662 threshold requires at most 3,414 CCX per pass. The 243,995,920 threshold requires at most 3,216. The remaining gaps are **117** and **315**. The first figure cannot be closed by scheduling the same five 3+8 covers alone. Each needs 144 independent bank directions beyond the free bits and constant. The selected family constructs 767 such products in total. Even if it achieved 720, the family would still cost 3,484 CCX per pass. This argument fixes the ten C-4 loaders, the five 3+8 covers, low functions and control forms. A different decomposition or table can change the bound.

For the omission experiment all 15 loaders were also synthesized in the C-4 geometry. The five 30-output ones each required 265 CCX there. [omission.py](omission.py) replaces a high-basis complement by independent products sharing one factor. For a required operand with retained coefficients u and omitted coefficients v, the encoded storage matrix M must satisfy uM = v. The controls generating the omitted products must have zero response. Each common-factor transition can be factored at binary rank cost. [windows.cc](windows.cc) screens 3,072 shuffled orders for each width and loader. A short constrained terminal batch is used when the quadratic span stalls. Every selected alternative was emitted and proved symbolically.

| Retained omitted products | Max loader width | CCX per pass | Symbolic passes |
|---:|---:|---:|---:|
| 0, direct C-4 reference | 126 | 3,585 | Costed reference |
| 6 | 121 | 3,993 | 15/15 |
| 7 | 120 | 4,096 | 15/15 |
| 8 | 119 | 4,225 | 15/15 |
| 9 | 118 | 4,305 | 15/15 |
| 10 | 117 | 4,395 | 15/15 |

The 230,400 partition trials reduced width, but the high products already fit the direct C-4 cache. The alternative had to pay for each change of encoding. The 117–121 qubit widths do not reduce Q because the inner state preparation determines the shared workspace. The selected family uses encoded erasure on the 3+8 path and direct cache construction for C-4.

The installed qrom-plan uses five eight-bit signed-gauge words. [diagnose.py](diagnose.py) duplicates bit 6 into an eighth bit to preserve all seven active bits for the information screen. Its output concerns its own padded ANF geometry. The emitted seven-bit circuits use the source planner. The additional seed search exported classical plane factors from source. No reference KMB or reconstructed public plan was an input.

## Numerical experiments

[cotrain.py](cotrain.py) ran with PyTorch 2.11.0+cu128 on an RTX 5050. The fitter uses a priority topological order, shared low-bit codes, progressive freezing, signed-weight Gauss-Newton updates and FP64 residual checks. The final discrete stage fixes all angles. A priority-only reorder destroyed existing correlations, lifting the sum of mixed ranks from 385 to 450. Replanting shared codes on that order returned to 385. Two runs keeping the original order planted 15 new relations, reducing each of loaders 5, 7 and 11 from rank 30 to 25. Neither met the physical criteria. The closer single-relation trial also failed.

| Trial | Extra relations | One-body mHa | Two-body mHa | λ_eff |
|---|---:|---:|---:|---:|
| [Initial 15](planted15.json) | 15 | 701.06 | 152.21 | 56.615 |
| [Priority order](priority.json) | 0 | 740.77 | 159.79 | 56.207 |
| [One coupled parity](bridge1.json) | 1 | 42.18 | 21.04 | 49.122 |
| [15 coupled parities](bridge15.json) | 15 | 1,204.52 | 150.30 | 73.711 |

These are local numerical screens. The failed training weights were kept out of both submission archives. The [coupled 15-relation candidate](bridge_compile.log) compiled to 3,514 CCX per pass. The three newly rank-25 batches each cost 236. All 15 [symbolic checks](excluded_trial.proof.json) passed against that candidate's table, but the numerical errors ruled it out before official verification. The measured gate count also exceeds the 3,414 target.

## Replay

Extract the source archive in a fresh directory directly under the VQCC project's sota_strike directory. Use WSL2, g++ with C++20, NumPy with bitwise_count, SciPy, the installed Google distribution and kickmix. Set VQ_PYTHON to the local WSL interpreter if it differs from the original setup. Keep assertions enabled. [run.sh](run.sh) limits affinity to three logical CPUs and library threads to one. The new search starts with the supplied classical source plans and guarded numerical seed. The seed folder preserves the original compiler and its own rebuild procedure.

* `bash reproduce.sh emit` emits and proves all 15 loaders, runs the negative controls and compares the 16 fresh file hashes with the admitted receipt.
* `bash reproduce.sh solve` builds the new native solvers, reruns the successful searches from the seed plans and compares the final plans and numerical arrays.
* `bash reproduce.sh admit` repeats emission and the three official salts. `bash reproduce.sh full` adds the solver run.
* `bash reproduce.sh fixed` checks the byte-identical numerical control on three salts.
* `bash reproduce.sh masks` rebuilds and proves the five compressed alternatives. It uses the intermediate paired table whose C-4 reference includes the original loader 10.
* The optional GPU trials use `python cotrain.py planted15 0 2 14`, `python cotrain.py priority 1 2 14`, `python cotrain.py bridge1 4 4 36` and `python cotrain.py bridge15 3 4 36` in the supplied Windows GPU environment. They read the original local FeMoCo reference caches. After building the native solvers, `python cost_training.py bridge15 5 7 11 0 1 2 3 4 6 8 9 10 12 13 14` prices the quantized candidate under WSL.

The [solver replay](regeneration.log) reproduced all 15 plans and every numerical array in a separate directory. A separate [emission run](reemit.log) reproduced all 16 submitted files byte for byte. The source-only archive omits qualification binaries and official data. For repackaging, [evidence.py](evidence.py) and [pack_results.py](pack_results.py) also need the local run's two verified ZIP archives and their extracted contents.
