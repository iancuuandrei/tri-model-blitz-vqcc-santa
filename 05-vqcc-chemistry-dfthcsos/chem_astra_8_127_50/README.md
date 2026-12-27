# Real FeMoCo76o113e, seven-bit DFTHC-SOS

The best full-XOR family is **260,128,220.152643** at **(9,127,45)**. The 8-block target and the two score targets were missed. This is a local verifier result. Nothing was submitted to Kaggle.

Use [best.zip](best.zip) for the numerical factorization and 15 compiled loaders. [RESULTS.json](RESULTS.json) ties the final score to the numerical screens and budget calculations. [best.receipt.json](best.receipt.json) binds the ZIP, its 16 members and the canonical circuit digest. The [source bundle](source.zip) contains code, licenses, numerical inputs, plans and receipts. It contains no KMBs.

## Verification

The public seven-bit angle table is Ertuğrul Özer's Apache-2.0 V15 numerical archive, retrieved by file name and checked against the public manifest. [Provenance](provenance.json) and [NOTICE](NOTICE) give the digest and attribution. The accepted control keeps its tree and angle words. I changed the weight and offset arrays to leave small positive margins. Its one-body residual is only about 1.04 × 10⁻¹¹ Ha below the ceiling, so portability across LAPACK versions merits a recheck.

The planner consumes integer words, never external binaries or extracted public plans. The 3+8 split represents each mixed address tensor by paired low-function planes, selected by nullspace solves. It maintains a sliding basis of high address functions. A released qubit is measured and its sign is corrected by a quadratic polynomial in live controls. The 4+7 split uses an entire bank basis and groups of independent outputs. The generator rejects any plan borrowing known values of incoming words. It selects the least expensive generated plan per loader before encoding the KMB.

[The proof](best.proof.json) covers all 1,219 contractual addresses. It propagates 35 independent formal incoming target bits through each serialized loader. It checks every measurement phase coefficient separately, restores the address, clears scratch, rejects nonlinear uses of target data and permits no Z_POW. The 15 loaders contain 1,695 HMR instructions in total. Invalid addresses outside the specified range are excluded. [The qhdl scan](best.qhdl.json) found no free retain or measure-out sites. No savings from that scan were assumed.

[Default](best.default.json), [salt A](best.fe76-source-xor-a.json) and [salt B](best.fe76-source-xor-b.json) use 64 shots per address, with the original verifier selecting the seed from the canonical digest and salt. Each call reloads the reference. For I/O speed the multi-salt runs used a private RAM directory under this workspace with byte-identical copies of the packaged verifier, FCIDUMP, fixed shifts and kickmix. The copy script compares the bytes before use and records the [source hashes](official-inputs.json). The original verifier and files are unchanged. The earlier 3,721-CCX run also used the installed project interpreter and verifier directly.

At 3,642 CCX per pass, the 6,422 heuristic Toffolis and 7,284 loader Toffolis give 13,706 in total. Q is 405 with a maximum loader width of 128. At the measured effective normalization it would take another 228 CCX off each pass to beat 251,511,662.47, or 426 to beat 243,995,920.05. These break-even figures hold only for this factorization and width.

## Numerical search

The [initial screen](screen.json) uses the official metric functions. The [polished screen](final_screen.json) rechecks against the actual FCIDUMP. A failed numerical trial has no circuit score. The four smaller shapes tested here all exceeded the 20 mHa two-body limit. This finite search gives no infeasibility bound.

| Shape | One-body error (mHa) | Two-body error (mHa) | Numerical gate |
|---|---:|---:|---|
| 8 × 127 × 50 | 25.956 | 36.215 | Fail |
| 8 × 127 × 51 | 25.975 | 38.182 | Fail |
| 8 × 128 × 48 | 26.113 | 39.118 | Fail |
| 9 × 127 × 44 | 26.132 | 20.295 | Fail |
| 9 × 127 × 45 | 19.999999990 | 19.999993924 | Pass |

The four failed rows use the final one-body and rotation trials. They still miss both error gates. On the 44-copy trial the one-body descent reduced its residual from 79.218 to 26.132 mHa. Copy rotations reduced the raw normalization from 483.44 to 295.07. These moves preserve the two-body integrals. The best accepted control retains the original numerical seed's angle table and uses guarded weights. For reproducibility a tiny alternative copy rotation on the passing control is logged separately and excluded from the delivered family.

The first compiled family used 3,721 CCX per pass. Selecting low-cost plans across the two address splits reduced that to 3,649. Changing the first group of bank functions and the number of retained directions on slots 7 and 11 saved a further 4 and 3. The final per-slot counts are 262, 260, 234, 232, 235, 260, 236, 262, 235, 232, 232, 263, 235, 232 and 232. The proof checker rejected five deliberately damaged in-memory controls, including a target-to-target CX that would be invisible on an all-zero word input. See [negative.json](negative.json).

* [init.py](init.py) initializes a scratch trial with pivoted QR of the spectral square root and successive rank-one projector fits. The primary warm start redistributes the weakest of nine blocks over the remaining eight, then truncates the local copy spaces. No external circuit is needed.
* [train.py](train.py) uses the orthonormal lower-triangle coordinates of Sym(76). Each orbital is a product of the sines and cosines along its root-to-leaf path. For the packed factor X, the derivative of ‖XᵀX − G‖²/4 is X(XᵀX − G). PyTorch differentiates backwards from that adjoint through the weights and tree, with CUDA graphs and block-preconditioned L-BFGS. Float32 search results are rescored in float64. [sweep.py](sweep.py) tests all five shapes. [progressive.py](progressive.py) changes the locking order.
* [rank2.py](rank2.py) proposes both one-step neighbors of every angle. A row change d adds d zᵀ + z dᵀ to the Gram residual with z = wᵢ X + ‖wᵢ‖² d / 2. Simultaneous updates include the quadratic cross terms. [projected.py](projected.py) compensates the part inside the local projector span and retests the accepted batch. The search uses a shortlist. It does not certify local optimality.
* [finish.py](finish.py) propagates subtree signs to the parent for a specified top-bit convention. The reverse-mode, rank-two, sign and neighbor checks are in [checks.json](checks.json). [onebody.py](onebody.py) alternates discrete row updates with continuous offsets, recomputing the eigenvector assignment. [rotate.py](rotate.py) searches orthogonal copy rotations that leave the reconstructed tensors unchanged.
* The supplied maoxin123 ledger lists 28.057 mHa at 240 iterations for (8,127,50). Its 20.38 mHa figure extrapolates from an estimated continuous limit and a different quantizer. I found no corresponding measured seven-bit checkpoint in that ledger. The primary local continuous fit reached 16.4285 mHa, the first fully quantized weight fit 47.8654 mHa, and discrete refinement 36.2150 mHa.

## Reproduction in WSL

Keep this directory under the same VQCC project, two levels below the directory containing the supplied data and .venv. Run commands from here. The C++20 planner uses g++. The numerical optimizer used PyTorch 2.11.0+cu128 on an RTX 5050, with NumPy 2.3.5 and SciPy 1.18.1. Set VQ_PYTHON to an interpreter containing those libraries if the local torch environment is elsewhere. The shell wrapper binds the workload to logical cores 10 through 12 and sets numerical thread counts to one.

```bash
bash replay.sh verify best
bash replay.sh emit
bash replay.sh rebuild
bash replay.sh train
```

The first command runs Google's installed CLI for each salt on the extracted submission folder named best. The second regenerates the KMBs from the saved locally synthesized text plans, audits them and verifies the replay. The third recompiles the C++ planner from vendored source and reruns the full plan search. The last retrains and screens the tensors. The saved table is the exact reproducibility input. Floating-point retraining is hardware sensitive and can follow a different sequence of discrete moves. Use a fresh extraction for retraining or rebuilding to preserve the logged checkpoints. The separate search mode accepts a new numeric archive with angle_words and the six official entries.

The submission ZIP contains only the dfthcsos part of the competition. The original source, preparation scripts and supporting receipts remain separate.
