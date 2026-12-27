# Reproduce the FeMoCo76o113e raw-data build

This is the Apache-2.0 source for the independent three-group experiment. The separate historical control is covered by control-source.zip. The result archive is the chemistry component only. No Kaggle upload was made.

## Inputs and software

Start from an empty extraction. Point Project to the existing VQCC root containing data/official/verifiers/dfthcsos, data/official/kickmix/kickmix.so and .venv/bin/python. The official raw file is FeMoCo76o113e.fcidump, 128,128,348 bytes, SHA-256 e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd. The required fixed shift archive is FeMoCo76o113e.fixed_shifts.npz, SHA-256 7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87. The loader checks both before use. No public numerical tensor, KMB, donor plans or circuit-derived data enter the raw training and synthesis path.

The observed native stack was Windows, Python 3.13.7, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128 and an NVIDIA GeForce RTX 5050 Laptop GPU. WSL Ubuntu used the project's Python environment, NumPy 2.5.5, SciPy 1.18.1, g++ in C++20 mode and the official kickmix binary. The RAM-stage launcher needs unprivileged user and mount namespaces, taskset and /usr/bin/time. FE76_CPUS designates the two available WSL logical CPUs. The supplied PowerShell example uses logical CPUs 6 and 20. Adjust the pair on machines with different CPU numbering.

## Build and verification

In PowerShell from the extraction directory on the original machine, run

~~~powershell
.\replay.ps1
~~~

For another project location and native interpreter, use

~~~powershell
.\replay.ps1 -Project 'D:\path\to\04-google-quantum-vqcc' -Python 'D:\path\to\win_gpu_venv\Scripts\python.exe'
~~~

The default reads the FCIDUMP, trains the factors, quantizes them, tunes the offsets, builds the binary family from the resulting integer table, proves its action, calls the official verifier three times and validates the archive and receipts. Keep assertions enabled. Use a fresh directory for each run. To regenerate the exact measured circuit family independently of GPU arithmetic, run the same command with -UseCheckpoint. That switch reads the archived clean.npz in checkpoint. The default retraining path never opens the checkpoint. Repeated GPU and LAPACK computations on different versions may select different discrete updates. Always check the output hash and numerical gates.

The stages can also be run separately. In Windows set DFTHCSOS to the package directory under the official verifiers, then run the native interpreter with train_clean.py. Under WSL in the same directory, export PROJECT as the absolute WSL project path, set FE76_CPUS to two available cores and run

~~~bash
bash run_wsl.sh emit clean.npz reproduced 10
bash run_wsl.sh proof reproduced
bash run_wsl.sh verify reproduced
"$PROJECT/.venv/bin/python" -B check_receipt.py reproduced
~~~

For diagnostics, run lineaudit.py and gridreport.py with Python. Before gridreport.py, use bash run_wsl.sh grid to build grid.csv.gz from reference.npz. The table enumerates the requested grid and does not include the separate three-group feasibility experiment.

## Numerical method

1. raw.py imports the original reference loader. Pack each symmetric pair with an off-diagonal factor of square root two. The resulting 2,926 by 2,926 target includes the mandatory particle-number shift. Its eigensystem and the shifted one-body matrix form the generated reference cache.
2. starts.py constructs unit rows from basis elements and seeded orbital pairs, adds locality-dependent perturbations and solves regularized least squares for a partition of the leading eigenmodes. The selected shape is R=3, B=381, C=138, seed 442. It keeps exactly 1,219 addresses. The original requested ranges were screened separately.
3. fit.py optimizes the squared Frobenius residual by compact preconditioned L-BFGS with CUDA graph replay and tangent gradients after normalizing the rows. The continuous fit runs for 8,000 steps. regularize.py then applies three increasingly strong smooth squared L1 penalties on the factors over 4,100, 3,900 and 5,200 steps. The penalty controls an upper bound on the nuclear norm. These are FP32 training operations with double-precision diagnostics and no BF16 throughput claim.
4. qat.py applies signed binomial-tree quantization, a straight-through derivative and three interpolation stages. It checks full-grid cost before accepting the changes, then refits weights on the fixed grid. discrete.py screens one-step angle changes using a first-order residual term and rank-update terms, retests simultaneous candidates against the full residual and refits weights after each cycle. All saved candidates are checked in float64. The ten-bit path uses four discrete cycles.
5. solve_sos.py minimizes a smoothed convex gap function of the identity offsets at fixed X. It decodes the resulting one-body eigenvectors on the same tree. scale.py solves a small constrained rescaling problem and bisects back to a checked feasible point. The raw SLSQP search reported a positive directional derivative, so the feasible bisection and direct metric checks are essential. Scaling along each group's offset direction and dividing that offset by the same scale leaves the one-body matrix unchanged. rotate.py reduces the exact column L1 expression by orthogonal copy rotations. canonical.py maps signed internal radii to a sign-extended interval without changing any row projector.
6. generator.py converts each XOR delta table to algebraic normal form. It recombines prior products, then decomposes mixed coefficients between four low bits and two successive windows of high functions. For low forms L,M and high forms H,G, the product (L+G)(M+H) supplies LH+MG after correcting the pure terms LM and GH. Earlier terms can be fanned into later targets. The small second window calls fast_meet.cc for possible joint rank reductions. This is a bounded search. Every proposed reduction is checked by exact binary elimination and again through the serialized KMB. The 7-bit solve143.py path is specialized to the control geometry. Its fixed 35 target wires and 82 scratch wires do not fit with 50 target wires. This is why the independent build uses a different scheduling routine with the same strict emitter.
7. specialize.py parameterizes only the upstream compiler and symbolic checker for the new word width. No official code is patched. The strict emitter reserves a clean fan-out qubit and uses HMR with a conditional phase correction. independent.py checks serialized circuits against an independently computed XOR delta. It forbids every word control. With no reads of the word registers each incoming bit necessarily passes through unchanged apart from its address-dependent XOR. Both checkers track each measurement sign separately. The proof covers all 1,219 contractual addresses. No behavior is assumed for padded addresses.
8. admit.py calls the unmodified official verify function three times in sequence. It keeps the default 64 shots per address, never passes an explicit seed, and records each salt, canonical digest, ZIP members, peak RSS and charged resources. The launcher compares its temporary copies byte for byte with the original package, including FCIDUMP and kickmix. The process uses a 2.8 GiB virtual address limit plus a bounded 256 MiB private mount. See the measured RSS in the receipts. No --threads option exists on this verifier. BLAS is single-threaded and CPU affinity is bounded to two logical CPUs.

## Same-host replay evidence

The independent full retraining produced the same clean.npz SHA-256, 1c2f82c3a8e417617ece3b6e74a3cff919826a9bfc1bb6a6428d3bc40477fd68. The compiler regenerated all 16 admitted member hashes on a separate extraction. The evidence folder includes the stage-by-stage hashes, proof records, salted verifier output and archive receipt. Loading and resaving the numeric arrays with the Linux NumPy build gives different ZIP-level bytes from the Windows clean.npz. The member comparison is against the measured WSL submission.npz.

## Scope of the results

The proof and costs pertain to this specific factorization and circuit family. The physical energy of the many-body ground state is not recomputed. The host's fixed upper energy and the SOS estimate determine the gap. A passing local verification does not decide competition eligibility. The separate audit explains the hard lower bound on effective normalization, the allowable shifts, the score formula and the grid's rank exclusions. See AUDIT.md and the supporting evidence for the measured limits.
