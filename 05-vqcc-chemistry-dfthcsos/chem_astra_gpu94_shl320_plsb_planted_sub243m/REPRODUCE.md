# Reproduce Astra 94

## Check the archived result

Use native Windows PowerShell from this directory. The supplied Python environment and local inputs are described in [env_notes94.md](env_notes94.md). The following command checks the manifest, verifies upstream pins, reopens the gate traces, checks every mutation, and performs an isolated fresh raw-FCIDUMP replay. It requires the read-only Google package at its current relative path. It writes no new evidence files.

~~~powershell
.\audit_input94.ps1
~~~

For a shorter independent chemistry check, read the final command inside audit_input94.ps1. The factorization is [best_submission.npz](best_submission.npz), the fresh receipt is [independent_best.json](independent_best.json), and [proof_best.json](proof_best.json) binds the 15 decoded programs to its physical words. Each file in the proof list is a gzip-compressed JSON array of operations. Wire 0 through 10 stores the little-endian address, 11 through 45 store five seven-bit words, and 46 through 127 are initially clean. HMR assigns a fresh bit index. Z, CZ and NEG in these operation lists refer to corrections conditioned on that index.

The check is exhaustive on both reachable endpoints of each legal address. The proof does not cover arbitrary unrelated input words. This archive contains no binary circuit submission. Its score is an arithmetic projection from the verified chemistry and gate counts. No official assessment of this new archive was attempted.

## Rebuild the experiment

Use [source94.zip](source94.zip) in a fresh sibling directory at the same depth as this run. Keep the original read-only reference locations from inputs94.json. The script refuses to overwrite a run directory. Open a shell in the new extraction and run the following command.

~~~powershell
.\replay94.ps1
~~~

The script is a serial recipe for this machine. A full numerical regeneration is sensitive to floating-point and GPU-library changes. The run used PyTorch 2.11.0+cu128, NumPy 2.5.5, Python 3.13.7 and the laptop RTX 5050. The optional schema check uses the system Python's jsonschema. g++ must be on PATH. The reconstruction uses the original hash-pinned steering and paired-plane DLLs from the read-only #93 directory and builds leader.dll and bank94.dll locally. The relevant C++ sources are included. Recompiling the reference libraries with a different compiler may change the deterministic search order. The ledger records the actual runs. The complete serial regeneration was not repeated.

The script first regenerates synthetic circuits and the curvature-optimal bank labels, checks the continuous states, searches leader schedules and reproduces the retained fixed-word control. zero94.py compiles a fully planted first loader by treating the sign as five high-only outputs. syntheticfull94.py exercises the rank-14 labels on a 15-loader synthetic fixture. The original process overlapped independent single-thread CPU tasks with the sole GPU trainer. The serial recipe separates them. All GPU executions are mutually exclusive. Each GPU wrapper checks the device after the process exits. The 320-wave trajectories start from the cold Astra 83 state in runs/D/probe/refined. pins94.py binds it to the 62,000-step fit events, phase5 and gap-corrected data. This run does not regenerate the 62,000-step upstream fit.

The experiment uses four trajectory implementations. train94.py performs the original two direct physical-chart trials. bounded94.py adds exact per-bank sign changes, a smooth interval penalty and hash-bound shared wave prefixes. cell94.py adds a conditional five-word feasibility search for the ten-follower diagnostic. periodic94.py evaluates the wall on the circle and recenters each free coordinate modulo a full turn. It replaces the diverged partial B2_14 pilot in the diagnostics directory. The old pilot is excluded from the regeneration. prefix94.py accepts only a prefix which made no parity-forced edits and for which every fixed word remains jointly feasible. The final masks cover 1,397 × 75 entries. recover94.py and polish94.py fill all 76 one-body rows while conditioning on rows 76 to 79 of the mixed bank, then search legal single and paired edits and refit the weights. controls94.py rechecks every transition at both checkpoints. fixedgrid94.py separately relaxes the normalization cost during 20 blockwise weight sweeps on eight fixed word grids. The diagnostic is checked by the same isolated evaluator. Any registry of passes must use the official receipt at the measured checkpoint.

The recipe covers the observed failed Arm B gate. A different result within 0.3 mHa of the limit requires evaluating the uniform m = 16 branch before drawing the same conclusion. The mixed-rank stress test is independent. A real pass on any new chain also requires a complete proof and independent raw replay. The report scripts check that the archived branch conditions still hold to prevent accidental reuse of the recorded conclusions.

## Reproduce the passing export separately

From a fresh extraction, dot-source env94.ps1 and run native94.ps1, then follow replay94.ps1 through the fixed-word continuation. The primary schedules in schedules.json are the selected upstream weight-independent compiler options. leader94.py searches the three previously 272-CCX leaders using seed 94. proof94.py re-emits every operation from the original numerical input with these new schedules. Additional B0 experiments have separate trial receipts. The unsuccessful request for 28 independent quadratic products was replaced by a rank guard and a feasible request for 27. The leading two high-address bits never overlap on the legal prefix, so one of the nominal quadratic products vanishes.

After the numerical search, export94.py chooses the lowest passing projected cost among the rebound chains and performs another raw replay. It reproduces the control export without a GPU when the source extraction has no SHL run folders. The data-dependent finalists are selected by actual checks. The archived best is a new fit of W and offsets with unchanged Astra 89 B words. The five search stages in costfit94.py and four in extension94.py reached their iteration limits. Their outputs are finite candidates without convergence or optimality claims.

## Evidence and attribution

* [RESULTS.json](RESULTS.json) separates historical certification, new numerical and symbolic verification, and score projections.
* [verified94.zip](verified94.zip) contains the numerical export, receipts and the 15 compressed gate programs. Extract it and run python -B read_archive94.py for a stand-alone symbolic replay.
* [trials.csv](trials.csv) and [gpu_jobs.csv](gpu_jobs.csv) preserve run-level outcomes. The 320-wave trajectories have full initial and final table checks and separate pre-recovery diagnostics in waves.csv. Intermediate diagnostics are separate vector-only receipts, never accepted as full tables.
* [LICENSE](LICENSE), [NOTICE](NOTICE), [NOTICE89](NOTICE89) and the notices directory preserve Apache-2.0 attribution. The Google evaluator, molecular data and trained input states remain external source dependencies.
* [SHA256SUMS.txt](SHA256SUMS.txt) covers the evidence directory except the manifest itself.


