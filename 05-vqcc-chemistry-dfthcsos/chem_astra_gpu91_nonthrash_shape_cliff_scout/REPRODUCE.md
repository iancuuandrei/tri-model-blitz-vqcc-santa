# Reproducing Astra GPU Scout 91

## Environment and inputs

Use native Windows x64, PowerShell 7 and an idle RTX 5050. The Python interpreter and all temporary paths are set by `env91.ps1`. The recorded stack is Python 3.13.7, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128 and CUDA 12.8. The only other dependency is the system Python installation with jsonschema, used to validate the discovery record. Python assertions must be enabled.

The project folder is one level below `sota_strike`. It locates the official `data/official/verifiers/dfthcsos` folder two levels up. The external read-only schema is at `../chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json`. Reference code, FCIDUMP and fixed shift hashes are in [provenance91.json](provenance91.json). That file also identifies the original #90 solver files, the local adaptations and the arrays produced by the official FCIDUMP reader.

The code in this directory uses the Apache-2.0 license and retains the inherited notices. No external trained state, topology or angle table enters the cold fit. The official reference data, evaluator and schema are external inputs. No verifier file is patched. Python bytecode and CUDA disk caches are disabled, and temporary paths and all experiment writes stay in the working directory.

## Check existing evidence

Run in this directory. The hash check expects the entire evidence tree. The audit verifies state arrays, the CPU receipt attached to each training checkpoint, conditional branches, the complete sequence of GPU jobs and both sides of each integer score budget. The all-state audit replays every corrected checkpoint on a new raw reference and requires exact equality of every metric. The last command reparses the original FCIDUMP in an isolated CPU process and verifies the selected continuous checkpoint, without replacing the archived replay.

~~~powershell
. .\env91.ps1
& $py -B manifest91.py --check
& $py -B audit91.py
python -B validate91.py
$receipt = Get-Content -Raw -LiteralPath .\independent_best.json | ConvertFrom-Json
& $py -B raw_audit91.py --dry
& $py -B independent91.py $receipt.source --dry
~~~

Stop on a nonzero exit code. The optional `& $py -B provenance91.py` compares the current environment and the local and upstream file hashes against the original provenance record. The official parser reads FCIDUMP again for the independent replay. Only after parsing does that process compare each raw array to the local cache. The evaluated vectors and weights come from the hash-checked corrected state.

## New cold run

In a fresh working directory with the same relative layout, place just the local Python and PowerShell sources, LICENSE and NOTICE. Leave out all logs, NPY arrays, state directories, receipts, JSON summaries, cache files and manifests. The training scripts refuse to overwrite a job log or checkpoint. Use the existing GPU environment and leave the device free for the full serial run.

~~~powershell
. .\env91.ps1
& $py -B -u prepare91.py
& $py -B provenance91.py
& $py -B -u campaign91.py
& $py -B ledger91.py
& $py -B audit91.py
& $py -B -u independent91.py
& $py -B -u raw_audit91.py
~~~

The pilot source directory named in `provenance91.py` is used only to compare code hashes. Training and evaluation require no pilot data. Each candidate starts with a new seed-42 pivoted Cholesky decomposition of rank R × C from the official integrals. The solver clusters and aligns those factors, projects onto positive semidefinite factors for 600 iterations, and solves in squared weights for 7,600 accepted steps. Each R × B row has an independent orbital. The signed solve uses the block Kronecker weight curvature, the orbital Gram preconditioner, 15-vector L-BFGS memory, FP64 residual anchors and a smooth signed weight penalty of 10⁻⁵. The flatness coefficient is zero throughout this continuous scout. Each checkpoint starts a fresh L-BFGS history for the next block. The tree in a continuous state is a placeholder for the Cartesian chart and never enters the error calculation.

A fresh CPU process loads each saved checkpoint and computes offsets from the density dual. If the gap allows correction, it scales the component of each weight group parallel to its offset and applies the inverse scale to the offset. It then rotates the copy space to reduce normalization cost. Full-precision eigenvectors of the resulting one-body target supply the first 76 rows. Both the uncorrected and corrected metrics use the official `evaluate_dfthc_vectors` on all rows, with fixed shifts. The continuous one-body error should be near machine precision. Seven-bit errors require a separate integer table.

All four math thread limits are one. CUDA is hidden from every CPU check and a Torch import fails that check. The worker working-set maxima are 1,160 MiB for training and 1,100 MiB for physics checks. The Torch allocator is capped at 1,960 MiB, leaving room below the 2,560 MiB device limit for the runtime. The launcher samples total device memory every six seconds and at job boundaries. Training also samples the device at stage boundaries and records allocator high-water marks. Every job calls torch.cuda.empty_cache() and exits before the next may start. Live allocations can remain at the in-process cache-clear sample. The launcher checks total device memory again after process exit and requires 0 MiB before proceeding. The Windows Python launcher PID in the sampling CSV can differ from the actual interpreter PID in the event stream.

An early stop at 15k requires both corrected error above 35 mHa and a drop smaller than 1 mHa since 10k for B ≤ 16. The other shapes run to 30k. Branches depend on each shape's final corrected error. A new run can select a different branch after changes to CUDA, BLAS or floating-point ordering. This experiment measures finite-step results with a single initialization. Repeating the checks on archived states and repeating the entire nonlinear optimization are separate operations.

## Resource arithmetic

For each measured λ_eff, use the unmodified SpinFreeData_V1 model with N = 76, χ = 10, β = 7 and five persistent angle words. Add the larger shared temporary requirement to the persistent qubits. The state preparation temporary space dominates at every tested shape even with loader width 128. T_nl includes outer and inner state preparation and Givens rotations.

For a loader count L per pass the conditional model is λ_eff × Q × (T_nl + 2L). The counterfactual scale is L = 3817 × H16 / 93 with no rounding. The b243 and b200 fields are the greatest integers producing a strictly smaller score than 243,000,000 and 200,000,000, respectively. Additional columns cover 243,730,000 and 243,995,920 and the common λ_eff = 46.94 case. The headroom fields subtract either the exact scaled estimate or its ceiling. These are conditional resource budgets even when continuous physics fails. No score, eviction count or successful loader follows from those projections.


## Regenerate reports for this outcome

When the admission set is empty, the following commands complete the run. The wrapper command `pwsh -NoProfile -File .\replay91.ps1` combines training and reporting in a fresh directory. If a changed environment produces an admitted shape, the continuous-only report builder stops and identifies that the Stage 2 branch is required. There is no trained or precomputed input in this wrapper.

~~~powershell
& $py -B gpu_final91.py
& $py -B results91.py
python -B validate91.py
& $py -B manifest91.py
& $py -B manifest91.py --check
~~~

The manifest includes the local raw-array cache, numerical states, checks, scripts, reports and logs. It excludes itself and runtime cache folders for bytecode and CUDA tools. A state hash covers its JSON manifest of individual NPY digests. The discovery ID is local to this run and validation reads the council schema without changing the archive.
