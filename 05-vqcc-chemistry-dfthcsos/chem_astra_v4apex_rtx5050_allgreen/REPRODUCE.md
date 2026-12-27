# V4-APEX native replay

Use the supplied Windows Python environment and an empty sibling work directory under `sota_strike`. Copy the Python sources, license and notices into that directory. The programs use relative paths for the official package and the permitted R10 parent. The RTX 5050 must be device 0.

Each GPU process holds the Windows V4 mutex, disables TF32 and limits the PyTorch allocator to 2,688 MiB. The drivers and other reservations contribute to the device samples. Every GPU stage synchronizes, empties the CUDA cache and exits. The supervisor waits for process exit before starting the next worker. Its launcher PID can differ from the actual Python PID in the stage events. A separate CPU subprocess runs the unmodified official evaluator with CUDA hidden and no PyTorch import. All commands below run in the new workspace.

## Inputs and provenance

The continuous B28 and B26 jobs each initialize from the official FCIDUMP and fixed shifts. Both start with seeded pivoted Cholesky, spatial grouping, PSD Procrustes, 600 positive projection steps and 7,600 positive-cone steps. The signed Block-Kronecker solve uses smooth absolute weights and β = 10⁻⁵. Its first five phases use γ of 8.0319×10⁻⁶, 2.4096×10⁻⁶, 4×10⁻⁷, 4×10⁻⁸ and zero for 11,000, 12,500, 10,500, 11,500 and 10,000 steps. The optional 12,000-step extensions use zero γ. The raw grid enters locking. Separate gap-corrected continuous vectors are diagnostics.

R10 continues only the permitted raw-derived V3 continuous state. The V3 metadata ties it to a V2 seed-42 raw fit with 7,600 cone and 45,500 signed steps. V3 then ran four 10,000-step blocks. The V4 loader checks the parent, events, lineage, five historical sources, input hashes, shape, step counts and independently recomputed e_c. The provenance records trace the prior training. This run did not retrain the historical V2 and V3 parents. No earlier integer table enters training.

| File | SHA-256 |
| --- | --- |
| Official FCIDUMP | `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd` |
| Official fixed shifts | `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87` |
| V2 R10 raw parent via V3 lineage | `9fa1f7eff865d9c17254f690a56407345c4d7f13c9ca031f47011bb4c31871e8` |
| V3 R10 continuous parent | `2c591616bb33a961ada2bb490d4d4348a7d36ab6ad1dddb464235e2f74f35b65` |
| V3 R10 continuous events | `7aedc2b41990bc8dd0f57b1637cd84ae4b05259f0ccf7e10759255c07703da11` |
| V3 R10 lineage | `a5f1cd065ff2551aebcb7c3d96ac513d4b0bbe65bd45fd97ed6a7a0dbe2d0da3` |

## Commands

```powershell
$python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& $python -B -X utf8 -u sweep.py
& $python -B -X utf8 -u validate.py
& $python -B -X utf8 -u j5_costs.py
& $python -B -X utf8 -u campaign.py all
```

The measured B28 continuous command was launched directly with `train.py B28 continuous`, then monitored by `monitor.py` and followed by `campaign.py continue`. The `all` command covers the same dependencies. Every lock uses the measured cluster tree and three 320-wave full passes. The second and third reopen all angles. A focused continuation keeps the second pass at wave 160, refits all free variables for 1,500 + 1,700 steps and uses 260 waves. The early alternative starts at the third pass at wave 120 and uses 352 waves. Final selection before the one-body fit compares reconstructed two-body error. A provisional one-body readback is never a release.

The solver stores its continuous arrays and partly locked checkpoints as individual NPY files with per-array hashes. All NPZ files produced in this directory are integer grids. Their first readbacks are stored beside the candidates. Final releases are copied from these checked files and independently checked again by the audit.

The four protected B28 files are listed in `protected_B28.sha256`. Copy this manifest to the replay directory before running the optional B28 extensions. These extensions pin the exact measured tight table. A different BLAS, device, CUDA build or local optimization trajectory may produce different hashes. Use a separate run directory for such a replay. The recorded stage event files contain the source hashes at launch. Development of later stages overlapped earlier training.

```powershell
& $python -B -X utf8 -u campaign.py single B28 mixed
& $python -B -X utf8 -u compact.py
& $python -B -X utf8 -u campaign.py group B26
& $python -B -X utf8 -u group_edits.py
& $python -B -X utf8 -u wider.py
& $python -B -X utf8 -u wide_finish.py
& $python -B -X utf8 -u lower_rank.py
& $python -B -X utf8 -u select_table.py
& $python -B -X utf8 -u lower_rank.py
```

The grouped edit search, wider search and two CPU finishes ran during B26 training with CUDA hidden. Serial replay preserves their inputs. The measured files under `runs/B28/mixed` were generated on the GPU with no overlap with other GPU stages. Their candidate archives have provisional one-body rows. The compact and wider searches use the same fixed inputs, actual word constraints and fresh one-body solutions. The final fixed-offset solve preserves each constrained word, including entries on zero-amplitude tree branches.

## Recheck the delivered files

To check the original digest list, do so before regenerating anything. A fresh audit changes the recorded process IDs and timings. These commands do not train.

```powershell
& $python -B -X utf8 -u manifest.py check
& $python -B -X utf8 -u loader_map.py
& $python -B -X utf8 -u audit.py
& $python -B -X utf8 -u chart.py
& $python -B -X utf8 -u report.py
```

The exact XOR maps describe table reconstruction at legal addresses. A compiler must still fit its workspace, implement uncomputation and pass the circuit verifier. No WSL build, simulation of submitted circuits or upload is part of this campaign.
