# Reproducing V3-APEX

Use native Windows PowerShell, the RTX 5050 Laptop GPU on device 0, and a fresh copy of the V3 source in its own directory beside the supplied V2 workspace. Copy the top-level Python sources, provenance and notices to an empty destination. All training directories are created once. Never rerun a stage in an occupied directory. Keep both the official package and the original V2 runs read-only.

```powershell
$python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:DFTHCSOS = 'D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos'
& $python -B -X utf8 -u .\selftest.py
& $python -B -X utf8 -u .\resources.py
```

## Inputs

The two permitted V2 parents use the official FCIDUMP and fixed shift file. Their own continuous-fit trees are used during the extensions. V3 computes new cluster trees for locking. Their initial guesses used pivoted Cholesky, spatial grouping, PSD Procrustes and 600 projection steps with seed 42. A nonnegative 7,600-step warmup preceded 45,500 signed steps. The other shapes begin with the same initializer directly in V3. The four input hashes, actual source versions and optimizer history are recorded in the run events and the two V2 lineage files.

| V2 shape | Signed phase lengths | Continuous archive SHA-256 |
| --- | --- | --- |
| 11/127/37 | 11000, 12500, 10500, 11500 | 7b5ee3893f88ab042d8cbe75adf077ba140e71170e5cefd7cb60a482918f1dd5 |
| 10/127/41 | 9000, 10500, 12000, 14000 | 9fa1f7eff865d9c17254f690a56407345c4d7f13c9ca031f47011bb4c31871e8 |

The signed stages used γ of 8.0319e-6, 2.4096e-6, 4e-7 and 4e-8, with a smooth absolute weight of sqrt(w² + 1e-8) and β = 1e-5. The fixed shifts are never optimized. The V3 loader checks each V2 archive, training event digest and three source hashes and recomputes the original continuous error. The [provenance directory](provenance) contains source and training logs. The corresponding factor files are read only from the two V2 paths.

The optional commands below independently rerun those historical continuous stages using their archived source. The helper stops at the original call to the tree tournament and records any digest difference. No older quantized table is loaded. These two optional replays were not required for the measured campaign. A different BLAS, CUDA, or hardware environment may change an optimization trajectory.

```powershell
& $python -B -X utf8 -u .\replay_parent.py R11
& $python -B -X utf8 -u .\replay_parent.py R10
```

## Measured R11 sequence

```powershell
& $python -B -X utf8 -u .\train_v3.py R11 continuous
& $python -B -X utf8 -u .\campaign.py r11lock
& $python -B -X utf8 -u .\anneal.py R11 rescue
& $python -B -X utf8 -u .\sharp.py R11 endgame
& $python -B -X utf8 -u .\release.py runs/R11/sharp_endgame submission_11_127_37_official.npz
& $python -B -X utf8 -u .\focus.py R11 focus
& $python -B -X utf8 -u .\polish.py R11 focus
```

The measured GPU work was serial. The optional all-angle penalty experiment and the CPU-only work on the first integer grid overlapped in time. Running the commands serially also respects the data dependencies. Every V3 GPU entrypoint uses a process mutex, disables TF32, requires at least 4.5 GiB free before launch, caps the PyTorch allocator at 2,688 MiB and empties the CUDA cache on exit.

* The continuous extension uses four 10,000-step blocks at γ = 4e-8, 1e-8, 2e-9 and 0. Each checkpoint records the raw error and a separate gap-corrected solution. Only the raw factors enter locking.
* The cluster tree is computed from the current fit. All three complete passes use 320 waves. Both relocks begin with zero locks and two blocks of free relaxation. The GPU optimizer uses a tilted matrix for the gap. Selection uses the error against the original Hamiltonian.
* The broad all-angle annealing experiment is an ablation. The successful focused continuation comes from wave 160 of the second full pass. It checks the source hash, preserves the 4,448 entries already locked, settles the rest for 3,200 steps, then uses 260 waves and a paired edit pass.
* The first CPU solver fits one-body words and offsets, then changes weights in the orthogonal complement of each offset. The second solver prices the augmented norm and enforces the measured normalization cap. Integer sign propagation makes the two high bits equal even at quarter turns. Whole groups of low-curvature bit edits are accepted only after checking the physical errors, gap and normalization. The final archives receive separate CPU readbacks.

## B = 63 and R10

```powershell
& $python -B -X utf8 -u .\campaign.py cliffs
```

The cliff screen processes 24/63/27 and then 22/63/33. Both fits use 7,600 positive steps and 55,500 signed steps, with 10,000 zero-flatness steps at the end. The launcher compares their continuous errors. A best error at or below 15.2 mHa immediately starts all three locking passes and the CPU endgame. The two shapes have 1,588 and 1,462 addresses respectively.

The measured 24-group result entered locking. The two-body error remained above the official cutoff after three passes, the pair search and the CPU finish. Its intermediate numerical files are retained in the run tree.

The complete R10 command is given below. It performs the continuous extension, three locks and CPU finish.

```powershell
& $python -B -X utf8 -u .\campaign.py r10
```

The measured R10 worker saved wave 320 and its candidate, then the official CPU worker failed to allocate 18.1 MiB of host memory while reconstructing X. The trainer exited and the device returned to zero. A fresh CPU process re-read the same candidate. The campaign preserved the original log and verified the SHA-256 values of its event stream, the checkpoint and the candidate. It also checked exact equality of the weights, angle words and edges before continuing. These recovery commands only apply to that specific interrupted state. A clean run should use the command above.

```powershell
& $python -B -X utf8 -u .\readback.py .\runs\R10\lock\candidates\SHL320\candidate.npz > R10_recovered_receipt.json
& $python -B -X utf8 -u .\resume_r10.py
& $python -B -X utf8 -u .\campaign.py single R10 endgame
```

The first R10 CPU receipt is linked to the saved file hash in [R10_recovered_receipt.json](R10_recovered_receipt.json). The original events remain in [events_before_resume.jsonl](runs/R10/lock/events_before_resume.jsonl). The new process rebuilt GPU optimizer buffers and resumed at the boundary between the first and second passes. The numerical factors and angle words of pass 1 were retained without alteration. Since the workers reinitialize some state at process boundaries, the uninterrupted and interrupted trajectories need not be bit-identical.

## Verification

Run the independent CPU reader from this directory. It pins the reference data and official Python code, checks archive dtypes and layout, validates the stored U against the decoded words and calls the unmodified evaluate_dfthc_angle_words function. The full audit includes continuous vector diagnostics, all saved intermediate candidates, all released tables, exact column histograms and resource projections.

```powershell
& $python -B -X utf8 -u .\readback.py .\submission_11_127_37_tight.npz .\submission_11_127_37_pruned.npz
& $python -B -X utf8 -u .\select_release.py
& $python -B -X utf8 -u .\audit.py
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free --format=csv | Set-Content .\gpu_final.csv -Encoding utf8NoBOM
& $python -B -X utf8 -u .\report.py
```

Executing a new audit writes new process IDs and timings. To check the original file digests, perform that check before writing new receipts or use a separate copy. The official checker and model are separate dependencies. The GPU solver uses NVRTC in memory. This campaign builds no circuit, performs no sampled circuit verification and sends no upload.
