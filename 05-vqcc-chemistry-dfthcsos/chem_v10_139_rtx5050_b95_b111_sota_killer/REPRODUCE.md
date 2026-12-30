<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproducing experiment 139

Use PowerShell in this directory on the assigned RTX 5050. The Python paths and thread settings are in env.ps1. The source of the fit is the #113 portable numerical engine and its official data. The local copies include #135’s NVRTC, working-set guard, raw replay and physical tree selector, #132’s fixed H2_I snapper, the #126 tree, #123's angle codes and the supplied #04b continuous method. The CPU compiler loads the original official Windows verifier, native Kickmix and sibling Apache-licensed compiler modules through guard136.py. The #100 build requires a fixed 1,473-row input. It cannot consume the new shape directly.

The #123 controls are byte copies of margin_fit1, pair111_fit1 and three_fit2. Keep their original shapes and the upstream notice files. The raw verifier verifies digests against raw_replay.json. The continuous evaluator uses the packed target for fitting and never confers pass status. All candidate tables must have a separate raw receipt.

## Replaying the saved exports

Stop the campaign before replaying. Use a fresh copy for independent reproduction because replay creates new timing and RSS records. All job outputs, native files and temporary compiler paths belong under the assigned directory. PYTHONDONTWRITEBYTECODE must remain enabled to protect sibling libraries.

```powershell
. .\env.ps1
$files = Get-ChildItem .\exports\*.npz | ForEach-Object FullName
python -B replay135.py @files
python -B report139.py
```

## Starting from the pinned seeds

Use an empty output tree for a fresh fit. Preserve inputs, trees, the three imported controls, data, source, notices and native libraries. The initial warm seed is inputs/original.npz after a successful warm run. Restore it to inputs/15_95_29.npz only in a fresh copy. The local copy of job_04b is for source provenance. The generated continuous139.py adds the missing accepted point and gradient updates to the original solver. The wall-clock budgets mean that a rerun can follow a different optimization trajectory.

```powershell
. .\env.ps1
python -B adapt139.py
g++ -O3 -std=c++17 -shared -static -o local139.dll moves111.cpp arrange139.cpp prefix.cpp
python -B replay135.py exports/margin_fit1.npz exports/pair111_fit1.npz exports/three_fit2.npz
& $py -B -u wave139.py margin three
python -B -u campaign139.py all
```

Each GPU worker checks free memory and sets the allocator cap to min(0.35, 2800 MiB / device capacity). The worker working set is bounded at 920 MB. Compiler workers run separately with a 183 MB limit and one thread per numerical library. Use only one GPU worker at a time. The campaign launches a separate process for each stage, waits for exit, and logs device-wide measurements in logs/hardware.csv. The optional wave argument is for the initial launch when logs/wave.log is being produced by the first worker. The halt marker is checked between stages and at lock checkpoints. Removing a prior halt marker is a manual choice. The checkpoint loader restores angles, weights and the active mask.

The 15/95/29 lock uses 300 stages, 180 steps per early stage, 153 per late stage, a 480-step final solve and StageLM. The remaining shapes use 280 stages and 160 early steps. The topology comparison includes the physical tree. The exact sign recurrence is checked on reconstructed projectors. solve_one, coupled refits and the offset snapper precede promotion. The first projection tries B14 rank 16 L12 and rank 20/22 L15 fallbacks from margin_fit1, and B8 from three_fit2. The alternate solver uses per-bank and per-lane labels to meet the same mixed-rank target, with no L12 mask requirements on L15. It optimizes only one new pair at a time. Already fixed words and their tree edges must be identical after each new projection. Internal optimization steps are not candidates.

## Circuit checks

```powershell
. .\env.ps1
python -B -u compile139.py three_fit2
python -B -u compile_second.py three_fit2
python -B report139.py --final
```

The second run can reuse the first three compressed-loader receipts and KMBs in compiled/three_fit2_v2 for B10, B12 and B14. Each reuse requires a matching SHA-256 over both input and output words and the stored KMB. The second run reduces the requested initial quadratic count and adds a #136 fallback. New qualifying tables can be supplied by stem to compile139_next.py. Verification records 4 independent batches of 16 shots per legal address in both directions. Each loader also undergoes symbolic proof and fault rejection. The whole family uses the actual submission NPZ and edge array as seed inputs. A release must have a lower measured walk cost than #134. The official WSL certification is separate.

 
The three principal families also have separate last-address native fault tests. Run these on the host Python after family compilation.

```powershell
python -B -u faults139.py three_fit2_v2 flex_margin_b10_r22 pair111_fit1
```

The adapted #134 fixture verifies the unmodified official source-file hashes, native wheel digest and per-submission digest. It inserts a reversible predicate for the last legal address, mutates selection or phase, and requires the original verifier to raise the expected exception. Clean one-shot recovery must also agree with all words and the measured cost. These additional checks are independent of the 64-shot family verification and the per-loader symbolic mutation tests.

## Final replays

After the scheduled campaign, the following commands attempt one unrestricted rescue of each optional shape and audit every exported table in a fresh process. The audit checks the original hash pins, coefficient and angle metadata, raw thresholds and the frozen tree and word columns of the rank-code trials. The results and checksums are generated after all workers have exited.

```powershell
. .\env.ps1
python -B -u extra139.py
python -B -u audit139.py
python -B report139.py
python -B pass_chart.py
python -B report139.py --final
```
