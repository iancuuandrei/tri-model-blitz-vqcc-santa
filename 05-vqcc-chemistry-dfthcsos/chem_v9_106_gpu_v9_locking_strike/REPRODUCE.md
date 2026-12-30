<!-- SPDX-License-Identifier: Apache-2.0 -->
# Numerical lineage for V9-TITAN 106

## What the archive establishes

Five tables for 15/95/29 passed the raw numerical gates. Each contains brot, angle_words, tree_edges, U, W, H2_I, H1_I and Hsym_lower. The word address order is 76 one-body rows followed by the two-body rows in group-major order. The full physical loader has yet to be compiled. No count or score follows solely from the mixed ranks.

The reference Python environment is the Windows virtual environment selected in [env.ps1](env.ps1). The official modules and their packaged molecule remain outside this directory. The #105 fit files and #101 candidate tree arrays are read-only sources. The input pins in [results.json](results.json), [inputs.json](inputs.json) and [raw_replay.json](raw_replay.json) distinguish the packed matrix and the freshly parsed data. The local C++ files accompany the supplied #104 and #101 numerical DLLs. No third-party trained reference table was used.

Run the commands below sequentially from this directory. The optimization commands overwrite similarly named run and check files, so retain the original checked directory for comparison. Numerical trajectories may vary with BLAS, CUDA, and library versions. The archived tables and their replay hashes define the measured results.

## Training and search

The first command below establishes the tree search input. The original run pinned that tree in a separate initialization job. The 24/63/24 diagnostic used another instance of the same search. Its first run used the warm relock schedule and the second used the finer stages.

```powershell
. .\env.ps1
& $py -B -u v9_lock.py 15 a 240 154 1.3e-6
& $py -B -u campaign.py '24,b,new,240,136,8e-7,1.35,1.22,0,180,4' '15,a2,a,240,132,7e-7,2.4,1.5,1,245,4'
& $py -B -u micro.py search15 finish:bg1:b1:0.11 '15,a3,a,1.3e-6,240,4,103,0.67,0' grid:a3:a3g:4 finish:a3g2:a3joint:0.085
& $py -B -u micro.py residue:a3joint_0.npz:lsb20:20 '15,a4,tree15_1,1.45e-6,240,5,109,0.67,0' grid:a4:a4g:3 finish:a4g2:a4joint:0.085
& $py -B -u micro.py search24 '24,b2,tree24_1,2.4e-6,232,3,88,0.67,0' grid:b2:b2g:3 finish:b2g2:b2joint:0.105
```

The two-body optimizer uses the tilt from the fixed-shift density witness. The angular basis is the product of ordered Givens split derivatives, including at a zero child. For a fixed collection of normalized rays the Schur term removes the in-group projector span under a Gauss–Newton approximation. This local calculation is exact for that model. The tree search and staged locking remain heuristic. A sign recurrence rewrites a completed grid to the all-zero carrier chart without changing its projectors. During discrete polishing the local model shortlists singles and pairs. An aggregate FP64 evaluation accepts only improving edits.

## Followers and normalization

```powershell
& $py -B -u layout.py 'a4joint_start.npz,t2,12-20+14-16,7315' 'a4joint_start.npz,t3,10-20+12-20+14-20,6106' 'a4joint_start.npz,t16,12-16+14-16,7821'
& $py -B -u chains106.py 'a4joint_start.npz,n1,4-20+5-20+7-20+8-20+10-16+12-16+14-16,966' 'a4joint_start.npz,c3,11-20+12-20+14-16,7182'
& $py -B -u frontier.py boost:a4joint_4.npz:base:uncoded boost:t2_0.npz:duo:coded 'a4joint_start.npz,v3,10-22+12-20+14-20,9363' 'a4joint_start.npz,v4,8-24+10-22+12-22+14-20,8145' 'a4joint_start.npz,v16,12-16+14-16,10621'
& $py -B -u rematch.py 't3_start.npz,rem3,10-20+12-20+14-20,6106' 'v3_0.npz,remv3,10-22+12-20+14-20,9363'
$env:COLD_GRID='1'
& $py -B -u rematch.py 'v4_0.npz,rem4,8-24+10-22+12-22+14-20,8145'
```

For a follower with target mixed rank m the code constrains a 30-bit transition through 30−m binary parity checks. The syndrome is an XOR of a high-address table and a low-address table. Those two terms disappear in the mixed matrix. The one-body rematch keeps the low terms, the bank spanning addresses 64 to 79 and every later bank fixed. It changes only the first four bank labels and the assignment of the first 76 rays. The measured rank for each split is independently checked on the actual exported integer words.

## Verification

Run the exact qualify.py line in [RESULTS.md](RESULTS.md) to replay the delivered exports and archived control ledger. A fresh CPU-only process reads the official FCIDUMP for each export, calls the unmodified evaluator, and compares all saved numerical metrics. The internal checks reuse the last read-only parse. The control ledger includes every table inside the physical error caps and selected failures. Additional exploratory control branches are retained under checks and runs. The verified numerical arrays are byte-identical copies of the check files named in [selection.json](selection.json).

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
& $py -B -u handoff.py
& $py -B -u summarize106.py
& $py -B -u verify_handoff.py
& $py -B -u summarize106.py
& $py -B -u render.py
```

[loader_handoff.json](loader_handoff.json) describes bit packing, the low and high corrections, full fanouts, pivot positions and parity relations. [handoff_check.json](handoff_check.json) is a separate row-oriented check. It includes all legal cells of the last incomplete bank and makes no demand on padded addresses. A circuit implementation must still meet the loader budget and pass physical verification.
