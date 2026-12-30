<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproducing Wave 3

All commands are native Windows PowerShell, run from the directory containing this file. Keep the official Google verifier and its packaged molecule at their existing paths. This directory uses the existing Windows GPU virtual environment selected by [env.ps1](env.ps1). No external network service or submission is part of the workflow.

## Check the archived tables

The following uses CPU only. Run after the numerical processes have exited. The replay opens a new raw FCIDUMP parse per table, checks the hashes of the packaged inputs and the verifier, regenerates U, reads the fixed shifts and calls the unmodified evaluate_dfthc_angle_words function. The supplied checker also verifies the output convention H2_I = native offset + W.sum(axis=1). Both splits of the address space are reconstructed, including the physical tail. [verify_handoff.py](verify_handoff.py) uses a second GF(2) elimination by rows.

~~~powershell
. .\env.ps1
$env:CUDA_VISIBLE_DEVICES='-1'
& $py -B -u prepare111.py
& $py -B -u replay.py
& $py -B -u continuous111.py
& $py -B -u audit111.py
& $py -B -u results111.py
& $py -B -u verify_handoff.py
& $py -B -u chart111.py
~~~

The verification refreshes the ledgers. Replaying a clean copy of this research directory preserves the original measurements. A copy must have the same depth below the competition root for the relative official imports to resolve.

## Search lineage

The Apache-2.0 numerical modules and local cached target are from the assigned #106 workspace. [NOTICE](NOTICE) and [NOTICE101](NOTICE101) identify their lineage. [native.py](native.py) is extended with explicit direct-dispatch kernel names. [coupled.py](coupled.py) can use a fixed eigenvector assignment for one optimization interval. Each acceptance screen recomputes the actual assignment. [replay.py](replay.py) tightens the project gates while leaving the official Python evaluator untouched. [moves111.cpp](moves111.cpp) protects coded lanes through the angular annealer. [arrange.cpp](arrange.cpp) implements a water-filling placement heuristic inspired by the #98 method. [prefix.cpp](prefix.cpp) bounds the exchange region during extension. The new CUDA sources are compiled in memory via NVRTC. Use the same native g++ toolchain and machine for the CPU search libraries.

~~~powershell
. .\env.ps1
g++ -O3 -march=native -std=c++17 -shared -static -o local111.dll arrange.cpp moves111.cpp
g++ -O3 -march=native -std=c++17 -shared -static -o quad.dll quad.cpp
g++ -O3 -march=native -std=c++17 -shared -static -o prefix.dll prefix.cpp
~~~

Use a separate fresh copy for numerical regeneration. Keep the two original #105 checkpoints, the approved #106 margin and compressed arrays, and the two #109 spectral diagnostics as read-only sibling inputs. The [event ledger](events.jsonl) records intermediate results, exact initial seeds and resource statistics. [selection.json](selection.json) maps the archives to their trial names. The solver is time-bounded and a rerun may follow a different floating-point trajectory. Exact numerical replay starts at the archived integer words.

~~~powershell
. .\env.ps1
& $py -B -u push.py 15 485
& $py -B -u test111.py 'n1,N1,966,margin,1,2,10500,.12,.87' 'n2,N1,1268,compressed,0,0,8750,.18,1.' 'v6,4-22+5-22+7-22+8-22+11-20+14-20,672,margin,1,1,8500,.10'
& $py -B -u sweep.py sweep s7c,1,4 s6b,1,4
& $py -B -u near.py a7c a6b a11 a7b
& $py -B -u quartets.py 'q1,14-16,0926' 'q2,12-16+14-16,7315' 'q3,10-16+12-16+14-16,7347' 'q7,N1,966' 'q9,F9,7649' 'q10,F10,9805' 'fit:q1'
$env:BRANCH111='1'
& $py -B -u descent.py 'a7c,projection,b7c,9,4' 'a11,projection,b11,7,4' 'a6b,projection,b6,7,4' 'q1,projection,bq1,6,4'
& $py -B -u wave.py 'dN1,N1,739,wave,0,66,65' 'wc7,N1,821,compressed,0,34,50'
& $py -B -u campaign111.py 'project,z1,14-16,926' 'project,z2,12-16+14-16,7315' 'project,z3,10-16+12-16+14-16,7347' 'project,z7,N1,966' 'a8,f8,7' 'a9,f9,7' 'a10,f10,6' 'a7b,f7b,8' 'z2,fz2,10'
& $py -B -u portfolio.py
& $py -B -u bridge111.py
& $py -B -u edge111.py 'mixed7_0,fit_mixed7_0_3,tight7' 'tail7_2,fit_tail7_2_3,tightL12'
& $py -B -u late.py
& $py -B -u extend.py
& $py -B -u long24.py 1820
& $py -B -u finish111.py
& $py -B -u sectors.py
$env:CUDA_VISIBLE_DEVICES='-1'
& $py -B -u blend24.py
~~~

The initial device test exposed missing CUDA context initialization before driver loading. The next comparison exposed an incomplete shared lookup when fewer than 64 syndrome states were active. The corrected test checks five widths against the CPU trellis. An early s1d follow-up rejected an independently updated quartet at the one-body boundary. Those four rows are now kept together when the two sectors are updated separately. No export came from a rejected update.

The raw table requires a separate compiler and physical verification before it can establish any CCX count. Search scores are never submitted.

## Numerical restart notes

The archived run stopped extend.py after the first two layouts. During source review, the 35-entry scratch array in the native placement estimate was found too small for a 40-angle chain. It was enlarged to 75 and is now bounded by an explicit range check. The initial q10 projection was a failed diagnostic. Only q10_safe is retained as evidence for that layout. The ten-deep and eleven-deep bridge tests started from q9, whose largest chain spans 30 angles. The passing tables created before the fix used at most 35. The remaining extension trials and a corrected 40-angle replay are in finish111.py. A fresh run may omit the last three entries in extend.py to avoid repeating those trials.

The fifth 24/63/24 stage rejected a non-finite PCG step before saving a checkpoint. To reproduce the recovery from the preserved fourth state use `& $py -B -u long24.py 1820 4`. Its digest is checked before resuming. In the revised solver a shorter PCG interval and a damping ceiling route subsequent optimization through the signed continuation. Use the complete invocation without the restart argument on a fresh trajectory. The interpolation run keeps only improvements inside the normalization cap. [continuous_replay.json](continuous_replay.json) contains the separate CPU evaluation with the unmodified vector evaluator.

The GPU jobs are sequential and use one BLAS thread, a per-process CUDA fraction of 0.42, and direct CUDA launches. The final CPU-only run is scripted by [verify111.ps1](verify111.ps1). The optional continuous interpolation is already present in the numerical lineage above. If repeating the full pipeline, run interpolation just once.

## Portable numerical handoff

The ZIP includes the passing tables, the continuous shape checkpoints, source files, digests and evidence. It leaves out failed tables, working binaries, the packed optimization cache and the official Google distribution. To recheck the archived exports, unpack the ZIP at the same directory depth under the competition root. Use the existing virtual environment, set CUDA_VISIBLE_DEVICES to -1, then run replay.py, continuous111.py, audit111.py and verify_handoff.py. The bundled results.json contains the digest and rank mapping required by the last step. Skip prepare111.py in this mode because it selects from the full local trial directory. For optimization, use the full local workspace and the native setup above.

The final search group used sectors.py to optimize disjoint sets of complete 16-address banks within each weight sector. The original authority for a result is its recorded hash and independent replay. All working checkpoints and controls remain separate from exports. The verification script corrected a NumPy keepdims argument in the interpolation diagnostic before any replay. No interpolation passed the improvement criterion.
