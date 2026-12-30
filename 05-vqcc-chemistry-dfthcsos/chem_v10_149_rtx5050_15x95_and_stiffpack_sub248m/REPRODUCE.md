<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproducing V10 #149 on Windows

The checked-in output in this directory is the experimental record. The licensed dependencies and the original Google verifier are read from their existing local installations. Run from the #149 directory with Windows CPython 3.13, NumPy, SciPy and the native Windows Kickmix wheel. CPU scripts use the paths in guard143.py and readback.py. The optional GPU path uses the existing CUDA PyTorch environment specified in forge/env.ps1.

## VERIFIED release replay

The following command chain loads only the 19 ZIP members into a directory named by the ZIP hash. It checks all member hashes against receipts/best.json and compares the new official result with the selected receipt. It leaves best.zip unchanged.

~~~powershell
. .\env149.ps1
python -B -u independent149.py
python -B -u raw149.py scale149=compiled/scale149/submission.npz
~~~

VERIFY uses the unmodified Windows implementation with KMB, 64 shots per address, empty salt and the supplied standalone tree. The reference file pins are in official_pins.json. The dataset, package and native wheel were read locally. All fits and classifiers are chemistry-only. There is no remote submission step.

## VERIFIED derivation and compiler

The input compiled/H1fit/submission.npz is a byte copy of the #147 floor100_3_610155 winner. Its words are shared with #148. The CLI file is byte-identical to the #143 source. The local guard contains all temporary files within this directory.

~~~powershell
. .\env149.ps1
python -B -u v10_mega_compile_v143.py --input compiled/H1fit/submission.npz --out compiled/H1fit/cli --sub-npz compiled/H1fit/submission.npz --tree-edges compiled/H1fit/tree_edges.npy --lam 46.923803497367 --verify-shots 64 --fast
~~~

All schedules in the best family have the same KMB hashes as #148. The competition CLI was run once for the common angle word matrix. Later W and H2_I changes reused this result after comparing both the entire array and its hash. family149.py compares costs, proves each selected loader, verifies every mutation and reruns the bidirectional native family. faults144.py injects one selection and one phase fault at the last address of each loader. official149.py only writes a best archive below the full-precision #148 baseline. Its per-table verification includes fresh FCIDUMP parsing.

The new numerical endpoint comes from forge/floor149.py with the coupled loss, an orthogonal copy-space polish and a gap retraction. rescale149.py then solves for a positive scale and transported offset per copy. The winning starting point and penalty index are listed in receipts/rescale.json. During the original run the scale sweep saw the initial H1fit and floor0 through floor3. For replay use the same set. The stored exports/rescaled.npz is the authoritative input. Tiny BLAS differences or a new training duration can change fit bytes.

~~~powershell
. .\env149.ps1
$env:PYTHONPATH="$PWD\forge;D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"
python -B -u forge/floor149.py
. .\env149.ps1
python -B -u rescale149.py
python -B -u promote149.py
~~~

## Search runs

The topological permutation and separate mass-sorted tree are in stiff149.py. The new packed-input branch in project96.py pads the last group of 13 rows with three zero-cost rows while solving the constrained 16-row problem, then discards them and independently materializes the legal addresses. The compiler always sees 1,501 real addresses. The inherited #144 code is adapted for this envelope in shape144.py, physics.py, orientation.py and project96.py. PRICE149 selects a placement rule. FULL149 enables the longer joint, relax and regrow search. Use unique arm suffixes when rerunning to preserve the saved traces.

~~~powershell
. .\env149.ps1
python -B stiff149.py
python -B -u arms149.py 11_127_35 H1-exact H2B3 H1safe H4eight H9 H10
python -B -u arms149.py 11_127_37 H4eight H9 H10
python -B -u arms149.py 15_95_29 H0 H5 H1 H4full H4eight
$env:FULL149='1'
python -B -u arms149.py 11_127_35 H2B3 H1safe
python -B -u arms149.py 15_95_29 H1 H5 H0
Remove-Item Env:FULL149
$env:PRICE149='10'
$env:BASE149='exports/margin_fit1_fit2.npz'
python -B -u arms149.py 15_95_29 H1-polish H5-polish H4eight-polish H4full-polish H0-polish
~~~

The first low-mask experiment tested mixed support only. Those results are labeled with an a prefix. strict149.py repairs the shared pure-low term too. Only the corrected experiments have the confirmed L14 and L13 loader signatures. Adaptation edits one three-batch island at a time, keeping the other transition fixed. The native kernel enumerates one- and two-row alternatives, then searches a subset of pair updates. This finite method provides no optimality certificate.

~~~powershell
. .\env149.ps1
g++ -O3 -std=c++17 -shared -static -o mask149.dll mask149.cpp
python -B -u adapt149.py 18_15_901_8 18_15_903_7 18_15_905_5 18_15_907_4 19_15_909_8 19_15_911_5 16_14_913_8 16_13_915_8
python -B -u adapt149.py 20_14_94_8_7_5_4 20_13_94_8_7_5_4
python -B -u strict149.py 20_14_94_8_7_5_4 20_13_94_8_7_5_4 16_14_913_8 16_13_915_8 22_14_94_8
python -B structure149.py
python -B -u rescue149.py a20_14_94_8_7_5_4_b8 H1_m18 H2B3 H4full strict20_14_94_8_7_5_4_b8
python -B -u v10_mega_compile_v143.py --input exports/strict20_14_94_8_7_5_4_b4.npz --out compiled/strictC14 --batches 4,5,7,8 --fast --verify-shots 64
python -B -u v10_mega_compile_v143.py --input exports/strict20_13_94_8_7_5_4_b4.npz --out compiled/strictC13 --batches 4,5,7,8 --fast --verify-shots 64
$env:PYTHONPATH="$PWD\forge;D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers"
python -B -u forge/refit149.py exports/H2B3.npz exports/H1_m18.npz exports/H4full.npz exports/margin_fit1.npz
python -B -u forge/refit149.py exports/a20_14_94_8_7_5_4_b8.npz exports/a20_14_94_8_7_5_4_b7.npz
python -B -u forge/hostlock149.py 11_127_35 38 14
Set-Location -LiteralPath forge
python -B -u continuation149.py
~~~

The GPU branch is restartable from forge/runs/last.npz. The queue is stopped. On an idle RTX, archive the stop.gpu and stop.monitor marker files before starting monitor.ps1 and resume149.ps1 in separate shells. Run gpu_follow149.ps1 after the GPU lock completes. Keep a separate copy of the present evidence before rerunning any training. The original seed and its fit factors are from the pinned #139 warm run. The GPU runner enforces TF32 off, uses FP32 matrix-free products and checks accepted states in FP64. The CPU branch takes its initial point from the same saved state. Their traces are separate. See RESULTS.md for the actual completion status. The idle guard and monitor check the whole device and never signal another GPU process.

## Evidence refresh

~~~powershell
. .\env149.ps1
python -B -u batchraw149.py
python -B record149.py
python -B report149.py
python -B analysis149.py
python -B hashes149.py
~~~

The receipts distinguish raw chemistry from resource projections and local Windows acceptance. The historical #148 certification and the supplied public target have separate provenance.



