<!-- SPDX-License-Identifier: Apache-2.0 -->
# Search and audit notes for 161

The release builder in source.zip regenerates all 15 loaders from text schedules in isolation. Its operating instructions are in src/REPRODUCE.md. The optional search scripts in this directory use external Apache-2.0 compilers from the local chemistry checkout. They are outside the source archive.

## Input and verification

The selected input for the search was the file at chem_rescue_neon3_followers_sub243m/runs/11_127_35_H4full_B8L15_B6m22_winner/best.npz. The original is preserved at inputs/source_candidate.npz. The hash pins in inputs/official.json identify the packaged verifier, raw FeMoCo FCIDUMP and fixed shift data. The driver validates the pins before invoking any official code. For a fresh search, run the commands below from a fresh copy of the workspace with separate output paths. The working directory must be under the same sota_strike parent. The local guard aliases redirect compiler scratch space here. tensor_rank_gf2.dll is a copy of the Apache-2.0 #131 native helper used by a follower backend. No binary dependency is embedded in the submission or source kit.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = ''
foreach ($key in 'OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS') { Set-Item "Env:$key" 1 }
python -I -B -u run161.py raw
python -I -B -u run161.py structure
python -I -B -u run161.py balance161
python -I -B -u run161.py select161
~~~

The numerical search uses the coupled FP64 objective from #149 with the blocked residual construction from #141. The fixed gap and exploratory gap sweeps are recorded in logs/polish.json, logs/tight.json and logs/gap.json. The balanced continuation in logs/balance.json produced the selected file. The raw input replay, winning in-memory replay and fresh disk replay are verify_logs/raw_input.json, raw_polished.json and selected.json respectively. The submission hash and angle-table hash cover different byte sequences.

## Compilation

The unchanged #159 Python entry point compile_best_hybrid_loader_v159 ran with deep=True for all 15 batches. One process used each listed base seed plus 17 times the batch index. These are the nonredundant calls for the retained deep results. The actual parallel search also attempted other seeds. Superseded jobs were stopped only after saving verified results and their operating system peak measurements.

~~~powershell
python -I -B -u run161.py compile161 0,3,4,6,8,10,12,14 159
python -I -B -u run161.py compile161 7,11,13 161
python -I -B -u run161.py compile161 1,2,5,9 777
python -I -B -u run161.py dense161 0 161
python -I -B -u run161.py prefix_alt161 812
~~~

All the dense leaders after B0 reached 270 CCX. The four deep B0 attempts selected a 279-CCX circuit. An extra B0 run at seed 161 supplied a verified 280-CCX prefix donor. Following the #148 method, prefix_alt161.py recovered the two affine control masks for each early high product. It replayed 68 of these products up to the missed lock, then used a separate random stream to solve the remaining products. Three protected anchors at cut 20 with stream seed 812 gave the selected 278-CCX B0. This separate search used the same #153 backend and #159 validation functions. Its receipt is build/prefix812-3-20/b0.json. The original #159 file and its external dependencies stayed unchanged.

The selected per-loader receipts and schedule hashes are in src/pins.json. The full verification ran after rebuilding the release from those schedules. All reported official scores refer to the rebuilt release. See verify_logs/family.json for the four independent 16-shot passes and the separate salt logs for actual Google invocations. The initial import probe is identified in logs/peak.jsonl. OS-level samples of the longer searches are in logs/monitor.jsonl.
