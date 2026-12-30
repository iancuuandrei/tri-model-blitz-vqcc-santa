# Reproducing V8-OMEGA pilot 92

This directory contains the solver, native kernels, exact seven-bit tables, serialized gate streams and receipts. Work on a Windows machine with the official VQCC files and sibling research sources at the same relative depth. The current directory is an evidence set. Keep it intact.

## Verify the existing evidence

Use native PowerShell in this directory. The inventory check below reads the entire evidence set. The closing command replays the raw winning table into memory without writing a new receipt.

~~~powershell
. .\env92.ps1
& $py -B checksums92.py
@'
from receipt92 import *
checkenv()
v=json.loads((HERE/'independent_best.json').read_text())
raw=ref.load_reference(ref.check_fcidump())
r=table(HERE/v['path'],(raw,ref.load_fixed_shifts()))
assert r['passes'] and r['sha256']==v['sha256'] and r['official']==v['official']
print(r['official'], r['process'])
'@ | & $py -B -
~~~

The CPU-only verification entry points use the original official modules. In a verification copy, `raw92.py` reparses the reference and checks every passing table and the four corrected A1 endpoints. `audit92.py` replays the stored gate streams from the seven-bit tables, checks factor identities and verifies the matched seed arrays and frozen XORs. `floor92.py` computes the numerical span relaxation of the primary and deep archives by full economy QR. `schema92.py` uses the system Python with jsonschema and the council’s Draft 2020-12 contract. These scripts regenerate their own receipts, including process IDs. Run them in a verification copy to preserve the original manifest.

The mixed extension has a separate receipt in `mixed/table.cpu.json`. Its pair of gate lists and the frozen D14 identity are checked again by `quality92.py`. This check also verifies every linked trial, raw replay and complete score, recording counts in `quality.json`. The two-lock control from #85 was imported and is kept out of the fresh trial count.

## Local environment and boundaries

- The observed environment used Windows, an RTX 5050 Laptop GPU, Python 3.13.7, NumPy 2.5.5 and PyTorch 2.11.0+cu128. `env92.ps1` selects the native GPU interpreter and directs temporary paths to this directory. Use the same SciPy, NumPy, driver and compiler versions shown in `environment.json` to minimize numerical drift.
- The script pins OMP, MKL, OpenBLAS and NumExpr to one thread. A Windows hard working-set maximum of 1,040 MiB applies to the compute processes. Fresh CPU readers set `CUDA_VISIBLE_DEVICES=-1` and verify that Torch was never imported. The GPU runner takes the local device mutex, requires an idle device, caps the Torch allocator at 1,460 MiB, releases caches between jobs and checks device usage at stage boundaries. Multiple historical CPU jobs overlapped on separate single-threaded workers. The replay script serializes them.
- No WSL, upload, certification or circuit binary is needed. The compressed gate files contain JSON operations in invocation order. The official chemistry checker is external to this directory. Local gate simulation and the score formula have separate evidence levels.
- The unmodified official input directory is `../../data/official/verifiers/dfthcsos/`. Raw FCIDUMP SHA-256 is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. Shifts SHA-256 is `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87`. `readback.py` pins both Python evaluator files. `fcicache90.py` produces a local CPU cache from that raw file. `device92.py` reads the council chair’s shifted packed matrix, originally hashed in every GPU start event. `receipt92.py --baseline` compares that matrix against a new construction.
- The warm sources are `../chem_astra_v6apex_rtx5050_allgreen/runs/D/continuous/gap_corrected` for 37 copies, `runs/A/continuous/gap_corrected` in that directory for 42, and `../chem_astra_v4apex_rtx5050_allgreen/runs/B28/continuous/gap_corrected` for 24. `receipt92.sources` identifies the matching 7-bit guides, including the exact #60 augmented4 candidate. The three baseline receipts pin these inputs. The parent control #85 V9 is read only by CPU control and audit tools. Its data never enter an optimizer.
- `source_pins.json` records extraction-time SHA-256 values for the reference excerpts. One external P_LSB source file changed while the pilot was running. `audit.json` records the new file hash and confirms that the only retained function, `build_cross_lsb_rref`, is identical after normalizing line endings and trimming surrounding whitespace. Its SHA-256 is `b8da33fd52814f98a3c02305bbabb2e1f1560d20d2b833c2e5c66893f6337c3a`. The shipped code is authoritative. `adapt92.py` documents extraction and is unnecessary for replay.

## Fresh training on an equivalent machine

Use a fresh code-only directory in the same position of a separate local copy of the workspace. Include all root Python, C++, PowerShell, license, notice and source-pin files. The original source archives, sibling #85 DLLs and reference files must remain available. No existing results or checkpoints are removed. A clean replay rebuilds the native modules with g++, then executes the experiment.

~~~powershell
powershell -NoProfile -File .\replay92.ps1
~~~

`replay92.ps1` contains the complete cohort and continuation arguments. It refuses to overwrite a populated experiment directory. The source-only path uses the same numerical schedule with one GPU process per serial cohort. The recorded pilot also used a standalone process for the first #85 lock and CPU post-processing alongside subsequent GPU work. Its first pre-grid attempt ended at a gradient broadcasting mismatch. The stopped attempt is preserved under `runs/interrupted_before_grid`. A reshape fixed it before restarting from the original warm state. The fresh script uses the corrected version.

The old `#85` kernels for planes and leader scheduling are hash-pinned DLLs from the licensed local package. Their corresponding sources are present in the #83 directory. All added native routines are supplied as source. `planted92.cpp` adds a common high syndrome to the #85 generator. `sequential92.cpp` ties its last two nodes with a prescribed affine difference. `local92.cpp`, `swaps92.cpp` and `joint92.cpp` handle the local masks, row-exchange prices and two-delta initialization.

### Numerical schedule and interpretation

1. A1 alternates 500-step blocks with discrete sign proposals except after the final block. There are 12,000 steps for 256 templates and 10,000 for 128. `trajectory.csv` stores uncorrected packed values at every checkpoint. The directories one step beyond each endpoint hold a separate 12-sweep conditional PSD experiment. Their reported GPU step counts stay unchanged. Exact one-body eigenvectors are a continuous check only.
2. `prepare92.py` prices the exact masks, checks the tree permutation and emits a seed witness. `train92.py` reconstructs a sign-equivalent chart from the converged continuous vectors, relaxes the masked suffix, applies the strong grid prior and performs hard forward, straight-through gradient proposals with full physical acceptance. `series92.py` reuses the device context serially. The rollout used identical 746-step primary budgets across 34 seven-bit jobs. The prefix guide is intentional and material.
3. `recover92.py` performs conditional integer edits and simultaneous W and offset solves. `reopen92.py`, `finish92.py` and `finish42.py` are additional recovery schedules. `pairs92.py` changes only one-body words and offsets on the fifth 42-copy local pass. `gauge92.py` transports signs exactly before a fresh CPU receipt and a full 15-loader witness. `mixed92.py` tests one CPU-only extension with the passing local terminal XOR held fixed.
4. The matched frozen trials reuse exactly the same order, guide, H, continuous factors and code. `sequential92.py` first fits D14 and then fits D13 with D14 fixed. The local joint initialization and conditional initialization are different algorithms. Only the physical training and recovery caps are matched. The ledger distinguishes these controls from all extra budgets.
5. The first three fields in a trial’s name specify family, copy count and d, r or m. The final two integers specify L16 and depth. The `swap` suffix adds mask-aware row exchanges, and `seq` marks the frozen control. The `primary` stage is the matched comparison. `deep`, `reopenN`, `_one`, `_pairs` and `_gauge` are subsequent versions. Multiple receipts may validate the same physical table, including sign-equivalent rewrites.
6. Selection uses simultaneous error, gap and normalization thresholds. `independent_best.json` replays the lowest modeled full score from a new passing table. `raw_replays.json` also includes the lower individual loader-cost winner. Replays compare floating-point outputs exactly on this stack. Reported gate counts are for the actual saved gauges and addresses. Alternate builds may give different local optima, beam schedules, timings or array hashes. The manifest authenticates this run’s artifacts and is not a numerical reproducibility guarantee across devices.

For the report, `report92.py` collects physical records, `publish92.py` writes the tables and discovery record, and `chart92.py` writes the self-contained comparison. `checksums92.py --build` includes the files present at build time except the digest file itself and runtime scratch caches. Existing logs and traces remain in the measured directory. No single score is assigned to an incomplete loader family.
