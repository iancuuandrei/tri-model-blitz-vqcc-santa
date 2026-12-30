# Astra 144 replay notes

This is a Windows FeMoCo76o113e search and native verification run. Local changes use Apache-2.0. The official verifier, its packaged molecular data, fixed shifts and the installed Windows Kickmix wheel stay outside this workspace. The experiment used no WSL execution or uploads.

## Artifact checks

Run the following PowerShell 7 commands from the workspace. The first command checks the archived file pins without writing files. The process uses the working directory for its temporary files and disables Python bytecode.

~~~powershell
. .\env94.ps1
$env:CUDA_VISIBLE_DEVICES = ''
& $py -B -c "from pathlib import Path; from hashlib import file_digest; entries=[x.split('  ',1) for x in Path('SHA256SUMS.txt').read_text().splitlines()]; assert all(file_digest(open(p,'rb'),'sha256').hexdigest()==v for v,p in entries); print('PASS',len(entries))"
~~~

The JSON in `receipts/best.json` identifies the winning compiler run. The ZIP uses `submission.npz` for exactly the bytes in `lower.npz`. The selection, raw chemistry, 15 loader receipts, mutations, full-family replay and official results are linked by the submission and member hashes. The 64 shots in a single-loader receipt are split into four independent groups of 16. The official Windows call uses 64 shots in one invocation with the default salt.

## Direct replay without changing the saved receipts

The next command uses the system Python 3.13 environment, including psutil, and the original competition code. It reads the winning directory and prints a fresh result without creating a submission.

~~~powershell
. .\env94.ps1
$env:CUDA_VISIBLE_DEVICES = ''
python -B -c "import guard143 as g; g.setup_apache_paths(); import json, rss144; from dfthcsos import verify as v; rss144.refresh(); winner=json.loads((g.WORK_DIR/'official.json').read_text()); f=g.WORK_DIR/'compiled'/winner['name']; result=v.verify(f,tree_edges=f/'tree_edges.npy',format='kmb',shots_per_address=64,salt=''); assert result['status']=='PASS' and result['submission_sha256']==winner['submission_sha256'] and abs(result['score']-winner['score'])<1e-6; print(result['status'],result['score'],g.peak_rss_bytes())"
~~~

The CPU guard limits the Windows working set before numerical imports. All BLAS and OpenMP thread counts are one. The final output of `nvidia-smi` is separate from PyTorch's high-water memory counters.

## Search and compiler provenance

- `prepare144.py` evaluated all four A100 inputs, installed the 16-address sign gauge and compared reconstructed vectors and metrics. The input hashes and all selections are in `bases.json`.
- `portfolio144.py`, `run144.py` and `fit144.py` drive the adapted #98 code. The placement stage used imp8, six assignment cycles, one start and quad7. The search kept all constraints active during row changes. It reconstructed the one-body solution, ran joint fits for promising states, and retried recovery through block relaxation and regrowth.
- The 35-copy H1 assignment used #98's native trellis. CUDA then handled five-word pricing and matrix operations. The 35-copy H4full arm used CUDA pricing, coset and Gram updates. H2B3 switched to CPU after its coupled0 checkpoint. All later arms used the single-thread CPU solver with CUDA hidden. The GPU and CPU accelerators were tested against the native pricing routines. Tied prices may produce different legal trajectories.
- `raw144.py` reads a fresh original FCIDUMP through the official reference parser. `compile144.py` races the archived #134 engines and the #140 and #143 compilers. The first four H1 loaders used the early #143 snapshot in `rev_a143` and then ran a second race with the updated prefix order through `reprice144.py`. The separately pinned `lock144.py` is the late #143 variant used by `shave144.py` and `last144.py`. The latter two scripts only change compiled circuits. They keep the chemistry table fixed.
- The working compiler uses the guarded Apache search libraries in the sibling #103, #108, #112, #124, #131 and #136 directories. Do not run legacy launcher scripts in the original workspaces. The archived Python and DLL files already include the local changes. The port and edit utilities record the order of development and are unnecessary for replaying the result.
- `faults144.py` tests selection and phase corruption at the final address of every loader. `official144.py` invokes the unchanged Windows verifier. `export144.py` compares the 19 ZIP members and creates the loose files. `report144.py` generates the two ledgers. `audit144.py` checks the resulting files and stage coverage.

The preserved search is heuristic. The results describe these trajectories only. No optimality or independent certification is claimed.
