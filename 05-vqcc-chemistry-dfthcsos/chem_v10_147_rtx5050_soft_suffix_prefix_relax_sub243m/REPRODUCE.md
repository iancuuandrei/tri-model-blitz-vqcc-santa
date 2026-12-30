# Reproducing the FeMoCo76o113e result

The archive is local to the #147 Windows workspace. New solver and scheduling code is Apache-2.0. The official verifier, packaged FeMoCo76o113e data and native Windows Kickmix wheel remain external. Other dependencies are the supplied local clean-room sources and DLLs. No upload or WSL certification was attempted.

## Verify the archived submission

From PowerShell 7 in the #147 workspace, these commands verify the saved hashes, check the loader receipts against the circuit bytes and run the original Windows verifier on the selected folder. Use the existing system Python 3.13 environment for the compiler and verifier. It supplies psutil. The empty salt is the same one used for the saved official run.

~~~powershell
. .\env.ps1
$env:RSS143 = $env:RSS140 = '217000000'
$env:LOCALAPPDATA = $env:APPDATA = $env:USERPROFILE = $PWD.Path
& $py -B checksums147.py check
& $py -B check147.py family
Push-Location bank
try {
    python -B -c "import guard143 as g; g.setup_apache_paths(); import json,rss144; from dfthcsos import verify as v; rss144.refresh(); rec=json.loads((g.WORK_DIR.parent/'official.json').read_text()); f=g.WORK_DIR/'compiled'/rec['name']; x=v.verify(f,tree_edges=f/'tree_edges.npy',format='kmb',shots_per_address=64,salt=''); assert x['status']=='PASS' and x['submission_sha256']==rec['submission_sha256'] and abs(x['score']-rec['score'])<1e-6; print(x['status'],x['score'],x['resources']['angles_toffoli_per_pass'],g.peak_rss_bytes())"
} finally { Pop-Location }
~~~

To independently reparse the official reference and evaluate the selected words without changing any saved receipt, run the following in the workspace with the same environment.

~~~powershell
& $py -B -c "import guard140; from common import *; rec=json.loads(Path('official.json').read_text()); z=np.load('exports/floor100_3.npz'); w=z['W']; f,s,b=fixed(); assert all(np.array_equal(z[k],f[k]) for k in ('H1_I','Hsym_lower')); x=dm.evaluate_dfthc_angle_words(z['angle_words'],w,z['H2_I']-w.sum(1),s,b,ref.load_reference(ref.check_fcidump()),brot=7,tree_edges=z['tree_edges'],energy_upper=ref.UPPER_ENERGY); assert max(abs(x[k]-v) for k,v in rec['metrics'].items())<1e-8; print(x,guard140.peak_rss_bytes())"
~~~

## Numerical and circuit lineage

- Inputs are immutable copies of the two job04c winners and the four #144 endpoints. The raw input receipts pin the FCIDUMP, shifts, parser, checker, cost model and each table. The #144 input names H135, H2B335, H4full35 and H4full37 encode the arm and copy count.
- The winning path starts from inputs/H135.npz. The fixed-word steps are polish147.py → h1_0, eta147.py with η parameter 26 → fixed26_2, then floor147.py with η parameter 100 → floor100_3. The copy-basis change preserves the full copy Gram matrix. The subsequent numerical fits adjust W and H2_I. The final words, tree and U match H135 exactly.
- The separate layout search used main147.py, strike147.py, bank/project147.py, waves147.py and extra147.py. B14 was projected with coset93. Each chained lock changed only the new left endpoint. After projection both endpoints stayed fixed. The GPU search used v9_lock, car5, masked grid sweeps, gap correction, one-body absorption and coupled fits. The constrained regrow147.py uses the #98 finite-change test on the unlocked prefix. The deep, branch, fine and CPU continuation trials are separately identified in results.json. The CPU continuation uses a shorter FP64 NumPy and SciPy optimization with six progressive grid locks. It has no CUDA dependency and can take different numerical steps from v9_lock.
- In bank, build147.py compiled all 15 loaders on the H1 words with the #143 engines. The final family uses pool/h1_0/0 for B1–B14 and pool/h1_0/610155 for B0. The B0 command was `python -B -u tryphase147.py ../exports/h1_0.npz 0 610155 full40155 2 4 21`. Its inputs include the measured conjunction indices in logs/full40155.log. These reproduce concrete products, which the compiler checks again. The late low-bit schedule keeps two anchors and uses the full singleton address. phase147.py solves for the third control of a conditional phase after choosing two linear controls.
- final147.py checks identical words and edges before using the loaders with a different weight fit. The full compile_manifest.json contains fresh native recovery of this exact family. B0 starts on zero words. The remaining loaders are checked separately in both directions on the incident states and together using the unmodified official recovery function. faults144.py tests selection and phase faults at the terminal address of every loader. official144.py invokes dfthcsos.verify, checks its score and packs the local ZIP only below the specified #144 threshold.
- After the interrupted run, resume147.py recovered the duplicated family receipt by checking the intact manifest against every circuit SHA-256, then ran the unfinished fault tests and official check. The original truncated event log is only diagnostic. The B8 screen was recomputed. The raw replay, independent audit, native checks and official receipts are the evidence for reported results.

## Resource controls and scope

The search used the laptop RTX 5050, a single dedicated GPU worker, a Windows mutex, idle checks, a 1,630 MiB PyTorch allocator limit, TF32 disabled and all four requested numerical thread counts set to one. The process working-set limits apply per process. External GPU users were never modified. The device monitor is sampled and its last persisted sample may precede a stop. A reading taken after the worker exits can include other processes. The final device receipt and the per-process samples are separate.

Run the verification commands above for a read-only check. Numerical search drivers can write new trial files and diagnostics. The original job directories and the external verifier must stay read-only.
