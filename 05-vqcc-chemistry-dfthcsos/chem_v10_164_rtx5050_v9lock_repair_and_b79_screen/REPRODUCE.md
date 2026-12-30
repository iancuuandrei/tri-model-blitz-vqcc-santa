# Reproducing experiment 164

This Apache-2.0 search targets only FeMoCo76o113e. The unmodified dfthcsos distribution and its molecular data remain separate dependencies. The solver uses FP32 products with TF32 disabled, FP64 residual anchors, trust tests and block factorization. It has no upload step.

## Inputs

* #146 supplied M.npy, context.npz, pinned reference metadata, the 9/127/45 and 9/127/48 inputs and trees, and the old45 and old48 comparison tables. The last two are the one and fit2 exports. The local copies of the packed solver, chart and one-body tools have their original notices.
* The 12/111/33 and 15/95/27 inputs came from the local chem_v10_a100_overnight/harvest_20261230/job04db_bases directories. Both ordinary and high variants have raw receipts. The queue embeds the lower-e₂ high variants. old12_111_33 and old15_95_27 are archived job_04db candidates.
* The hybrid compiler, its guard and its soft backends are byte copies of #159. Keeping the guard in this folder redirects its output here. It imports the existing read-only Apache compiler libraries and official Windows Kickmix. CPU diagnostic modules adapt #159's CPU solver and #146's numerical helpers. No external submission enters the fitting or replay paths.

## Windows

Use PowerShell from this folder. The scripts use the existing Windows GPU environment and the local official verifier package. The compiler uses system Python. Read [RESULTS.md](RESULTS.md) and [results.json](results.json) for the numerical endpoints. The report distinguishes standard and longer schedules.

* [run164.ps1](run164.ps1) runs the four 210-second screens, checks their raw receipts and runs the standard locks. It skips completed screens and summaries and can resume partially completed locks. A qualifying screen would require a separate deep continuation. None opened that branch.
* [budget146.ps1](budget146.ps1) runs 9/127/48 at the #146 first-pass step budget. [budget45.ps1](budget45.ps1) does the same for 9/127/45. Both skip completed results. They call the repaired Lock, retain raw endpoints before gap retraction and run ten-follower co-training on passing shapes. [control12.ps1](control12.ps1) tests co-training on the archived passing job_04db table.
* [compile_verified164.ps1](compile_verified164.ps1) accepts -Tag budget_9_127_48_p1_before and checks the raw receipt hash before invoking the local copy of the #159 compiler with 64 shots and official verification. The verified archive contains all 15 loaders, the molecular NPZ and the tree.
* [audit164.py](audit164.py) checks the ZIP against the verified folder, the canonical submission digest, the official score, follower ranks, and every file in the queue bundle. [report164.py](report164.py) regenerates the JSON, Markdown and checksum list. Run these with the Python selected by [env.ps1](env.ps1).
* The CPU diagnostics use [cpu164.py](cpu164.py), [ablate_gap164.py](ablate_gap164.py), [warm164.py](warm164.py), [check_codes164.py](check_codes164.py) and [pilot_fit164.py](pilot_fit164.py). These are independent controls. A shorter CPU schedule cannot establish the quality of a full GPU lock.

For numerical reruns in a fresh sibling directory, copy the source modules, solver data, inputs, notices and trees. Copy only the two #146 tree JSON files into runs, and create empty logs, receipts and exports directories. The scripts pin the packaged FCIDUMP and fixed shifts. Timed cold starts can produce different iteration counts on a different host. The stored receipts and archive can be checked without repeating those searches.

## A100 queue

[The queue script](job_04df_v10_a100_v9lock_repaired_gentle_m24_sub235m.py) embeds the complete optimizer sources, selected seeds and trees. It requires the existing official dfthcsos distribution and its packaged data on the Colab path or PYTHONPATH, Linux with CUDA-enabled PyTorch, NVRTC, NumPy, SciPy and g++. The default Colab root is /content/titan_7bbe6381f300/colab_v9_sub200m. The packed matrix comes from the pinned cache when available or is rebuilt from the official data. The driver uses three isolated worker directories and β = 2.5e−7. It defaults to 420 stages with 220 early steps, two 90-stage relocks with 115 early steps, and both ten-follower projections. The Windows comparison used β = 2e−7 and different budgets.

The --smoke --cpu --backup PATH mode unpacks the archive, compiles its Python sources, validates all seed shapes and exercises both parity designs on a small synthetic table. It does not execute CUDA or the A100 workload. Use --backup PATH for a local backup target and --resume to restore compatible saved stages. No A100 execution or upload occurred here.

