# Reproduction guide for Astra 101

## Confirm the archived evidence

Open PowerShell 7 in this directory and run the CPU-only check.

~~~powershell
pwsh -NoProfile -File .\verify101.ps1
~~~

This command checks exact file-set equality and SHA-256, reparses the original FCIDUMP for all vector measurements, and rereads the physical tables from another fresh parse. For each passing promoted table it replays the archived compressed JSON gate streams with two independent decoders. It checks all 15 forward and reverse transformations, 90 mutation rejections, selectors, output words, zero scratch residue, every measurement phase coefficient, the gate count and the maximum wire index. It matches the export against the selected evidence, checks the resource ledger and validates the discovery record with the pinned Draft 2020-12 schema. It repeats the complete manifest check after replay. No circuit files are serialized in binary form.

A VERIFIED physical table has both the raw chemistry and complete symbolic evidence. Its score is PROJECTED. No external salts, remote submission or WSL certification were used. A partial lock retains continuous angles at unlocked positions. Its CPU e₂ uses the original unshifted two-electron target. No partial lock or continuous fit is a feasible submission by itself.

## Environment and inputs

The native Python interpreter is set in env94.ps1. The GPU environment uses Python 3.13.7, PyTorch 2.11.0+cu128 and NumPy 2.5.5. The host needs SciPy, the NVIDIA driver, nvrtc from the installed PyTorch distribution, nvidia-smi and a local C++20 g++ for rebuilding the native numerical kernels. System Python supplies jsonschema. Local source is licensed under Apache-2.0. The official reference code, shifts, FCIDUMP and discovery schema are external.

The original verifier package stays at ../../data/official/verifiers/dfthcsos. The two sibling workspaces named by import101.py must remain at their original locations. The source manifests, run summaries, all four NPY inputs per state, the tree and the official evaluator are checked before use. The cold trajectory inputs are solver U and W before evaluation-only retraction or rotations.

| Input | SHA-256 |
|---|---|
| R10 phase5 state.json | 20ea17dec5cb50d8a8042a05e1dd90b448f95474e0f738ea46c5d5ddfcf1970d |
| R9 k137 state.json | c83435f23a0f2e16ce5e11d71b9d1c79b2606736e900b066fd0569e5710eab28 |
| R10 archived aligned candidate, tree_edges only | 4fe044f07892fb057d0e0cb56d32e12b60e1d8aa72189f561ae180967bc1aa00 |
| R10 aligned edges.npy | a341534ba5d670bf8f439e1a2fd5d753c582469a8f36aee50dd1b330c0796040 |
| Official FCIDUMP | e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd |
| Discovery schema | d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6 |

The archived R10 topology includes the prior common leaf alignment. Its original unaligned probe has different edges. The fresh refinement uses the native tree, skewed and balanced candidates and local interchanges. An independent NumPy sign recurrence must match the chart rewrite. All legal rows are reconstructed with the official decoder. All 14 consecutive packet differences preserve the five gauge bits. Additional probes check all 32 masks twice. The count of equal child signs is a separate diagnostic for the simpler no-reflection recurrence.

## Numerical regeneration

Preserve the indexed result directory. For isolated regeneration use a fresh sibling under the same sota_strike folder. Copy the packaged root .py, .cpp, .ps1, LICENSE, NOTICE*, import101.json, derivations.json and this document. Omit binaries, generated evidence, logs, arrays and all subdirectories. The packaged source files include the final modifications. The import, prepare, port and islands scripts document source derivation and are not regeneration commands.

Stop on any error. Never run two trainers. The device mutex, pre-launch 0 MiB check, per-process 1,190 MiB PyTorch limit and 1,500 MiB stage sample guard run on every trainer. The CPU environment hides CUDA and sets OpenBLAS, MKL, OpenMP and NumExpr to one thread. The hard working-set setting uses 1,034 MiB to leave margin under 1,038 MiB. All temporary arrays remain local. The following sequential order is sufficient. The measured run overlapped CPU work with GPU-only stages, with at most two single-thread CPU helpers.

~~~powershell
. .\env94.ps1
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free,utilization.gpu --format=csv | Set-Content -Encoding ascii gpu_start.csv
& $py -u -B start101.py
.\build101.ps1
& $py -u -B unit101.py
& $py -u -B terminal101.py
.\tracks101.ps1 10
& $py -u -B mid101.py shl10
.\cut101.ps1 41 plus10/k167
if(Test-Path runs\end10\base.cpu.json){.\portfolio101.ps1 10}
.\tracks101.ps1 9
if(Test-Path runs\shl9\cpu.json){& $py -u -B mid101.py shl9}
if(Test-Path runs\end9\base.cpu.json){
 .\portfolio101.ps1 9 -Arms @('L3','B2','N1')
 if((Get-Content runs\end9\base.cpu.json -Raw|ConvertFrom-Json).official.error_2 -le 0.0188){.\cut101.ps1 45 depth9/k212}
}
~~~

Step labels carry the supplied historical labels. Each initial continuation is one 75,000-step signed L-BFGS solve with γ = 0 and β = 10⁻⁵. Snapshots preserve optimizer history in the running process. Every 15,000 steps a checkpoint is sealed. A CUDA-hidden reader recomputes the original error after gap retraction and 140 copy rotations. The R10 30,000-step extension starts with a new optimizer history at 137k because the last improvement exceeds 0.06 mHa. The three topologies are compared at both R10 endpoints. The R9 comparison uses its native and fresh trees at 212k. Selection uses the CPU error after 64 waves. R9 requires e_c ≤ 12.65 mHa or a winning probe below 21.8 mHa, with the stop rule above 22.5 mHa.

SHL1280 is the inherited schedule name. Its 984 early and 160 closing waves have a total budget of 127,178 iterations. The six target lock counts use the same fractions of 75 × R × 127 words as the original schedule, rounded to integers. Geometric counts increase by at least one per wave. The first 48 budgets are 148, then 114 through wave 984, then 80 and finally 650. Fixed positions may never be changed by later lock waves. A new one-body grid and joint coefficient fit follows. The C-reduction diagnostic uses the private projected PSD blocks, 12 recovery sweeps, orthogonal copy alignment and a separate 20,000-step signed run.

## Discrete search and symbolic replay

Portfolio101 first loads the zero-follower table on a fresh raw parse and compiles every packet. Its discrete jobs use the same-grid coefficient anchor, imp8 topological ordering, seven quad sweeps, six assignment cycles, one start and 39 angular sweeps. The fixed-assignment rescue starts at coupled0. When needed, relax98 reopens four-row parity groups and alternates the per-block coefficient solution with restoration of the one-body assignment. The arm directory holds the projected table, the configuration and the selected CPU receipt. The extensions directory records each rescue step. Trial scores and partial improvements do not establish feasibility.

The compiler derives A and H16 from the table. The 3+8 decomposition completes only illegal addresses additively and calculates every actual residual. The 4+7 terminal solver inserts an equation for each additional legal low in the partial bank. With insufficient free coordinates it uses the full high basis. The last five monomials enter in stages 3, 4 and 5. The L12 path extends a short bank with its fitted feature matrix and discards no legal row. Physical checks always use exactly A addresses. The cost uses SpinFreeData_V1 with N = 76, χ = 10 and β = 7 and the replayed CCX count. Gate streams use deterministic gzip headers.

Optional diagnostics leader101.py and calibrate101.py use cold or short-probe words. Exercise101 uses identity one-body placeholders in a temporary directory, tests the discrete N1 parity constraints, then removes only its own temporary data. Free101 tests a few unconstrained block updates separately. These diagnostic tables cannot enter the promoted-table scan.

## Measured continuation and compiler settings

In the recorded run, checkpoint101 read the first two R9 checkpoints during training. The remaining readbacks were serial after GPU release. On R10, the N1 and H4 initial jobs ran early while other stages were active. The serial portfolio command uses the same starts and arguments. Only the R10 L3 fixed-assignment extension passed, in addition to the baseline. The B2, N1 and H4 paths each proceeded through both jointfit96 and relax98.

After the search, run the following in order. The first command leaves all words and tree edges unchanged. Focus101 uses the two high-address seeds from the previous engine and selects a cheaper result only after both decoders succeed. The last command builds a separate R9 regression with the exact winning probe's two-body words and fixed gauge placeholders for the one-body prefix. It verifies all 15 packets on the physical short address domain. It assigns no chemistry status or score. No R9 endgame or R9 follower result is inferred from this regression.

~~~powershell
. .\env94.ps1
& $py -u -B lambda96.py arms/R10_L3fit/result.npz
& $py -u -B focus101.py R10_L3fit focus189 0
& $py -u -B focus101.py R10_L3fit focus394 258
& $py -u -B domain101.py
~~~

## Final evidence

After the recorded candidate searches, run the final reads from this directory. The raw vector pass and raw table pass each parse the official input independently. Numerical retraining can vary across hardware or library versions. Exact hash replay applies to the preserved evidence.

~~~powershell
. .\env94.ps1
& $py -u -B vectors101.py
if(Get-ChildItem arms\*\proof.json -ErrorAction SilentlyContinue){& $py -u -B replay101.py}
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free,utilization.gpu --format=csv | Set-Content -Encoding ascii gpu_final.csv
& $py -u -B audit101.py
& $py -u -B report101.py
& $py -u -B chart101.py
& python -B schema101.py
& $py -B manifest98.py
.\verify101.ps1
~~~


