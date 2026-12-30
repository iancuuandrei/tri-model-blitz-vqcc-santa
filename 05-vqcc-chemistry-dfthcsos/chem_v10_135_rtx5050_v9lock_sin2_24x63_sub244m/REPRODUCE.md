<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproducing the FeMoCo 135 experiment

Use the assigned Windows work directory with the local RTX 5050, the Python environment in env.ps1 for CUDA and the host Python 3.13 environment for replay. The scripts use one GPU process. The CPU price measurements can run separately. No upload or WSL certification is part of these scripts.

## Data and scope

The four inputs are immutable local copies. See [input hashes](receipts/inputs135.json), [upstream numerical provenance](PROVENANCE.md), LICENSE, NOTICE and the two additional upstream notice files. Code under dfthcsos retains the verifier's original license. The pinned FCIDUMP, fixed shifts, parser, evaluator and resource model are checked on every independent replay. The #113 packed target accelerates fitting only.

Use a new empty run directory under this workspace with copies of the sources, input folders, fixed data and libraries to start from scratch. Preserve the existing outputs. The compiler resolves sibling libraries relative to the original workspace, so use price135.py from this directory. The CPU and GPU working-set caps are set before heavy imports. The first 24/63/24 lock, base and even runs used 910,000,000 bytes. Subsequent runs used 680,000,000 bytes, with a tighter cap of 180,000,000 bytes for the offset retry. The compiler used a separate bound of 205,000,000 bytes. CUDA's allocator fraction was the smaller of 0.35 and 2,800 MiB divided by the device capacity.

## Original sequence

Run commands in PowerShell from the experiment directory. The stage script records logs, writes atomic checkpoints and checks that every exported trial has a separate replay receipt. It stops on worker errors. A local halt file stops the lock at its next checkpoint and prevents further phases. A resumed lock can recompute its stiffness and density initializations.

```powershell
. .\env.ps1
python -B -u project135.py
& .\stage135.ps1 -Tag 24_63_24 -Phases @('lock','base')
& $py -B -u ladder135_first_even.py 24_63_24 even
$batch = Get-ChildItem exports\24_63_24*.npz | ForEach-Object FullName
python -B -u replay135.py @batch
& .\stage135.ps1 -Tag 24_63_24 -Phases @('more')
& .\stage135.ps1 -Tag 24_63_22 -Phases @('lock')
python -B -u base135_original.py 24_63_22
python -B -u resnap135.py
& .\stage135.ps1 -Tag 24_63_22 -Phases @('even','more')
& .\stage135.ps1 -Tag D24_k2 -Phases @('lock','base','repair')
& .\stage135.ps1 -Tag 26_63_20 -Phases @('lock','base','even','more')
```

The first 24/63/24 mixed and pure run used ladder135_first_more.py, equivalent to ladder135.py for that seed. The 24/63/22 even projections use the original base. The pure controls use the improved bestbase. A fresh run using the current base135.py automatically keeps improving gap-valid offset proposals and skips the old regression. The original, pre-snap and corrected files remain separate. The #132 snapper can return a worse result when its attempted gap projection misses the requested target. The revised wrapper checks actual errors and gap eligibility and also tests the already feasible gap.

## Lock and refit budgets

The exact #113 Lock uses a 1.5e-6 beta, 240 geometric stages (220 for D24_k2), 140 steps dropping to 117 at 12 percent, a final 480-step solve and four projected LM steps with 72 CG iterations at each of eight milestones. The local topology selector includes the physical tree. The prefix uses the existing tree, starts at the saved signed angles and scales guide strength by the locked fraction of the free 83,160 entries. All 20 suffix columns stay fixed. Only the two-body rows enter Lock. The one-body prefix is optimized separately with the saved suffix protected.

Free full trees use the exact sign recurrence, chemistry correction, 120-step lambda polish and the 210-round one-body solve with a 46.99998 limit. D24_k2 replaces the unconstrained one-body solve with #133's continuous joint offset and protected prefix fit. The end test is always a physical seven-bit table. The #132 offset step is attempted above 19.5 mHa.

For disjoint L12 pairs, project135.py minimizes the local weighted squared displacement over all 64 possible leader words for each allowed XOR and solves the four-row parity relation exactly for each required quartet. The allowed lanes share three low bits on the first four lanes and two on the fifth. Pure L15 uses row-independent residue enumeration. Ranks 20, 18 and 16 use three low bits on zero, two and four lanes respectively and two on all remaining lanes. Adjacent L15 transitions choose the same residue along a connected run. No L15 quartets are imposed. The code only permutes commuting rotations and checks the physical reconstruction before fitting.

The grid uses four cycles of up to 8, 5, 5 and 5 sweeps for the disjoint tests, control repairs and any otherwise near-feasible projection. Distant mixed and pure controls use two cycles of three sweeps. W is refitted before each cycle and once more before the coupled solve. Near the threshold and for the repairs, three 305-iteration fits use successively smaller lambda penalties. Distant cases use a single 135-iteration or 85-iteration limit and a lower one-body penalty on the mixed and pure controls. Iteration limits and abnormal line-search stops are retained. The official raw evaluator checks every exported table independently. Internal search iterations are not submitted candidates.

## Audit and pricing

```powershell
. .\env.ps1
$files = Get-ChildItem exports\*.npz | ForEach-Object FullName
python -B -u replay135.py @files
$families = Get-ChildItem exports\24_63_24_pure*.npz | ForEach-Object BaseName
foreach ($family in $families) { python -B -u price135.py $family }
python -B -u nativecheck135.py
python -B -u validate135.py
python -B -u report135.py
python -B -u chart135.py
python -B -u hashes135.py
```

A long-lived Kickmix process failed to open a temporary file after loader 156. Separate processes resumed from the completed hash-keyed receipts. The commands above use a separate process per family. The diagnostic price run compiles the twelve requested pure L15 controls on 24/63/24. It uses #131's dense 3|8 sign-high path and the local snapshot of #136's 4|7 code with a short fixed search, no GL shears and no conditional CCZ. The upstream #136 engine47_v10.py and guard136.py changed during this run. The local copies stayed fixed. Their original hashes are recorded in receipts/inputs135.json. The unified #136 CLI was present at the final check. No candidate met the gate for a record attempt. The per-loader receipt pins the KMB and the hash of its actual endpoint pair. A symbolic check validates the transformation on all addresses and independent measurement branches. Prices refer only to these emitted schedules. A record claim additionally requires passing raw chemistry, a separate full native Kickmix run, mutation rejection and the requested submission package. No failed table can be promoted by circuit price.




