# Reproducing Astra 96

This is a native Windows experiment with a Python 3.13 environment, PyTorch 2.11.0+cu128, NumPy 2.5.5, SciPy, MinGW g++ and an RTX 5050 Laptop GPU. Run in PowerShell 7 from the experiment root. The license is Apache-2.0. Upstream attributions are in NOTICE and the retained notice files. The original Google chemistry reader, reference inputs and cost model stay external.

## Verify the saved evidence

The system Python provides jsonschema. The environment script selects the local GPU virtual environment for numerical work, hides CUDA by default, sets BLAS, OpenMP and NumExpr thread counts to one, and keeps all temporary paths local. Python programs enforce a Windows working-set limit before numerical imports. The 1,038 MiB request includes four MiB of accounting margin. In the block below the independent reader reparses the original FCIDUMP and replays all passing tables. It does not import Torch or use the parsed reference cache.

```powershell
. .\env94.ps1
& $py -B manifest96.py --verify
& python -B schema96.py
& $py -B unit96.py
& $py -u -B vectors96.py --verify
& $py -u -B replay96.py --verify
& $py -B audit96.py
```

Check each exit code. The unmodified evaluate_dfthc_angle_words must reproduce the complete metric dictionary and candidate digest exactly on this stack. The first independent symbolic decoder evaluates both endpoint directions and corrupts outputs, phase and gates. The second decoder also checks every phase coefficient and every work register. The SHA-256 index covers all regular files except itself. The export can be verified without rerunning numerical optimization.

## Provenance and isolation

Use a fresh code-only directory under the same sota_strike parent when regenerating. Preserve the completed experiment and the upstream directories. Copy only root .py, .cpp, .ps1, license and notice files. The reference package is under ../../data/official/verifiers/dfthcsos. The local virtual environment is selected in env94.ps1. The schema is under ../chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json.

- The reader verifies the raw molecular file, fixed shifts, math module and reference module before computing anything. A local array cache is created from ref.load_reference(ref.check_fcidump()) and checked on each use. The independent replays bypass that cache.
- input96.py reads the refined #83 manifest and its four arrays from ../chem_astra_v7apex_rtx5050_allgreen/runs/D/probe/refined. The #95 numerical source is ../chem_astra_gpu95_beta_cliff_and_plsb_sweetspot/runs/signed11/b5. The source manifest is c136826c265a7355557d3de838e8c561b04b76c4c6aceca417a03f79789d2d1e. The 77,000 step label combines the reported 62,000-step origin and 15,000-step signed branch. The trainer resumes the solver arrays before offset correction. The source receipt is matched again on CPU.
- References to incumbent scores use only the historical verification logs. references96.json pins those files. No incumbent submission supplies factors or words. adapt96.py records the source excerpts in excerpts96.json. The extracted functions ship with this experiment and need no further upstream code for execution.
- gpu95.ps1 checks an idle device, runs one GPU interpreter, waits for its exit and records the released device. device92.py uses a device mutex and a 1,190 MiB PyTorch allocator ceiling. Hardware usage is sampled at stage boundaries with a 1,500 MiB stop. CPU work runs in separate CUDA-hidden interpreters. CPU-only experiments can overlap the serial GPU queue.
- No external job, remote upload, binary submission circuit or official assessment is needed for these steps.

## Rebuild and fit

```powershell
. .\env94.ps1
.\build96.ps1
.\extend96.ps1
& $py -B fixed_source96.py
& $py -B unit96.py
& $py -B references96.py
& $py -u -B input96.py
.\gpu95.ps1 depth depth96.py
& $py -u -B evaluate95.py runs/depth/k92 runs/depth/k107 runs/depth/k122 runs/depth/k127 runs/depth/k137 runs/depth/k137reset runs/depth/k137flat runs/depth/k147flat
.\lock96.ps1
$choice=(Get-Content end_selection.json -Raw | ConvertFrom-Json).winner
& $py -u -B endgame96.py $choice endgame
& $py -u -B endgame96.py SHL320_deep baseline_control
.\arms96.ps1
& $py -u -B requeue96.py
& $py -u -B pipeline96.py
& $py -u -B reproof96.py
```

The depth job takes one uninterrupted 60,000-step trajectory and three independent 10,000-step suffixes. The primary schedules use the same winner of four 64-wave probes. SHL320 uses 165 iterations for its first 12 waves, 125 through wave 246 and 80 thereafter. The early schedule starts at 24 locks, maintains increasing integer counts and uses 148 iterations through wave 48, 114 through wave 984 and 80 thereafter. The last wave of each schedule uses 650 steps. The saved 320-wave relock starts fully released. Focus resumes relock wave 160, preserves its 4,448 fixed angles and uses 260 waves. The endgame compares every completed grid and reconstructs the one-body solution. The separate development control favors λ_eff at or below 46.945 before ranking e₂. Final-base selection uses the lowest passing e₂.

The arm list in arms96.ps1 gives the trial name, assignment cycles, restarts, discrete sweeps and recovery depth. Each arm uses a separate directory. A short run still receives official CPU readback. A failed short run is evidence about its tested budget only. Physical transition constraints are defined in arms96.py. project96.py handles the exact ten-word trellis, three-node elimination and joint matching. Local and L12 proposals are updated on the actual gauge before evaluation. No high-bank exception is used. A temporary price file is discarded after the order is chosen. one96.py may reassign complete one-body banks while preserving the mixed last bank. The final assignment is in selected_partition.json alongside result.npz. The original projection is retained separately.

The first ten runs used the lowest-error endgame weights through the entire grid fit. They exposed a mismatch between the starting normalization and the one-body correction target. The w suffix repeats those ten runs on the same initial projection, using joint0_0 coefficients fit to exactly the same base words for the discrete sweeps. The remaining primary arms use that handoff directly. rebase96.py checks the base word and tree arrays and recovers the legal within-group coefficient order. The primary projection, the original attempts and the repeats are all retained. No checkpoint is replaced.

The pipeline was started before the first primary arm completed. It is also safe to run it after the fitting queue. It skips existing proofs and generates the first full physical proof for every passing run. Multiple CPU processes may run in parallel, each with a single native steering and BLAS thread.

## SHL320 controls and solver development

The development controls start at runs/baseline_control/base.npz. Their inclusion documents attribution and permits the best verified table to come from either base. The following commands capture the original search budgets.

```powershell
& $py -u -B queue96.py fit development baseline_control 2 A0/7/2/16/full A1soft/6/2/16/full B3short/5/1/12/full
& $py -u -B queue96.py fit development baseline_control 1 A1r/5/1/13/full A1mixr/5/1/13/full
& $py -u -B queue96.py fit development baseline_control 2 A1mixs/5/1/15/full B1mixs/6/2/16/full
& $py -u -B queue96.py fit development baseline_control 1 B3mixs/4/2/9/short A3six/4/1/8/short
& $py -u -B surface96.py development/A1mixr coupled1
& $py -u -B fixed96.py development/A1mixr/sweep_coupled1/s1.npz
& $py -u -B scale96.py development/A1mixr/sweep_coupled1/fixed_s1/fixed0.npz development/A1fixed
& $py -u -B fixed96.py development/B1mixs/coupled1.npz
& $py -u -B scale96.py development/B1mixs/fixed_coupled1/fixed1.npz development/B1fixed
& $py -u -B queue96.py proof development fast 3 A0 A1soft A1fixed B1fixed
& $py -u -B queue96.py proof development strong 3 A0 A1soft A1fixed B1fixed
& $py -u -B lambda96.py development/A1fixed/result.npz
& $py -u -B lambda96.py development/B1fixed/result.npz
```

During development, the solver followed three one-body starts at κ = 0.10, 0.145 and 0.175. The primary runs widened this search and integrated the two separate recovery passes demonstrated above. The development replay selects the original κ list and the earlier traversal for the runs that used it. The later exact paired kernel can break ties differently from the original dynamic program. The unit test compares every syndrome price on small samples and checks traceback costs independently. The selected grids, intermediate arrays, control trajectories and hashes are preserved. Re-evaluation of saved evidence is exact. Fresh training on another GPU or BLAS may change the winning grid or the intermediate label that passes. If a continuation reaches feasibility earlier, select the first passing CPU receipt generated for the corresponding path. The probe-only development checks, including the corrected native export name used in the B1 pilot, and synthetic compiler tests are excluded from all ranked scores.

## Joint continuation and duration controls

After running the original arms, both coefficient starts and the SHL320 controls, run the following in the same environment.

```powershell
.\extensions96.ps1
```

This lists the exact continuation endpoints. joint96.py and jointfit96.py propagate the one-body error into the two-body proposal and price the full rank-one Gram interaction for every accepted row. They preserve all incident syndromes or enforce equal lane XOR on the special pairs. deep96.py additionally gives the softest angles longer unconstrained-by-H1 sweeps, followed by one-body recovery at the same legal labels. A passing continuation is promoted into arms with fixed-word copy scaling. The extra three designs were selected for a nominal count below 3,622 CCX. The four-lock residuals and the controlled joint attempts remain in extensions even when no passing table is promoted.

The two B2close compilation searches overlapped. Both used the same immutable words. The cheaper trace at each batch is selected by batch96.py. On sequential regeneration the strong pass may skip an already optimal batch. Run times and process identifiers are diagnostic only. The standalone proof readers replay the selected traces, independently of any subsequent optimizer or schedule choice.

After the strong pass, the leading fixed grid received a further terminal-functional search on all noninitial ordinary leaders. The two trials use prefix lengths 11 and 12. Only cheaper traces that survive both decoders are eligible. The trial receipts also record unsuccessful prefix attempts.

```powershell
& $py -u -B leader96.py B2close
if (Get-ChildItem 'arms/B2close/terminal96' -Filter 'B*.json') {
    & $py -u -B batch96.py arms/B2close gather
}
```

## Compile, recheck and summarize

The compiler uses M16 sign controls, J=5, 15 packets, and actual physical XORs. The council terminal extension and deferred low-wire schedule are attempted on the measured rank-20 and rank-22 tables. Higher-cost legal traces remain in contention when a cheaper schedule cannot be constructed. A longer prefix and terminal search can be requested for the selected arm names. commands96.jsonl records queued solver and loader invocations. The final leader search writes one trial receipt per batch in arms/B2close/terminal96. The trace index takes the lowest replayed count at each batch for the same word digest. A fixed-word normalization continuation can reuse a proof only after exact comparison of words and tree.

The original all-table replay and verification logs were written before the final terminal-functional search. Only the leading grid received a new trace. The final per-table receipts and proof index contain the selected schedule. Regenerating all receipts in one pass as below includes the last schedule. The independent vector reader also reparses the original molecular file. It checks all corrected continuous arrays and reconstructs every stored lock snapshot before calling the unmodified vector evaluator.

```powershell
& $py -u -B vectors96.py
& $py -u -B replay96.py
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free,utilization.gpu --format=csv | Set-Content -Encoding ascii gpu_final.csv
& $py -B data96.py
& $py -B report96.py
& $py -B discovery96.py
& python -B schema96.py
& $py -B chart96.py
& $py -B audit96.py
& $py -B manifest96.py
& $py -B manifest96.py --verify
```

The decision file contains recommendations only. A passing local table has verified chemistry and gate counts. Its score is a projection until an official assessment is performed.
