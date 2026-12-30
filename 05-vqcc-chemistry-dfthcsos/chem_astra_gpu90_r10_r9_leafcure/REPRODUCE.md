# Reproducing pilot 90

## Scope and input chain

Run locally on native Windows. Copy the checked source files (*.py and *.ps1), tree_max_followers.npy, LICENSE and NOTICE from this directory into an empty sibling below sota_strike. Leave out the run folders, generated binaries and caches. The replay script refuses a destination that already has a runs directory.

The local optimizer is adapted from #83. Its cold B report has SHA-256 358596fe1eeaf10c71fba6df76f9a35cc5ddb258a4df753e762d9f931a0e7a69 and names the seed-42 phase-5 manifest 20ea17dec5cb50d8a8042a05e1dd90b448f95474e0f738ea46c5d5ddfcf1970d. states.py checks each NPY against that manifest. The optimizer checks the seed, disjoint layout, array dimensions, raw error and official file hashes on entry. Aligned runs take the tree from the leaf search and the numerical U,W from that same phase. The protected baseline's original checkpoints and final table are copied only for independent readback.

The tree preparation, tangents, GPU engine, endgame and gauge helpers were copied from the read-only #83 source. The local modifications impose stricter working set limits, one computational thread per worker, one fresh process per archive, isolated CPU leases and more frequent hash checks. The L-BFGS update uses a captured CUDA graph, reset before the first live history step. The local reference cache saves only the unmodified official loader's arrays, with SHA-256 checks on source, loader and arrays each time. The verifier package and source directories remain unchanged. The one-time import patch adapt90.py is included for provenance only. Use the already-adapted files.

## Commands

In the fresh sibling, with the original official dfthcsos package and #83 input directory in place, run this command from native PowerShell.

~~~powershell
pwsh -NoProfile -File .\replay90.ps1
~~~

The script uses the existing Windows GPU environment in pilot_env.ps1. It runs the stages serially for clarity. This pilot overlapped independent CPU work with GPU work where the working set allowed it. Alternative BLAS or CUDA versions can change the selected integer grid even with fixed seeds. No exact second optimization replay is claimed.

The 64-wave probe uses the #83 tangent fit. The full refined arm uses the original SHL320 schedule, second lock, focused continuation and separate CPU endgames. The aligned arms sample 20 rounds of 600 pairs per topology using seed 711. The conditional prices are computed on all 127 blocks of 10 rows. Each block contains one row at the same local index per group. The chosen proposal must improve training cost and avoid any validation increase on the rotating holdout, both with frozen sensitivities and after refitting the inverse diagonal. Singular zero-mass columns receive zero price. The GPU version is compared with a direct FP64 Cholesky solve and an explicit packed Jacobian Gram on a full block.

The periodic fit uses eight blocks of 250 iterations with alpha 0.001, 0.003, 0.01 and 0.03 twice each. In the 320-wave lock the conditional diagonal is refreshed at intervals no longer than 250 accepted inner steps. Inside an interval the diagonal-to-local-curvature ratio is held fixed and the row mass and carrier norm are updated. The final solve freezes the whole table and fits W. There are 165 steps in the first 12 waves, 125 up to wave 246, 80 in the tail and 650 in the last weight solve. A direct FP64 reconstruction tests the single and paired coordinate moves. Both grids have fresh official receipts. The nearest-word ablations isolate immediate rounding before and after the swaps and guided fit. The full-lock comparison combines these changes with conditional priority. There are no separate full SHL320 permutation-only and guide-only ablations.

## Independent readback

In this evidence directory, verify the manifest first. This command uses isolated Python, so it leaves the receipt logs intact.

~~~powershell
python -I -S .\manifest90.py --check
~~~

To re-evaluate the best R10 grid without changing the existing evidence, omit the site hook and run from this directory. The cache and all evaluator inputs are checked. The verifier reads the archive once, then also evaluates the exact sign rewrite.

~~~powershell
. .\pilot_env.ps1
$best=(Get-Content -Raw -LiteralPath .\RESULTS.json | ConvertFrom-Json).best_r10
$env:PYTHONPATH=''
& $py -B -c "import sys, json, os; from pathlib import Path; import readback as r; r.limit_rss(365); print(r.encode(r.check(r.load(), Path(sys.argv[1]))))" $best.source
~~~

Use the reader in a fresh replay directory for new trial files. For an existing isolated numerical receipt, use the SHA-256 and source columns of trials.csv to locate its archive or state manifest. Partial waves are re-encoded with 52-bit words in continuous90.py for the two-body component only. The first 76 placeholder rows do not contribute to that component. Every reported seven-bit gate comes from actual integer words, including both one-body and two-body rows.

The discovery record is local and is validated against the required fields, types, enum values and ID pattern in the council contract. No changes were made to the archive. SHA256SUMS.txt excludes itself and runtime CUDA and Python caches. It includes the locally derived reference arrays and their hash receipt.

