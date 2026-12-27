# Reproducing the FeMoCo runs

All new files belong under `dfthcsos_arena/island_astra_v2_sparseframe`. The two official fixed shifts and the FCIDUMP remain in their original package. The verifier checks the latter's 128,128,348 bytes against SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. The unmodified verifier script has SHA-256 `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`. The manifest includes both, the other package hashes and the exact binary submission hashes.

## Quick check in WSL Ubuntu

```bash
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/island_astra_v2_sparseframe
source ./env.sh
python -B -m unittest discover -s tests -v
python "$V/verify.py" submission_sparseframe
python "$V/verify.py" submission_best_score
python "$V/verify.py" submission_9bit
```

Each official call uses the original 76-orbital, 113-electron FCIDUMP and fixed shifts. The receipts use regular script arguments via Python's `runpy.run_path` inside the supplied WSL Python with NumPy and SciPy already imported. The CLI uses the default salt and 64 shots per address, forward and reverse. The public-salt sampling is reproducible. It does not establish a total many-electron algorithm error bound.

## Rebuild from the frozen arrays

```bash
source ./env.sh
python synth.py --source submission_sparseframe/submission.npz --out rebuilt_primary
python synth.py --source submission_best_score/submission.npz --out rebuilt_score
python synth.py --source submission_9bit/submission.npz --out rebuilt_9bit
python "$V/verify.py" rebuilt_primary
python audit.py submission_sparseframe/submission.npz replay_audit.json
python audit.py submission_9bit/submission.npz replay9_audit.json
```

Choose new output directories when repeating these commands. The compiler refuses to overwrite a circuit family. The NPZ files include `angle_words` for replay. The verifier reads its angles from the KMB programs and ignores that extra array. The symbolic audit simulates the regenerated instruction stream with independent target symbols and tracks measurement phases algebraically. The official receipts check the actual files.

The numerical-only 8-bit result is reproducible with `python audit.py lift8_0.npz replay8_audit.json`. To compile and test that larger family independently, use `python synth.py --source lift8_0.npz --out rebuilt_8bit` and `python "$V/verify.py" rebuilt_8bit`.

## Repeat the searches

Use the supplied WSL virtual environment. For these measurements the slow shared drive made fresh Python imports expensive. The numerical search and symbolic audits therefore ran in a workspace-local portable Windows CPython 3.13.7 runtime with NumPy 2.5.5 and SciPy 1.18.1. All circuit serialization and official verification used the specified WSL environment and packaged kickmix. OMP was capped at four threads and BLAS at one to four. No external compute service or upload was used.

Run the following from the island after sourcing `env.sh`. These commands regenerate experimental records and working NPZs. Save a separate copy of the experiment logs first if keeping both trajectories matters. Floating-point tie breaks can change discrete choices across BLAS implementations. Rebuilding the KMBs from the frozen NPZs is the deterministic replication route.

```bash
python cost_scan.py
python bounds.py
python enumerate_small.py
python frames.py
python smallfit.py
python descent.py
python tradeoffs.py
python fit.py
python tangent.py
python followup.py
python refinal.py
python gaptune.py rank_31_0.npz rank_34_50.npz
cp tuned_rank_31_0.npz refined.npz
python interpolate.py
```

The cost scan calls the packaged `heuristic_costs` and adds the explicit ordinary unary lookup design. Invalid circuit widths are flagged separately. `bounds.py` caches the expensive realignment spectrum in `realigned.npz` and checks its squared norm. `enumerate_small.py` scans every small shape left after the pair-rank and B constraints. The experiments in `smallfit.py` and `followup.py` train on the leading 176 or 300 cached modes, then compute the full 2,926 by 2,926 residual. The continuous sparse-frame trials and integer fits use that full target directly.

The primary candidate uses `tuned_rank_31_0.npz`. The lower-score alternate uses `fit_4.npz`. The 9-bit and 8-bit controls use `lift9_0.npz` and `lift8_0.npz` respectively. The exact CLI reports are independent of these temporary filenames. `report.py` reads the frozen directories, receipt JSON and search logs to recreate the manifests and zip files. Run `python write_summary.py` to regenerate the README from those receipts.

## Read-only dependencies

- Official sample under `../../data/official/sample_submission/dfthcsos`, the official verifier and kickmix packages and their existing licenses.
- The isometric target and spectrum under `../island_neon_real_femoco/femoco_ref_cache.npz` and `../island_neon_real_femoco/femoco_h2s_eigs.npz`. The former stores H2_mat and the latter stores the eigensystem.
- The lower-score alternate starts from `../island_astra_real_femoco/submission_astra_femoco/submission.npz`. The primary factor search starts from the official sample. Both search routes use local data. Copy rotation polishing imports the existing Apache-2.0 pair sweeper in `../island_astra_real_femoco/rotation.py`. The Google comparison uses the pre-existing local official receipt in `../island_astra_real_femoco/runs/baseline.json`.
- The earlier four-lane work in `../island_astra_real_femoco` and `../island_astra_real_femoco_freeangle` informed the new compiler. This compiler uses the actual down-set of 994 high addresses with low selectors, direct Boolean derivatives and a measured prefix traversal.
