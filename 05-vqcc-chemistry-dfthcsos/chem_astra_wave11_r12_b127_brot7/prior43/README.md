# Cold seven-bit FeMoCo experiments

This archive contains Apache-2.0 numerical source and digests for a failed target-shape search. It has no numerical starts, circuit files, lookup plans or upload client. The evidence archive is optional and is never read by the build. Extract into a fresh directory. Keep the src folder intact. Outputs go in sibling work and logs folders.

## Reproduction on the measured host

The Windows build uses Python 3.13.7, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128, an RTX 5050 Laptop GPU and MinGW g++ 13.2.0. The Google task package remains external. The package path is the directory containing verify.py. The hash list includes the two official data files, reference and scorer modules, verifier and Kickmix shared object.

Run these commands in PowerShell from the extraction root.

```powershell
$env:DFTHCSOS = 'D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos'
$python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
& $python -B -u src\reproduce.py
```

The default run starts from an empty output directory, checks input hashes, reads FCIDUMP and fixed shifts through the official loaders, generates the packed target and density, fits the 200-wide seed and the contracted continuous model, localizes the directions, executes both principal grid fits and their C sweeps, tests three normalization prices, reads back the selected models and compares numerical payloads with expected.json. A comparison failure is fatal. Timing, environment records and log text are outside the byte comparison. The final JSON files distinguish numerical eligibility from any circuit score. There is no certified submission in this archive.

The optional experiments can be run after the default run. They use the fresh intermediates from that run.

```powershell
& $python -B -u src\reproduce.py controls live bounds
```

- controls runs the 200-direction quantization, perturbation, pruning and relaxation paths, three first-pass grid schedules, beam and paired edits, tree tuning, repeated cooling, conditional variance variants, a fixed-word relaxation, an offset study and analytical gradient checks. The archival simple search is selected explicitly for its two original runs.
- live differentiates the dependence of the penalty strength on sensitivity, then blends into the frozen-metric approximation.
- The default run already includes the three normalization settings on fin48.
- bounds solves the unrestricted symmetric block relaxation for the lowest-error grid in the main replay.

## Checking chemistry in WSL

From the same extraction root in WSL, after the default run, use the following command.

```bash
bash src/chemical.sh --threads 2 wsl-main fin45-joint fin46-joint fin47-joint fin48-joint fin48-best clean160-best
```

The launcher uses the project .venv under /mnt/d/tri-model-blitz/04-google-quantum-vqcc and accepts two threads only. It restricts affinity to CPUs 0 and 1 and sets a 3 GiB address-space limit. It calls Google's original evaluate_dfthc_angle_words function. It never simulates a loader. Its first positional argument after the thread limit names the JSON report and remaining arguments name NPZ stems in work. This independent evaluation reads the original integrals and both sets of integer angles, without using the packed reference for scoring. To summarize all such WSL reports, run reports.py from work using the Windows Python. Reports must be named wsl-*.json.

The strict target is R = 9, B = 127, C in 45 through 48, brot = 7. Both errors must be strictly below 20 mHa, E_gap above 3.914898 Ha and in the valid normalization domain, and Lambda above 49.0. Larger B controls can pass chemistry while remaining outside the requested shapes.

## Code map

- raw.py, density.py, dual.py and verify_inputs.py implement the cold data boundary.
- start.py, fresh.py, initialize.py, fit.py, local.py and deep.py build the continuous fits.
- continuation.py, adaptive.py, integrated.py and live.py provide the simultaneous grid paths.
- moves.py, weights.py, prunepath.py, thermal.py, reduce.py and cycles.py implement integer changes, pruning and separate continuous restarts.
- finalists.py, frontier.py, unpriced.py, measure.py and one.cc fit the fixed-grid copies and the one-body assignment. Chemical payloads use the physical identity shift H2_I.
- checks.py, blockfloor.py, readback.py, chemical.py and reports.py provide numerical diagnostics. See NOTICE.wave10 for attribution and changes.


