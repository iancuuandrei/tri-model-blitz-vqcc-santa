# CPU replay

The archive is rooted two levels below the competition root, in `sota_strike/chem_astra87_m32_cptensor_compiler`. Run from that directory on native Windows. All sibling releases and the official verifier are read-only. Source inputs and the derived cache hashes appear in [provenance.json](provenance.json). No external optimizer or emitter is imported.

The official raw inputs are FeMoCo76o113e FCIDUMP and fixed shifts. The only numerical checkpoints are #78 cold 11/127/42 and 11/127/37, the #77 and #86 cold releases, and named cold #85 controls. The #79 comparison tree is hash-pinned. Each #78 tree was retained for its own experiments.

## Native setup

Use the installed Python 3.13 environment with NumPy 2.5.5 and SciPy 1.18.1 for numerical work. The native kernel is single-threaded C++17. The optional rebuild uses the system Python with psutil, MinGW g++ and a 240 MB private allocation job limit. The wrapper aborts if it cannot set that limit. The research drivers use a hard Windows working-set cap. The large official evaluator arrays page and require more virtual memory than resident memory.

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:TEMP = $PWD.Path
$env:TMP = $PWD.Path
$env:TMPDIR = $PWD.Path
$py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
```

## Audit the delivered bundle

The first command verifies the manifest without loading a numerical library. The second rebuilds and checks a single trace entirely in memory. Running the latter from PowerShell also checks its digest against the stored receipt.

```powershell
& $py -B checksums.py check
& $py -B -c "from proof_lab import *; tag='42_1_full30_183.json'; assert prove_row(Path('rows')/tag)['rows']==json.loads((Path('proofs')/tag).read_text())['rows'];print('pass')"
```

Each file under `plans` stores the projected suffix in a uint8 NPY and its factorization in gzip JSON. The paired `rows` receipt binds its plan and full physical words. Restore the prefix by permuting the base columns and rows as in the `charts` receipt, replanting the destination gauge and substituting the stored suffix. The matching proof gives the SHA-256 of every serialized Kickmix text program. To export one, use the same arguments as `prove_row` in `proof_lab.py`, followed by `kmx(ops).encode()`. The experiment uses no binary KMB scratch.

## Fresh execution order

Use the following sequence in a fresh source copy at the same directory depth to retain the measured run separately. The sweep and some independent checks resume from existing receipts. Regenerating a measurement changes PID, timing and peak-memory fields. The large derived reference arrays are intentionally excluded from the delivered bundle. The first numerical command regenerates them. No GPU runtime is needed by the fitter or evaluator. Only the final autograd test loads PyTorch, with tensors allocated explicitly on CPU.

```powershell
python -B build.py
& $py -B -u lab.py
& $py -B -u showdown.py
& $py -B -u proof_lab.py tests batch
& $py -B -u chains.py
& $py -B -u lossless.py
& $py -B -u polish.py
& $py -B -u fit_joint.py 42_1_183 37_1_183 42_1_149 37_1_149 42_2_183 37_2_183 42_4_183 37_4_183 42_1_183_T 37_1_183_T
& $py -B -u controls.py
& $py -B -u test_training.py
& $py -B -u test_operator.py
& $py -B -u validate.py
& $py -B -u rollup.py
& $py -B -u publish.py
& $py -B -u export_plugin.py
& $py -B -u checksums.py write
```

The measured execution overlapped the frozen sweep with at most one secondary worker capped at 32,000,000 bytes by `CP_SMALL=1` or the standalone proof harness. The commands above may run serially. Only materialize `lab.py` reference arrays inside this directory. The earlier normalization pilot is preserved as an excluded diagnostic log. No code above uses that pilot.

For the comparison, the primary cost is the emitted, unpaired CP or scheduled M16 suffix. A lower fitted term count is retained. The charts are re-estimated at each lock depth. A whole-chain conditional repair is a separate experiment. It does not silently replace any primary cell. The program checks the exact chemistry by calling the official module, without invoking the competition CLI. Replaying a subset of addresses, reusing a chemistry metric on changed words or supplying an unpriced leader would violate these evidence boundaries.


