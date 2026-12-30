# Reproducing the #145 experiment

Use the assigned Windows workspace, original inputs and existing Apache-2.0 dependencies. The paths in guard140.py are relative to the workspace parent, with the native Windows Kickmix wheel in the arena scripts directory. The literal source paths, SHA-256 digests, CPython build and NumPy version used for the evidence are in results.json. The upstream guard was copied into this workspace so its working directory and temporary files are local. Python assertions must remain enabled.

To reproduce without overwriting the evidence, copy only the Python and C sources, LICENSE and NOTICE into a new empty run directory under the same dependency layout when authorized to do so. The commands below assume an empty run directory. In the evidence directory the family runner will resume already audited KMBs and skip a family with an existing official receipt. Run the workers serially. The environment assignments precede the compiler and Python invocations.

~~~powershell
$ErrorActionPreference = 'Stop'
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = $env:TMP = $env:TMPDIR = (Get-Location).Path
gcc -O3 -march=native -shared -o planes_j_145.dll planes_j_145.c
if ($LASTEXITCODE) { throw 'Compiler failed' }
python -B -u core145.py
python -B -u pilot_run145.py 7 6 8 9 10 5 7,4 7,3,quad,0 7,3,random,0
python -B -u run145.py 7 9 10 8 6,4 8,4 9,4 10,4 f5 f6
python -B -u run145.py f7 f8 f9 f10
python -B -u run145.py f6,11_127_35 f6,11_127_37
python -B -u followers145.py 6 7 8 9 10 5
python -B -u leaders145.py 6 7 8 9 10 5
python -B -u run145.py 11 7,3,quad,0 5,4
python -B -u report145.py
python -B -u seal145.py
~~~

The pilot runner recreates an earlier schedule for comparison. Its two failed J=9 and J=10 searches are expected. It emits no cost receipt on failure. The later lock-based runs cover those widths. The second-transition benchmark arguments are J, low-address bits, gauge and zero-based transition index. Defaults are 3, random and 1 for the last three fields. The family command accepts fJ,base and uses the primary base if the base is omitted.

For an isolated recheck of the winning family, run the following in the finished workspace. The official call uses all 64 shots per address, with the default salt and a simulator seed derived from the submission. Independent symbol checks and mutation tests live in run145.py and the imported verify136.py. The independent proof tracks reachable inputs in both directions. Each HMR result is an independent symbolic phase variable. The check requires the coefficient of every such variable to vanish.

~~~powershell
python -B -c "from core145 import *; z=json.loads((W/'results.json').read_text()); f=W/z['best']; r=official.verify(f,format='kmb',shots_per_address=64); ref=json.loads((f/'official.json').read_text()); assert r['status']=='PASS' and r['submission_sha256']==ref['submission_sha256'] and abs(r['score']-ref['score'])<1e-5; print(r['score'],r['submission_sha256'],peak())"
~~~

SHA256SUMS.txt excludes itself and the process-local scratch directory. Runtime logs and memory or elapsed-time receipts can vary between runs. The circuit hashes and gate counts are the primary replay identifiers. The code uses a hard Windows maximum working set, so checking the full reference tensors can take considerably longer than compiling one loader.

