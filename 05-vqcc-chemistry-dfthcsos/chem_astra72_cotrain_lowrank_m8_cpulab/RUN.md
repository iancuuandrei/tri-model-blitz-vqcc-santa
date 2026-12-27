# CPU replay and compiler handoff

The assigned laboratory is `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra72_cotrain_lowrank_m8_cpulab`. Run from that directory with native Windows PowerShell, Python 3.13, NumPy 2.4.4, SciPy 1.18.1, psutil and g++ 13.2. The full lab expects the competition's unmodified package two directories up under `data/official/verifiers`. No dependency on a live accelerator, external service, or checkout of a training environment is required for the CPU paths.

## Quick handoff

1. Give [the primary archive](submission_lowccx_b63.npz) to the compiler. Keep its tree, physical addresses, weights and all seven bits. The [fan file](submission_lowccx_b63.fans.json) gives both layouts. The five 7-bit lanes at k=0 receive the first five angles from zero. At k>0 each lane XORs the transition at that address. The same transition reverses the exchange.
2. Keep the primary and [its constraints](submission_lowccx_b63.constraints.json) together to use [the future V4 host adapter](v5_guided.py). The wider-margin [backup](submission_pair28.npz) has its own book. These releases are CPU-verified angle tables, not competition-ready circuit archives.
3. See [RESULTS.md](RESULTS.md) for what was measured and [V5_APEX.md](V5_APEX.md) for the model. The lab stores complete rejected numerical trials under screen/. The smaller handoff package omits screen files, physics caches and compiled libraries. All archive hashes are recorded in the accompanying JSON files.

## CPU settings and compilation

The first import of each lab program sets CUDA_VISIBLE_DEVICES to an empty string, configures one numerical thread, installs a 416,000,000-byte Windows hard working-set ceiling and pins the process to one CPU. A72_CORE defaults to logical CPU 24. Choose an available core for another Windows host. For other operating systems use the independent host adapter and a native shared trellis library. The Windows hard-RSS lab bootstrap intentionally fails closed when that quota is unavailable. Two workers at most were used. A Linux V4 host can build the standalone library with `g++ -std=c++17 -O3 -march=native -fPIC -shared -o trellis.so trellis.cpp`. Only the Windows build was run here. All generated files, including compiler temporary files, stay here.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = (Get-Location).Path
$env:TMP = $env:TEMP
g++ -std=c++17 -O3 -march=native -shared -static -o trellis.dll trellis.cpp
g++ -std=c++20 -O3 -march=native -shared -static -o ref71\astra.dll ref71\kernel.cpp
~~~

## Verification and independent replay

The two provided files were copied from the read-only #60 directory. [lab.py](lab.py) verifies the official checker and reference code pins, reference integrals and symmetry shifts. Running it with no arguments checks both starting inputs and writes the packed M76 and A76 caches. With explicit filenames it checks the listed competition-shaped NPZ files. Rechecking overwrites the corresponding JSON receipts with a fresh process ID and peak memory, leaving the published NPZ unchanged. [replay_primary.py](replay_primary.py) starts from submission_b63.npz, not a projected checkpoint. It repeats the optimizer and checks byte equality in a distinct replay/ folder. Reproduction on a different BLAS or architecture can diverge along a thresholded decision.

~~~powershell
python -B lab.py
python -B -c "from real import prep; prep()"
python -B replay_primary.py
python -B lab.py submission_lowccx_b63.npz submission_pair28.npz submission_banks32.npz submission_rank419.npz submission_from426.npz
python -B audit.py submission_b63.npz submission_28_63_24_j5_rank426.npz submission_lowccx_b63.npz
python -B handoff.py submission_lowccx_b63.npz submission_pair28.npz submission_banks32.npz submission_rank419.npz submission_from426.npz
python -B bridge_test.py submission_lowccx_b63.npz submission_pair28.npz submission_banks32.npz
~~~

The scheduling benchmark imports an isolated read-only snapshot of #71 under ref71. Exact snapshots are pinned in each *.schedule71.json. The script reuses finished rows with the same archive hash. For a fresh comparison use a separate result filename when calling proxy71.py, e.g. copy the primary to trial71.npz and its *.official.json to trial71.official.json here. All schedules use the same seed series. Whole high-column states, corrections and quadratic phase-repair equations are checked for every scheduled operation. The wrapper retries an unsuccessful cover with a new seed, restricting pool size before expensive low-codimension enumeration. It does not import any sibling DLL.

~~~powershell
python -B proxy71.py submission_b63.npz submission_28_63_24_j5_rank426.npz submission_lowccx_b63.npz
python -B small.py
python -B focus24.py
~~~

The M24 lab uses local copies of Council 4 scripts_astra/m24.npy, scripts_astra/r2_main_shl40_pair.npz and scripts_fable/cache/basin_S2_k0.01.npz. The continuous archive supplies the incidence layout. It is not the starting angular checkpoint. SHA-256 assertions are in [small.py](small.py). Run small.py first, then focus24.py to add the hard-only and protected homotopy arms. Each checkpoint stores the angles, weights, shared-ray indices and tree, plus the auxiliary JSON book and trace.

## Full experiment sequence

The commands below regenerate named research states under screen/. They are unnecessary for primary replay. Preserve the existing screen states if the exact original grid is needed. The stored JSONs include the actual masks, permutations and seeds implicit in each script. Commands are serial. The physical gate takes a dense reference and uses operating-system paging to meet the RSS cap. The working-set ceiling limits resident memory, not virtual allocation.

~~~powershell
New-Item -ItemType Directory -Force -Path screen | Out-Null
python -B real.py
python -B refine.py 18 24
python -B -c "from refine import run; run('28',49); run('32',51)"
python -B polish.py 28r78
python -B rank426.py
python -B banks.py
python -B -c "from refine import run; run('b32_-1',52); run('extra426',25)"
python -B polish.py b32_-1r78
python -B global_fit.py 28r78w 2 3 4 5 10 20 34 62
python -B global_fit.py 18r78 12 16 22
python -B -c "from global_fit import *; q1,q,w,t,o=start(0); store_screen('base',q,w,o,t,q1,dict(src=0,plans=[],order1=np.arange(76),order2=np.arange(1764))); run_global('base',[28,45,65,90])"
python -B recover_global.py 28r78wg2 18r78g12 28r78wg3
python -B polish_more.py 28r78wg3h93
python -B joint_geometry.py
python -B polish_more.py j29r57
python -B -c "from refine import run; run('j29r57f',32)"
python -B -c "from gate import *; f=reference(); [verify(str(p),f) for p in sorted(Path('screen').glob('*.npz'))]"
python -B release.py j29r57f=submission_lowccx_b63.npz 28r78w=submission_pair28.npz b32_-1r78w=submission_banks32.npz 28r78wg3h93f=submission_rank419.npz extra426r103=submission_from426.npz
python -B ledger.py
~~~

The release utility requires an official passing receipt before writing an archive. It refuses to overwrite a different existing release, then evaluates the literal round-tripped arrays again. The ledger rechecks the input pins, all stored hashes, all affine, separable and global checks, and all permitted permutations. Numeric states include all intermediate failures, while abstract local prices and coordinate-search iterates are internal optimizer steps.

## Provenance

* The two numerical parents and rank426 label metadata came from chem_astra_v4apex_rtx5050_allgreen. The host-independent NumPy functions in cpu60.py were taken from its Apache-2.0 sources. [extract.py](extract.py) records the function list in [source_pins.json](source_pins.json) and avoids importing any training module. Prior notices and licenses are retained. The official FCIDUMP and checker remain external prerequisites.
* [ref71](ref71) is a pinned copy of three files from chem_astra71_allgreen_753092_b63_and_11x37 read while development was ongoing. Newer #71 runs can differ from this snapshot. No #59 or #61 gate lists, checkpoints or compiled libraries were used. The #59 results and Council #4 calculations informed the model and controls.
* The official data system is FeMoCo76o113e. [checks.json](checks.json) records its hash, fixed shifts, mathematical checker, reference and cost formulas. The controller and the scheduler check different properties. Only a separate circuit build and official verify.py run could certify a competition score.