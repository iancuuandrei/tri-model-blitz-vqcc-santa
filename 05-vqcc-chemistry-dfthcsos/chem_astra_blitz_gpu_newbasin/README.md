# FeMoCo76o113e from the official FCIDUMP

This is a chemistry-only local experiment. The generator needs the official
FCIDUMP and fixed shift file. There is no chemical initializer, trained
factor, angle table, plan, or loader binary in the source bundle. Historical
credits for the two supplied code archives appear in NOTICE and NOTICE.astra.

## Rebuild the selected entry

Extract this archive to a fresh directory. On Windows set the current directory
to that extraction. Use an x64 MinGW g++ with C++17 and native Python 3.13
with NumPy, SciPy and PyTorch 2.11.0+cu128. The native replay used Python
3.13.7, NumPy 2.5.5, SciPy 1.18.1, an RTX 5050 Laptop GPU and MinGW g++
13.2.0. Pass the directory containing verify.py to
the native generator.

```powershell
.\rebuild.ps1 -Python 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe' -Verifier 'D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos'
```

This compiles one.cc, executes generate.py and produces best/submission.npz
plus generation.json and local checkpoints. The generator runs each stage
from its own preceding output. Archive reproducibility depends on numerical
libraries, GPU kernels and the eigensolver. Results on other hardware must
be rescored. The design uses fp32 with explicit fp64 checks because the
two-body residual is a small difference of large Gram matrices.

The generation log's projected_score and ccx_projection are estimates for
the direct layout. The selected packed score is in best.default.json after
the WSL step, and in RESULTS.json under selected.official.score.
For independent scalar checks after training, run check_invariants.py best
with the same native Python and DFTHCSOS environment variable.

In WSL Ubuntu enter the same extraction. Point PROJECT at the project containing
data/official, and VQ_PYTHON at a Linux Python with NumPy and SciPy and the ABI
used by the official kickmix.so. User namespaces and a private tmpfs mount
must be available for the supplied fast verifier runner.

```bash
export PROJECT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export VQ_PYTHON="$HOME/opus55_venv/bin/python"
bash admit.sh best
```

This step writes 15 new KMBs from the generated delta table, rereads them and
runs the symbolic proof with 16 negative mutations per loader. It then
runs unmodified official verify() once per salt in separate serial processes.
Only after all checks succeed does archive.py build best.zip. The WSL script
sets thread limits to two, caps each process at 2,936,012 KiB of virtual
memory and mounts a private tmpfs capped at 160 MiB. Its inputs are byte-checked
against the supplied official files and hashed in official-inputs.json.
The local kickmix engine and competition submission endpoints are unused.

For a separate compilation of the older direct layout, copy only the generated
submission.npz to a fresh subdirectory and pass the name of that directory to
admit.sh with COMPILER_LAYOUT=plain. The default chooses the packed layout.
The two compilations use the same numerical submission. Both emitters target
the selected dimensions. Modifying the search shape may require a new register
allocation and a new address layout.

## Reproduce the search evidence

The following commands are optional. Run them in a separate clean extraction
after the native prerequisites have been installed and one.dll compiled.
Set DFTHCSOS to the verifier folder, set the three numerical thread limits
as in rebuild.ps1 and use the native GPU Python for all Windows commands.

```powershell
& $Python raw.py
& $Python dual.py
& $Python fit.py a --steps 7000
& $Python runs.py
& $Python regular.py
& $Python second.py
& $Python qat.py
& $Python refine.py
& $Python expand.py
& $Python rescue.py
& $Python squeeze.py
& $Python cotrain.py
& $Python evaluate.py q10 q8 q7 q6 br2 br a2 b c d e ar
& $Python finalize.py r8 r8p r8x q8fine q7fine par0-15 par1-7 par2-7 par3-7 par4-7 par4-5 trim145 trim143
```

In WSL set PROJECT and VQ_PYTHON as above and run the cost sweep.

```bash
source env.sh
"$VQ_PYTHON" grid.py
```

The measured runs are recorded in the evidence directory. The CSV grid
enumerates exact cost formulas and rank relaxations. Training was sampled
on selected shapes. The CSV by itself makes no claim that a shape passes
the quantum chemistry checks. The angle projection and synthesis stages
do not assume that a predicted rank is an actual gate count.
