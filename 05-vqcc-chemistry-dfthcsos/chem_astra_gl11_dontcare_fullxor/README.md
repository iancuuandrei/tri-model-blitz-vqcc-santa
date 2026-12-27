# Replay the FeMoCo76o113e full-XOR builds

Use a fresh extraction of source.zip on native Windows. Both scored builds start with the supplied numerical control. The raw fixture is a separate compiler measurement. No search program uses an external plan, vector space, netlist, a solver output from another build or an online service.

## Requirements

The tested environment used CPython 3.13.7 with NumPy 2.5.5, Strawberry MinGW-w64 GCC 13.2.0 on PATH, x86-64 AVX-512 with VPOPCNTDQ and Python assertions enabled. The native binaries are compiled from the .cc files. Some native Windows PE files have a .so suffix for the inherited ctypes call sites. Do not mix toolchains for a byte comparison. The compiler includes its own restricted Kickmix v2 serializer and reader. It needs no external Kickmix installation. Windows Kickmix 1.0.0 was also used as an independent interoperability check.

## Compile from scratch

Run in the extraction folder in Windows PowerShell. Substitute your Python installation if needed. The comparison assumes the independently collected receipts are in the parent folder.

```powershell
$python = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $python -B -u compiler.py rebuild --raw --negative
& $python -B compiler.py compare .. strict_unchanged_table best_symmetry_opt raw_check
```

The first command builds the kernels, makes fresh solver directories, writes both scored archives and the optional raw test, and runs all 16 rejection cases per loader. The second command reads reference hashes only after synthesis. It never uses the references as compiler inputs. A clean extraction is important because the work directories are intentionally created once. Use a short local path for the nested Windows scratch folders.

To compile a different 1,219 by 75 integer table after the native build, use `python compiler.py compile input.npz result`. The table field is `angle_words` in 0 through 127 and the ordered tree field is `tree_edges` of shape (75,2). Family dimensions are fixed at 11 selection bits, five seven-bit words and 15 batches. Additional numerical arrays are preserved. Use `--opt` only with a compatible full numerical control and tree. The specialized branch assumes the tested 9-group, 127-vector layout, sign structure and coded batches. Arbitrary compatible tables use a general 4+7 factorizer with a 1+6+4 fallback. Other table sizes were outside this test.

## Run the unmodified official verifier

The unmodified Google data and Linux dependencies are external prerequisites for scoring. The verifier command is the only Python work run under WSL. The script runs both families in sequence in a private mount namespace, checks all ten input hashes against official.sha256, binds CPUs 0 and 1, limits address space to 2,048,000 KiB and uses one BLAS and OpenMP thread. Each salt gets a fresh process. Peak RSS must be below 2 GiB. Set PROJECT to the Linux path of your competition root if it differs from the local default in verify.sh.

```powershell
wsl.exe -d Ubuntu -- bash verify.sh strict_unchanged_table best_symmetry_opt
& $python archive.py strict_unchanged_table official
& $python archive.py best_symmetry_opt official
```

The receipt collector checks PASS, shots, width, count, score arithmetic, per-member hashes, unchanged before and after manifests, common submission digest and strict accuracy. The verification directory contains JSON, stdout, stderr and GNU time logs. No command uploads data.

## Reproduce the experiments

After the native build run the commands below from the same directory. The supplied numerical fixture permits a compiler-only replay without reading FCIDUMP. Regeneration uses the official reference parser and the raw boost checkpoint on Windows.

```powershell
$ref = 'D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos'
& $python fixture.py $ref boost.npz regenerated.npz
& $python scan.py guarded.npz 1536
& $python symmetry.py guarded.npz
& $python joint.py compare guarded.npz runs
& $python compiler.py compile guarded.npz axis_check --opt --axis
& $python ablation.py guarded.npz dc
$env:PYTHONPATH = (Get-Location).Path
& $python extras\audit.py
& $python extras\ranklift.py best_symmetry_opt\submission.npz ranklift.json
g++ -std=c++20 -O3 -march=native -static -shared '-Wl,--export-all-symbols' extras/shear.cc -o shear.dll
& $python extras\gl_demo.py guarded.npz scatter
```

The extras directory contains follow-up analyses. Its copy of ablation.py adds an optional address shear. The clean compiler uses the original root-level module. For PowerShell versions that parse the linker option as a list, quote the entire `'-Wl,--export-all-symbols'` argument. The four joint runs vary row order and availability of basis changes. The independent all-address rank study is an algebraic diagnostic. Its matrix ranks are never used as gate counts.
