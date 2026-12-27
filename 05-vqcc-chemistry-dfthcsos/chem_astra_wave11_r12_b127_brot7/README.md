# Cold seven-bit FeMoCo submission

Extract this archive into a new directory on the measured Windows host. The
work and logs directories are created under the extraction. Enable Python
assertions. The only external numerical inputs are the official FCIDUMP
and fixed shifts. The manifest also pins the official Python and Kickmix
dependencies. No other release or evidence archive is consumed.

The tested software stack is native CPython 3.13.7, NumPy 2.5.5, SciPy
1.18.1, PyTorch 2.11.0+cu128, RTX 5050 Laptop GPU and MinGW g++ 13.2 on
PATH with AVX-512. Reproduction on a different stack has not been tested.

Run in PowerShell from the extraction root.

```powershell
$python='D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
$env:DFTHCSOS='D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dfthcsos'
& $python -B -u src\build11.py
if ($LASTEXITCODE) {throw 'Build failed'}
Set-Location -LiteralPath work
wsl.exe -d Ubuntu -- bash ../src/official.sh --threads 2 full32
if ($LASTEXITCODE) {throw 'Full XOR verification failed'}
wsl.exe -d Ubuntu -- bash ../src/official.sh --threads 2 best
if ($LASTEXITCODE) {throw 'Sequential verification failed'}
```

The two outputs are work/full32.zip and work/best.zip. Full32 implements
an arbitrary-word XOR on every contractual address, with zero word
controls. Best uses the previous batch's six high sign bits on interior
steps and is proved for both sequential transitions. The two artifacts
have different angle representations. The directory next to each ZIP
contains the exact same members as the ZIP. Each has an independent
serialized proof and mutation report. Run official.sh from work. It
requires exactly two threads at the launcher, uses CPUs 0 and 1 and
limits address space to 3 GiB. Google's verify.py has no thread flag.
The three salts are the empty string, wave11-r12-A and wave11-r12-B.

The default stages train, coefficients, compile and audit can be run
individually in that order. The last stage checks the supplied digest
manifest only after generating the payloads. Stage train fits the fast
13-group path and the longer localized continuation. Coefficients keeps
the absorbed one-body shift fixed and refits 32 copies. Compile starts
from that new fit, builds the native kernels locally and proves both
families. The optional stages sweep and controls can be run after the
default build to reproduce additional shape, parity, selector and earlier
candidate studies. A measured one- or two-loader pilot is not a full pass.

To read back the optional chemistry trials in WSL, from the extraction
root use e.g. bash src/chemical.sh --threads 2 wsl-audit r12-36joint
r13-33joint r14-31joint r15-28joint r11-39joint. Independent chemistry
readback evaluates integer words without scoring a circuit.

