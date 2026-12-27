import os, sys, shutil, subprocess

print("PY:", sys.executable, sys.version.split()[0], flush=True)
for p in [
    "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix",
    "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers",
    "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_fullxor_cotrain",
]:
    if p not in sys.path:
        sys.path.insert(0, p)

for mod in ["numpy", "scipy", "torch", "numba", "kickmix"]:
    try:
        m = __import__(mod)
        extra = ""
        if mod == "torch":
            extra = f" cuda={m.cuda.is_available()}"
            if m.cuda.is_available():
                extra += f" dev={m.cuda.get_device_name(0)}"
        print(f"  {mod}: {getattr(m, '__version__', 'ok')}{extra}", flush=True)
    except Exception as e:
        print(f"  {mod}: MISSING ({type(e).__name__})", flush=True)

for cmd in [["which", "g++"], ["which", "nvcc"], ["which", "nvidia-smi"]]:
    print(f"  {cmd[1]}: {shutil.which(cmd[1])}", flush=True)

if shutil.which("nvidia-smi"):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"],
            stderr=subprocess.STDOUT, text=True, timeout=5,
        ).strip()
        print("  GPU:", out, flush=True)
    except Exception as e:
        print("  GPU ERR:", e, flush=True)
