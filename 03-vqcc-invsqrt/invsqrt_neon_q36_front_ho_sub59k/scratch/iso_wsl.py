"""Isolated WSL Linux rebuild verification from clean Apache-2.0 source.zip."""
import hashlib, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

WS = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k")
ZIP_PATH = WS / "source.zip"
ISO = Path("/tmp/vqcc_lane2_iso_wsl")
RELS = ["output/invsqrt.kmb", "output/invsqrt.kmx", "output/parent.kmx", "output/stages.json"]

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

if ISO.exists():
    shutil.rmtree(ISO)
ISO.mkdir(parents=True)

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    zf.extractall(ISO)

env = dict(
    os.environ,
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
)
py = sys.executable
subprocess.run([py, "-B", "rebuild.py", "manifest"], cwd=ISO, env=env, check=True)
subprocess.run([py, "-B", "build.py", "--folder", "output"], cwd=ISO, env=env, check=True)
subprocess.run([py, "-B", "ledger.py", "output"], cwd=ISO, env=env, check=True)
subprocess.run([py, "-B", "rebuild.py"], cwd=ISO, env=env, check=True)

rec = {
    "platform": "wsl-linux",
    "python": sys.version,
    "source_zip_sha256": sha256(ZIP_PATH),
    "files": {r: sha256(ISO / r) for r in RELS},
    "byte_identical_to_work_cr": all(sha256(ISO / r) == sha256(WS / "work_cr" / r) for r in RELS),
}
assert rec["byte_identical_to_work_cr"], rec
(WS / "output/isolated_rebuild_wsl.json").write_text(json.dumps(rec, indent=2) + "\n")
print("ISOLATED WSL REBUILD BYTE-IDENTICAL PASS!", json.dumps(rec, indent=2))
shutil.rmtree(ISO)
