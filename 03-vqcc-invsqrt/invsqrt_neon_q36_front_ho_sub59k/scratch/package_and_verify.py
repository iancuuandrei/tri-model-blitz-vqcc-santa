"""Update work_cr expected.sha256 & MANIFEST.sha256, build clean Apache-2.0 source.zip,
copy verified outputs to workspace/output/, and run isolated Windows rebuild check."""
import hashlib, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k")
WORK = WS / "work_cr"
OUT = WS / "output"

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Update work_cr/expected.sha256 from verified work_cr/output/
exp_files = [
    "output/invsqrt.kmb",
    "output/invsqrt.kmx",
    "output/parent.kmx",
    "output/stages.json",
]
exp_lines = [f"{sha256(WORK / rel)}  {rel}" for rel in exp_files]
(WORK / "expected.sha256").write_text("\n".join(exp_lines) + "\n", encoding="ascii", newline="\n")
print("Updated expected.sha256:")
for ln in exp_lines:
    print(" ", ln)

# 2. Update work_cr/MANIFEST.sha256 for every clean source file (matching exact inclusion policy)
EXCLUDE_DIRS = {"tmp", "output", "__pycache__", "scratch", "isolated", "rebuild"}
EXCLUDE_EXTS = {".dll", ".exe", ".npz", ".npy", ".kmb", ".kmx", ".pyc", ".pyo", ".zip", ".log"}
EXCLUDE_NAMES = {"MANIFEST.sha256"}

src_files = []
for root_dir, dirs, files in os.walk(WORK):
    dirs[:] = sorted(d for d in dirs if d not in EXCLUDE_DIRS)
    for fn in sorted(files):
        p = Path(root_dir) / fn
        rel = p.relative_to(WORK).as_posix()
        if fn in EXCLUDE_NAMES or p.suffix.lower() in EXCLUDE_EXTS:
            continue
        src_files.append((rel, p))

src_files.sort(key=lambda t: t[0].lower())
manifest_lines = [f"{sha256(p)}  {rel}" for rel, p in src_files]
(WORK / "MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="ascii", newline="\n")
print(f"Updated MANIFEST.sha256 ({len(src_files)} files).")

# 3. Verify work_cr/rebuild.py passes!
subprocess.run([sys.executable, "-B", "rebuild.py"], cwd=WORK, check=True)

# 4. Build clean Apache-2.0 source.zip (includes MANIFEST.sha256 + all src_files, ZERO binaries/caches!)
zip_path = WS / "source.zip"
all_zip_files = sorted(src_files + [("MANIFEST.sha256", WORK / "MANIFEST.sha256")], key=lambda t: t[0])
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for rel, p in all_zip_files:
        assert not any(part in EXCLUDE_DIRS for part in Path(rel).parts), rel
        assert p.suffix.lower() not in EXCLUDE_EXTS, rel
        zi = zipfile.ZipInfo(rel, date_time=(2026, 12, 27, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(zi, p.read_bytes())
print(f"Created clean source.zip ({len(all_zip_files)} files, {zip_path.stat().st_size} bytes, sha256={sha256(zip_path)}).")

# 5. Copy verified outputs into WS/output/
OUT.mkdir(exist_ok=True)
for fn in sorted((WORK / "output").iterdir()):
    if fn.is_file():
        shutil.copy2(fn, OUT / fn.name)
print(f"Copied {len(list(OUT.iterdir()))} files to {OUT}.")

# 6. Isolated Windows rebuild test from source.zip
iso_win = WS / "tmp_iso_win"
if iso_win.exists():
    shutil.rmtree(iso_win)
iso_win.mkdir(parents=True)
with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(iso_win)

env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
subprocess.run([sys.executable, "-B", "rebuild.py", "manifest"], cwd=iso_win, env=env, check=True)
subprocess.run([sys.executable, "-B", "build.py", "--folder", "output"], cwd=iso_win, env=env, check=True)
subprocess.run([sys.executable, "-B", "ledger.py", "output"], cwd=iso_win, env=env, check=True)
subprocess.run([sys.executable, "-B", "rebuild.py"], cwd=iso_win, env=env, check=True)

win_receipt = {
    "platform": "windows",
    "python": sys.version,
    "source_zip_sha256": sha256(zip_path),
    "files": {rel: sha256(iso_win / rel) for rel in exp_files},
    "byte_identical_to_work_cr": all(sha256(iso_win / rel) == sha256(WORK / rel) for rel in exp_files),
}
assert win_receipt["byte_identical_to_work_cr"], win_receipt
(OUT / "isolated_rebuild_windows.json").write_text(json.dumps(win_receipt, indent=2) + "\n")
print("ISOLATED WINDOWS REBUILD BYTE-IDENTICAL PASS!", json.dumps(win_receipt, indent=2))
shutil.rmtree(iso_win)
