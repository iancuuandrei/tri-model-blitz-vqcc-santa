# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN A100-80GB 3x-Parallel <200M Continuous Shape-Cliff Scout.

Runs 3 independent GPU turbo.py continuous Global-LM workers simultaneously on
A100-SXM4-80GB alongside Preset A (total ~4.8 / 80 GB VRAM) and mirrors every
finished checkpoint + summary.json immediately to Google Drive backup.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = threading.Lock()

TASKS = [
    # (name, cold, steps, beta, seed)
    ("26_63_20", False, 450, 5e-7, 201),
    ("24_63_20", False, 450, 5e-7, 201),
    ("30_47_20", True,  400, 5e-7, 201),
    ("32_47_20", True,  400, 5e-7, 201),
    ("34_47_20", True,  400, 5e-7, 201),
    ("25_47_20", True,  400, 5e-7, 201),
    ("18_63_28", True,  400, 5e-7, 201),
    ("15_63_34", True,  400, 5e-7, 201),
    ("20_47_26", True,  400, 5e-7, 201),
    ("9_127_45", False, 450, 5e-7, 201),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_dir(src: Path, dst: Path) -> None:
    if dst is None:
        return
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.rglob("*")):
        if f.is_symlink() or not f.is_file():
            continue
        if f.suffix not in {".npz", ".npy", ".json", ".jsonl", ".log"} or ".partial." in f.name:
            continue
        rel = f.relative_to(src)
        target = dst / rel
        if target.is_file() and sha256_file(f) == sha256_file(target):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".syncing")
        shutil.copyfile(f, tmp)
        tmp.replace(target)


def run_one(task, out_root: Path, backup_root: Path | None, summary: dict):
    name, cold, steps, beta, seed = task
    t0 = time.time()
    work_dir = out_root / name
    work_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TITAN_TF32="1",
        TITAN_OUTPUT=str(work_dir),
    )
    cmd = [
        sys.executable, "-B", "-u", "turbo.py",
        "--shapes", name,
        "--seeds", str(seed),
        "--mode", "continuous",
        "--deep", str(steps),
        "--deep-cg", "96",
        "--beta", str(beta),
        "--out", str(work_dir),
    ]
    if cold:
        cmd.append("--cold")
    log_path = work_dir / "worker.log"
    print(f"[START] {name} (cold={cold}, steps={steps}, seed={seed})", flush=True)
    with log_path.open("w", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    dt = round(time.time() - t0, 1)
    metric_files = sorted(work_dir.rglob("metrics.json"))
    rec = {"shape": name, "cold": cold, "steps": steps, "seed": seed, "rc": rc, "elapsed_s": dt}
    if metric_files:
        m = json.loads(metric_files[-1].read_text(encoding="utf-8"))
        rec.update(
            e2_mHa=m.get("e2_mHa"),
            lambda_eff=m.get("lambda_eff"),
            Lambda=m.get("Lambda"),
            E_gap=m.get("E_gap"),
            metrics_path=str(metric_files[-1].relative_to(out_root)),
        )
    print(f"[DONE]  {name} rc={rc} dt={dt}s e2={rec.get('e2_mHa')} lam={rec.get('lambda_eff')}", flush=True)
    with LOCK:
        summary["tasks"][name] = rec
        summary["updated_utc"] = time.ctime()
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if backup_root is not None:
            sync_dir(work_dir, backup_root / name)
            shutil.copyfile(out_root / "summary.json", backup_root / "summary.json")
    return rec


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--backup", type=Path, default=None)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()

    out_root = ROOT / "runs" / "V10_sub200m_scout"
    out_root.mkdir(parents=True, exist_ok=True)
    backup_root = (args.backup / "V10_sub200m_scout") if args.backup else None
    if backup_root is not None:
        backup_root.mkdir(parents=True, exist_ok=True)

    summary = {"job": "job_01_v10_parallel_sub200m_scout", "workers": args.workers, "tasks": {}}
    print(f"Launching V10 <200M Scout: {len(TASKS)} shapes, {args.workers} parallel GPU workers", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, t, out_root, backup_root, summary) for t in TASKS]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    print("=== V10 <200M SCOUT COMPLETE ===", flush=True)
    for name, rec in sorted(summary["tasks"].items(), key=lambda kv: kv[1].get("e2_mHa") or 9999.0):
        print(f"  {name:10s} | rc={rec['rc']} | e2={rec.get('e2_mHa')} mHa | lam={rec.get('lambda_eff')} | {rec['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
