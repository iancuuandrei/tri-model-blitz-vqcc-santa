# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN A100-80GB 2x-Parallel 7-Bit Locking & Deep Follower Campaign.

Runs 2 parallel GPU workers alongside Preset A (keeping Preset A fast at ~40s/stage)
with 10-minute atomic Drive mirroring:
  1) 26_63_20 (from job_02 14.435 mHa -> LM polish <47 -> 240-stage 7-bit lock + follow4/6 + raw_check)
  2) 24_63_22 (from job_02 14.867 mHa -> LM polish <47 -> 240-stage 7-bit lock + follow4/6 + raw_check)
  3) 15_95_29 (from 12.476 mHa -> ultra-deep 240-stage x 4000-iter 7-bit lock targeting <=17.8 mHa + follow8/10 + raw_check)
  4) 9_127_45 (from 13.82 mHa -> 450-step LM polish -> 240-stage 7-bit lock + follow4/6 + raw_check)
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_dir(src: Path, dst: Path | None) -> None:
    if dst is None or not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.rglob("*")):
        if f.is_symlink() or not f.is_file():
            continue
        if f.suffix not in {".npz", ".npy", ".json", ".jsonl", ".log"} or ".partial." in f.name:
            continue
        rel = f.relative_to(src)
        target = dst / rel
        try:
            if target.is_file() and sha256_file(f) == sha256_file(target):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".syncing")
            shutil.copyfile(f, tmp)
            tmp.replace(target)
        except OSError:
            pass


def find_seed_npz(name: str, backup_base: Path | None) -> Path:
    candidates = [
        ROOT / "runs" / "V10_cold_deep" / name / "continuous" / f"{name}.npz",
        ROOT / "runs" / "V10_cold_deep" / name / "continuous" / f"{name}_high.npz",
    ]
    if backup_base is not None:
        candidates += [
            backup_base / "V10_cold_deep" / name / "continuous" / f"{name}.npz",
            backup_base / "V10_cold_deep" / name / "continuous" / f"{name}_high.npz",
        ]
    candidates += sorted((ROOT / "runs" / "V10_sub200m_scout" / name).rglob("continuous.npz"))
    candidates.append(ROOT / "checkpoints" / f"{name}.npz")
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"No seed npz found for {name}")


def run_worker(name: str, seed_path: Path, out_dir: Path, seed: int, deep: int, beta: float, follows: list[int]) -> None:
    os.environ["TITAN_OUTPUT"] = str(out_dir)
    os.environ["TITAN_TF32"] = "1"
    sys.path.insert(0, str(ROOT))
    import torch
    from lm_engine import Problem, start, finish, flush
    from turbo import parse, execute
    from relax98 import relax
    from raw_check import run as raw_run

    torch.backends.cuda.matmul.allow_tf32 = True
    start()
    try:
        p = Problem()
        args = [
            "--out", str(out_dir),
            "--shapes", name,
            "--input", str(seed_path),
            "--seeds", str(seed),
            "--bits", "7",
            "--mode", "both",
            "--deep", str(deep),
            "--deep-cg", "96",
            "--beta", str(beta),
            "--stages", "240",
            "--iters", "4000",
            "--lm-steps", "2",
            "--cg", "32",
            "--rounds", "195",
            "--levels", "2", "2", "2", "2",
        ]
        cfg = parse(args)
        print(f"[{name}] Starting deep={deep} beta={beta} from {seed_path}", flush=True)
        dest = execute(p, cfg, name, seed, False)
        candidate = dest / "candidate.npz"
        raw_targets = [candidate]
        for nf in follows:
            sub = dest / f"follow{nf}"
            chosen = relax(p, candidate, sub, nf, cycles=3)
            raw_targets.append(chosen)
        raw_run(raw_targets)
        flush()
        print(f"[{name}] Complete! dest={dest}", flush=True)
    finally:
        finish()


def launch_one(spec: dict, out_root: Path, backup_base: Path | None, summary: dict):
    name = spec["name"]
    work_dir = out_root / name
    work_dir.mkdir(parents=True, exist_ok=True)
    seed_path = find_seed_npz(name, backup_base)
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
        sys.executable, "-B", "-u", str(Path(__file__).resolve()),
        "--worker", name,
        "--seed-path", str(seed_path),
        "--out", str(work_dir),
        "--seed", str(spec["seed"]),
        "--deep", str(spec["deep"]),
        "--beta", str(spec["beta"]),
        "--follows", *[str(x) for x in spec["follows"]],
    ]
    print(f"[START] {name} from {seed_path.name} (deep={spec['deep']}, beta={spec['beta']}, follows={spec['follows']})", flush=True)
    t0 = time.time()
    with (work_dir / "worker.log").open("w", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    dt = round(time.time() - t0, 1)
    rec = {"name": name, "seed_path": str(seed_path), "rc": rc, "elapsed_s": dt, "raw": []}
    for rj in sorted(work_dir.rglob("*.raw.json")):
        d = json.loads(rj.read_text(encoding="utf-8"))
        m = d.get("metrics", {})
        rec["raw"].append({
            "file": str(rj.relative_to(work_dir)),
            "pass": d.get("chemistry_pass"),
            "e1_mHa": 1000.0 * m["error_1"] if "error_1" in m else None,
            "e2_mHa": 1000.0 * m["error_2"] if "error_2" in m else None,
            "lambda_eff": m.get("lambda_eff"),
        })
    print(f"[DONE]  {name} rc={rc} dt={dt}s raw={rec['raw']}", flush=True)
    with LOCK:
        summary["tasks"][name] = rec
        summary["updated_utc"] = time.ctime()
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if backup_base is not None:
            sync_dir(work_dir, backup_base / "V10_job03_7bit" / name)
            shutil.copyfile(out_root / "summary.json", backup_base / "V10_job03_7bit" / "summary.json")
    return rec


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--backup", type=Path, default=None)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--worker", type=str, default=None)
    cli.add_argument("--seed-path", type=Path, default=None)
    cli.add_argument("--out", type=Path, default=None)
    cli.add_argument("--seed", type=int, default=301)
    cli.add_argument("--deep", type=int, default=360)
    cli.add_argument("--beta", type=float, default=1.1e-6)
    cli.add_argument("--follows", type=int, nargs="+", default=[4])
    args = cli.parse_args()

    if args.worker is not None:
        run_worker(args.worker, args.seed_path, args.out, args.seed, args.deep, args.beta, args.follows)
        return

    out_root = ROOT / "runs" / "V10_job03_7bit"
    out_root.mkdir(parents=True, exist_ok=True)
    backup_dir = (args.backup / "V10_job03_7bit") if args.backup else None
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        {"name": "26_63_20", "seed": 301, "deep": 360, "beta": 1.2e-6, "follows": [4, 6]},
        {"name": "24_63_22", "seed": 301, "deep": 360, "beta": 1.4e-6, "follows": [4, 6]},
        {"name": "15_95_29", "seed": 301, "deep": 180, "beta": 6.0e-7, "follows": [6, 8, 10]},
        {"name": "9_127_45", "seed": 301, "deep": 450, "beta": 8.0e-7, "follows": [4, 6]},
    ]
    summary = {"job": "job_03_v10_a100_b63_champion_7bit", "workers": args.workers, "tasks": {}}

    stop_ev = threading.Event()
    def bg_mirror():
        while not stop_ev.wait(600):
            with LOCK:
                sync_dir(out_root, backup_dir)
                print(f"[MIRROR] synced V10_job03_7bit at {time.ctime()}", flush=True)

    mt = threading.Thread(target=bg_mirror, daemon=True)
    mt.start()
    try:
        print(f"Launching V10 job_03 7-bit campaign: {[s['name'] for s in specs]}, workers={args.workers}", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(launch_one, s, out_root, args.backup, summary) for s in specs]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
    finally:
        stop_ev.set()
        mt.join()
        sync_dir(out_root, backup_dir)

    print("=== V10 JOB_03 7-BIT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
