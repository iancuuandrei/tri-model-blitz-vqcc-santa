#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Google Colab A100/H100 Multi-Worker V7-APEX Co-Training Orchestrator.

Runs parallel cold-FCIDUMP continuous fits + protected/skew tree probes +
SHL320 / 3-pass relock + focused relock + pure-M16 multi-follower co-training
(L=15 and L=12, m=24..16), syncing every verified winner to Google Drive.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from shapes_colab import SHAPES, STEMS


CAMPAIGNS: dict[str, dict] = {
    # Primary <243M ALL-GREEN strike: exploit A=1,219 & A=1,346 (Q=405, X_o<=512) + 11/127/39!
    "sub243_strike": {
        "desc": "Multi-seed blitz on 9/127/48 (A=1219,Q=405), 9/127/45 (guarded shape!), 10/127/43 (A=1346,Q=405), 11/127/39 (Q=405), 11/127/37 -> lock + deep pure-M16 followers",
        "bases": ["G948", "G945", "B", "E", "D"],
        "default_seeds": [42, 101, 202, 303],
        "ec_cutoff_mHa": 13.65,
        "probe_trees": ["native", "skew", "refined", "protected"],
        "lock_passes": 3,
        "follower_specs": [
            # label/nf/m/L/seed/orient/steps/restarts/greedy
            ("p8m24",  "p8m24/8/24/15/701/0/4/2/0",  180),
            ("p10m24", "p10m24/10/24/15/703/0/4/2/0", 200),
            ("p12m24", "p12m24/12/24/15/705/0/4/2/0", 220),
            ("p10m22", "p10m22/10/22/15/707/0/4/2/0", 220),
            ("p12m20", "p12m20/12/20/15/709/0/4/2/0", 240),
            ("p10q20", "p10q20/10/20/12/711/0/4/2/0", 240),
            ("p10q18", "p10q18/10/18/12/713/0/4/2/0", 240),
        ],
    },
    # Focused 10-seed blitz on A=1,219 (guarded.npz exact shape 9/127/45 + 9/127/48)
    "a1219_blitz": {
        "desc": "10-seed A100/H100 blitz on A=1,219 shapes (9/127/45 & 9/127/48, Q=405) to find the flattest sub-13mHa basin!",
        "bases": ["G945", "G948"],
        "default_seeds": [42, 101, 202, 303, 404, 505],
        "ec_cutoff_mHa": 13.80,
        "probe_trees": ["native", "skew", "refined", "protected"],
        "lock_passes": 3,
        "follower_specs": [
            ("p8m24",  "p8m24/8/24/15/701/0/4/2/0",  180),
            ("p10m24", "p10m24/10/24/15/703/0/4/2/0", 200),
            ("p12m22", "p12m22/12/22/15/707/0/4/2/0", 220),
            ("p10q20", "p10q20/10/20/12/711/0/4/2/0", 240),
        ],
    },
    # Deep 11/127/37 + 10/127/43 + 11/127/42 protected-tree follower co-training
    "deep_cotrain": {
        "desc": "Multi-seed 11/127/37, 10/127/43, 10/127/47, 11/127/42 -> deep pure-M16 follower chains (m=24..16, L=15 & L=12)",
        "bases": ["B", "D", "B47", "A"],
        "default_seeds": [42, 101, 202],
        "ec_cutoff_mHa": 13.50,
        "probe_trees": ["protected", "native", "refined"],
        "lock_passes": 3,
        "follower_specs": [
            ("p10m24", "p10m24/10/24/15/703/0/4/2/0", 200),
            ("p12m24", "p12m24/12/24/15/705/0/4/2/0", 220),
            ("p12m22", "p12m22/12/22/15/707/0/4/2/0", 220),
            ("p12m20", "p12m20/12/20/15/709/0/4/2/0", 240),
            ("p10q18", "p10q18/10/18/12/713/0/4/2/0", 240),
            ("p10q16", "p10q16/10/16/12/715/0/4/2/0", 260),
        ],
    },
}


def detect_gpu() -> tuple[str, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits", "-i", "0"],
            text=True,
        ).strip().splitlines()[0]
        name, mem_str = [x.strip() for x in out.split(",")]
        return name, int(mem_str)
    except Exception:
        return "CPU/Unknown", 0


def auto_workers(gpu_name: str, mem_mib: int) -> int:
    u = gpu_name.upper()
    if "H100" in u or "B200" in u or ("A100" in u and mem_mib >= 70000):
        return 6
    if "A100" in u or mem_mib >= 35000:
        return 4
    if "L4" in u or mem_mib >= 20000:
        return 2
    return 1


def preflight() -> None:
    print("=== PREFLIGHT: Build C++20 kernels + NVRTC & Official SHA-256 Check ===", flush=True)
    subprocess.run([sys.executable, "-B", str(HERE / "build.py")], cwd=HERE, check=True)
    smoke = (
        "import torch as t, apex, readback; "
        "raw, fixed = readback.load(); "
        "nat = apex.Native(); "
        "print('PREFLIGHT PASS:', t.cuda.get_device_name(0), 'cap=', t.cuda.get_device_capability(0), 'NVRTC_kernels=', sorted(nat.functions.keys()))"
    )
    subprocess.run([sys.executable, "-B", "-c", smoke], cwd=HERE, check=True)


def run_cmd(cmd: list[str], log_path: Path, env: dict[str, str]) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== CMD [{time.strftime('%Y-%m-%d %H:%M:%S')}]: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.run(cmd, cwd=HERE, env=env, stdout=lf, stderr=subprocess.STDOUT)
        return proc.returncode


def sync_to_drive(drive_dir: Path | None) -> None:
    if drive_dir is None:
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    # 1. Sync all published submissions & receipts
    for pat in ("submission_*.npz", "submission_*.json", "colab_scoreboard.csv"):
        for src in HERE.glob(pat):
            dst = drive_dir / src.name
            if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime + 1:
                shutil.copy2(src, dst)
    # 2. Sync compact run reports & continuous/lock checkpoints so disconnects resume cleanly
    runs_src = HERE / "runs"
    if runs_src.exists():
        for src in runs_src.rglob("report.json"):
            rel = src.relative_to(HERE)
            dst = drive_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime + 1:
                shutil.copy2(src, dst)
        for src in runs_src.rglob("*.log"):
            rel = src.relative_to(HERE)
            dst = drive_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime + 5:
                shutil.copy2(src, dst)


def restore_from_drive(drive_dir: Path | None) -> None:
    if drive_dir is None or not drive_dir.exists():
        return
    restored = 0
    for pat in ("submission_*.npz", "submission_*.json"):
        for src in drive_dir.glob(pat):
            dst = HERE / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
                restored += 1
    if restored:
        print(f"Restored {restored} prior submission/receipt files from {drive_dir}", flush=True)


def write_scoreboard(drive_dir: Path | None) -> None:
    rows = []
    for rec_path in sorted(HERE.glob("submission_*.official.json")):
        try:
            rec = json.loads(rec_path.read_text())
            off = rec["official"]
            wp = rec_path.with_name(rec_path.name.replace(".official.json", ".widths.json"))
            widths = json.loads(wp.read_text()) if wp.exists() else {}
            m16 = widths.get("post_sign_m16", [])
            followers = sum(1 for x in m16[1:] if x <= 24) if m16 else 0
            rows.append({
                "archive": rec.get("archive", rec_path.name),
                "shape": "x".join(map(str, rec.get("shape", []))),
                "A": rec.get("distinct_addresses", 0),
                "pass": rec.get("passes_chemistry", False),
                "gate": rec.get("gate", False),
                "e1_mHa": round(off["error_1"] * 1000.0, 4),
                "e2_mHa": round(off["error_2"] * 1000.0, 4),
                "lambda_eff": round(off["lambda_eff"], 6),
                "followers_m24": followers,
                "post_sign_m16": ",".join(map(str, m16)),
                "sha256": rec.get("archive_sha256", "")[:16],
            })
        except Exception:
            continue
    rows.sort(key=lambda r: (not r["gate"], -r["followers_m24"], r["A"], r["e2_mHa"]))
    sb = HERE / "colab_scoreboard.csv"
    if rows:
        with sb.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n=== LIVE COLAB PASSING SCOREBOARD ({len(rows)} archives) ===", flush=True)
        for r in rows[:15]:
            print(
                f"  {r['archive']:48s} shape={r['shape']:9s} A={r['A']:4d} "
                f"e1={r['e1_mHa']:6.3f} e2={r['e2_mHa']:6.3f} lam={r['lambda_eff']:.4f} "
                f"f24={r['followers_m24']:2d} gate={r['gate']}",
                flush=True,
            )
    sync_to_drive(drive_dir)


def run_continuous_one(tag: str, gpu_env: dict[str, str], drive_dir: Path | None) -> tuple[str, float | None]:
    rep = HERE / "runs" / tag / "continuous" / "report.json"
    if rep.exists():
        data = json.loads(rep.read_text())
        ec = data.get("gap_corrected", {}).get("e_c_mHa", data.get("e_c_mHa"))
        print(f"[SKIP continuous] {tag} already done: e_c={ec:.4f} mHa", flush=True)
        return tag, float(ec)
    t0 = time.time()
    print(f"[START continuous] {tag} shape={SHAPES[tag]}", flush=True)
    rc = run_cmd([sys.executable, "-B", "-u", "train.py", tag, "continuous"], HERE / "runs" / tag / "continuous.log", gpu_env)
    dt = time.time() - t0
    if rc == 0 and rep.exists():
        data = json.loads(rep.read_text())
        ec = float(data.get("gap_corrected", {}).get("e_c_mHa", data.get("e_c_mHa")))
        print(f"[DONE continuous] {tag} in {dt/60:.1f}m -> e_c={ec:.4f} mHa", flush=True)
        sync_to_drive(drive_dir)
        return tag, ec
    print(f"[FAIL continuous] {tag} rc={rc} ({dt/60:.1f}m)", flush=True)
    return tag, None


def run_lock_and_followers(
    tag: str,
    cfg: dict,
    gpu_env: dict[str, str],
    cpu_env: dict[str, str],
    drive_dir: Path | None,
) -> None:
    run_dir = HERE / "runs" / tag
    # 1. Tree probe (native, skew, refined, protected)
    probe_rep = run_dir / "probe" / "report.json"
    if not probe_rep.exists():
        print(f"[START probe] {tag} trees={cfg['probe_trees']}", flush=True)
        rc = run_cmd(
            [sys.executable, "-B", "-u", "experiment.py", tag, "probe", *cfg["probe_trees"]],
            run_dir / "probe.log",
            gpu_env,
        )
        if rc != 0 or not probe_rep.exists():
            print(f"[FAIL probe] {tag} rc={rc}", flush=True)
            return
        sync_to_drive(drive_dir)

    # 2. Full SHL320 + multi-pass relock on best tree
    lock_rep = run_dir / "lock" / "report.json"
    if not lock_rep.exists():
        print(f"[START lock] {tag} passes={cfg['lock_passes']}", flush=True)
        rc = run_cmd(
            [sys.executable, "-B", "-u", "experiment.py", tag, "lock", "probe", "best", str(cfg["lock_passes"])],
            run_dir / "lock.log",
            gpu_env,
        )
        if rc != 0 or not lock_rep.exists():
            print(f"[FAIL lock] {tag} rc={rc}", flush=True)
            return
        sync_to_drive(drive_dir)

    # 3. Focused relock
    focus_rep = run_dir / "focus" / "report.json"
    if not focus_rep.exists():
        print(f"[START focus] {tag}", flush=True)
        rc = run_cmd(
            [sys.executable, "-B", "-u", "experiment.py", tag, "focus", "focus", "lock"],
            run_dir / "focus.log",
            gpu_env,
        )
        if rc != 0:
            print(f"[WARN focus] {tag} rc={rc}, falling back to lock for endgame", flush=True)
        sync_to_drive(drive_dir)

    # 4. Endgame CPU official certification of the base table
    base_npz = HERE / f"submission_{STEMS[tag]}.npz"
    if not base_npz.exists():
        stage = "focus" if focus_rep.exists() else "lock"
        print(f"[START endgame] {tag} from {stage}", flush=True)
        rc = run_cmd(
            [sys.executable, "-B", "-u", "endgame.py", tag, "--stage", stage],
            run_dir / "endgame.log",
            cpu_env,
        )
        write_scoreboard(drive_dir)
        if rc != 0 or not base_npz.exists():
            print(f"[MISS base] {tag} did not pass chemistry gate", flush=True)
            return

    # 5. Pure-M16 deep follower co-training ladder (prepare83 -> recover83/joint -> finish83)
    for label, spec, steps in cfg["follower_specs"]:
        fin_rep = run_dir / f"fin{label}" / "report.json"
        if fin_rep.exists():
            continue
        prep_rep = run_dir / label / "report.json"
        if not prep_rep.exists():
            print(f"[START prepare83] {tag} {spec}", flush=True)
            rc = run_cmd([sys.executable, "-B", "-u", "prepare83.py", tag, spec], run_dir / f"{label}_prep.log", cpu_env)
            if rc != 0:
                print(f"[FAIL prepare83] {tag} {label} rc={rc}", flush=True)
                continue
        L_val = int(spec.split("/")[3])
        rec_stage = f"rec{label}"
        rec_rep = run_dir / rec_stage / "report.json"
        if not rec_rep.exists():
            if L_val == 15:
                cmd = [sys.executable, "-B", "-u", "experiment.py", tag, f"joint{label}", label, str(steps), "normal"]
                rec_stage = f"joint{label}"
            else:
                cmd = [sys.executable, "-B", "-u", "experiment.py", tag, rec_stage, label, str(steps), "6"]
            print(f"[START follower-GPU] {tag} {rec_stage}", flush=True)
            rc = run_cmd(cmd, run_dir / f"{rec_stage}.log", gpu_env)
            if rc != 0:
                print(f"[FAIL follower-GPU] {tag} {rec_stage} rc={rc}", flush=True)
                continue
        else:
            rec_stage = f"joint{label}" if L_val == 15 else f"rec{label}"

        print(f"[START finish83] {tag} {rec_stage} -> fin{label}", flush=True)
        run_cmd(
            [sys.executable, "-B", "-u", "finish83.py", tag, f"{rec_stage}/fin{label}/220"],
            run_dir / f"fin{label}.log",
            cpu_env,
        )
        write_scoreboard(drive_dir)


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--campaign", choices=sorted(CAMPAIGNS), default="sub243_strike")
    cli.add_argument("--workers", type=str, default="auto")
    cli.add_argument("--seeds", type=str, default="")
    cli.add_argument("--bases", type=str, default="")
    cli.add_argument("--drive-dir", type=str, default="")
    cli.add_argument("--skip-preflight", action="store_true")
    args = cli.parse_args()

    cfg = dict(CAMPAIGNS[args.campaign])
    gpu_name, mem_mib = detect_gpu()
    workers = auto_workers(gpu_name, mem_mib) if args.workers == "auto" else int(args.workers)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else cfg["default_seeds"]
    bases = [x.strip() for x in args.bases.split(",") if x.strip()] if args.bases else cfg["bases"]
    drive_dir = Path(args.drive_dir) if args.drive_dir else None

    print(f"=== FeMoCo V7-APEX Colab Orchestrator ===", flush=True)
    print(f"GPU: {gpu_name} ({mem_mib} MiB) | Campaign: {args.campaign} | Workers: {workers}", flush=True)
    print(f"Bases: {bases} | Seeds: {seeds} | Drive sync: {drive_dir}", flush=True)

    restore_from_drive(drive_dir)
    if not args.skip_preflight:
        preflight()

    gpu_env = {
        **os.environ,
        "V7_COLAB_SHARED_GPU": "1",
        "V7_GPU_SMI_CAP_MIB": str(max(mem_mib - 512, 16000)),
        "V7_GPU_RES_CAP_MIB": str(max(mem_mib // max(workers, 1), 8000)),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    cpu_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    # Build wave-1 tags: <base>s<seed>
    tags = []
    for base in bases:
        for sd in seeds:
            tag = f"{base}s{sd}"
            assert tag in SHAPES, f"Unknown tag {tag}"
            tags.append(tag)

    print(f"\n=== WAVE 1: Parallel Cold Continuous Exploration ({len(tags)} runs, {workers} workers) ===", flush=True)
    ec_results: list[tuple[str, float]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_continuous_one, tag, gpu_env, drive_dir) for tag in tags]
        for f in as_completed(futs):
            tag, ec = f.result()
            if ec is not None:
                ec_results.append((tag, ec))

    ec_results.sort(key=lambda x: x[1])
    print("\n=== WAVE 1 CONTINUOUS LEADERBOARD ===", flush=True)
    for tag, ec in ec_results:
        status = "ADVANCE" if ec <= cfg["ec_cutoff_mHa"] else "PRUNE"
        print(f"  {tag:14s} shape={str(SHAPES[tag]):14s} e_c={ec:7.4f} mHa  [{status}]", flush=True)

    # Pick top advancing basins (prioritize best seed per base + top overall!)
    selected = []
    seen_bases: dict[str, int] = {}
    for tag, ec in ec_results:
        if ec > cfg["ec_cutoff_mHa"]:
            continue
        b = tag.split("s")[0]
        if seen_bases.get(b, 0) < 2:
            selected.append(tag)
            seen_bases[b] = seen_bases.get(b, 0) + 1
    if not selected and ec_results:
        selected = [t for t, _ in ec_results[: min(3, len(ec_results))]]

    print(f"\n=== WAVE 2: Probe -> 3-Pass Lock -> Focus -> Pure-M16 Followers ({len(selected)} winners) ===", flush=True)
    lock_workers = max(1, min(workers, 4, len(selected)))
    with ThreadPoolExecutor(max_workers=lock_workers) as ex:
        futs = [ex.submit(run_lock_and_followers, tag, cfg, gpu_env, cpu_env, drive_dir) for tag in selected]
        for f in as_completed(futs):
            f.result()

    write_scoreboard(drive_dir)
    print("\n=== CAMPAIGN COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
