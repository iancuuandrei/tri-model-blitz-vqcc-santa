# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN A100-80GB job_04: v9_lock Adaptive sin^2(64*theta) Quantization-Pull Locking.

Fixes fine4.py's missing quantization-pull cliff (Stages 190-240) by running the proven
v9_lock.py engine (with adaptive `guide * sin^2(64*theta) / 4096` + StageLM polish) across:
  1) 24_63_24 (13.29 mHa continuous -> 7-bit lock + relax98 follow 4/6/8 + raw_check)
  2) 26_63_20 (14.35 mHa continuous from job_02 -> 7-bit lock + relax98 follow 4/6/8 + raw_check)
  3) 24_63_22 (14.84 mHa continuous from job_02 -> 7-bit lock + relax98 follow 4/6/8 + raw_check)
  4) 15_95_29 on #126 T_phys_spectral_bal tree (12.48 mHa continuous -> ultra-high-margin 7-bit lock + follow 6/8/10)

Uses 2 parallel GPU workers with 10-minute atomic Drive mirroring to checkpoints/7bbe6381f300/V10_job04_v9lock_sin2/.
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
    candidates = []
    if backup_base is not None:
        candidates += sorted((backup_base / "V10_job03_7bit" / name).rglob("continuous.npz"))
        candidates += [
            backup_base / "V10_cold_deep" / name / "continuous" / f"{name}.npz",
            backup_base / "V10_cold_deep" / name / "continuous" / f"{name}_high.npz",
        ]
    candidates += sorted((ROOT / "runs" / "V10_job03_7bit" / name).rglob("continuous.npz"))
    candidates += [
        ROOT / "runs" / "V10_cold_deep" / name / "continuous" / f"{name}.npz",
        ROOT / "runs" / "V10_cold_deep" / name / "continuous" / f"{name}_high.npz",
        ROOT / "checkpoints" / f"{name}.npz",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"No continuous seed npz found for {name}")


def run_worker(
    tag: str,
    name: str,
    seed_path: Path,
    out_dir: Path,
    stages: int,
    steps: int,
    beta: float,
    follows: list[int],
    tree_path: Path | None,
) -> None:
    os.environ["TITAN_OUTPUT"] = str(out_dir)
    os.environ["TITAN_TF32"] = "1"
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    from common import save, sha, log
    from lm_engine import Problem, start, finish, flush, gpu
    from turbo import load_seed
    from topology import select, STEP, validate
    from v9_lock import Lock
    from lambda_floor_polish import context, hprime, polish, factors, decode
    from joint_tree_1body import banks, solve_one
    from shared_residue import check, plan
    from fine4 import write_state
    from relax98 import relax
    from raw_check import run as raw_run

    torch.backends.cuda.matmul.allow_tf32 = True
    os.chdir(ROOT)
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    start()
    try:
        p = Problem()
        u, w, o = load_seed(seed_path, p.chem)
        t_file = out_dir / "tree.npy"
        if t_file.is_file():
            ed = validate(np.load(t_file))
        elif tree_path is not None and tree_path.is_file():
            ed = validate(np.load(tree_path))
            np.save(t_file, ed)
        else:
            ed = select(u, w, o, p, tag)
            np.save(t_file, ed)

        job = Lock(p, ed, u, w, beta=beta)
        ckpt = out_dir / "v9_state.npz"
        first = 1
        if ckpt.is_file():
            with np.load(ckpt) as z:
                job.x = job.join(gpu(z["theta"]), gpu(z["w"]))
                job.active = gpu(z["active"], torch.bool)
                first = int(z["stage"]) + 1
            print(f"[{tag}] Resuming v9_lock at stage {first}/{stages}", flush=True)
        else:
            m0 = job.measure()
            print(f"[{tag}] Initial continuous e2={m0['e2']:.4f} mHa, lam={m0['lambda_eff']:.5f} from {seed_path}", flush=True)
            log("v9_input", tag=tag, shape=name, **m0)

        counts = np.rint(np.geomspace(15, job.nu, stages)).astype(int)
        for i in range(1, len(counts)):
            counts[i] = max(counts[i - 1] + 1, counts[i])
        counts[-1] = job.nu

        t0 = time.time()
        for j in range(first, stages + 1):
            target = int(counts[j - 1])
            job.lock(target, j)
            budget = steps if target < job.nu * 0.12 else int(0.85 * steps)
            job.solve(budget if j < stages else 480)
            if j in (1, stages // 6, stages // 3, stages // 2, 2 * stages // 3, 4 * stages // 5, 9 * stages // 10, stages - 1):
                job.polish(4, 72)
            if j % 10 == 0 or j in (1, stages):
                th, w_cur = job.state()
                active = job.active.detach().cpu().numpy()
                write_state(ckpt, theta=th, w=w_cur, active=active, edges=ed, stage=j)
                rec = job.measure()
                print(
                    f"[{tag}] stage {j:3d}/{stages} locked={target}/{job.nu} "
                    f"e2={rec['e2']:.4f} raw={rec['raw']:.4f} lam={rec['lambda_eff']:.5f} "
                    f"t={time.time()-t0:.0f}s",
                    flush=True,
                )
                log("v9_lock", tag=tag, shape=name, stage=j, locked=target, total=job.nu, **rec)

        # Convert locked angles to exact 7-bit zero-carrier canonical words [-32, 31] (mod 128)
        th, w_fin = job.state()
        words_raw = np.rint(th / STEP).astype(int) % 128
        v_raw = decode(words_raw, ed, 7).reshape(-1, 76)
        # Exact zero-carrier re-expression (zero clipping on +/-pi/2 endpoints!)
        vv = v_raw.copy()
        w_can = np.empty((len(vv), 75), dtype=int)
        for kk in reversed(range(75)):
            pa, ch = int(ed[kk, 0]), int(ed[kk, 1])
            aa, bb = vv[:, pa], vv[:, ch]
            ln = np.hypot(aa, bb)
            # If aa==0 and bb>0 (theta=+pi/2 -> +32), flip sign so theta=-pi/2 -> -32 (zero carrier!)
            sgn = np.where((aa < 0.0) | ((aa == 0.0) & (bb > 0.0)), -1.0, 1.0)
            ang = np.arctan2(sgn * bb, np.abs(aa))
            q_k = np.rint(ang / STEP).astype(int)
            # Guard rare numerical +32 -> -32 with matching subtree flip
            is_p32 = (q_k == 32)
            if np.any(is_p32):
                q_k = np.where(is_p32, -32, q_k)
                sgn = np.where(is_p32, -sgn, sgn)
            w_can[:, kk] = q_k % 128
            vv[:, pa] = ln * sgn
        words = w_can.astype(int)
        v = decode(words, ed, 7).reshape(w_fin.shape[0], w_fin.shape[1], 76)
        v_raw_3d = v_raw.reshape(w_fin.shape[0], w_fin.shape[1], 76)
        proj_diff = float(np.max(np.abs(np.einsum("rbi,rbj->rbij", v, v) - np.einsum("rbi,rbj->rbij", v_raw_3d, v_raw_3d))))
        print(f"[{tag}] Zero-carrier canonical re-encode max projector diff = {proj_diff:.3e}", flush=True)
        assert proj_diff < 1e-11, f"Canonical projector drift: {proj_diff}"
        p.chem.prev = None
        g, offset, _ = p.chem.correct(v, w_fin)
        g, offset, _ = polish(v, g, offset, n=120)

        base, g0 = context()
        car = np.zeros((76 + int(np.prod(g.shape[:2])), 5), dtype=int)
        levels = plan(0, levels=[])
        Y = factors(v, g)
        H = hprime(Y, offset, base)
        one, offset, info = solve_one(
            H, ed, car[:76], levels, g, offset, Y, g0,
            bits=7, seed=401, rounds=195, limit=46.99998
        )
        code = np.vstack((one, words)).astype("uint8")
        info["e2_mHa"] = p.error(gpu(v), gpu(g))
        cand = out_dir / "candidate.npz"
        write_state(
            cand, U=v, W=g, H2_I=offset + g.sum(1),
            tree_edges=ed, angle_words=code, brot=7, **p.chem.fixed
        )
        info.update(path=str(cand), sha256=sha(cand), tag=tag, shape=name)
        save(out_dir / "metrics.json", info)
        print(
            f"[{tag}] LOCKED candidate.npz: e1={info['e1_mHa']:.4f} e2={info['e2_mHa']:.4f} "
            f"lam={info['lambda_eff']:.5f}",
            flush=True,
        )

        raw_targets = [cand]
        if info["e2_mHa"] <= 20.5:
            for nf in follows:
                sub = out_dir / f"follow{nf}"
                try:
                    chosen = relax(p, cand, sub, nf, cycles=3)
                    raw_targets.append(chosen)
                except Exception as exc:
                    print(f"[{tag}] follow{nf} failed: {exc!r}", flush=True)
        raw_run(raw_targets)
        flush()
        print(f"[{tag}] ALL DONE!", flush=True)
    finally:
        finish()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup", type=Path, default=None)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--tag", type=str)
    ap.add_argument("--name", type=str)
    ap.add_argument("--seed-path", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--stages", type=int, default=260)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--beta", type=float, default=1.4e-6)
    ap.add_argument("--follows", type=int, nargs="*", default=[4, 6, 8])
    ap.add_argument("--tree-path", type=Path, default=None)
    args, _ = ap.parse_known_args()

    if args.worker:
        run_worker(
            args.tag, args.name, args.seed_path, args.out_dir,
            args.stages, args.steps, args.beta, args.follows, args.tree_path
        )
        return

    drive_root = Path("/content/drive/MyDrive/vqcc_chem_colab_v9_sub200m")
    backup_base = args.backup if args.backup is not None else (drive_root / "checkpoints" / "7bbe6381f300" if drive_root.exists() else None)
    backup_out = backup_base / "V10_job04_v9lock_sin2" if backup_base is not None else None
    local_out = ROOT / "runs" / "V10_job04_v9lock_sin2"
    local_out.mkdir(parents=True, exist_ok=True)

    t_phys = drive_root / "v10_assets" / "T_phys_spectral_bal.npy"
    t_phys_arg = t_phys if t_phys.is_file() else None

    tasks = [
        ("24_63_24_deep320_v9sin2", "24_63_24", 320, 200, 1.5e-6, [2, 4, 6, 8, 10], None),
        ("24_63_22_deep320_v9sin2", "24_63_22", 320, 200, 1.4e-6, [2, 4, 6, 8, 10], None),
        ("26_63_20_deep320_v9sin2", "26_63_20", 320, 200, 1.3e-6, [2, 4, 6, 8], None),
        ("15_95_29_deep320_tphys_v9sin2", "15_95_29", 320, 200, 1.5e-6, [6, 8, 10, 12], t_phys_arg),
        ("24_63_22_tphys_v9sin2", "24_63_22", 280, 180, 1.4e-6, [2, 4, 6, 8], t_phys_arg),
    ]

    stop_sync = threading.Event()
    def sync_loop() -> None:
        while not stop_sync.wait(300):
            sync_dir(local_out, backup_out)

    syncer = threading.Thread(target=sync_loop, daemon=True)
    syncer.start()

    def launch_one(spec):
        tag, name, stages, steps, beta, follows, tp = spec
        seed_path = find_seed_npz(name, backup_base)
        out_dir = local_out / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        log_file = out_dir / "worker.log"
        cmd = [
            sys.executable, "-B", "-u", str(Path(__file__).resolve()),
            "--worker",
            "--tag", tag,
            "--name", name,
            "--seed-path", str(seed_path),
            "--out-dir", str(out_dir),
            "--stages", str(stages),
            "--steps", str(steps),
            "--beta", str(beta),
            "--follows", *[str(x) for x in follows],
        ]
        if tp is not None:
            cmd += ["--tree-path", str(tp)]
        print(f"[START] {tag} ({name}) from {seed_path} stages={stages} steps={steps} tree={tp}", flush=True)
        with log_file.open("a", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        sync_dir(out_dir, backup_out / tag if backup_out is not None else None)
        print(f"[DONE] {tag} rc={proc.returncode}", flush=True)
        return tag, proc.returncode

    print(f"Launching V10 job_04 (v9_lock adaptive sin^2 guide): {[t[0] for t in tasks]}, workers=2", flush=True)
    results = {}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(launch_one, sp) for sp in tasks]
            for f in concurrent.futures.as_completed(futs):
                tag, rc = f.result()
                results[tag] = rc
    finally:
        stop_sync.set()
        syncer.join(timeout=30)
        sync_dir(local_out, backup_out)
    print("V10 job_04 summary:", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
