# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN A100-80GB 3x-Parallel Full-#105 Cold & Deep <200M Shape Strike.

Embeds the proven #105 Continuation (positive L-BFGS -> signed L-BFGS -> Cholesky
shrink -> alternating L-BFGS + global LM) with direct CUDA execution (zero graph
capture collisions across 3 parallel GPU workers) and live per-shape Drive backup.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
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
    # (name, mode, budget_s, seed)
    # Priority 1: Deep push on already-breaking <200M B=63 shapes!
    ("26_63_20", "warm_push",  480, 202),
    ("24_63_20", "warm_push",  480, 202),
    ("24_63_22", "shrink24",   480, 202),
    # Priority 2: Untested 140k-param B=47 & B=55 <200M shapes (cold #105 schedule!)
    ("34_47_20", "cold",       520, 202),
    ("32_47_20", "cold",       520, 202),
    ("30_47_20", "cold",       520, 202),
    ("25_47_20", "cold",       480, 202),
    ("28_55_20", "cold",       520, 202),
    ("24_55_22", "cold",       480, 202),
    # Priority 3: 10-bit (A<=1024, H16=64 -> 186-195M dense!) & H16=76 B=63 shapes!
    ("18_63_28", "cold",       480, 202),
    ("15_63_34", "cold",       480, 202),
    ("20_47_26", "cold",       480, 202),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_dir(src: Path, dst: Path | None) -> None:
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


def run_worker(name: str, mode: str, budget_s: int, seed: int, out_dir: Path) -> None:
    os.environ["TITAN_OUTPUT"] = str(out_dir)
    os.environ["TITAN_TF32"] = "1"
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch as t
    from chemistry import covariance, normalized
    from continuation import History
    from lm_engine import LM, Problem, clock, cpu, finish, flush, gpu, log, start, stats, tangent, unit, N, D
    from seeds import initialize

    class DirectContinuation:
        def __init__(self, p, u, w, cone=False, beta=1e-6, eps=1e-4, mem=18):
            self.p = p
            self.cone = cone
            self.beta, self.eps = gpu(0.0 if cone else beta), eps
            self.r, self.b, self.c = r, b, c = w.shape
            self.nu = r * b * N
            self.x = self.join(gpu(u), gpu(np.sqrt(np.maximum(np.abs(w), 1e-12))) if cone else gpu(w))
            self.z = self.x.clone()
            self.g, self.step, self.origin = [t.zeros_like(self.x) for _ in range(3)]
            self.alpha = gpu(1.0)
            self.hist = History(len(self.x), mem)
            self.u_metric = t.empty((r * b, r * b) if not cone else (r, b, 1), device="cuda", dtype=t.float32)
            self.w_metric = t.empty((r, b, c), device="cuda", dtype=t.float64)
            self.l = gpu(np.zeros((r, b, b)))
            self.h = gpu(np.zeros((r, c, c)))
            self.e0 = t.empty_like(p.M, dtype=t.float32)
            self.y0 = t.empty((r, c, D), device="cuda", dtype=t.float32)
            self.p0 = t.empty((r, b, D), device="cuda", dtype=t.float32)
            self.target = p.M if cone else p.target
            self.it = self.calls = self.back = self.anchors = 0
            self.max_drift = 0.0

        def split(self, v):
            return v[:self.nu].view(self.r, self.b, N), v[self.nu:].view(self.r, self.b, self.c)

        def join(self, a, b):
            return t.cat((a.flatten(), b.flatten()))

        def weights(self, q):
            return q.square() if self.cone else q

        def state(self):
            u, q = self.split(self.x)
            return cpu(u), cpu(self.weights(q))

        def anchor(self):
            u, q = self.split(self.x)
            p = self.p.project(u)
            W = self.weights(q)
            y = W.mT @ p
            flat = y.view(-1, D)
            e = t.addmm(self.target, flat.T, flat, beta=-1.0)
            self.p0.copy_(p)
            self.y0.copy_(y)
            self.e0.copy_(e)
            self.origin.copy_(self.x)
            self.anchors += 1
            return float(t.linalg.norm(e)) * 1000.0

        def metric(self):
            u, q = self.split(self.x)
            w = self.weights(q)
            k = (u @ u.mT).square()
            h = w.mT @ k @ w
            if self.cone:
                a = 2 * ((w @ h) * w).sum(-1, True)
                b = 4 * w * h.diagonal(dim1=-2, dim2=-1)[:, None, :]
                self.u_metric.copy_(1.0 / (a + 0.006 * a.mean().clamp_min(1e-14)))
                self.w_metric.copy_(1.0 / (b + 0.006 * b.mean().clamp_min(1e-14)))
            else:
                y = w.float().mT @ self.p.project(u.float()).float()
                g = (w.float() @ y).flatten(0, 1)
                v = u.float().flatten(0, 1)
                m = 2 * (v @ v.T) * (g @ g.T)
                d = m.diagonal()
                d.add_(0.008 * d + 0.00012 * d.mean().clamp_min(1e-12))
                self.u_metric.copy_(t.linalg.inv_ex(m)[0])
                dk, uk = np.linalg.eigh(cpu(k))
                dh, uh = np.linalg.eigh(cpu(h))
                self.l.copy_(gpu(uk))
                self.h.copy_(gpu(uh))
                lift = 0.002 if self.it < 900 else 0.00065
                self.w_metric.copy_(gpu(1.0 / (np.maximum(dk, 0)[:, :, None] * np.maximum(dh, 0)[:, None, :] + lift)))

        def pre(self, x):
            a, b = self.split(x)
            if self.cone:
                return self.join(a * self.u_metric, b * self.w_metric)
            l, h = self.l, self.h
            ap = (self.u_metric @ a.float().reshape(-1, N)).view_as(a).double()
            bp = l @ ((l.mT @ b @ h) * self.w_metric) @ h.mT
            return self.join(ap, bp)

        def fg(self):
            p = self.p
            u, q = self.split(self.z)
            u0, q0 = self.split(self.origin)
            w, w0 = self.weights(q), self.weights(q0)
            dp = p.k("diff", ((u + u0) * 0.5).float(), (u - u0).float(), p.ij, t.empty_like(self.p0))
            proj = self.p0 + dp
            dy = t.baddbmm((w - w0).float().mT @ proj, w0.float().mT, dp)
            delta = dy.view(-1, D).T @ (self.y0 + 0.5 * dy).view(-1, D)
            e = (delta + delta.T) + self.e0
            err = t.sum(e.square(), dtype=t.float64)
            y = self.y0 + dy
            g = (y.view(-1, D) @ e).view_as(y)
            gw = (proj @ g.mT).double()
            gu = p.k("adj", u.float(), (w.float() @ g).contiguous(), p.sym, t.empty_like(u, dtype=t.float32))
            if self.cone:
                gw *= 2 * q
                tax = t.zeros_like(err)
            else:
                soft = t.sqrt(w * w + self.eps ** 2)
                norm = soft.sum(1)
                mass = w.sum(1)
                tax = 0.5 * ((norm + mass) * (norm - mass)).sum()
                gw += self.beta * (norm[:, None, :] * w / soft - mass[:, None, :])
            return t.stack((0.25 * err + self.beta * tax, 1000 * err.sqrt(), (dy * dy).sum(), tax)), self.join(tangent(u, gu.double()), gw)

        def refresh(self):
            exact = self.anchor()
            self.z.copy_(self.x)
            info, g = self.fg()
            self.g.copy_(g)
            self.info = cpu(info)
            return exact

        def solve(self, seconds, tag, limit=500000):
            zero = nextlog = clock()
            self.metric()
            self.refresh()
            self.ng = t.zeros_like(self.g)
            last = 0
            while self.it < limit and clock() - zero < seconds:
                if self.it and self.it % 140 == 0:
                    self.metric()
                a, b = self.split(self.hist.apply(self.g, self.pre))
                self.step.copy_(self.join(tangent(self.split(self.x)[0], a), b))
                slope = float(self.step @ self.g)
                if not math.isfinite(slope) or slope <= 0:
                    self.hist.clear()
                    a, b = self.split(self.hist.apply(self.g, self.pre))
                    self.step.copy_(self.join(tangent(self.split(self.x)[0], a), b))
                    slope = float(self.step @ self.g)
                    if not (math.isfinite(slope) and slope > 0):
                        break
                step = 1.0
                for _ in range(18):
                    u_tr, w_tr = self.split(self.x - step * self.step)
                    self.z.copy_(self.join(unit(u_tr), w_tr))
                    info, g = self.fg()
                    trial = cpu(info)
                    self.calls += 1
                    if math.isfinite(trial[0]) and trial[0] <= self.info[0] - 1e-4 * step * slope:
                        break
                    step *= 0.5
                    self.back += 1
                else:
                    self.hist.clear()
                    self.refresh()
                    if self.it == last:
                        break
                    last = self.it
                    continue
                self.ng.copy_(g)
                if float(self.hist.insert(self.z - self.x, self.ng - self.g, self.pre)) <= 0:
                    self.hist.clear()
                self.it += 1
                self.info = trial
                if self.info[2] > 0.0006 or self.it % 200 == 0:
                    old = self.info[1]
                    self.max_drift = max(self.max_drift, abs(old - self.refresh()))
                if clock() > nextlog:
                    log("bfgs", tag=tag, i=self.it, elapsed=round(clock() - zero, 1), fit=float(self.info[1]))
                    nextlog = clock() + 30
            log("bfgs_end", tag=tag, i=self.it, elapsed=round(clock() - zero, 1), fit=float(self.anchor()))
            return self.state()

    def run_cont(p, u, w, secs, tag, cone=False, beta=1e-6, eps=1e-4, limit=500000):
        job = DirectContinuation(p, u, w, cone=cone, beta=beta, eps=eps)
        u, w = job.solve(secs, tag, limit=limit)
        del job
        flush()
        return u, w

    def run_shrink(p, u, w, c, rounds=10, blend=1.0):
        raw = p.error(gpu(u), gpu(w))
        z = covariance(u, w, c, p.target, rounds)
        if blend < 1.0:
            z = blend * z + (1.0 - blend) * w
        after = p.error(gpu(u), gpu(z))
        log("covariance", shape=list(z.shape), before=raw, after=after, rounds=rounds, blend=blend)
        return z

    def run_lm(p, u, w, stage, secs, schedule, mu=1e-3):
        solver = LM(p, u, w, mu=mu)
        zero = clock()
        nextlog = zero
        for end, beta, eps, cg in schedule:
            solver.beta, solver.eps, solver.cg = beta, eps, cg
            solver.ready = False
            while clock() - zero < secs * end:
                try:
                    solver.step()
                except RuntimeError as exc:
                    log("lm_recover", stage=stage, err=str(exc), mu=solver.mu)
                    solver.mu = min(max(solver.mu * 10.0, 1e-2), 10.0)
                    solver.ready = False
                    if solver.mu >= 10.0:
                        break
                    continue
                now = clock()
                if now >= nextlog:
                    log("lm", stage=stage, elapsed=round(now - zero, 1), fit=solver.err, mu=solver.mu)
                    nextlog = now + 25
            p.snap(*solver.state(), stage, elapsed=round(clock() - zero, 1), beta=beta)
        res = solver.state()
        del solver
        flush()
        return res

    r, b, c = map(int, name.split("_"))
    start()
    try:
        p = Problem()
        begin = clock()

        def left(frac):
            return max(5.0, budget_s * frac - (clock() - begin))

        if mode == "cold":
            u, w = initialize(p, r, b, c + 4, seed=seed)
            flush()
            u, w = run_cont(p, u, w, left(0.18), f"{name}_pos", cone=True, limit=9000)
            u, w = run_cont(p, u, w, left(0.32), f"{name}_over", beta=6e-6, eps=1e-4)
            w = run_shrink(p, u, w, c, rounds=10)
            p.snap(u, w, f"{name}_trunc")
            u, w = run_cont(p, u, w, left(0.55), f"{name}_rec", beta=5e-6, eps=1e-4)
            p.snap(u, w, f"{name}_rec")
            u, w = run_lm(p, u, w, f"{name}_lm1", left(0.76), [(0.35, 3e-6, 1.8e-4, 96), (1.0, 1e-6, 1e-4, 152)], mu=1e-3)
            u, w = run_cont(p, u, w, left(0.90), f"{name}_signed", beta=1e-6, eps=7e-5)
            p.snap(u, w, f"{name}_signed")
            u, w = run_lm(p, u, w, f"{name}_polish", left(1.0), [(1.0, 5e-7, 7e-5, 196)], mu=2e-4)
        elif mode == "shrink24":
            src = ROOT / "checkpoints" / "24_63_24.npz"
            with np.load(src, allow_pickle=False) as z:
                u, w = z["U"].astype(float), z["W"].astype(float)
            w = run_shrink(p, u, w, c, rounds=10)
            p.snap(u, w, f"{name}_trunc")
            u, w = run_cont(p, u, w, left(0.40), f"{name}_rec", beta=3e-6, eps=1e-4)
            p.snap(u, w, f"{name}_rec")
            u, w = run_lm(p, u, w, f"{name}_lm1", left(0.68), [(1.0, 1e-6, 1e-4, 160)], mu=3e-4)
            u, w = run_cont(p, u, w, left(0.86), f"{name}_signed", beta=5e-7, eps=7e-5)
            p.snap(u, w, f"{name}_signed")
            u, w = run_lm(p, u, w, f"{name}_polish", left(1.0), [(1.0, 4e-7, 6e-5, 200)], mu=1e-4)
        elif mode == "warm_push":
            # Prefer job_01's fresh continuous checkpoint if present, else packaged checkpoint
            cands = sorted((ROOT / "runs" / "V10_sub200m_scout" / name).rglob("continuous.npz"))
            src = cands[-1] if cands else (ROOT / "checkpoints" / f"{name}.npz")
            with np.load(src, allow_pickle=False) as z:
                u, w = z["U"].astype(float), z["W"].astype(float)
            log("warm_loaded", src=str(src), start_e2=p.error(gpu(u), gpu(w)))
            w = run_shrink(p, u, w, c, rounds=5, blend=0.18)
            u, w = run_cont(p, u, w, left(0.38), f"{name}_long", beta=1e-6, eps=8e-5)
            p.snap(u, w, f"{name}_long")
            u, w = run_lm(p, u, w, f"{name}_lm1", left(0.68), [(1.0, 8e-7, 8e-5, 200)], mu=2e-4)
            u, w = run_cont(p, u, w, left(0.85), f"{name}_margin", beta=4e-7, eps=6e-5)
            v = p.snap(u, w, f"{name}_margin")
            b_final = 7e-7 if v["lambda_eff"] >= 47.0 else 3.5e-7
            u, w = run_lm(p, u, w, f"{name}_polish", left(1.0), [(1.0, b_final, 5e-5, 200)], mu=1e-4)
        else:
            raise ValueError(mode)

        # Pick best snap under lam < 47, else high
        cdir = out_dir / "continuous"
        best_j = cdir / f"{name}.json"
        high_j = cdir / f"{name}_high.json"
        res = {"shape": name, "mode": mode, "elapsed_s": round(clock() - begin, 1)}
        if best_j.is_file():
            res["best_lt47"] = json.loads(best_j.read_text(encoding="utf-8"))
        if high_j.is_file():
            res["best_high"] = json.loads(high_j.read_text(encoding="utf-8"))
        (out_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[WORKER DONE] {name} lt47={res.get('best_lt47',{}).get('e2_mHa', res.get('best_lt47',{}).get('e_c_mHa'))} high={res.get('best_high',{}).get('e_c_mHa')}", flush=True)
    finally:
        finish()


def launch_one(task, out_root: Path, backup_root: Path | None, summary: dict):
    name, mode, budget_s, seed = task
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
        sys.executable, "-B", "-u", str(Path(__file__).resolve()),
        "--worker", name, "--mode", mode, "--budget", str(budget_s), "--seed", str(seed), "--out", str(work_dir),
    ]
    print(f"[START] {name} ({mode}, {budget_s}s)", flush=True)
    t0 = time.time()
    with (work_dir / "worker.log").open("w", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    dt = round(time.time() - t0, 1)
    rec = {"shape": name, "mode": mode, "budget_s": budget_s, "rc": rc, "elapsed_s": dt}
    rj = work_dir / "result.json"
    if rj.is_file():
        rec.update(json.loads(rj.read_text(encoding="utf-8")))
    ec = rec.get("best_lt47", {}).get("e_c_mHa")
    lam = rec.get("best_lt47", {}).get("lambda_eff")
    ech = rec.get("best_high", {}).get("e_c_mHa")
    print(f"[DONE]  {name:9s} rc={rc} dt={dt:5.1f}s | lt47: e_c={ec} lam={lam} | high: e_c={ech}", flush=True)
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
    cli.add_argument("--worker", type=str, default=None)
    cli.add_argument("--mode", type=str, default="cold")
    cli.add_argument("--budget", type=int, default=480)
    cli.add_argument("--seed", type=int, default=202)
    cli.add_argument("--out", type=Path, default=None)
    args = cli.parse_args()

    if args.worker is not None:
        run_worker(args.worker, args.mode, args.budget, args.seed, args.out)
        return

    out_root = ROOT / "runs" / "V10_cold_deep"
    out_root.mkdir(parents=True, exist_ok=True)
    backup_root = (args.backup / "V10_cold_deep") if args.backup else None
    if backup_root is not None:
        backup_root.mkdir(parents=True, exist_ok=True)

    summary = {"job": "job_02_v10_cold_and_deep_sub200m", "workers": args.workers, "tasks": {}}
    print(f"Launching V10 Cold+Deep <200M Strike: {len(TASKS)} shapes, {args.workers} parallel A100 workers", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(launch_one, task, out_root, backup_root, summary) for task in TASKS]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    print("=== V10 COLD+DEEP <200M COMPLETE ===", flush=True)
    for name, rec in sorted(summary["tasks"].items(), key=lambda kv: (kv[1].get("best_lt47") or {}).get("e_c_mHa") or 9999.0):
        b47 = rec.get("best_lt47") or {}
        bhi = rec.get("best_high") or {}
        print(f"  {name:9s} | rc={rec['rc']} | lt47={b47.get('e_c_mHa')} (lam={b47.get('lambda_eff')}) | high={bhi.get('e_c_mHa')}", flush=True)


if __name__ == "__main__":
    main()
