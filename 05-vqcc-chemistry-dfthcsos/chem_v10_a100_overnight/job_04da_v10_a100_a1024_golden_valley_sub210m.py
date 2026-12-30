# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN A100-80GB Golden-Valley A<=1024 (10-bit!) & High-Capacity Low-A Base Forge (job_04da).

Discovered from exact dfthcsos.verify.heuristic_costs() audit:
  Every previously tested shape had either B=127/111 (A=1408..1473, 11-bit) or B=63 (quant wall).
  The entire Golden Valley A <= 1,024 (10-bit addressing, H8 <= 128, dense leader ~215 CCX!)
  and B in {79, 86, 94, 95, 103, 105, 111} with R*C = 429..492 was NEVER trained!
  Even at ZERO followers, A<=1024 shapes score 228M-242M (< Public SOTA 243.73M!),
  at 7 followers (proven H1) 209M-224M, and at 10-12 followers 195M-205M (<200M!).

3-way parallel on A100-SXM4-80GB, pure continuous + deep v9_lock (360x220) + coupled W/H2_I refit
+ exact raw FCIDUMP verification. Exports BOTH base_zc.npz (ready for #98/#144 bank98/regrow98)
AND base_car5.npz (0.000 mHa car5 gauge)!
"""
from __future__ import annotations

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
    # Wave 1: Pure 10-bit A <= 1,024 Golden Valley! (0F = 235M-242M, 7F = 216M-224M!)
    ("9_105_49",  1600, 360, 220),
    ("10_94_45",  1600, 360, 220),
    ("11_86_41",  1600, 360, 220),
    # Wave 2: Safe High-B=103..111 Low-A + 12/79/41 (<200M Moonshot!)
    ("10_111_43", 1500, 360, 220),
    ("10_103_45", 1500, 360, 220),
    ("12_79_41",  1600, 360, 220),
    # Wave 3: 12/111/33 Warm-Finish (+0.49 mHa away in job_04d!) + 12/95/39 + 11/111/39
    ("12_111_33", 1500, 360, 220),
    ("12_95_39",  1500, 360, 220),
    ("11_111_39", 1500, 360, 220),
]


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


def _gf2_rank(M):
    import numpy as np
    A = M.copy() % 2
    r = 0
    for c in range(A.shape[1]):
        piv = np.where(A[r:, c] == 1)[0]
        if len(piv) == 0:
            continue
        A[[r, r + piv[0]]] = A[[r + piv[0], r]]
        for i in range(A.shape[0]):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r


def make_car5_rows(A: int, seed: int = 1405):
    """Build exact rank-5 bank-constant car5 (A, 5) outside affine span(1, h0..h6)."""
    import numpy as np
    H16 = (A + 15) // 16
    rng = np.random.default_rng(seed + A)
    h_idx = np.arange(H16)
    base = np.column_stack(
        [np.ones(H16, dtype=np.uint8)] + [((h_idx >> b) & 1).astype(np.uint8) for b in range(7)]
    )
    r_base = _gf2_rank(base)
    for _ in range(256):
        car_bank = rng.integers(0, 2, size=(H16, 5), dtype=np.uint8)
        if _gf2_rank(np.hstack([base, car_bank])) == r_base + 5:
            return car_bank[np.arange(A) >> 4].astype(np.uint8)
    raise RuntimeError(f"Failed to sample rank-5 car5 for A={A}")


def canonicalize_with_car5(v_all, ed, car_rows):
    """Exact 0.000000 mHa Givens canonicalization enforcing b6^b5 == car_rows[a, k%5]."""
    import numpy as np
    STEP = np.pi / 64.0
    vv = np.array(v_all, dtype=np.float64, copy=True)
    n = len(vv)
    q_out = np.empty((n, 75), dtype=np.uint8)
    for kk in reversed(range(75)):
        pa, ch = int(ed[kk, 0]), int(ed[kk, 1])
        aa, bb = vv[:, pa], vv[:, ch]
        ln = np.hypot(aa, bb)
        sgn = np.where((aa < 0.0) | ((aa == 0.0) & (bb > 0.0)), -1.0, 1.0)
        ang = np.arctan2(sgn * bb, np.abs(aa))
        q_k = np.rint(ang / STEP).astype(int)
        is_p32 = (q_k == 32)
        if np.any(is_p32):
            q_k = np.where(is_p32, -32, q_k)
            sgn = np.where(is_p32, -sgn, sgn)
        mid_k = car_rows[:, kk % 5].astype(int) * 64
        q_out[:, kk] = ((q_k + mid_k) % 128).astype(np.uint8)
        vv[:, pa] = ln * sgn * np.where(mid_k == 0, 1.0, -1.0)
    return q_out


def run_worker(name: str, budget_s: int, stages: int, steps: int, out_dir: Path, backup_base: Path | None) -> None:
    os.environ["TITAN_OUTPUT"] = str(out_dir)
    os.environ["TITAN_TF32"] = "1"
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch as t
    from chemistry import covariance
    from common import save, sha, log
    from continuation import History
    from lm_engine import LM, Problem, clock, cpu, finish, flush, gpu, start, tangent, unit, N, D
    from seeds import initialize
    from topology import select, STEP, validate
    from v9_lock import Lock
    from lambda_floor_polish import context, hprime, polish, factors, decode
    from joint_tree_1body import solve_one
    from shared_residue import plan as sr_plan, parity as sr_parity
    from fine4 import write_state
    from followers import Grid, costs as f_costs, reorder as f_reorder
    import coupled as co
    import recover as re
    from raw_check import run as raw_run

    t.backends.cuda.matmul.allow_tf32 = True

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
                self.x.copy_(self.z)
                self.g.copy_(self.ng)
                self.it += 1
                self.info = trial
                if self.info[2] > 0.0006 or self.it % 200 == 0:
                    self.refresh()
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

    def run_lm(p, u, w, stage, secs, schedule, mu=3e-4):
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
                    nextlog = now + 30
            p.snap(*solver.state(), stage, elapsed=round(clock() - zero, 1), beta=beta)
        res = solver.state()
        del solver
        flush()
        return res

    r, b, c = map(int, name.split("_"))
    A = 76 + r * b
    start()
    try:
        p = Problem()
        summary_rec = {"shape": name, "A": A, "sel_bits": math.ceil(math.log2(A)), "R_C": r * c}

        # Check warm continuous checkpoint from job_04d / job_04c / job_04b (e.g. 12_111_33!)
        u = w = None
        cont_cands = []
        for root_cand in ([backup_base] if backup_base is not None else []) + [ROOT / "runs"]:
            for sub in ("V10_job04d_car5_trellis_r2l_sub240m", "V10_job04c_deep_b111_b127_b95", "V10_job04b_b95_b111_sota_killer"):
                cont_cands += [
                    root_cand / sub / name / "continuous" / f"{name}.npz",
                    root_cand / sub / name / "continuous" / f"{name}_high.npz",
                ]
        for sp in cont_cands:
            if sp.is_file():
                with np.load(sp, allow_pickle=False) as z:
                    u, w = z["U"].astype(float), z["W"].astype(float)
                print(f"[{name}] Loaded warm continuous {sp}: e_c={p.error(gpu(u), gpu(w)):.4f} mHa", flush=True)
                summary_rec["warm_source"] = str(sp)
                break

        if u is None:
            # Cold start with slight over-parameterization (c + 4) then covariance trim to c
            u, w = initialize(p, r, b, c + 4, seed=701 + 17 * r + 3 * b)
            u, w = run_cont(p, u, w, max(75.0, 0.14 * budget_s), f"{name}_pos", cone=True, limit=12000)
            u, w = run_cont(p, u, w, max(150.0, 0.25 * budget_s), f"{name}_over", beta=6e-6, eps=1e-4)
            w = covariance(u, w, c, p.target, 10)

        begin = clock()
        def left(frac):
            return max(10.0, budget_s * frac - (clock() - begin))

        u, w = run_cont(p, u, w, left(0.24), f"{name}_bfgs1", beta=1.2e-6, eps=7e-5)
        p.snap(u, w, f"{name}_bfgs1")
        u, w = run_lm(p, u, w, f"{name}_lm1", left(0.56), [(0.45, 8e-7, 6e-5, 180), (1.0, 5e-7, 5e-5, 220)], mu=3e-4)
        u, w = run_cont(p, u, w, left(0.76), f"{name}_bfgs2", beta=4e-7, eps=5e-5)
        p.snap(u, w, f"{name}_bfgs2")
        u, w = run_lm(p, u, w, f"{name}_polish", left(1.0), [(1.0, 2.5e-7, 3.5e-5, 260)], mu=1e-4)

        cdir = out_dir / "continuous"
        chosen_cont = (cdir / f"{name}.npz") if (cdir / f"{name}.npz").is_file() else (cdir / f"{name}_high.npz")
        with np.load(chosen_cont, allow_pickle=False) as z:
            u_c, w_c = z["U"].astype(float), z["W"].astype(float)
            o_c = z["H2_I"].astype(float) if "H2_I" in z else None
        e_cont = float(p.error(gpu(u_c), gpu(w_c)))
        summary_rec["e_c_mHa"] = e_cont
        print(f"[{name}] Continuous DONE: e_c={e_cont:.4f} mHa (A={A}, sel={summary_rec['sel_bits']})", flush=True)

        if e_cont > 16.0:
            print(f"[{name}] Skipping v9_lock (e_c={e_cont:.4f} > 16.0 mHa)", flush=True)
            (out_dir / "result.json").write_text(json.dumps(summary_rec, indent=2), encoding="utf-8")
            return

        if o_c is None:
            p.chem.prev = None
            w_c, o_c, _ = p.chem.correct(u_c, w_c)
        ed = select(u_c, w_c, o_c, p, f"{name}_04da")
        np.save(out_dir / "tree.npy", ed)

        # Deep 7-bit v9_lock (360 stages x 220 steps)
        job = Lock(p, ed, u_c, w_c, beta=1.3e-6)
        counts = np.rint(np.geomspace(15, job.nu, stages)).astype(int)
        for i in range(1, len(counts)):
            counts[i] = max(counts[i - 1] + 1, counts[i])
        counts[-1] = job.nu
        t_lock = time.time()
        for j in range(1, stages + 1):
            target = int(counts[j - 1])
            job.lock(target, j)
            budget = steps if target < job.nu * 0.12 else int(0.85 * steps)
            job.solve(budget if j < stages else 640)
            if j in (1, stages // 6, stages // 3, stages // 2, 2 * stages // 3, 4 * stages // 5, 9 * stages // 10, stages - 1):
                job.polish(6, 90)
            if j % 30 == 0 or j in (1, stages):
                rec = job.measure()
                print(f"[{name}] v9_lock {j:3d}/{stages} e2={rec['e2']:.4f} lam={rec['lambda_eff']:.5f} dt={time.time()-t_lock:.0f}s", flush=True)

        th, w_fin = job.state()
        words_raw = np.rint(th / STEP).astype(int) % 128
        v_raw = decode(words_raw, ed, 7).reshape(-1, 76)
        zeros_car = np.zeros((len(v_raw), 5), dtype=np.uint8)
        w_can = canonicalize_with_car5(v_raw, ed, zeros_car)
        v = decode(w_can, ed, 7).reshape(w_fin.shape[0], w_fin.shape[1], 76)
        p.chem.prev = None
        w_b, o_b, _ = p.chem.correct(v, w_fin)
        w_b, o_b, _ = polish(v, w_b, o_b, n=200)
        base, g0 = context()
        Y = factors(v, w_b)
        H = hprime(Y, o_b, base)
        one, o_b, _ = solve_one(H, ed, np.zeros((76, 5), dtype=int), sr_plan(0, levels=[]), w_b, o_b, Y, g0, bits=7, seed=401, rounds=260, limit=46.99998)
        q_zc = np.vstack((one, w_can)).astype(np.uint8)

        # Coupled W + H2_I + 1-body polish on zero-carrier base (squeezes -0.3..-0.8 mHa!)
        os.environ["COUPLED_GPU"] = "1"
        raw0 = re.rawmodel(ed)
        m_pre = re.screen(raw0, q_zc, ed, w_b, o_b)
        print(f"[{name}] PRE-FIT ZC: e1={m_pre['e1_mHa']:.4f} e2={m_pre['e2_mHa']:.4f} lam={m_pre['lambda_eff']:.5f}", flush=True)

        best_q, best_w, best_o, best_m = q_zc.copy(), w_b.copy(), o_b.copy(), dict(m_pre)
        for eta in (1.2e-6, 3e-7, 1e-7):
            u_cur = co.decode(q_zc[76:], ed).reshape(*w_b.shape[:2], 76)
            y_cur = co.tensor(u_cur, w_b)
            H_cur = raw0.base - co.unpack(o_b.ravel() @ y_cur)
            q_zc[:76], rows, err1 = co.polish_one(H_cur, q_zc[:76], ed, rounds=14)
            if err1 > 0.0192:
                o_b = co.absorb_one(raw0, y_cur, w_b, o_b, rows, cut=0.0192)
            w_b, o_b = co.gap_retract(raw0, y_cur, w_b, o_b)
            w_b, o_b, _ = co.fit(raw0, q_zc, w_b, o_b, 360, 14.0, eta, 0.01975)
            m_cur = re.screen(raw0, q_zc, ed, w_b, o_b)
            cur_key = (max(m_cur["e1_mHa"], m_cur["e2_mHa"]) > 20.0, max(m_cur["e1_mHa"], m_cur["e2_mHa"]), m_cur["lambda_eff"])
            best_key = (max(best_m["e1_mHa"], best_m["e2_mHa"]) > 20.0, max(best_m["e1_mHa"], best_m["e2_mHa"]), best_m["lambda_eff"])
            if cur_key < best_key:
                best_q, best_w, best_o, best_m = q_zc.copy(), w_b.copy(), o_b.copy(), dict(m_cur)

        q_zc, w_b, o_b = best_q, best_w, best_o
        v_zc = decode(q_zc[76:], ed, 7).reshape(*w_b.shape[:2], 76)
        cand_zc = out_dir / "base_zc.npz"
        write_state(
            cand_zc, U=v_zc, W=w_b, H2_I=o_b + w_b.sum(1),
            tree_edges=ed, angle_words=q_zc, brot=7, **p.chem.fixed,
        )
        summary_rec["base_zc"] = best_m
        print(f"[{name}] BASE ZC: e1={best_m['e1_mHa']:.4f} e2={best_m['e2_mHa']:.4f} lam={best_m['lambda_eff']:.5f}", flush=True)

        # 0.000 mHa followers.reorder + car5 gauge export
        grid = Grid(p, q_zc[76:], w_b, ed)
        g_b, h_b = f_costs(grid, q_zc[:76], o_b)
        del grid
        q_ord, ed_ord, _, _ = f_reorder(q_zc, ed, g_b, h_b)
        car_rows = make_car5_rows(A, seed=1405)
        np.save(out_dir / "car5_rows.npy", car_rows)
        v_ord = decode(q_ord, ed_ord, 7)
        q_car5 = canonicalize_with_car5(v_ord, ed_ord, car_rows)
        v_chk = decode(q_car5, ed_ord, 7)
        max_diff = float(np.max(1.0 - np.abs(np.sum(v_ord * v_chk, axis=1))))
        assert max_diff < 1e-11, f"car5 decode mismatch {max_diff}"
        assert np.array_equal(sr_parity(q_car5, 7), car_rows[:, np.arange(75) % 5])

        raw1 = re.rawmodel(ed_ord)
        m_car5 = re.screen(raw1, q_car5, ed_ord, w_b, o_b)
        cand_car5 = out_dir / "base_car5.npz"
        write_state(
            cand_car5, U=v_chk[76:].reshape(*w_b.shape[:2], 76), W=w_b, H2_I=o_b + w_b.sum(1),
            tree_edges=ed_ord, angle_words=q_car5, brot=7, **p.chem.fixed,
        )
        summary_rec["base_car5"] = dict(max_gauge_diff=max_diff, **m_car5)
        print(f"[{name}] BASE CAR5 (diff={max_diff:.2e}): e1={m_car5['e1_mHa']:.4f} e2={m_car5['e2_mHa']:.4f} lam={m_car5['lambda_eff']:.5f}", flush=True)

        raw_run([cand_zc, cand_car5])
        (out_dir / "result.json").write_text(json.dumps(summary_rec, indent=2), encoding="utf-8")
        flush()
        print(f"[{name}] JOB_04DA DONE!", flush=True)
    finally:
        finish()


def launch_one(task: tuple, out_root: Path, backup_root: Path | None, backup_base: Path | None, summary: dict) -> None:
    name, budget_s, stages, steps = task
    out_dir = out_root / name
    cmd = [
        sys.executable, "-B", "-u", str(Path(__file__).resolve()),
        "--worker", name,
        "--budget", str(budget_s),
        "--stages", str(stages),
        "--steps", str(steps),
        "--out", str(out_dir),
    ]
    if backup_base is not None:
        cmd += ["--backup", str(backup_base)]
    t0 = time.time()
    print(f"[START] {name} (budget={budget_s}s, v9={stages}x{steps})", flush=True)
    rc = subprocess.call(cmd)
    dt = time.time() - t0
    rec = {"shape": name, "rc": rc, "elapsed_s": round(dt, 1)}
    rfile = out_dir / "result.json"
    if rfile.is_file():
        try:
            rec.update(json.loads(rfile.read_text(encoding="utf-8")))
        except Exception:
            pass
    with LOCK:
        summary["tasks"][name] = rec
        summary["updated_utc"] = time.asctime(time.gmtime())
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sync_dir(out_dir, (backup_root / name) if backup_root is not None else None)
    sync_dir(out_root, backup_root)
    print(f"[DONE]  {name} rc={rc} dt={dt:.1f}s | e_c={rec.get('e_c_mHa')} | zc={rec.get('base_zc')}", flush=True)


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--backup", type=Path, default=None)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--worker", type=str, default=None)
    cli.add_argument("--budget", type=int, default=1500)
    cli.add_argument("--stages", type=int, default=360)
    cli.add_argument("--steps", type=int, default=220)
    cli.add_argument("--out", type=Path, default=None)
    args, _ = cli.parse_known_args()

    drive_root = Path("/content/drive/MyDrive/vqcc_chem_colab_v9_sub200m")
    backup_base = args.backup if args.backup is not None else (drive_root / "checkpoints" / "7bbe6381f300" if drive_root.exists() else None)

    if args.worker is not None:
        run_worker(args.worker, args.budget, args.stages, args.steps, args.out, backup_base)
        return

    out_root = ROOT / "runs" / "V10_job04da_a1024_golden_valley"
    out_root.mkdir(parents=True, exist_ok=True)
    backup_root = (backup_base / "V10_job04da_a1024_golden_valley") if backup_base is not None else None
    if backup_root is not None:
        backup_root.mkdir(parents=True, exist_ok=True)

    stop_sync = threading.Event()
    def sync_loop():
        while not stop_sync.wait(300):
            sync_dir(out_root, backup_root)
    syncer = threading.Thread(target=sync_loop, daemon=True)
    syncer.start()

    summary = {"job": "job_04da_v10_a100_a1024_golden_valley_sub210m", "workers": args.workers, "tasks": {}}
    print(f"Launching V10 job_04da A<=1024 Golden Valley Base Forge: {[t[0] for t in TASKS]}, workers={args.workers}", flush=True)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(launch_one, task, out_root, backup_root, backup_base, summary) for task in TASKS]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
    finally:
        stop_sync.set()
        syncer.join(timeout=30)
        sync_dir(out_root, backup_root)
    print("=== V10 job_04da COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
