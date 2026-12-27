"""Weapon 1 Probe: True train.py-style progressive QAT with mod=2 (6-bit even) on light slots!
Tests whether progressive locking + rank-2 discrete refinement hits < 19.5 mHa with 11-13 slots at mod=2!
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(WORK))
import chem
from train import Objective, amplitude, chart, arr, it, cpu, D
import coded_qat_gpu as cq


def run_mod2_qat(k_from: int = 3, qat_stages: int = 12, reg: float = 1e-7, seed: int = 42, use_rem_chain: bool = False):
    t0 = time.time()
    ref = dict(np.load(ASTRA / "reference.npz"))
    G_gpu = arr(ref["G"])
    d = np.load(WORK / "sorted_base.npz")
    aw0 = d["angle_words"].astype(np.int64)
    edges = d["tree_edges"].astype(np.int64)
    W = d["W"].astype(np.float64)
    t2 = (cq.u7_to_signed(aw0[76:]) * chem.step).reshape(9, 127, 75)

    # Stage 1: Continuous warm-up (2 rounds x 150 steps -> ~14.8 mHa!)
    free = np.ones_like(t2, dtype=bool)
    rem = np.zeros_like(t2, dtype=np.int64)
    mod = np.ones_like(t2, dtype=np.int64)
    for r_i in range(2):
        obj = cq.CodedObjective(G_gpu, t2, W, edges, free, rem, mod, penalty=0.0, reg=reg)
        t2, W, n_it, e2 = obj.fit(150)
        print(f"[Cont {r_i}] it={n_it:3d} e2={e2*1e3:.4f} mHa lam2={0.25*(np.abs(W).sum(1)**2).sum():.2f} ({time.time()-t0:.1f}s)", flush=True)

    # Set mod=2 (even integers -> bit0 == 0!) on slots k_from..14!
    mod[:, :, 5 * k_from :] = 2

    # Stage 2: Exact train.py progressive QAT schedule (pen = 0.0025 * 1300^ratio, locking free from 100% -> 0%)!
    rng = np.random.default_rng(seed)
    for j in range(qat_stages):
        ratio = (j + 1) / qat_stages
        pen = 0.0025 * (1300.0 ** ratio)
        obj = cq.CodedObjective(G_gpu, t2, W, edges, free, rem, mod, penalty=pen, reg=reg)
        tn, W, n_it, e2 = obj.fit(60)
        t2 = np.where(free, tn, t2)
        # Snap candidates in legal mod lattice inside [-32, 31]
        w_near = cq.nearest_legal_val(t2.reshape(-1, 75), rem.reshape(-1, 75), mod.reshape(-1, 75)).reshape(9, 127, 75)
        dist = np.abs(t2 / chem.step - w_near) / mod
        keys = dist * ((obj.diag + 1e-15) ** 0.025) * (0.94 + 0.12 * rng.random(t2.shape))
        keys[~free] = np.inf
        target_free = round(t2.size * ((1.0 - ratio) ** 1.35))
        n_lock = int(free.sum()) - target_free
        if n_lock > 0:
            flat_idx = np.argpartition(keys.reshape(-1), n_lock - 1)[:n_lock]
            free_flat = free.reshape(-1)
            free_flat[flat_idx] = False
            free = free_flat.reshape(t2.shape)
            t2 = np.where(free, t2, w_near * chem.step)
        print(f"[QAT {j+1:2d}/{qat_stages}] pen={pen:6.4f} it={n_it:2d} free={int(free.sum()):6d} e2={e2*1e3:.4f} mHa ({time.time()-t0:.1f}s)", flush=True)

    # Exact snap + W refit + discrete rank-2 polish!
    ws = cq.nearest_legal_val(t2.reshape(-1, 75), rem.reshape(-1, 75), mod.reshape(-1, 75)).reshape(9, 127, 75)
    e2_snap = chem.exact(chem.decode(cq.signed_to_u7(ws) * chem.step, edges), W, ref["G"])
    print(f"[Snap] e2={e2_snap*1e3:.4f} mHa ({time.time()-t0:.1f}s)", flush=True)

    for rnd in range(4):
        ow = cq.CodedObjective(G_gpu, ws * chem.step, W, edges, np.zeros_like(t2, bool), rem, mod, penalty=0.0, reg=reg * (0.5 ** rnd))
        _, W, _, e2_w = ow.fit(120)
        ws = cq.discrete_coded_refine(ws, W, mod, edges, G_gpu, sweeps=30)
        e2_d = chem.exact(chem.decode(cq.signed_to_u7(ws) * chem.step, edges), W, ref["G"])
        print(f"[Polish {rnd}] W-refit={e2_w*1e3:.4f} -> discrete={e2_d*1e3:.4f} mHa, lam2={0.25*(np.abs(W).sum(1)**2).sum():.2f} ({time.time()-t0:.1f}s)", flush=True)

    # Verify delta ranks on 2-body rows (with dummy even one-body on k_from..14)!
    aw = aw0.copy()
    aw[76:] = cq.signed_to_u7(ws.reshape(-1, 75))
    aw[:76, 5 * k_from :] &= ~1
    ranks = cq.verify_delta_ranks(aw)
    print(f"\n=== RESULT k_from={k_from} ({15-k_from} even slots -> {14-k_from} b0=0 delta slots) ===", flush=True)
    print(f"  ranks = {ranks} (sum={sum(ranks)})", flush=True)
    print(f"  final e2 = {e2_d*1e3:.4f} mHa | lam2_base = {0.25*(np.abs(W).sum(1)**2).sum():.2f}", flush=True)
    np.savez(WORK / f"probe_mod2_k{k_from}.npz", aw=aw, W=W, edges=edges, ws=ws)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--k-from", type=int, default=3)
    p.add_argument("--qat", type=int, default=12)
    p.add_argument("--reg", type=float, default=1e-7)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    run_mod2_qat(a.k_from, a.qat, a.reg, a.seed)
