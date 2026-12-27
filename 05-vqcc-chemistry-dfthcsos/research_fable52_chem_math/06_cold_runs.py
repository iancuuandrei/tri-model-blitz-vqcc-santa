"""Cold (raw-FCIDUMP) capacity probes with an independent algorithm.

Algorithm ("spectral deflation -> exact block weights -> quasi-Newton"):
  1. greedy spectral deflation init.  For group rho: take the leading eigen-matrices L_c of the current
     residual E (as 76x76 symmetric matrices), pool the rank-one terms of their eigen-decompositions
     L_c = sum_i mu_ci e_ci e_ci^T scored by lam_c mu_ci^2, keep the B best as the frame, solve the group's
     rank-C PSD core exactly (Eckart-Young inside span of the frame) and deflate E.
  2. exact joint block-coordinate weight solve (fx_frame.Frames.bcd).
  3. L-BFGS on (v, w) with periodic exact weight steps (fx_train.train).

Purpose: (a) test the capacity law e ~ kappa / (R B^2) with a trainer that shares no code or initialisation
with the wave-12 screen, (b) probe the low-R regime (R = 1..4, C = B) that nobody measured.

usage: python 06_cold_runs.py R,B,C[,iters[,rounds]] ...
"""
import sys
import time

import numpy as np
from scipy.sparse.linalg import eigsh

import fx_common as fx
import fx_train
from fx_frame import Frames


def unpack(y):
    out = np.zeros((fx.N, fx.N))
    vals = y / fx.PAIR_SCALE
    out[fx.TRIL_P, fx.TRIL_Q] = vals
    out[fx.TRIL_Q, fx.TRIL_P] = vals
    return out


def greedy_init(m, R, B, C, log=print):
    e = m.copy()
    v = np.zeros((R, B, fx.N))
    w = np.zeros((R, B, C))
    nt = max(3, int(np.ceil(2.0 * B / fx.N)) + 1)
    for r in range(R):
        lam, vec = eigsh(e, k=nt, which="LA")
        cands, scores = [], []
        for c in range(nt):
            mu, ev = np.linalg.eigh(unpack(vec[:, c]))
            for i in range(fx.N):
                cands.append(ev[:, i])
                scores.append(lam[c] * mu[i] ** 2)
        order = np.argsort(scores)[::-1]
        chosen = []
        for idx in order:                              # skip near-duplicates (|cos| > 0.98)
            cand = cands[idx]
            if all(abs(float(cand @ c2)) < 0.98 for c2 in chosen):
                chosen.append(cand)
            if len(chosen) == B:
                break
        v[r] = np.array(chosen)
        p = fx.pack(v[r])
        s = p @ p.T
        sev, svec = np.linalg.eigh(s)
        keep = sev > 1e-10 * sev[-1]
        q = (svec[:, keep] / np.sqrt(sev[keep])).T @ p
        tgt = q @ e @ q.T
        tev, tvec = np.linalg.eigh(0.5 * (tgt + tgt.T))
        tev = np.maximum(tev, 0.0)
        tev[: max(len(tev) - C, 0)] = 0.0
        root = (tvec * np.sqrt(tev))[:, ::-1][:, :C]
        mr = q.T @ (root @ root.T) @ q
        e -= mr
        lmat = svec[:, keep] * np.sqrt(sev[keep])
        wr = np.linalg.pinv(lmat).T @ root
        w[r, :, : wr.shape[1]] = wr
        log(f"  init group {r}: residual {1e3 * np.linalg.norm(e):.2f} mHa")
    return v, w


def run(m, R, B, C, iters, rounds, tgt, tag=None):
    tag = tag or f"cold_{R}_{B}_{C}"
    t0 = time.time()
    v0, w0 = greedy_init(m, R, B, C)
    e_init = 1e3 * fx.e2_of(m, v0, w0)
    # exact joint weights for the greedy frames
    fr = Frames(m, v0)
    h0 = [fr.l[r].T @ (w0[r] @ w0[r].T) @ fr.l[r] for r in range(R)]
    hc, hist = fr.bcd(rank=C, init=h0, sweeps=100)
    w1 = fr.weights_from(hc, C)
    e_bcd = 1e3 * fx.e2_of(m, v0, w1)
    del fr
    # tiny noise on zero weight columns so that no copy is a stationary dead direction
    rng = np.random.default_rng(1234)
    w1 = w1 + 1e-4 * np.abs(w1).mean() * rng.normal(size=w1.shape)
    print(f"[{tag}] greedy init {e_init:.3f} -> exact weights {e_bcd:.3f} mHa ({time.time() - t0:.0f}s)", flush=True)
    v, w, hist2 = fx_train.train(m, v0, w1, iters=iters, rounds=rounds, tag=tag, target=tgt,
                                 log=lambda s: print(s, flush=True))
    e_fin = 1e3 * fx.e2_of(m, v, w)
    out = {"shape": [R, B, C], "RB2": R * B * B, "RC": R * C, "addresses": fx.N + R * B,
           "e_greedy_init_mHa": e_init, "e_init_exact_weights_mHa": e_bcd, "e_final_mHa": e_fin,
           "product_e_RB2": e_fin * R * B * B, "history": hist2, "seconds": time.time() - t0}
    (fx.HERE / "ckpt").mkdir(exist_ok=True)
    np.savez(fx.HERE / "ckpt" / f"{tag}.npz", V=v, W=w, err2=e_fin * 1e-3)
    return out


def main():
    m = fx.build_mpack()
    tgt = fx_train.LowRankTarget(800)
    resfile = fx.HERE / "results" / "06_cold_runs.json"
    res = []
    if resfile.exists():
        import json
        res = json.loads(resfile.read_text())
    for spec in sys.argv[1:]:
        parts = [int(t) for t in spec.split(",")]
        R, B, C = parts[:3]
        iters = parts[3] if len(parts) > 3 else 1500
        rounds = parts[4] if len(parts) > 4 else 2
        out = run(m, R, B, C, iters, rounds, tgt)
        res.append(out)
        fx.dump_json(resfile, res)
        print({k: v for k, v in out.items() if k != "history"}, flush=True)


if __name__ == "__main__":
    main()
