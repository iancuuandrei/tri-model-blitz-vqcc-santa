"""Fine-grained Water-Filling curve (b0 = 7.5..9.0 at brot=7, J=5,6,7) on boost_9_127_48."""
import json
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors, symmetric_from_lower
from dfthcsos.scoreinfra.reference import check_fcidump, load_fixed_shifts, load_reference

GUARDED = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_dualsubspace_sub3250\guarded.npz")
BOOST = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_fadeshrink_sa10_sub225m\boost_9_127_48_pos.npz")
LAMBDA_PUB = 46.862097009445804


def encode_mp(U, edges, bits_per_col, brot_max=7):
    A, N = U.shape
    M = len(edges)
    work = U.copy().astype(np.float64)
    work /= np.linalg.norm(work, axis=1, keepdims=True)
    th_pi = np.zeros((A, M), dtype=np.float64)
    for k in range(M - 1, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        vp, vc = work[:, p], work[:, c]
        r = np.hypot(vp, vc)
        dead = r < 1e-14
        sgn = np.where(vp < 0.0, -1.0, 1.0)
        th = np.where(dead, 0.0, np.arctan2(vc * sgn, vp * sgn))
        work[:, p] = sgn * r
        work[:, c] = 0.0
        th_pi[:, k] = th / np.pi
    sc = 1 << (brot_max - 1)
    mod = 1 << brot_max
    words = np.zeros((A, M), dtype=np.int64)
    for k in range(M):
        step = 1 << (brot_max - int(bits_per_col[k]))
        words[:, k] = (np.rint(th_pi[:, k] * (sc / step)).astype(np.int64) * step) % mod
    return words, reconstruct_u_vectors(words / float(sc), edges)


def price_fullxor(batch_ranks, mode="current"):
    tot = 0.0
    for r in batch_ranks:
        if r <= 0:
            continue
        if r >= 27:
            tot += (242.5 if r == 30 else 147 + 3.2 * r) if mode == "current" else (241.0 if r == 30 else 145 + 3.1 * r)
        else:
            if mode == "current":
                nf, rem = r // 6, r % 6
                out = nf * 36.5 + (0 if rem == 0 else (31.5 if rem == 5 else 6.3 * rem))
                tot += 79.0 + out
            else:
                tot += 79.0 + 1127.0 * r / (178.0 + r)
    return tot


def main():
    d = np.load(GUARDED, allow_pickle=False)
    edges_orig = d["tree_edges"].astype(np.int64)
    bd = np.load(BOOST, allow_pickle=False)
    V_b = bd["V"].astype(np.float64)
    W_b = bd["W"].astype(np.float64)
    u_cont = V_b.reshape(-1, 76)
    u_cont /= np.linalg.norm(u_cont, axis=1, keepdims=True)

    # Exact incoming amp_rms on edges_orig
    work = u_cont.copy()
    amp_rms = np.zeros(75)
    for k in range(74, -1, -1):
        p, c = int(edges_orig[k, 0]), int(edges_orig[k, 1])
        r = np.hypot(work[:, p], work[:, c])
        amp_rms[k] = float(np.sqrt(np.mean(r ** 2)))
        work[:, p] = r
        work[:, c] = 0.0

    # Priority topological sort by amp_rms
    node_to_edge = {int(c): idx for idx, (p, c) in enumerate(edges_orig)}
    ch = [[] for _ in range(75)]
    ready = []
    for idx, (p, c) in enumerate(edges_orig):
        if int(p) == 0: ready.append(idx)
        else: ch[node_to_edge[int(p)]].append(idx)
    topo = []
    while ready:
        ready.sort(key=lambda i: -amp_rms[i])
        cur = ready.pop(0)
        topo.append(cur)
        ready.extend(ch[cur])
    edges_s = edges_orig[topo]
    amp_s = amp_rms[topo]

    N = 76
    ref = load_reference(check_fcidump())
    shifts = load_fixed_shifts()
    S = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    tei = ref["tei"]
    ri, ci = np.tril_indices(N)
    sc = np.where(ri == ci, 1.0, math.sqrt(2.0))
    M_pack = tei[ri[:, None], ci[:, None], ri[None, :], ci[None, :]].astype(np.float64)
    s_vec, i_vec = S[ri, ci], (ri == ci).astype(np.float64)
    M_pack += 0.5 * (np.outer(s_vec, i_vec) + np.outer(i_vec, s_vec))
    M_pack *= np.outer(sc, sc)
    norm_M2 = float(np.sum(M_pack ** 2))

    print(f"{'Schedule (brot=7, J=5 vs J=6)':34s} | {'sum_r':5s} | {'5/6/7':10s} | {'rms_v':6s} | {'e2_fix':6s} | {'e2_flr':6s} | {'J5_C4':7s} | {'J5_bd':7s} | {'J6_C4':7s} | {'J6_bd':7s}")
    print("-" * 125)
    for label, bits in [
        ("Uniform 7-bit", np.full(75, 7)),
        ("WF-b7 b0=8.8 (min5)", np.clip(np.rint(8.8 + np.log2(amp_s)), 5, 7).astype(int)),
        ("WF-b7 b0=8.5 (min5)", np.clip(np.rint(8.5 + np.log2(amp_s)), 5, 7).astype(int)),
        ("WF-b7 b0=8.2 (min5)", np.clip(np.rint(8.2 + np.log2(amp_s)), 5, 7).astype(int)),
        ("WF-b7 b0=8.0 (min5)", np.clip(np.rint(8.0 + np.log2(amp_s)), 5, 7).astype(int)),
        ("WF-b7 b0=7.8 (min5)", np.clip(np.rint(7.8 + np.log2(amp_s)), 5, 7).astype(int)),
        ("WF-b7 b0=7.5 (min5)", np.clip(np.rint(7.5 + np.log2(amp_s)), 5, 7).astype(int)),
        ("Uniform 6-bit (b=6)", np.full(75, 6)),
        # Also test exact guarded-like parity budget (top 10 cols @ 7-bit, next 35 @ 6-bit, bottom 30 @ 5-bit!)
        ("Tiered 10x7 + 35x6 + 30x5", np.array([7]*10 + [6]*35 + [5]*30)),
        ("Tiered 10x7 + 25x6 + 40x5", np.array([7]*10 + [6]*25 + [5]*40)),
        ("Tiered 15x7 + 35x6 + 25x5", np.array([7]*15 + [6]*35 + [5]*25)),
        ("Tiered 20x7 + 30x6 + 25x5", np.array([7]*20 + [6]*30 + [5]*25)),
    ]:
        bmax = 6 if "Uniform 6" in label else 7
        _, u_dec = encode_mp(u_cont, edges_s, bits, brot_max=bmax)
        dots = np.sum(u_dec * u_cont, axis=1)
        rms_v = float(np.sqrt(np.mean(np.sum((u_dec - np.sign(dots)[:, None] * u_cont) ** 2, axis=1))))
        u3 = u_dec.reshape(9, 127, 76)
        P3 = (u3[:, :, ri] * u3[:, :, ci]) * sc[None, None, :]
        X_rc = np.einsum("rbp,rbc->rcp", P3, W_b, optimize=True).reshape(-1, len(ri))
        e2_fix = float(np.linalg.norm(X_rc.T @ X_rc - M_pack)) * 1e3
        Q_qr, _ = np.linalg.qr(P3.reshape(-1, len(ri)).T, mode="reduced")
        ev = np.sort(np.linalg.eigvalsh(Q_qr.T @ M_pack @ Q_qr))[::-1]
        e2_flr = math.sqrt(max(0.0, norm_M2 - float(np.sum(ev[ev > 0][:405] ** 2)))) * 1e3
        # J=5 ranks (15 batches of 5) and J=6 ranks (12 batches of 6 + 1 batch of 3!)
        r5 = [int(np.sum(bits[5*k:5*k+5] - 1)) for k in range(15)]
        r6 = [int(np.sum(bits[6*k:min(75, 6*k+6)] - 1)) for k in range(13)]
        c5_c4, c5_bd = price_fullxor(r5, "current"), price_fullxor(r5, "bound")
        c6_c4, c6_bd = price_fullxor(r6, "current"), price_fullxor(r6, "bound")
        Q5, Th5 = (400, 6122) if bmax == 6 else (405, 6422)
        Q6, Th6 = (406, 6122) if bmax == 6 else (412, 6422)
        s5_c4 = LAMBDA_PUB * Q5 * (Th5 + 2 * c5_c4) / 1e6
        s5_bd = LAMBDA_PUB * Q5 * (Th5 + 2 * c5_bd) / 1e6
        s6_c4 = LAMBDA_PUB * Q6 * (Th6 + 2 * c6_c4) / 1e6
        s6_bd = LAMBDA_PUB * Q6 * (Th6 + 2 * c6_bd) / 1e6
        hist = f"{int(np.sum(bits==5)):2d}/{int(np.sum(bits==6)):2d}/{int(np.sum(bits==7)):2d}"
        print(f"{label:34s} | {sum(r5):5d} | {hist:10s} | {rms_v:6.4f} | {e2_fix:6.1f} | {e2_flr:6.2f} | {s5_c4:6.2f}M | {s5_bd:6.2f}M | {s6_c4:6.2f}M | {s6_bd:6.2f}M")


if __name__ == "__main__":
    main()
