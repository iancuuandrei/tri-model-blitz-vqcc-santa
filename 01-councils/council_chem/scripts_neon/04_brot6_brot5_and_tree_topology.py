"""Fast low-RAM (<70 MB) empirical FeMoCo tests:
  1. Exact brot=8,7,6,5 quantization floor (naive vs closed-form W-refit vs global ALS W-refit)
     with exact verify.py consistent h1_prime(u2_q) one-body e1 + 1-pass +/-1 coordinate polish!
  2. Givens-tree topology comparison (base, path, star_0, balanced_binary, max_corr_mst, energy_binary)
     on BOTH continuous sample_submission (65,60,60) and #48 ALL-GREEN (13,127,32).
  3. Coding-theory Walsh-Hadamard spectrum & intra-group row-ordering (NN-path) analysis.
  4. Batch-level Vector Quantization (codebook M=32/64/128/256) rate-distortion test.
"""
from __future__ import annotations

import ctypes
import gc
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIFIER_ROOT))

from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import ELECTRONS, ORBITALS

L500_PATH = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_L500_cache.npz")
OUT_JSON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\04_brot_tree_coding.json")
WAVE12_BEST_ZIP = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave12_allgreen_b7_sub220m\release\best.zip")
SAMPLE_NPZ = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\sample_submission\dfthcsos\submission.npz")


def peak_rss_mb() -> float:
    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    ps = ctypes.windll.psapi
    ps.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.PeakWorkingSetSize / (1024 * 1024)


def load_L500() -> dict:
    with np.load(L500_PATH, allow_pickle=False) as d:
        res = {k: np.array(d[k]) for k in d.files}
    rows, cols = np.tril_indices(ORBITALS)
    res["rows"] = rows
    res["cols"] = cols
    res["mu"] = np.where(rows == cols, 1.0, math.sqrt(2.0))
    res["beta_1"] = float(res["beta_1"])
    res["ecore"] = float(res["ecore"])
    res["frob_M2"] = float(res["frob_M2"])
    return res


def encode_givens_folded(U: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    V = U.astype(np.float64).copy()
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    A, _ = V.shape
    E = edges.shape[0]
    theta_pi = np.zeros((A, E), dtype=np.float64)
    inc_rms = np.zeros(E, dtype=np.float64)
    for idx in range(E - 1, -1, -1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        vp, vc = V[:, p].copy(), V[:, c].copy()
        r = np.hypot(vp, vc)
        inc_rms[idx] = float(np.sqrt(np.mean(r ** 2)))
        sgn = np.where(vp < 0.0, -1.0, 1.0)
        theta_pi[:, idx] = np.arctan2(sgn * vc, sgn * vp) / np.pi
        V[:, p] = sgn * r
        V[:, c] = 0.0
    return theta_pi, inc_rms


def quantize_words(theta_over_pi: np.ndarray, brot: int) -> np.ndarray:
    scale = 1 << (brot - 1)
    mask = (1 << brot) - 1
    return np.rint(theta_over_pi * scale).astype(np.int64) & mask


def eval_e2_L500(U_2b: np.ndarray, w_rbc: np.ndarray, meta: dict) -> float:
    R, B, C = w_rbc.shape
    rows, cols, mu, L500 = meta["rows"], meta["cols"], meta["mu"], meta["L500"]
    U_n = U_2b / np.linalg.norm(U_2b, axis=2, keepdims=True)
    Y = np.empty((R * C, len(rows)), dtype=np.float64)
    for r in range(R):
        P_r = (U_n[r][:, rows] * U_n[r][:, cols]) * mu[None, :]
        Y[r * C : (r + 1) * C] = w_rbc[r].T @ P_r
    G = Y @ Y.T
    YL = Y @ L500
    err2_sq = float(np.sum(G * G) - 2.0 * np.sum(YL * YL) + meta["frob_M2"])
    return math.sqrt(max(err2_sq, 0.0))


def compute_consistent_e1(U_2b_q: np.ndarray, w_rbc: np.ndarray, W_rc: np.ndarray, edges: np.ndarray, brot: int, meta: dict, polish: bool = False) -> float:
    """Exact verify.py-consistent e1: builds h1_prime from decoded U_2b_q, encodes its exact eigenvectors at `brot`."""
    U2 = U_2b_q / np.linalg.norm(U_2b_q, axis=2, keepdims=True)
    W_eff = np.einsum("rc,rbc->rb", W_rc, w_rbc)
    WX = np.einsum("rb,rbp,rbq->pq", W_eff, U2, U2)
    h1_p = meta["h1_thc"] - 0.5 * ELECTRONS * meta["S"] + meta["beta_1"] * np.eye(ORBITALS) - WX
    evals, evecs = np.linalg.eigh(h1_p)
    theta1, _ = encode_givens_folded(evecs.T, edges)
    w1 = quantize_words(theta1, brot)
    scale = 1 << (brot - 1)
    mask = (1 << brot) - 1

    if polish:
        # 2-pass coordinate +/-1 polish per row maximizing |dot(v_q, evec)|
        for r_idx in range(ORBITALS):
            target_v = evecs[:, r_idx]
            cur_w = w1[r_idx].copy()
            for _ in range(2):
                for ei in range(ORBITALS - 1):
                    orig = cur_w[ei]
                    best_val = orig
                    # evaluate orig, -1, +1
                    best_ov = -1.0
                    for delta in (0, -1, 1):
                        cand = (orig + delta) & mask
                        cur_w[ei] = cand
                        v = np.zeros(ORBITALS, dtype=np.float64)
                        v[0] = 1.0
                        for ej, (p, c) in enumerate(edges):
                            th = math.pi * cur_w[ej] / scale
                            ct, st = math.cos(th), math.sin(th)
                            vp, vc = v[p], v[c]
                            v[p] = ct * vp - st * vc
                            v[c] = st * vp + ct * vc
                        ov = abs(float(np.dot(v, target_v)))
                        if ov > best_ov:
                            best_ov = ov
                            best_val = cand
                    cur_w[ei] = best_val
            w1[r_idx] = cur_w

    u1_q = reconstruct_u_vectors(w1 / scale, edges)
    ov = np.abs(u1_q @ evecs)
    ri, ci = linear_sum_assignment(-ov)
    matched = np.empty_like(evals)
    matched[ri] = evals[ci]
    h1_q = np.einsum("j,jp,jq->pq", matched, u1_q, u1_q)
    return float(np.linalg.norm(h1_q - h1_p))


def refit_w_closed_form(U_2b_q: np.ndarray, U_2b_ref: np.ndarray, w_ref: np.ndarray, meta: dict, ridge: float = 1e-5) -> np.ndarray:
    R, B, C = w_ref.shape
    rows, cols, mu = meta["rows"], meta["cols"], meta["mu"]
    U_q = U_2b_q / np.linalg.norm(U_2b_q, axis=2, keepdims=True)
    U_r = U_2b_ref / np.linalg.norm(U_2b_ref, axis=2, keepdims=True)
    w_new = np.empty_like(w_ref)
    for r in range(R):
        P_r = (U_r[r][:, rows] * U_r[r][:, cols]) * mu[None, :]
        Y_target = w_ref[r].T @ P_r
        P_q = (U_q[r][:, rows] * U_q[r][:, cols]) * mu[None, :]
        w_new[r] = np.linalg.solve(P_q @ P_q.T + ridge * np.eye(B), P_q @ Y_target.T)
    return w_new


def refit_w_global_als(U_2b_q: np.ndarray, w_init: np.ndarray, meta: dict, n_iters: int = 5) -> np.ndarray:
    R, B, C = w_init.shape
    rows, cols, mu, L500 = meta["rows"], meta["cols"], meta["mu"], meta["L500"]
    U_q = U_2b_q / np.linalg.norm(U_2b_q, axis=2, keepdims=True)
    # Process in float32 for Q_r storage to stay super lean (< 20 MB)!
    Q_list, Rinv_list, Y_list, QMQ = [], [], [], []
    for r in range(R):
        P_q = (U_q[r][:, rows] * U_q[r][:, cols]) * mu[None, :]
        Q_r, R_tri = np.linalg.qr(P_q.T, mode="reduced")
        Q_list.append(Q_r.astype(np.float32))
        Rinv_list.append(np.linalg.pinv(R_tri, rcond=1e-5))
        Y_list.append((w_init[r].T @ P_q).astype(np.float32))
        QL = Q_r.T @ L500
        QMQ.append(QL @ QL.T)
        del P_q, Q_r
    Y_all = np.vstack(Y_list)
    del Y_list
    w_cur = w_init.copy()
    for _ in range(n_iters):
        for r in range(R):
            Q_r = Q_list[r]
            YQ_all = (Y_all @ Q_r).astype(np.float64)
            YrQ = YQ_all[r * C : (r + 1) * C]
            A_r = QMQ[r] - (YQ_all.T @ YQ_all) + (YrQ.T @ YrQ)
            A_r = 0.5 * (A_r + A_r.T)
            ev, evec = np.linalg.eigh(A_r)
            idx = np.argsort(ev)[::-1][:C]
            pos = np.maximum(ev[idx], 0.0)
            Z = (evec[:, idx] * np.sqrt(pos)[None, :]).T
            W_r = Rinv_list[r] @ Z.T
            w_cur[r] = W_r
            Y_all[r * C : (r + 1) * C] = (Z @ Q_r.T).astype(np.float32)
    return w_cur


def build_trees(U_all: np.ndarray, base_edges: np.ndarray) -> dict[str, np.ndarray]:
    n = ORBITALS
    trees = {"base_provided": base_edges.copy()}
    trees["path"] = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.int64)
    trees["star_0"] = np.array([[0, i] for i in range(1, n)], dtype=np.int64)
    trees["balanced_binary"] = np.array([[(i - 1) // 2, i] for i in range(1, n)], dtype=np.int64)
    Un = U_all / np.linalg.norm(U_all, axis=1, keepdims=True)
    corr = (np.abs(Un).T @ np.abs(Un)) / Un.shape[0]
    np.fill_diagonal(corr, -1.0)
    visited = {0}
    mst_e = []
    for _ in range(n - 1):
        best_w, best_pair = -1.0, (0, 1)
        for u in visited:
            for v in range(n):
                if v not in visited and corr[u, v] > best_w:
                    best_w, best_pair = corr[u, v], (u, v)
        mst_e.append(best_pair)
        visited.add(best_pair[1])
    trees["max_corr_mst"] = np.array(mst_e, dtype=np.int64)
    orb_rms = np.sqrt(np.mean(Un ** 2, axis=0))
    order = [0] + sorted(range(1, n), key=lambda i: -orb_rms[i])
    trees["energy_binary"] = np.array([[order[(pos - 1) // 2], order[pos]] for pos in range(1, n)], dtype=np.int64)
    return trees


def analyze_walsh_and_ordering(words: np.ndarray, brot: int, R: int, B: int, label: str) -> dict:
    A, E = words.shape
    sel = (A - 1).bit_length()
    Npad = 1 << sel
    half = 1 << (brot - 1)
    ang_s = words.astype(np.float64)
    ang_s = np.where(ang_s >= half, ang_s - (1 << brot), ang_s)

    def nn_order(sub: np.ndarray) -> np.ndarray:
        rem = list(range(sub.shape[0]))
        cur = rem.pop(0)
        ord_idx = [cur]
        while rem:
            diffs = np.sum((sub[rem] - sub[cur]) ** 2, axis=1)
            cur = rem.pop(int(np.argmin(diffs)))
            ord_idx.append(cur)
        return np.array(ord_idx, dtype=np.int64)

    perm = np.arange(A)
    perm[:ORBITALS] = nn_order(ang_s[:ORBITALS])
    for r in range(R):
        s0 = ORBITALS + r * B
        perm[s0 : s0 + B] = s0 + nn_order(ang_s[s0 : s0 + B])

    res = {}
    for name, W_use in [("original", words), ("nn_path", words[perm])]:
        adj_xor = W_use[:-1] ^ W_use[1:]
        bit_flips = sum(int(np.sum((adj_xor >> b) & 1)) for b in range(brot)) / (adj_xor.size * brot)
        ang_pad = np.zeros((Npad, E), dtype=np.float64)
        au = W_use.astype(np.float64)
        ang_pad[:A] = np.where(au >= half, au - (1 << brot), au)
        fw = ang_pad.copy()
        h = 1
        while h < Npad:
            fw = fw.reshape(-1, 2, h, E)
            a0, a1 = fw[:, 0].copy(), fw[:, 1].copy()
            fw[:, 0] = a0 + a1
            fw[:, 1] = a0 - a1
            fw = fw.reshape(Npad, E)
            h <<= 1
        fw /= math.sqrt(Npad)
        pop = np.array([bin(k).count("1") for k in range(Npad)], dtype=np.int64)
        tot_e = float(np.sum(fw ** 2))
        e_deg = {f"deg<={d}": round(float(np.sum(fw[pop <= d] ** 2)) / tot_e, 4) for d in (1, 2, 3, 4)}
        freq_e = np.sort(np.sum(fw ** 2, axis=1))[::-1]
        e_top = {f"top{k}": round(float(np.sum(freq_e[:k])) / tot_e, 4) for k in (64, 128, 256, 512)}
        res[name] = {"adj_bit_flip_rate": round(bit_flips, 4), "walsh_deg_energy": e_deg, "walsh_topK_energy": e_top}
        print(f"  [{label} | {name:8s}] adj_flip={bit_flips:.4f} | Walsh deg<=2:{e_deg['deg<=2']:.3f} deg<=3:{e_deg['deg<=3']:.3f} | top128:{e_top['top128']:.3f} top256:{e_top['top256']:.3f}")
    return res


def main() -> None:
    meta = load_L500()
    print(f"Loaded L500 cache (peak RSS {peak_rss_mb():.1f} MB)")

    # 1. CONTINUOUS BASELINE (sample_submission 65,60,60): TRUE brot=8,7,6,5 + TREE TOPOLOGY FLOOR!
    print("\n=== 1. CONTINUOUS FeMoCo BASELINE (65,60,60): TRUE TREE TOPOLOGY & brot=8,7,6,5 FLOOR ===")
    with np.load(SAMPLE_NPZ, allow_pickle=False) as sd:
        us = np.array(sd["U"], dtype=np.float64)
        ws = np.array(sd["W"], dtype=np.float64)
        h2is = np.array(sd["H2_I"], dtype=np.float64)
        edgess = np.array(sd["tree_edges"], dtype=np.int64)
    Ws = h2is - np.sum(ws, axis=1)
    us_n = us / np.linalg.norm(us, axis=2, keepdims=True)
    e2_s_cont = eval_e2_L500(us_n, ws, meta) * 1e3
    print(f"  Sample (65,60,60) continuous e2 (L500) = {e2_s_cont:.4f} mHa")

    trees_s = build_trees(us_n.reshape(-1, ORBITALS), edgess)
    sample_tree_res = {}
    for tname, edges in trees_s.items():
        theta_s, inc_rms = encode_givens_folded(us_n.reshape(-1, ORBITALS), edges)
        grad = float(np.max(inc_rms) / max(np.min(inc_rms), 1e-12))
        print(f"\n  Tree [{tname:15s}]: incoming_rms min={np.min(inc_rms):.4f}, med={np.median(inc_rms):.4f}, max={np.max(inc_rms):.4f} ({grad:.2f}x)")
        sample_tree_res[tname] = {"inc_rms_med": round(float(np.median(inc_rms)), 4), "inc_rms_ratio": round(grad, 2), "brots": {}}
        for brot in (8, 7, 6, 5):
            words = quantize_words(theta_s, brot)
            u2_q = reconstruct_u_vectors(words / (1 << (brot - 1)), edges).reshape(us.shape)
            e2_n = eval_e2_L500(u2_q, ws, meta) * 1e3
            w_rf = refit_w_closed_form(u2_q, us_n, ws, meta, ridge=1e-5)
            e2_rf = eval_e2_L500(u2_q, w_rf, meta) * 1e3
            e1_c = compute_consistent_e1(u2_q, w_rf, Ws, edges, brot, meta, polish=False) * 1e3
            sample_tree_res[tname]["brots"][str(brot)] = {
                "e1_consistent_mHa": round(e1_c, 2), "e2_naive_mHa": round(e2_n, 2), "e2_wrefit_mHa": round(e2_rf, 2)
            }
            print(f"    brot={brot}: consistent e1={e1_c:6.2f} mHa | naive e2={e2_n:6.2f} mHa | W-refit e2={e2_rf:6.2f} mHa")

    # 2. ONE-BODY e1 EXACT POLISHED FLOOR AT brot=7, 6, 5 ON #48!
    with zipfile.ZipFile(WAVE12_BEST_ZIP) as zf:
        raw_npz = zf.read("submission.npz")
    with np.load(io.BytesIO(raw_npz), allow_pickle=False) as d:
        u48 = np.array(d["U"], dtype=np.float64)
        w48 = np.array(d["W"], dtype=np.float64)
        h2i48 = np.array(d["H2_I"], dtype=np.float64)
        edges48 = np.array(d["tree_edges"], dtype=np.int64)
    W48 = h2i48 - np.sum(w48, axis=1)
    R48, B48, C48 = w48.shape
    u48_n = u48 / np.linalg.norm(u48, axis=2, keepdims=True)
    e2_48_chk = eval_e2_L500(u48_n, w48, meta) * 1e3
    print(f"\n=== 2. #48 (13,127,32) CHECK (L500 e2={e2_48_chk:.4f} vs exact 19.9370 mHa) & ONE-BODY e1 POLISH AT brot=7,6,5 ===")
    e1_pol_res = {}
    for brot in (7, 6, 5):
        e1_raw = compute_consistent_e1(u48_n, w48, W48, edges48, brot, meta, polish=False) * 1e3
        e1_pol = compute_consistent_e1(u48_n, w48, W48, edges48, brot, meta, polish=True) * 1e3
        e1_pol_res[str(brot)] = {"e1_naive_mHa": round(e1_raw, 3), "e1_2pass_polish_mHa": round(e1_pol, 3)}
        print(f"  #48 1-body brot={brot}: consistent naive e1={e1_raw:6.2f} mHa -> 2-pass +/-1 polish e1={e1_pol:6.2f} mHa")

    # 3. GLOBAL ALS W-REFIT AT brot=7, 6, 5 ON #48 (base tree) + SAMPLE (base tree)!
    print("\n=== 3. #48 (13,127,32) brot=7,6,5 GLOBAL ALS W-REFIT ON BASE TREE ===")
    W_eff48 = np.einsum("rc,rbc->rb", W48, w48)
    WX48 = np.einsum("rb,rbp,rbq->pq", W_eff48, u48_n, u48_n)
    h1_p48 = meta["h1_thc"] - 0.5 * ELECTRONS * meta["S"] + meta["beta_1"] * np.eye(ORBITALS) - WX48
    _, evecs48 = np.linalg.eigh(h1_p48)
    u48_all = np.vstack([evecs48.T, u48_n.reshape(-1, ORBITALS)])
    theta48, _ = encode_givens_folded(u48_all, edges48)
    b48_res = {}
    for brot in (7, 6, 5):
        w_q = quantize_words(theta48, brot)
        u_dec = reconstruct_u_vectors(w_q / (1 << (brot - 1)), edges48)
        u2_q = u_dec[ORBITALS:].reshape(R48, B48, ORBITALS)
        e2_n = eval_e2_L500(u2_q, w48, meta) * 1e3
        w_rf = refit_w_closed_form(u2_q, u48_n, w48, meta, ridge=1e-5)
        e2_rf = eval_e2_L500(u2_q, w_rf, meta) * 1e3
        w_als = refit_w_global_als(u2_q, w_rf, meta, n_iters=5)
        e2_als = eval_e2_L500(u2_q, w_als, meta) * 1e3
        b48_res[str(brot)] = {"e2_naive": round(e2_n, 2), "e2_wrefit": round(e2_rf, 2), "e2_global_als": round(e2_als, 2)}
        print(f"  #48 brot={brot}: naive e2={e2_n:6.2f} mHa | W-refit={e2_rf:6.2f} mHa | global_ALS={e2_als:6.2f} mHa")

    # 4. WALSH SPECTRUM & ROW ORDERING ON #48
    print("\n=== 4. WALSH DEGREE & ROW-ORDERING STRUCTURE ON #48 ===")
    w48_b7 = quantize_words(theta48, 7)
    w48_b6 = quantize_words(theta48, 6)
    gf2_b7 = analyze_walsh_and_ordering(w48_b7, 7, R48, B48, "#48-b7")
    gf2_b6 = analyze_walsh_and_ordering(w48_b6, 6, R48, B48, "#48-b6")

    # 5. BATCH CODEBOOK VQ TEST (M=32, 64, 128, 256) ON #48!
    print("\n=== 5. BATCH-LEVEL CODEBOOK VQ TEST (J=5, M=32/64/128/256 CODEWORDS/BATCH) ON #48 ===")
    vq_results = {}
    rng = np.random.default_rng(7)
    for M_cb in [32, 64, 128, 256]:
        theta_vq = theta48.copy()
        for k in range(15):
            X = theta48[:, 5 * k : 5 * (k + 1)]
            cent = X[rng.choice(X.shape[0], size=M_cb, replace=False)].copy()
            for _ in range(10):
                d2 = np.sum((X[:, None, :] - cent[None, :, :]) ** 2, axis=2)
                lbl = np.argmin(d2, axis=1)
                for m_i in range(M_cb):
                    sel_m = (lbl == m_i)
                    if np.any(sel_m):
                        cent[m_i] = np.mean(X[sel_m], axis=0)
            theta_vq[:, 5 * k : 5 * (k + 1)] = cent[lbl]
        w_vq = quantize_words(theta_vq, 7)
        u2_vq = reconstruct_u_vectors(w_vq / 64.0, edges48)[ORBITALS:].reshape(R48, B48, ORBITALS)
        e2_vq_raw = eval_e2_L500(u2_vq, w48, meta) * 1e3
        w_vq_rf = refit_w_closed_form(u2_vq, u48_n, w48, meta, ridge=1e-5)
        e2_vq_rf = eval_e2_L500(u2_vq, w_vq_rf, meta) * 1e3
        vq_results[str(M_cb)] = {"e2_raw_mHa": round(e2_vq_raw, 2), "e2_wrefit_mHa": round(e2_vq_rf, 2)}
        print(f"  Codebook M={M_cb:>3} ({int(math.log2(M_cb))}-bit/batch): raw e2={e2_vq_raw:7.2f} mHa | W-refit e2={e2_vq_rf:7.2f} mHa")

    peak_mb = peak_rss_mb()
    print(f"\nPeak OS Working Set RAM: {peak_mb:.1f} MB")
    OUT_JSON.write_text(json.dumps({
        "sample_tree_and_brot": sample_tree_res,
        "one_body_e1_polish_48": e1_pol_res,
        "brot_global_als_48": b48_res,
        "walsh_b7": gf2_b7, "walsh_b6": gf2_b6,
        "batch_codebook_vq": vq_results,
        "peak_ram_mb": round(peak_mb, 2),
    }, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
