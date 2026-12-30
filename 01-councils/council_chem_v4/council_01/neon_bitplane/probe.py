# SPDX-License-Identifier: Apache-2.0
import hashlib
import sys
import time
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra import dfthc_math as dm

CACHE_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v4_council\council_01\chair\femoco_ref_cache.npz")
BASE42_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra85_omega_coupled_cotrain\submission_base_11_127_42.npz")
BASE37_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra85_omega_coupled_cotrain\submission_base_11_127_37.npz")

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load_cache_slim():
    keys = ["orbitals", "electrons", "ecore", "energy_upper", "oei", "h1_thc", "S", "beta_1",
            "tril_i", "tril_j", "w_pair", "M_shifted", "fcidump_sha256"]
    with np.load(CACHE_PATH, allow_pickle=False) as z:
        d = {k: z[k] for k in keys}
    d["diff_buf"] = np.empty_like(d["M_shifted"])
    return d

def fast_eval_words(words, W, offsets, tree_edges, cache, check_exact_lam=False):
    u_all = dm.reconstruct_u_vectors(words.astype(np.float64) / 64.0, tree_edges)
    u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
    one_u, u_b_rho = dm.split_u_vectors(u_all, W)
    X_rho_c = dm.reconstruct_x(u_b_rho, W)
    X_rho_c = np.tril(X_rho_c) + np.swapaxes(np.tril(X_rho_c, k=-1), -1, -2)

    tril_i = cache["tril_i"]
    tril_j = cache["tril_j"]
    w_pair = cache["w_pair"]
    Y = (X_rho_c[:, :, tril_i, tril_j] * w_pair[None, None, :]).reshape(-1, len(tril_i))
    buf = cache["diff_buf"]
    np.matmul(Y.T, Y, out=buf)
    buf -= cache["M_shifted"]
    error_2 = float(np.linalg.norm(buf))

    h1_thc = cache["h1_thc"]
    S = cache["S"]
    beta_1 = float(cache["beta_1"])
    electrons = int(cache["electrons"])
    h1_prime = dm.build_h1_prime(h1_thc, S, beta_1, electrons, offsets, X_rho_c)
    eigenvalues = np.linalg.eigvalsh(h1_prime)
    error_1 = dm.h1_thc_reconstruction_error(one_u, h1_thc, S, beta_1, electrons, offsets, X_rho_c)
    lam_h1 = float(np.sum(np.abs(eigenvalues)))
    Lambda = lam_h1 + dm.lambda_h2(W, offsets)
    E_SOS = float(
        float(cache["ecore"])
        - electrons * beta_1
        - (lam_h1 - float(np.sum(eigenvalues)))
        - 0.5 * float(np.sum(offsets ** 2))
    )
    E_gap = float(float(cache["energy_upper"]) - E_SOS)
    gap_in_domain = 0.0 < E_gap <= 2.0 * Lambda
    lambda_eff = float(np.sqrt(E_gap * (2.0 * Lambda - E_gap))) if gap_in_domain else float("nan")
    if check_exact_lam and gap_in_domain:
        ex = dm._exact_lambda_eff(eigenvalues, W, offsets, beta_1, float(cache["ecore"]), electrons, float(cache["energy_upper"]))
        assert ex is not None and abs(ex - lambda_eff) / ex < 1e-6
    return dict(error_1=error_1, error_2=error_2, Lambda=Lambda, E_SOS=E_SOS, E_gap=E_gap, lambda_eff=lambda_eff)

def replant(q, tree, gauge):
    w = np.asarray(q, dtype=np.int64).copy()
    g = np.asarray(gauge, dtype=np.int64)
    state = np.zeros((len(w), w.shape[1] + 1), dtype=np.int64)
    for k in range(w.shape[1] - 1, -1, -1):
        i, j = tree[k]
        v = (w[:, k] * (1 - 2 * (state[:, i] ^ state[:, j]))) % 128
        flip = (v >> 6) ^ ((v >> 5) & 1) ^ g[:, k % 5]
        state[:, i] ^= flip
        w[:, k] = v ^ (flip << 6)
    return w.astype(np.uint8)

def make_m16_gauge(n, seed=6174):
    rng = np.random.default_rng(seed)
    nb = (n + 15) // 16
    gb = rng.integers(0, 2, (nb, 5), dtype=np.int64)
    return np.repeat(gb, 16, axis=0)[:n]

def signed6(q):
    return ((np.asarray(q, dtype=np.int64) + 32) % 64) - 32

def physical6(x, gauge):
    x = np.asarray(x, dtype=np.int64) & 63
    g = np.asarray(gauge, dtype=np.int64)
    return (x | (((x >> 5) ^ g) << 6)).astype(np.uint8)

def bin_to_gray(x):
    x = np.asarray(x, dtype=np.int64)
    return x ^ (x >> 1)

def gray_to_bin(g, nbits):
    x = np.asarray(g, dtype=np.int64).copy()
    shift = 1
    while shift < nbits:
        x ^= (x >> shift)
        shift <<= 1
    return x

def signed_to_sm6(s):
    s = np.asarray(s, dtype=np.int64)
    return np.where(s >= 0, s, np.where(s == -32, 32, 32 | (-s)))

def sm6_to_signed(sm):
    sm = np.asarray(sm, dtype=np.int64)
    sign = (sm >> 5) & 1
    mag = sm & 31
    return np.where(sign == 0, mag, np.where(mag == 0, -32, -mag))

def curvature(q, edges, W, one_values):
    w = np.asarray(W, float)
    q = np.asarray(q, float)
    r, b, c = w.shape
    n = q.shape[1] + 1
    edges = np.asarray(edges, int)
    co = np.cos(q * (np.pi / 64.0))
    si = np.sin(q * (np.pi / 64.0))
    u = np.zeros((len(q), n))
    u[:, 0] = 1.0
    amp = np.empty_like(q)
    for k, (i, j) in enumerate(edges):
        amp[:, k] = u[:, i]
        u[:, j] = amp[:, k] * si[:, k]
        u[:, i] = amp[:, k] * co[:, k]
    H = np.empty_like(q)
    H[:n] = 2.0 * (np.asarray(one_values)[:, None] * amp[:n]) ** 2
    v = u[n:].reshape(r, b, n)
    K = v @ v.transpose(0, 2, 1)
    a = w @ w.transpose(0, 2, 1)
    mass = np.einsum("rij,rij->ri", a @ (K ** 2), a).ravel()
    z = ((a * K) @ v).reshape(-1, n)
    for k in range(n - 2, -1, -1):
        i, j = edges[k]
        jac = co[n:, k] * z[:, j] - si[n:, k] * z[:, i]
        H[n:, k] = (4.0 * mass + 8.0 * jac ** 2) * amp[n:, k] ** 2
        z[:, i] = co[n:, k] * z[:, i] + si[n:, k] * z[:, j]
    return np.maximum(H, 0.0) * (np.pi / 64.0) ** 2

def get_H(q, edges, W, offsets, cache):
    u_all = dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges)
    u_all /= np.linalg.norm(u_all, axis=1, keepdims=True)
    one_u, u_b_rho = dm.split_u_vectors(u_all, W)
    X_rho_c = dm.reconstruct_x(u_b_rho, W)
    X_rho_c = np.tril(X_rho_c) + np.swapaxes(np.tril(X_rho_c, k=-1), -1, -2)
    h1p = dm.build_h1_prime(cache["h1_thc"], cache["S"], float(cache["beta_1"]), int(cache["electrons"]), offsets, X_rho_c)
    ev, V = np.linalg.eigh(h1p)
    ri, ci = linear_sum_assignment(-np.abs(one_u @ V))
    matched_ev = np.empty_like(ev)
    matched_ev[ri] = ev[ci]
    return curvature(q, edges, W, matched_ev)

def commuting_soft_order(edges, H):
    """Exact commuting topological reorder of tree_edges placing lowest-stiffness edges last.
    Two edges commute iff they share no vertices; an edge can be scheduled whenever its parent
    has already been visited (all edges with parent on path from 0 to it are already scheduled).
    Wait: a vertex v is ready once the unique edge creating v (child == v) has been scheduled!
    Vertex 0 is ready initially. Greedy: at each step pick the ready edge with HIGHEST total curvature H!"""
    N_e = len(edges)
    # Verify exact commuting condition: we can pick ANY edge whose parent is already visited AND
    # whose child is not yet visited — WAIT! Does reordering two edges sharing the SAME parent commute?
    # NO! (p, c1) then (p, c2) rotates p before (p, c2), so they DO NOT commute!
    # The exact partial order (DAG) of Givens edges: edge k must come BEFORE edge m if
    # edges[k] and edges[m] share ANY vertex (parent or child)!
    # So we compute the exact dependency DAG: edge k -> edge m for k < m whenever {p_k, c_k} ∩ {p_m, c_m} != ∅!
    adj = [[] for _ in range(N_e)]
    indeg = [0] * N_e
    for k in range(N_e):
        vk = {int(edges[k, 0]), int(edges[k, 1])}
        for m in range(k + 1, N_e):
            if int(edges[m, 0]) in vk or int(edges[m, 1]) in vk:
                adj[k].append(m)
                indeg[m] += 1
    # Priority of edge k: total stiffness (weighted: H2 + 0.15*H1)
    score = H[76:].sum(axis=0) + 0.15 * H[:76].sum(axis=0)
    # Also compute max-stiffness in its future cone (so we don't block heavy descendants!)
    cone = score.copy()
    for k in range(N_e - 1, -1, -1):
        for m in adj[k]:
            if cone[m] > cone[k]:
                cone[k] = cone[m]
    ready = [k for k in range(N_e) if indeg[k] == 0]
    order = []
    while ready:
        # Pick highest (cone, score) first so softest commuting leaves go to the VERY END!
        ready.sort(key=lambda k: (cone[k], score[k]), reverse=True)
        cur = ready.pop(0)
        order.append(cur)
        for m in adj[cur]:
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
    assert len(order) == N_e
    return np.array(order, dtype=np.int64)

def main():
    t0 = time.monotonic()
    cache = load_cache_slim()
    print(f"Slim cache loaded in {time.monotonic()-t0:.3f}s", flush=True)

    for label, path in [("42", BASE42_PATH), ("37", BASE37_PATH)]:
        with np.load(path, allow_pickle=False) as z:
            q = z["angle_words"].astype(np.int64)
            W = z["W"].astype(np.float64)
            offsets = (z["H2_I"] - W.sum(axis=1)).astype(np.float64)
            edges = z["tree_edges"].astype(np.int64)
        r = fast_eval_words(q, W, offsets, edges, cache, check_exact_lam=True)
        print(f"Base {label} ({sha256(path)[:16]}): e1={r['error_1']*1e3:.6f} e2={r['error_2']*1e3:.6f} lam={r['lambda_eff']:.9f}", flush=True)

        GA = make_m16_gauge(len(q), 6174)
        q_g = replant(q, edges, GA)
        H = get_H(q_g, edges, W, offsets, cache)

        # Verify commuting soft-tail topological reorder!
        perm_cols = commuting_soft_order(edges, H)
        edges_r = edges[perm_cols]
        q_r = replant(q_g[:, perm_cols], edges_r, GA)
        r_r = fast_eval_words(q_r, W, offsets, edges_r, cache)
        H_r = get_H(q_r, edges_r, W, offsets, cache)
        print(f"  Commuting soft-order: e1={r_r['error_1']*1e3:.6f} e2={r_r['error_2']*1e3:.6f} (exact invariance check!)", flush=True)

        if label == "42":
            print("\n=== PER-BATCH CURVATURE MASS H (ORIG vs SOFT-REORDER) & ENTROPY (11/127/42) ===", flush=True)
            H2_tot = H[76:].sum()
            H1_tot = H[:76].sum()
            for k in range(15):
                blk = q_g[:, 5*k:5*k+5].astype(np.int64)
                s = signed6(blk)
                x = blk & 63
                g = bin_to_gray(x)
                h2k = H[76:, 5*k:5*k+5].sum()
                h2r = H_r[76:, 5*k:5*k+5].sum()
                def ent(arr):
                    out = []
                    for b in range(6):
                        p = float(np.mean((arr >> b) & 1))
                        h = 0.0 if p in (0.0, 1.0) else -(p*np.log2(p)+(1-p)*np.log2(1-p))
                        out.append(h)
                    return out
                eb, eg = ent(x), ent(g)
                print(f"  B{k:02d}: H2_orig={100*h2k/H2_tot:5.2f}% H2_reord={100*h2r/H2_tot:5.2f}% "
                      f"|s|_med={np.median(np.abs(s)):4.1f} p90={np.percentile(np.abs(s),90):4.1f} "
                      f"H_bin=[{' '.join(f'{v:.2f}' for v in eb)}] H_gray=[{' '.join(f'{v:.2f}' for v in eg)}]", flush=True)

            # Per-bit-plane sensitivity across ALL 15 batches B0..B14 (using 50% random flip on each bit-plane b)
            rng = np.random.default_rng(12345)
            mask50 = rng.integers(0, 2, (len(q_g), 5), dtype=np.int64)
            print("\n=== PER-BIT-PLANE 50%-FLIP SENSITIVITY (e2 mHa, base=17.304) ===", flush=True)
            for enc_name in ["raw_bin7", "raw_gray7", "pg_bin6", "pg_gray6", "pg_sm6"]:
                nbits = 7 if enc_name.endswith("7") else 6
                print(f"\n--- {enc_name} ---", flush=True)
                print("  Scope   | " + " ".join(f"    b{b:d}   " for b in range(nbits)), flush=True)
                for scope_name, batches in [("B0", [0]), ("B2", [2]), ("B3", [3]), ("B7", [7]), ("B11", [11]), ("B14", [14]), ("B3..B14", list(range(3, 15)))]:
                    vals = []
                    for b in range(nbits):
                        qt = q_g.copy()
                        for k in batches:
                            blk = qt[:, 5*k:5*k+5].astype(np.int64)
                            if enc_name == "raw_bin7":
                                blk ^= (mask50 << b)
                                qt[:, 5*k:5*k+5] = (blk & 127).astype(np.uint8)
                            elif enc_name == "raw_gray7":
                                g = bin_to_gray(blk)
                                g ^= (mask50 << b)
                                qt[:, 5*k:5*k+5] = (gray_to_bin(g, 7) & 127).astype(np.uint8)
                            elif enc_name == "pg_bin6":
                                x = blk & 63
                                x ^= (mask50 << b)
                                qt[:, 5*k:5*k+5] = physical6(x, GA)
                            elif enc_name == "pg_gray6":
                                x = blk & 63
                                g = bin_to_gray(x)
                                g ^= (mask50 << b)
                                qt[:, 5*k:5*k+5] = physical6(gray_to_bin(g, 6), GA)
                            elif enc_name == "pg_sm6":
                                sm = signed_to_sm6(signed6(blk))
                                sm ^= (mask50 << b)
                                x = sm6_to_signed(sm) & 63
                                qt[:, 5*k:5*k+5] = physical6(x, GA)
                        res = fast_eval_words(qt, W, offsets, edges, cache)
                        vals.append(res["error_2"] * 1000.0)
                    print(f"  {scope_name:7s} | " + " ".join(f"{v:9.3f}" for v in vals), flush=True)

        # ZERO-REFIT LSB BANK-CONSTANT SWEEP on BOTH original and commuting soft-reordered trees!
        nb = (len(q_g) + 15) // 16
        for chart_name, q_use, e_use, H_use in [("orig", q_g, edges, H), ("soft_reord", q_r, edges_r, H_r)]:
            print(f"\n=== ZERO-REFIT LSB BANK-CONSTANT ({label}, {chart_name}) ===", flush=True)
            for k_lsb in [1, 2, 3]:
                step_m = 1 << k_lsb
                for locks in [2, 4, 6, 8, 10, 12]:
                    head_b = 14 - locks
                    qt_shr = q_use.copy()
                    qt_anc = q_use.copy()
                    # Also test NO-MSB-REROUNDING (naive bit truncation of b0..b_{k-1} to bank majority!) to show why MSB re-rounding matters!
                    qt_norr = q_use.copy()
                    for lane in range(5):
                        cols = [5*b + lane for b in range(head_b, 15)]
                        s_sub = signed6(q_use[:, cols])
                        w_sub = H_use[:, cols].copy()
                        w_sub[:76] *= 0.15
                        for bnk in range(nb):
                            sl = slice(16*bnk, min(16*(bnk+1), len(q_use)))
                            s_b = s_sub[sl]
                            w_b = w_sub[sl]
                            # (B) shared H(h) WITH nearest-grid MSB re-rounding
                            best_cost, best_S = 1e30, None
                            best_norr_cost, best_S_norr = 1e30, None
                            for c in range(step_m):
                                k_q = np.rint((s_b - c) / step_m).astype(np.int64)
                                sp = k_q * step_m + c
                                sp = np.where(sp > 31, sp - step_m, np.where(sp < -32, sp + step_m, sp))
                                cost = float(np.sum(w_b * (sp - s_b) ** 2))
                                if cost < best_cost:
                                    best_cost = cost; best_S = sp
                                # No MSB re-rounding: just replace low k_lsb bits of x = s & 63
                                sp_nr = signed6(((s_b & 63) & ~(step_m - 1)) | c)
                                c_nr = float(np.sum(w_b * (sp_nr - s_b) ** 2))
                                if c_nr < best_norr_cost:
                                    best_norr_cost = c_nr; best_S_norr = sp_nr
                            for d_i, col in enumerate(cols):
                                qt_shr[sl, col] = physical6(best_S[:, d_i] & 63, GA[sl, lane])
                                qt_norr[sl, col] = physical6(best_S_norr[:, d_i] & 63, GA[sl, lane])
                            # (C) free per-row anchor A(a)
                            best_rc = np.full(len(s_b), 1e30)
                            best_rS = np.zeros_like(s_b)
                            for a_r in range(step_m):
                                k_q = np.rint((s_b - a_r) / step_m).astype(np.int64)
                                sp = k_q * step_m + a_r
                                sp = np.where(sp > 31, sp - step_m, np.where(sp < -32, sp + step_m, sp))
                                rc = np.sum(w_b * (sp - s_b) ** 2, axis=1)
                                take = rc < best_rc
                                best_rc[take] = rc[take]
                                best_rS[take] = sp[take]
                            for d_i, col in enumerate(cols):
                                qt_anc[sl, col] = physical6(best_rS[:, d_i] & 63, GA[sl, lane])
                    rB = fast_eval_words(qt_shr, W, offsets, e_use, cache)
                    rN = fast_eval_words(qt_norr, W, offsets, e_use, cache)
                    rC = fast_eval_words(qt_anc, W, offsets, e_use, cache)
                    print(f"  k_lsb={k_lsb} (m={30-5*k_lsb:2d},r={5*k_lsb:2d}) locks={locks:2d} | "
                          f"shr_H(rernd): {rB['error_1']*1e3:6.2f}/{rB['error_2']*1e3:6.2f} | "
                          f"shr_H(trunc): {rN['error_1']*1e3:6.2f}/{rN['error_2']*1e3:6.2f} | "
                          f"anc_A: {rC['error_1']*1e3:6.2f}/{rC['error_2']*1e3:6.2f} mHa", flush=True)

    print(f"Done in {time.monotonic()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    main()
