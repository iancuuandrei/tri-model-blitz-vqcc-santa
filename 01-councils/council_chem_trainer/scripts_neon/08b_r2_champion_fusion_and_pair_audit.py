"""Council #4 Round 2 (Neon) — Script 08b:
THE TRUE CHAMPION PIPELINE BENCHMARK + BUG-FREE FULL-COORDINATE ASTRA PAIR POLISH!

Tests the exact winning fusion discovered in Script 08:
  (1) On Fable's EXACT saved basin_S2_k0.01.npz (e_cont = 24.4186 mHa):
      - Fable SHL_scalar (K=80, inner=8)
      - + Opus #3 Second Pass (keep top 12% stiff, re-lock soft 88% with scalar SHL!)
      - + Astra FULL-coordinate (top-8 of 23 angles!) Compensated Rank-2 Pair Polish (monotonic!)
  (2) End-to-End Champion on S2(6,40,15) (75s continuous + K=80 SHL + Opus Pass-2 + Astra Full-Coord Pair Polish):
      - PolarQM -> Fable plbfgs (kappa=0.01) -> Fable SHL_scalar -> Opus Pass-2 -> Astra Pair Polish!
      - Directly tests whether the fused engine breaks <= 33-34 mHa (vs Fable's 36.06 mHa)!
  (3) End-to-End Champion on S2_sparse_8_30_11:
      - PolarQM + G_k Align -> Fable plbfgs -> Fable SHL_scalar -> Opus Pass-2 -> Astra Pair Polish!

CPU-only, <= 120 MB RAM, ~4 min total.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_fable")
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
import tlab as T
from importlib import import_module
m02 = import_module("02_quantization_arena_m24")
m04 = import_module("04_prebasin_geometry_flatness_and_homotopy_m24")
m08 = import_module("08_r2_clash1_m5_on_fable_converged_basin")

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
FABLE_CACHE = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_fable\cache")


def rss_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(pmc)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / (1024 * 1024), pmc.PeakWorkingSetSize / (1024 * 1024)


def astra_fullcoord_pair_polish_monotonic(md, ch, q_in, W_in, rounds=6, top_k=6, seed=42):
    """Bug-free, strictly monotonic full-coordinate (top_k angles -> 2*top_k moves per vector!)
    Astra compensated rank-2 single & disjoint-group pair polish (accepting uphill-partner pairs!)."""
    q = q_in.copy()
    W = W_in.copy()
    na = md.n - 1
    rng = np.random.default_rng(seed)
    occ = [[] for _ in range(md.N)]
    for r in range(md.R):
        for b in range(md.B):
            occ[int(md.tie[r, b])].append((r, b))
    occ_sets = [set(r for r, _ in occ[d]) for d in range(md.N)]
    total_singles = 0
    total_pairs = 0
    total_uphill = 0
    f_cur = float(md.f(ch.decode(q * ch.step)[0], W))

    for rd in range(rounds):
        U, _ = ch.decode(q * ch.step)
        Z = md.pack(U)
        P = Z[md.tie]
        Y3 = np.matmul(W.transpose(0, 2, 1), P)
        Y = Y3.reshape(md.R * md.C, md.npair)
        E = md.m - Y.T @ Y
        f_cur = float(np.sum(E * E))
        invG = np.array([np.linalg.inv(P[r] @ P[r].T + 1e-4 * np.eye(md.B)) for r in range(md.R)])

        perm = rng.permutation(md.N)
        pkt_sz = 16
        accepted_rd = 0
        for s0 in range(0, md.N, pkt_sz):
            seq = perm[s0:s0 + pkt_sz]
            if len(seq) < 2:
                continue
            th = q * ch.step
            _, J_ang, amp = ch.jac(th)
            A = md.carriers(W, Y)
            gZ = -4.0 * (A[seq] @ E)
            gU = md.pull(gZ, U[seq])
            slopes = np.einsum("dnk,dn->dk", J_ang[seq], gU)
            h_est = 4.0 * np.sum(A[seq] ** 2, axis=1, keepdims=True) * (amp[seq] ** 2)
            # Rank angles by predicted best +-1 gain!
            pred = (ch.step ** 2) * h_est - ch.step * np.abs(slopes)
            pred = np.where(np.abs(amp[seq]) < 1e-10, np.inf, pred)
            k_use = min(top_k, na)
            topk = np.argsort(pred, axis=1)[:, :k_use]
            L = 2 * k_use
            m_len = len(seq)
            cand = np.repeat(q[seq][:, None, :], L, axis=1)
            for ii in range(m_len):
                for kk in range(k_use):
                    cand[ii, 2 * kk, topk[ii, kk]] -= 1
                    cand[ii, 2 * kk + 1, topk[ii, kk]] += 1
            U_c, _ = ch.decode(cand.reshape(-1, na) * ch.step)
            dp_all = md.pack(U_c).reshape(m_len, L, md.npair) - Z[seq][:, None, :]

            M_c = m_len * L
            gains = np.full(M_c, np.inf, dtype=np.float64)
            cand_data = [None] * M_c
            for ii in range(m_len):
                d_id = int(seq[ii])
                for ll in range(L):
                    cid = ii * L + ll
                    dp = dp_all[ii, ll]
                    if float(dp @ dp) < 1e-18:
                        continue
                    ok = True
                    terms = []
                    for r, b in occ[d_id]:
                        coef = (dp @ P[r].T) @ invG[r]
                        den = 1.0 + float(coef[b])
                        if den <= 0.25:
                            ok = False
                            break
                        dd = (dp - coef @ P[r]) / den
                        w_rb = W[r, b]
                        vv = w_rb @ Y3[r] + 0.5 * float(w_rb @ w_rb) * dd
                        terms.append((r, b, coef, dd, vv))
                    if not ok:
                        continue
                    lin_t = 0.0
                    quad_t = 0.0
                    for _, _, _, d1, v1 in terms:
                        lin_t += -4.0 * float((d1 @ E) @ v1)
                        for _, _, _, d2, v2 in terms:
                            quad_t += 2.0 * (float(d1 @ d2) * float(v1 @ v2) + float(d1 @ v2) * float(v1 @ d2))
                    gains[cid] = lin_t + quad_t
                    cand_data[cid] = (d_id, cand[ii, ll], terms)

            best_val = float(np.min(gains))
            best_choice = [int(np.argmin(gains))] if np.isfinite(best_val) else []
            # Keep top 48 candidates (including slightly uphill ones!) for compensating pair search!
            pool = [int(c) for c in np.argsort(gains)[:min(48, M_c)] if cand_data[c] is not None]
            for pi in range(len(pool)):
                c1 = pool[pi]
                d1_id, _, t1 = cand_data[c1]
                for pj in range(pi + 1, len(pool)):
                    c2 = pool[pj]
                    d2_id, _, t2 = cand_data[c2]
                    if d1_id == d2_id or not occ_sets[d1_id].isdisjoint(occ_sets[d2_id]):
                        continue
                    cross = 0.0
                    for _, _, _, dd1, vv1 in t1:
                        for _, _, _, dd2, vv2 in t2:
                            cross += 4.0 * (float(dd1 @ dd2) * float(vv1 @ vv2) + float(dd1 @ vv2) * float(vv1 @ dd2))
                    val2 = gains[c1] + gains[c2] + cross
                    if val2 < best_val - 1e-13:
                        best_val = val2
                        best_choice = [c1, c2]

            if best_choice and best_val < -1e-12 * f_cur:
                q_try = q.copy()
                W_try = W.copy()
                for cid in best_choice:
                    d_id, q_vec, terms = cand_data[cid]
                    q_try[d_id] = q_vec
                    for r, b, coef, _, _ in terms:
                        W_try[r] -= np.outer(coef, W[r, b]) / (1.0 + float(coef[b]))
                f_new = float(md.f(ch.decode(q_try * ch.step)[0], W_try))
                if f_new < f_cur - 1e-13:
                    q, W, f_cur = q_try, W_try, f_new
                    accepted_rd += 1
                    if len(best_choice) == 2:
                        total_pairs += 1
                        if any(gains[c] > 0 for c in best_choice):
                            total_uphill += 1
                    else:
                        total_singles += 1
                    U, _ = ch.decode(q * ch.step)
                    Z = md.pack(U); P = Z[md.tie]
                    Y3 = np.matmul(W.transpose(0, 2, 1), P)
                    Y = Y3.reshape(md.R * md.C, md.npair)
                    E = md.m - Y.T @ Y
                    invG = np.array([np.linalg.inv(P[r] @ P[r].T + 1e-4 * np.eye(md.B)) for r in range(md.R)])

        # Strictly monotonic W polish!
        W_try, f_w, _ = md.w_solve(ch.decode(q * ch.step)[0], W, sweeps=400, tol=1e-13)
        if f_w < f_cur:
            W, f_cur = W_try, float(f_w)
        if accepted_rd == 0:
            break
    e_fin = 1e3 * float(np.sqrt(max(f_cur, 0.0)))
    return q, W, e_fin, dict(singles=total_singles, pairs=total_pairs, uphill_pairs=total_uphill)


def run_champion_chain(label, md, ch7, U0, W0, K=80, inner=8):
    e_cont = md.e2(U0, W0)
    th0 = ch7.encode(U0)
    print(f"\n=== CHAMPION CHAIN: {label} (e_cont={e_cont:.4f} mHa, K={K}, inner={inner}) ===")
    t1 = time.time()
    q1, W1, e1, _ = m08.run_shl_unified(md, ch7, th0, W0, K=K, inner=inner, mode="fable_scalar")
    dt1 = time.time() - t1
    print(f"  1_Fable_SHL_scalar            : e2={e1:7.3f} mHa | q={np.sqrt(max(e1**2-e_cont**2,0)):6.3f} | ({dt1:5.1f}s)")

    # Opus #3 Second Pass directly on top of Fable_SHL_scalar!
    t2 = time.time()
    q2, W2, e2, _ = m08.run_shl_unified(md, ch7, th0, W0, K=K, inner=inner, mode="fable_scalar",
                                        opus_pass2=True, pass2_keep_frac=0.12)
    dt2 = time.time() - t2
    print(f"  2_Fable_SHL_Plus_OpusPass2    : e2={e2:7.3f} mHa | q={np.sqrt(max(e2**2-e_cont**2,0)):6.3f} | ({dt2:5.1f}s, d={e2-e1:+.3f})")

    # Astra Full-Coord Monotonic Compensated Pair Polish on top of Arm 2!
    t3 = time.time()
    q3, W3, e3, pstat = astra_fullcoord_pair_polish_monotonic(md, ch7, q2, W2, rounds=8, top_k=6)
    dt3 = time.time() - t3
    print(f"  3_Plus_AstraFullPairPolish    : e2={e3:7.3f} mHa | q={np.sqrt(max(e3**2-e_cont**2,0)):6.3f} | ({dt3:5.1f}s, d={e3-e2:+.3f}) | {pstat}")
    return dict(
        e_cont_mHa=round(e_cont, 4),
        shl_scalar_mHa=round(e1, 3),
        plus_opus_pass2_mHa=round(e2, 3),
        plus_astra_pairs_mHa=round(e3, 3),
        delta_pass2=round(e2 - e1, 3),
        delta_pairs=round(e3 - e2, 3),
        pair_stats=pstat,
        w_l1_final=round(float(np.abs(W3).sum()), 2),
    )


def main():
    t0 = time.time()
    m = T.load_m(24)
    out = {}

    # 1. Exact Fable saved basin_S2_k0.01.npz (e_cont = 24.4186 mHa)
    z = np.load(FABLE_CACHE / "basin_S2_k0.01.npz")
    md_s2 = T.Model(m, z["tie"], z["W"].shape[2])
    ch7 = T.Chart(T.balanced_tree(md_s2.n), 7)
    out["Fable_Saved_S2_k0.01"] = run_champion_chain("Fable_Saved_S2_k0.01", md_s2, ch7, z["U"], z["W"], K=80, inner=8)

    # 2. PolarQM -> Fable plbfgs (kappa=0.01, 75s) -> Champion chain on S2(6,40,15)
    ch6 = T.Chart(T.balanced_tree(md_s2.n), 6)
    c_reg = 0.01 * (ch6.step ** 2 / 12.0)
    prob = T.ProbUReg(md_s2, ch6, c=c_reg)
    tp, tq = np.tril_indices(md_s2.n)
    sc = np.where(tp == tq, 1.0, np.sqrt(2.0))
    m_wrap = m02.TiedDFTHC(m, tp, tq, sc, md_s2.R, md_s2.B, 15, z["tie"])
    U_pq, W_pq, _ = m04.polar_quartimax_with_alignment(m_wrap, align=False, seed=0)
    x_pq, _ = T.plbfgs(prob, prob.join(U_pq, W_pq), 20000, update=50, tmax=66.0)
    U_pq, W_pq = prob.split(x_pq)
    out["PolarQM_plbfgs_S2_6_40_15"] = run_champion_chain("PolarQM_plbfgs_S2_6_40_15", md_s2, ch7, U_pq, W_pq, K=80, inner=8)

    # 3. PolarQM + G_k Align -> Fable plbfgs -> Champion chain on S2_sparse_8_30_11
    tie_sp = m04.make_sparse_s2_map()[3]
    md_sp = T.Model(m, tie_sp, 11)
    prob_sp = T.ProbUReg(md_sp, ch6, c=c_reg)
    m_wrap_sp = m02.TiedDFTHC(m, tp, tq, sc, md_sp.R, md_sp.B, 11, tie_sp)
    U_sp, W_sp, _ = m04.polar_quartimax_with_alignment(m_wrap_sp, align=True, seed=0)
    x_sp, _ = T.plbfgs(prob_sp, prob_sp.join(U_sp, W_sp), 20000, update=50, tmax=67.0)
    U_sp, W_sp = prob_sp.split(x_sp)
    out["PolarQM_GkAligned_plbfgs_S2_sparse"] = run_champion_chain("PolarQM_GkAligned_S2_sparse", md_sp, ch7, U_sp, W_sp, K=50, inner=6)

    cur_mb, peak_mb = rss_mb()
    out["rss_mb"] = round(cur_mb, 1)
    out["peak_rss_mb"] = round(peak_mb, 1)
    out["elapsed_s"] = round(time.time() - t0, 2)
    (OUT_DIR / "08b_r2_champion_fusion.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved 08b_r2_champion_fusion.json | peak RSS={peak_mb:.1f} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
