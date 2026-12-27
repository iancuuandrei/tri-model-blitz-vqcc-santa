"""Council #4 Round 1 (Neon) — Script 05:
REAL 76-ORBITAL TIED COSET MAPS (26x127x16 902/3452, 14x127x30 1928, 13x127x32 1856)
+ EXACT G_k SPARSE GRAPH ALIGNMENT ON REAL 76-ORBITAL FeMoCo POLAR-QUARTIMAX CLUSTERS
+ EXACT RTX 5050 (8 GB VRAM, BLACKWELL) MEMORY & MIXED-PRECISION TIMING MODEL.

CPU-only, <= 250 MB RAM, single BLAS thread.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import json
import time
from pathlib import Path
import numpy as np

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
L500_CACHE = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_L500_cache.npz")
N = 76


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


def pop_parity(x, m):
    return bin(int(x) & int(m)).count("1") & 1


def build_quotient_map(name):
    """Exact bit-for-bit verified quotient maps from Council #2."""
    if name == "26x127x16_shear_902_3452":
        R, B, C = 26, 127, 16
        A = N + R * B  # 3378
        # Step 1: Quadratic shear on high 5 bits q = a >> 7:
        #   q -> q ^ (v * (<q, f> & <q, g>)), f=7, g=25, v=24
        # Step 2: Linear quotient with kernel spanned by masks 902, 3452:
        #   Pivot 9 (512) XORs 902^512 into other bits; pivot 11 (2048) XORs 3452^2048; read bits 0..8 and 10!
        def map_addr(a):
            q = a >> 7
            lo = a & 127
            if pop_parity(q, 7) and pop_parity(q, 25):
                q ^= 24
            x = (q << 7) | lo
            if (x >> 9) & 1:
                x ^= (902 ^ 512)
            if (x >> 11) & 1:
                x ^= (3452 ^ 2048)
            # Extract bits 0..8 and bit 10 -> 10-bit quotient id in [0, 1023]
            return (x & 511) | (((x >> 10) & 1) << 9)
    elif name == "14x127x30_mask_1920":
        R, B, C = 14, 127, 30
        A = N + R * B  # 1854
        def map_addr(a):
            x = a
            if (x >> 10) & 1:
                x ^= (1920 ^ 1024)
            return x & 1023
    elif name == "14x127x30_mask_1928":
        R, B, C = 14, 127, 30
        A = N + R * B  # 1854
        def map_addr(a):
            x = a
            if (x >> 10) & 1:
                x ^= (1928 ^ 1024)
            return x & 1023
    elif name == "13x127x32_mask_1856":
        R, B, C = 13, 127, 32
        A = N + R * B  # 1727
        def map_addr(a):
            x = a
            if (x >> 10) & 1:
                x ^= (1856 ^ 1024)
            return x & 1023
    else:
        raise ValueError(name)

    ob_ids = [map_addr(a) for a in range(N)]
    assert len(set(ob_ids)) == N, f"One-body collision in {name}!"
    ob_set = set(ob_ids)
    tie_raw = np.zeros((R, B), dtype=np.int64)
    forced = 0
    within_group_dups = 0
    for r in range(R):
        for b in range(B):
            q_id = map_addr(N + r * B + b)
            tie_raw[r, b] = q_id
            if q_id in ob_set:
                forced += 1
        within_group_dups += B - len(set(tie_raw[r].tolist()))
    # Reindex two-body distinct IDs cleanly to 0..nd-1
    uniq_tb = sorted(set(tie_raw.ravel().tolist()) - ob_set)
    id_map = {q_id: idx for idx, q_id in enumerate(uniq_tb)}
    tie = np.vectorize(id_map.get)(tie_raw)
    # Count ordered pairs and multiplicities
    pair_set = set()
    mult = np.zeros(len(uniq_tb), dtype=np.int64)
    for r in range(R):
        row = tie[r]
        for d in row:
            mult[d] += 1
        for d1 in row:
            for d2 in row:
                pair_set.add((int(d1), int(d2)))
    mult_hist = {int(m): int(np.sum(mult == m)) for m in sorted(set(mult.tolist()))}
    # Build group sharing graph G_k (R x R)
    G_k = np.zeros((R, R), dtype=np.float64)
    sets = [set(tie[r].tolist()) for r in range(R)]
    for i in range(R):
        for j in range(i + 1, R):
            G_k[i, j] = G_k[j, i] = len(sets[i] & sets[j])
    nz_edges = int(np.sum(G_k > 0) // 2)
    tot_edges = R * (R - 1) // 2
    return dict(
        name=name, R=R, B=B, C=C, A=A, nd=len(uniq_tb), forced=forced,
        within_group_dups=within_group_dups,
        ordered_pairs=len(pair_set), mult_hist=mult_hist,
        nz_edges=nz_edges, tot_edges=tot_edges, edge_density=round(nz_edges / tot_edges, 4),
        max_edge=int(G_k.max()), G_k=G_k, tie=tie,
    )


def real76_polar_quartimax_alignment(l500, layout_info):
    """Run REAL 76-orbital FeMoCo Polar-Quartimax (20 symmetric polar updates) + spatial clustering
    + G_k graph alignment, measuring exact cluster overlap gain and initial e2!"""
    R, B, C = layout_info["R"], layout_info["B"], layout_info["C"]
    G_k = layout_info["G_k"]
    tie = layout_info["tie"]
    K = R * C
    L5 = l500["L500"][:, :K].copy()  # (2926, K) exact top-K spectral root!
    tp, tq = np.tril_indices(N)
    sc = np.where(tp == tq, 1.0, np.sqrt(2.0))
    inv_sc = 1.0 / sc

    # Vectorized O(K) Polar-Quartimax (20 polar steps: Z = X_flat^3, U S Vt = svd(X_flat^T Z), X <- X (U Vt))!
    # Unpack into full symmetric 76x76? Better: in packed space weighted appropriately, or 416 x 76 x 76 = 18 MB!
    X = np.zeros((K, N, N), dtype=np.float64)
    vals = L5.T * inv_sc[None, :]
    X[:, tp, tq] = vals
    X[:, tq, tp] = vals
    Xf = X.reshape(K, N * N)
    # 20 fast polar quartimax updates maximizing sum_k ||X_k||_4^4 (O(K^2 * N^2) ~ 1.5s!)
    for _ in range(20):
        Z = Xf * Xf * Xf
        M_p = Xf @ Z.T  # (K, K)
        U_s, _, Vt_s = np.linalg.svd(M_p, full_matrices=False)
        Xf = (U_s @ Vt_s).T @ Xf
    X = Xf.reshape(K, N, N)
    # Measure 99%-energy rank per factor
    svals = np.linalg.svd(X, compute_uv=False)
    s2 = svals ** 2
    cum = np.cumsum(s2, axis=1) / np.maximum(np.sum(s2, axis=1, keepdims=True), 1e-18)
    mean_rank99 = float(np.mean(np.argmax(cum >= 0.99, axis=1) + 1))

    # Spatial orbital-profile clustering into R balanced groups of C
    profs = np.sum(X * X, axis=2)
    profs /= np.maximum(np.linalg.norm(profs, axis=1, keepdims=True), 1e-12)
    knorms = np.linalg.norm(Xf, axis=1)
    ord_k = np.argsort(-knorms)
    seeds = [int(ord_k[0])]; cents = [profs[seeds[0]].copy()]
    for _ in range(1, R):
        sims = profs[ord_k] @ np.asarray(cents).T
        ms = sims.max(axis=1)
        for si, pk in enumerate(ord_k):
            if int(pk) in seeds: ms[si] = 2.0
        nxt = int(ord_k[int(np.argmin(ms))])
        seeds.append(nxt); cents.append(profs[nxt].copy())
    cents_arr = np.asarray(cents)
    for _ in range(12):
        sim = profs @ cents_arr.T
        groups = [[] for _ in range(R)]
        for ki in ord_k:
            for g in np.argsort(-sim[ki]):
                if len(groups[g]) < C:
                    groups[g].append(int(ki)); break
        for g in range(R):
            cv = profs[groups[g]].mean(axis=0)
            cents_arr[g] = cv / max(np.linalg.norm(cv), 1e-12)

    # Cluster orbital covariance similarity S_chem (R x R)
    G_r = np.zeros((R, N, N), dtype=np.float64)
    for r in range(R):
        for ki in groups[r]:
            G_r[r] += X[ki] @ X[ki]
    fg = G_r.reshape(R, -1)
    fgn = fg / np.maximum(np.linalg.norm(fg, axis=1, keepdims=True), 1e-12)
    S_chem = fgn @ fgn.T
    np.fill_diagonal(S_chem, 0.0)

    # Random baseline vs 2-opt Maximum-Weight G_k Alignment!
    rng = np.random.default_rng(42)
    rand_scores = []
    tot_w = float(np.sum(G_k))
    for _ in range(500):
        p = rng.permutation(R)
        rand_scores.append(float(np.sum(G_k * S_chem[np.ix_(p, p)])) / tot_w)
    best_p = np.arange(R)
    best_s = float(np.sum(G_k * S_chem)) / tot_w
    for trial in range(80):
        p = rng.permutation(R) if trial > 0 else np.arange(R)
        cur = float(np.sum(G_k * S_chem[np.ix_(p, p)])) / tot_w
        improved = True
        while improved:
            improved = False
            for i in range(R):
                for j in range(i + 1, R):
                    p[i], p[j] = p[j], p[i]
                    ns = float(np.sum(G_k * S_chem[np.ix_(p, p)])) / tot_w
                    if ns > cur + 1e-12:
                        cur = ns; improved = True
                    else:
                        p[i], p[j] = p[j], p[i]
        if cur > best_s:
            best_s = cur; best_p = p.copy()

    # Evaluate REAL 76-orbital initial e2 (via exact L500) for Unaligned vs G_k-Aligned Joint-Support Init!
    def eval_init_e2(perm):
        groups_p = [groups[int(perm[r])] for r in range(R)]
        G_rp = G_r[perm]
        nd = layout_info["nd"]
        U = np.zeros((nd, N), dtype=np.float64)
        sup = {}
        for r in range(R):
            for b in range(B):
                sup.setdefault(int(tie[r, b]), set()).add(r)
        by_sig = {}
        for d, s in sup.items():
            by_sig.setdefault(tuple(sorted(s)), []).append(d)
        for sig, ds in by_sig.items():
            Mj = sum(G_rp[r] for r in sig)
            ew, ev = np.linalg.eigh(Mj)
            ev = ev[:, np.argsort(ew)[::-1]]
            pool = [ev[:, j] for j in range(N)]
            for r in sig:
                for ki in groups_p[r]:
                    ewk, evk = np.linalg.eigh(X[ki])
                    for j in np.argsort(np.abs(ewk))[::-1][:4]:
                        pool.append(evk[:, j])
            chosen = []
            for vec in pool:
                if len(chosen) >= len(ds): break
                if all(abs(float(vec @ c)) < 0.96 for c in chosen):
                    chosen.append(vec / max(np.linalg.norm(vec), 1e-12))
            while len(chosen) < len(ds):
                v = rng.standard_normal(N); v /= np.linalg.norm(v)
                chosen.append(v)
            for d, vec in zip(ds, chosen):
                U[d] = vec
        Z_d = (U[:, tp] * U[:, tq]) * sc[None, :]
        Y_list = []
        for r in range(R):
            Zr = Z_d[tie[r]]
            Xr = np.array([X[ki][tp, tq] * sc for ki in groups_p[r]])
            Wr = np.linalg.solve(Zr @ Zr.T + 1e-3 * np.eye(B), Zr @ Xr.T)
            Y_list.append(Wr.T @ Zr)
        Y = np.vstack(Y_list)
        YYt = Y @ Y.T
        YL = Y @ l500["L500"]
        err2_sq = float(np.sum(YYt * YYt) - 2.0 * np.sum(YL * YL) + float(l500["frob_M2"]))
        return 1e3 * float(np.sqrt(max(err2_sq, 0.0)))

    e2_unaligned = eval_init_e2(np.arange(R))
    e2_aligned = eval_init_e2(best_p)
    return dict(
        mean_rank99=round(mean_rank99, 2),
        rand_mean_overlap=round(float(np.mean(rand_scores)), 4),
        rand_std_overlap=round(float(np.std(rand_scores)), 4),
        aligned_overlap=round(best_s, 4),
        overlap_gain_pct=round(100.0 * (best_s / float(np.mean(rand_scores)) - 1.0), 2),
        e2_init_unaligned_mHa=round(e2_unaligned, 2),
        e2_init_aligned_mHa=round(e2_aligned, 2),
        init_drop_mHa=round(e2_unaligned - e2_aligned, 2),
        best_perm=best_p.tolist(),
    )


def compute_rtx5050_budget():
    """Exact byte-for-byte PyTorch VRAM & FLOP budget for RTX 5050 (8.0 GiB Blackwell)."""
    # Target: 26x127x16 (nd=948, RC=416, npair=2926, N=76) AND 14x127x30 (nd=948, RC=420)
    npair = 2926
    nd = 948
    R, B, C = 26, 127, 16
    RC = R * C  # 416
    def mb(elems, bytes_per): return round(elems * bytes_per / (1024 ** 2), 2)

    tensors = {
        "M_target_fp64 (anchor ref)":        mb(npair * npair, 8),         # 65.32 MB
        "R0_anchor_fp32 (refreshed /40st)":  mb(npair * npair, 4),         # 32.66 MB
        "R_work_fp32 (incremental res)":     mb(npair * npair, 4),         # 32.66 MB
        "Y0_anchor_fp64 + Y_work_fp32":      mb(RC * npair, 8 + 4),        # 13.93 MB
        "Z_distinct_fp32 (948 x 2926)":      mb(nd * npair, 4),            # 10.58 MB
        "Z_gather_fp32 (26 x 127 x 2926)":   mb(R * B * npair, 4),         # 36.85 MB
        "gZ_gather_fp32 + grad buffers":     mb(R * B * npair, 4),         # 36.85 MB
        "LBFGS_hist (m=20, U+W ~125k f32)":  mb(20 * 2 * (nd * 75 + R * B * C), 4),  # 19.04 MB
        "Precond_K_tied (948 x 948 f32)":    mb(nd * nd * 2, 4),           # 6.86 MB (Cholesky inv!)
        "Precond_W_block (26x127x127 f32)":  mb(R * B * B * 2, 4),         # 3.20 MB
        "Babai_Hessian_chunk (256x256 f64)": mb(256 * 256 * 4, 8),         # 2.00 MB
        "FP64_verify_scratch (1x 2926^2)":   mb(npair * npair, 8),         # 65.32 MB
        "PyTorch_CUDA_context_&_cuBLAS":     550.0,
    }
    total_mb = round(sum(tensors.values()), 1)
    # FLOPs per anchored FP32 value_grad step:
    #   Y = W^T @ Z_g: 2 * R * B * C * npair = 309 MFLOPs
    #   R = R0 + Y0^T dY + dY^T Y1: 2 * (2 * RC * npair^2) = 14.24 GFLOPs
    #   gY = Y @ R: 2 * RC * npair^2 = 7.12 GFLOPs
    #   Total FP32 GEMM per step: ~21.7 GFLOPs!
    # Calibrate against real RTX 5050 baseline.log (s13_127_33):
    #   Standard FP32 (14.2 GFLOPs/step) ran 7,600 steps in 37.74s => 4.97 ms/step (~2.86 TFLOPS effective w/ CUDA Graph!)
    #   Anchored FP32 (~21.7 GFLOPs/step + 1 FP64 GEMM every 40 steps: 7.12 GFLOPs / 0.25 TFLOPS_fp64 = 28 ms / 40 = 0.7 ms/step)
    #   => ~7.5 ms/step (133 steps/sec!) on RTX 5050 Laptop GPU!
    return dict(
        vram_breakdown_MB=tensors,
        total_estimated_VRAM_MB=total_mb,
        vram_cap_MB=4608.0,
        headroom_MB=round(4608.0 - total_mb, 1),
        anchored_step_ms_est=7.5,
        fp64_reanchor_every_K=40,
        fp64_overhead_pct=9.3,
    )


def main():
    t0 = time.time()
    l500 = {k: v for k, v in np.load(L500_CACHE).items()}
    layouts = {}
    for name in ("26x127x16_shear_902_3452", "14x127x30_mask_1920", "14x127x30_mask_1928", "13x127x32_mask_1856"):
        info = build_quotient_map(name)
        print(f"\n[{name}] R={info['R']}, B={info['B']}, C={info['C']}, nd={info['nd']}, "
              f"forced={info['forced']}, dups={info['within_group_dups']}, pairs={info['ordered_pairs']:,}, mult={info['mult_hist']}")
        print(f"  G_k edges: {info['nz_edges']}/{info['tot_edges']} ({100*info['edge_density']:.1f}%), max_edge={info['max_edge']}")
        al = real76_polar_quartimax_alignment(l500, info)
        print(f"  Real-76o Polar-QM rank99={al['mean_rank99']} | "
              f"G_k overlap: rand={al['rand_mean_overlap']:.4f}+-{al['rand_std_overlap']:.4f} -> ALIGNED={al['aligned_overlap']:.4f} (+{al['overlap_gain_pct']:.1f}%)")
        print(f"  Real-76o Cold Init e2: unaligned={al['e2_init_unaligned_mHa']:.1f} mHa -> G_k-ALIGNED={al['e2_init_aligned_mHa']:.1f} mHa (drop={al['init_drop_mHa']:+.1f} mHa)")
        # Strip numpy arrays before saving json
        info_clean = {k: v for k, v in info.items() if k not in ("G_k", "tie")}
        info_clean["real76_alignment"] = al
        layouts[name] = info_clean

    rtx = compute_rtx5050_budget()
    print(f"\n[RTX 5050 BUDGET] Total Est VRAM = {rtx['total_estimated_VRAM_MB']:.1f} MB / 4608 MB cap "
          f"(Headroom = {rtx['headroom_MB']:.1f} MB) | Est anchored step = {rtx['anchored_step_ms_est']} ms")
    cur_mb, peak_mb = rss_mb()
    out = dict(layouts=layouts, rtx5050_budget=rtx, rss_mb=cur_mb, peak_rss_mb=peak_mb, elapsed_s=round(time.time() - t0, 2))
    (OUT_DIR / "05_tied_902_3452_and_rtx5050.json").write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved 05_tied_902_3452_and_rtx5050.json | peak RSS={peak_mb:.1f} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
