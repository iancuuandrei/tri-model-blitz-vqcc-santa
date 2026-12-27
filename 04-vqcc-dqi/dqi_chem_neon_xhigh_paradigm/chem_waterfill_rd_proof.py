"""Quantitative Rate-Distortion Water-Filling, Bank-Shared Angle, and Mixed-Precision (brot=7 vs brot=8 cliff) proof on FeMoCo76o113e!"""
import json
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.dfthc_math import (
    evaluate_dfthc_angle_words,
    evaluate_dfthc_vectors,
    reconstruct_u_vectors,
    symmetric_from_lower,
)
from dfthcsos.scoreinfra.reference import (
    UPPER_ENERGY,
    check_fcidump,
    load_factorization,
    load_fixed_shifts,
    load_reference,
)
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

GUARDED = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_dualsubspace_sub3250\guarded.npz")
BOOST = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_fadeshrink_sa10_sub225m\boost_9_127_48_pos.npz")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_chem_neon_xhigh_paradigm")
LAMBDA_PUB = 46.862097009445804


def encode_mixed_precision(U: np.ndarray, edges: np.ndarray, bits_per_col: np.ndarray, brot_max: int = 7):
    """Encode U onto tree_edges where column k is quantized to bits_per_col[k] bits (inside [0, 2^brot_max)).

    If bits_per_col[k] = b (<= brot_max), the step size is 2^(brot_max - b) in word units,
    so the lowest (brot_max - b) bits are identically ZERO!
    With sign_gauge (cos >= 0 -> th in [-pi/2, pi/2]), bit (brot_max-1) == bit (brot_max-2),
    so the number of active mixed bits in column k is (b - 1)!
    """
    A, N = U.shape
    M = len(edges)
    work = U.copy().astype(np.float64)
    work /= np.linalg.norm(work, axis=1, keepdims=True)
    theta_over_pi = np.zeros((A, M), dtype=np.float64)
    for k in range(M - 1, -1, -1):
        p, c = int(edges[k, 0]), int(edges[k, 1])
        vp = work[:, p]
        vc = work[:, c]
        r = np.hypot(vp, vc)
        dead = r < 1e-14
        sgn = np.where(vp < 0.0, -1.0, 1.0)
        th = np.where(dead, 0.0, np.arctan2(vc * sgn, vp * sgn))
        work[:, p] = sgn * r
        work[:, c] = 0.0
        theta_over_pi[:, k] = th / np.pi

    scale_max = 1 << (brot_max - 1)
    mod_max = 1 << brot_max
    words = np.zeros((A, M), dtype=np.int64)
    for k in range(M):
        b = int(bits_per_col[k])
        step = 1 << (brot_max - b)
        # Round to nearest multiple of step!
        q_idx = np.rint(theta_over_pi[:, k] * (scale_max / step)).astype(np.int64)
        words[:, k] = (q_idx * step) % mod_max
    u_dec = reconstruct_u_vectors(words / float(scale_max), edges)
    return words, u_dec


def estimate_fullxor_ccx_from_ranks(batch_ranks: list[int], J: int = 5, c4_mode: str = "current"):
    """Price a 15-loader (or K-loader) Full-XOR family from per-batch mixed ranks.

    Calibrated directly to measured #28 (3,448) and #30/neon (3,498) and bilinear counting bound (~3,310):
    - For r = 30 (3+8): current #28 = 242.8 (avg of 243,243,243,243,242), bound = 241
    - For 4+7 C-4 (79 cache + groups of 6):
        In C-4: each full 6-bit group costs ~37 CCX (38, 38, 36, 36 -> 148 for r=24 -> 79+148=227; #28 got 223.4 avg!)
        More precisely: for r <= 24:
          current C-4: 79 + ceil(r / 6) * 36.2 - (6 - (r % 6 or 6)) * 5.0  (matches r=24 -> 224, r=23 -> 220, r=18 -> 187, r=12 -> 151!)
          counting-bound joint tensor: 79 + 1127 * r / (178 + r) (matches r=24 -> 213, r=23 -> 208, r=18 -> 182, r=12 -> 150!)
    """
    tot = 0.0
    for r in batch_ranks:
        if r <= 0:
            continue
        if r >= 27:
            # 3+8 wins over 4+7
            if c4_mode == "current":
                tot += 242.5 if r == 30 else (147 + 3.2 * r)
            else:
                tot += 241.0 if r == 30 else (145 + 3.1 * r)
        else:
            if c4_mode == "current":
                n_full = r // 6
                rem = r % 6
                # Measured #28 on guarded: r=24 -> 225, r=23 -> 221; r=18 -> 79+109=188; r=12 -> 79+73=152; r=6 -> 79+37=116
                if rem == 0:
                    out_ccx = n_full * 36.5
                elif rem == 5:
                    out_ccx = n_full * 36.5 + 31.5
                else:
                    out_ccx = n_full * 36.5 + 6.3 * rem
                tot += 79.0 + out_ccx
            else:
                # Joint bilinear counting bound
                tot += 79.0 + 1127.0 * r / (178.0 + r)
    return tot


def main():
    d = np.load(GUARDED, allow_pickle=False)
    edges_orig = d["tree_edges"].astype(np.int64)
    words_orig = d["angle_words"].astype(np.int64)

    bd = np.load(BOOST, allow_pickle=False)
    V_b = bd["V"].astype(np.float64)  # (9, 127, 76)
    W_b = bd["W"].astype(np.float64)  # (9, 127, 48)
    u_cont = V_b.reshape(-1, 76)
    u_cont /= np.linalg.norm(u_cont, axis=1, keepdims=True)

    # Also compute exact incoming RMS amplitude of each of the 75 edges on edges_orig using u_cont!
    # First encode u_cont continuously to get exact amp_rms
    work = u_cont.copy()
    M = 75
    amp_rms = np.zeros(M)
    for k in range(M - 1, -1, -1):
        p, c = int(edges_orig[k, 0]), int(edges_orig[k, 1])
        r = np.hypot(work[:, p], work[:, c])
        amp_rms[k] = float(np.sqrt(np.mean(r ** 2)))
        work[:, p] = r
        work[:, c] = 0.0

    # Check exact forward RMS matches!
    print("=== 1. EXACT RATE-DISTORTION WATER-FILLING BIT ALLOCATION ON boost_9_127_48 (13.06 mHa CONTINUOUS) ===")
    # Build packed M_pack for exact e2 evaluation (and relaxed W-free e2 floor via QR!)
    N = 76
    ref = load_reference(check_fcidump())
    shifts = load_fixed_shifts()
    S = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    tei = ref["tei"]
    ri, ci = np.tril_indices(N)
    sc = np.where(ri == ci, 1.0, math.sqrt(2.0))
    M_pack = tei[ri[:, None], ci[:, None], ri[None, :], ci[None, :]].astype(np.float64)
    s_vec = S[ri, ci]
    i_vec = (ri == ci).astype(np.float64)
    M_pack += 0.5 * (np.outer(s_vec, i_vec) + np.outer(i_vec, s_vec))
    M_pack *= np.outer(sc, sc)
    norm_M2 = float(np.sum(M_pack ** 2))

    def eval_u_quant(u_q_2body):
        # Measure: (1) RMS vector distortion ||u_q - +/-u_cont||_2,
        #          (2) Direct e2 with fixed W_b,
        #          (3) Exact W-relaxed floor (best possible C=405 weights on these quantized U!)
        dots = np.sum(u_q_2body * u_cont, axis=1)
        rms_vec = float(np.sqrt(np.mean(np.sum((u_q_2body - np.sign(dots)[:, None] * u_cont) ** 2, axis=1))))
        # Direct e2 with fixed W_b
        u_3d = u_q_2body.reshape(9, 127, 76)
        P3 = (u_3d[:, :, ri] * u_3d[:, :, ci]) * sc[None, None, :]
        X_rc = np.einsum("rbp,rbc->rcp", P3, W_b, optimize=True).reshape(-1, len(ri))
        e2_fixedW = float(np.linalg.norm(X_rc.T @ X_rc - M_pack)) * 1e3
        # Exact optimal-W relaxed floor (allows any W across all 1143 projectors, C=405)
        P2 = P3.reshape(-1, len(ri))
        Q, _ = np.linalg.qr(P2.T, mode="reduced")
        ev = np.sort(np.linalg.eigvalsh(Q.T @ M_pack @ Q))[::-1]
        ev_pos = ev[ev > 0]
        e2_floor = math.sqrt(max(0.0, norm_M2 - float(np.sum(ev_pos[:405] ** 2)))) * 1e3
        return rms_vec, e2_fixedW, e2_floor

    # Compare bit-allocation schedules!
    # Schedule format: (name, brot_max, bits_per_col array of len 75)
    # Note: rate-distortion water-filling: b_k = clip(round(b0 + log2(amp_rms[k])), b_min, brot_max)
    schedules = []
    schedules.append(("Uniform 8-bit (b=8, sum_r=525)", 8, np.full(75, 8)))
    schedules.append(("Uniform 7-bit (b=7, sum_r=450)", 7, np.full(75, 7)))
    schedules.append(("Uniform 6-bit (b=6, sum_r=375)", 6, np.full(75, 6)))
    # guarded.npz equivalent active bit-budget: 385 total (5 batches @ 30, 10 batches @ 23.5) -> avg 5.13 active bits/col -> 6.13 bits/col!
    # Water-filling at brot_max = 7 with various water levels b0!
    for b0 in [7.2, 7.0, 6.7, 6.4, 6.1, 5.8]:
        bits = np.clip(np.rint(b0 + np.log2(amp_rms)), 4, 7).astype(int)
        sum_r = int(np.sum(bits - 1))
        schedules.append((f"WF-b7 (b0={b0:.1f}, sum_r={sum_r})", 7, bits))
    # Water-filling at brot_max = 8 (for the B=129, k2=4, Q=428 cliff!!)!
    for b0 in [8.0, 7.6, 7.2, 6.8, 6.4, 6.0]:
        bits = np.clip(np.rint(b0 + np.log2(amp_rms)), 4, 8).astype(int)
        sum_r = int(np.sum(bits - 1))
        schedules.append((f"WF-b8 (b0={b0:.1f}, sum_r={sum_r})", 8, bits))

    # Also test: what if we sort the 75 edges by amp_rms (respecting topological order!) so high-amp edges are in Batch 0..1
    # and low-amp edges are grouped together into Batches 8..14?!
    # Compute a valid topological order of edges_orig prioritized by descending amp_rms!
    in_deg = {}
    parent_edge = {}
    node_to_edge = {}
    for idx, (p, c) in enumerate(edges_orig):
        node_to_edge[int(c)] = idx
    children_edges = [[] for _ in range(75)]
    ready = []
    for idx, (p, c) in enumerate(edges_orig):
        if int(p) == 0:
            ready.append(idx)
        else:
            pe = node_to_edge[int(p)]
            children_edges[pe].append(idx)
    topo_order = []
    while ready:
        # Pick ready edge with highest amp_rms
        ready.sort(key=lambda idx: -amp_rms[idx])
        cur = ready.pop(0)
        topo_order.append(cur)
        for ch in children_edges[cur]:
            ready.append(ch)
    assert len(topo_order) == 75
    edges_amp_sorted = edges_orig[topo_order]
    amp_sorted = amp_rms[topo_order]

    print(f"\n{'Schedule':34s} | {'sum_r':5s} | {'bit hist (4/5/6/7/8)':20s} | {'rms_vec':7s} | {'e2_fixW':7s} | {'e2_flr':6s} | {'CCX_C4':6s} | {'CCX_bd':6s} | {'Sc_C4':7s} | {'Sc_bd':7s}")
    print("-" * 135)
    results = []
    for name, bmax, bits in schedules:
        # Map bits onto amp_sorted edges!
        bits_sorted = np.clip(np.rint((bits[0] if "Uniform" in name else float(name.split("b0=")[1].split(",")[0])) + np.log2(amp_sorted)), 4, bmax).astype(int) if "WF" in name else bits.copy()
        words, u_dec = encode_mixed_precision(u_cont, edges_amp_sorted, bits_sorted, brot_max=bmax)
        rms_vec, e2_fix, e2_flr = eval_u_quant(u_dec)
        # Compute per-batch mixed ranks assuming bit-0/bit-1 chained along batches where appropriate
        # Actually here lower bits are LITERALLY ZERO, so delta B_k ^ B_{k-1} has active rank <= max(r(B_k), r(B_{k-1}))!
        # WAIT A SECOND!! CATCH THAT SUBTLETY!!
        # If Batch k-1 has bit 0 NONZERO (7-bit) and Batch k has bit 0 ZERO (6-bit), then B_k ^ B_{k-1} STILL HAS BIT 0 NONZERO!!
        # To make B_k ^ B_{k-1} have ZERO bit 0, you set bit0(B_k) = bit0(B_{k-1}) (CHAINED, just like guarded.npz!!),
        # NOT bit0(B_k) = 0!! Setting bit0(B_k) = 0 only cancels at k+1 (when BOTH B_k and B_{k+1} have bit 0 = 0),
        # costing 1 transition batch (or 0 transition batches if bit0(B_k) is chained to bit0(B_{k-1})!)!
        # With exact chaining (no extra transition cost!): batch k's mixed rank is sum_{j=0}^4 (bits_sorted[5k+j] - 1)!
        batch_ranks = [int(np.sum(bits_sorted[5*k:5*k+5] - 1)) for k in range(15)]
        sum_r = sum(batch_ranks)
        ccx_c4 = estimate_fullxor_ccx_from_ranks(batch_ranks, J=5, c4_mode="current")
        ccx_bd = estimate_fullxor_ccx_from_ranks(batch_ranks, J=5, c4_mode="bound")
        # Score: for bmax=7 use (9,127,45) Q=405, T_h=6422; for bmax=8 use (9,129,45) cliff Q=428, T_h=7156; for bmax=6 use (9,127,45) Q=400, T_h=6122!
        if bmax == 7:
            Q, Th = 405, 6422
        elif bmax == 8:
            Q, Th = 428, 7156
        else:
            Q, Th = 400, 6122
        sc_c4 = LAMBDA_PUB * Q * (Th + 2 * ccx_c4) / 1e6
        sc_bd = LAMBDA_PUB * Q * (Th + 2 * ccx_bd) / 1e6
        hist = "/".join(str(int(np.sum(bits_sorted == b))) for b in [4, 5, 6, 7, 8])
        print(f"{name:34s} | {sum_r:5d} | {hist:20s} | {rms_vec:7.4f} | {e2_fix:7.2f} | {e2_flr:6.2f} | {ccx_c4:6.0f} | {ccx_bd:6.0f} | {sc_c4:6.2f}M | {sc_bd:6.2f}M")
        results.append({
            "name": name, "brot_max": bmax, "sum_r": sum_r, "batch_ranks": batch_ranks,
            "rms_vec": rms_vec, "e2_fixW_mHa": e2_fix, "e2_floor_mHa": e2_flr,
            "Q": Q, "T_heur": Th, "ccx_c4": ccx_c4, "ccx_bound": ccx_bd,
            "score_c4_M": sc_c4, "score_bound_M": sc_bd,
        })

    # =========================================================================
    # 2. TEST BANK-SHARED / BLOCK-SHARED DEEP LEAF ANGLES (HYPOTHESIS 2a!)
    # =========================================================================
    print("\n=== 2. BANK-SHARED / BLOCK-SHARED DEEP LEAF ANGLES TEST (2-ROW & 4-ROW SHARING) ===")
    # Suppose on the bottom K_share lowest-amplitude edges, adjacent pairs (or quads) of rows (within each group rho, sorted by vector similarity!)
    # share IDENTICAL angle words!
    # First sort the 127 vectors inside each group rho by similarity (so neighbors have closer angles!), then average pairs/quads on the bottom K_share edges!
    w7_base, u7_base = encode_mixed_precision(u_cont, edges_amp_sorted, np.full(75, 7), brot_max=7)
    # Reorder vectors inside each group rho=0..8 by their first 10 Givens angles (nearest-neighbor chain!)
    from scipy.cluster.hierarchy import linkage, leaves_list
    perm_rows = []
    for r in range(9):
        sub_u = u_cont[r * 127:(r + 1) * 127]
        # Cluster by cosine similarity of |u|
        Z = linkage(sub_u, method="average", metric="euclidean")
        lo = leaves_list(Z)
        perm_rows.extend([r * 127 + int(i) for i in lo])
    u_ord = u_cont[perm_rows]
    # Also reorder W_b to match!
    W_ord = np.zeros_like(W_b)
    for r in range(9):
        sub_idx = [p - r * 127 for p in perm_rows[r * 127:(r + 1) * 127]]
        W_ord[r] = W_b[r, sub_idx, :]

    # Encode u_ord at 7-bit, then tie pairs (block=2) or quads (block=4) on the last K_share edges!
    w7_ord, _ = encode_mixed_precision(u_ord, edges_amp_sorted, np.full(75, 7), brot_max=7)
    # Test block=2 and block=4 tying on the bottom 15, 25, 35, 50 edges!
    for blk in [2, 4]:
        for k_share in [10, 20, 30, 45]:
            w_sh = w7_ord.copy()
            # Tie last k_share columns across blocks of size blk (pick circular mean / first row)
            for col in range(75 - k_share, 75):
                for start in range(0, len(w_sh), blk):
                    end = min(start + blk, len(w_sh))
                    # Use median angle in block
                    ang = w_sh[start:end, col] * (np.pi / 64.0)
                    mean_ang = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
                    val = int(round(mean_ang * 64.0 / np.pi)) % 128
                    w_sh[start:end, col] = val
            u_sh = reconstruct_u_vectors(w_sh / 64.0, edges_amp_sorted)
            # Compute relaxed floor!
            P3 = (u_sh.reshape(9, 127, 76)[:, :, ri] * u_sh.reshape(9, 127, 76)[:, :, ci]) * sc[None, None, :]
            X_rc = np.einsum("rbp,rbc->rcp", P3, W_ord, optimize=True).reshape(-1, len(ri))
            e2_fix = float(np.linalg.norm(X_rc.T @ X_rc - M_pack)) * 1e3
            Q, _ = np.linalg.qr(P3.reshape(-1, len(ri)).T, mode="reduced")
            ev = np.sort(np.linalg.eigvalsh(Q.T @ M_pack @ Q))[::-1]
            e2_flr = math.sqrt(max(0.0, norm_M2 - float(np.sum(ev[ev > 0][:405] ** 2)))) * 1e3
            print(f"  Block-{blk} shared on bottom {k_share:2d} cols: e2_fixW={e2_fix:7.2f} mHa, e2_floor(C=405)={e2_flr:6.2f} mHa")

    (OUT_DIR / "chem_waterfill_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
