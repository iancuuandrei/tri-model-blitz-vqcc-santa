# SPDX-License-Identifier: Apache-2.0
"""FREE PHASE-MARGIN CHAMPION SEARCH (0.00 T arithmetic cost, 0 extra qubits!!):
Key discovery:
  - skip/idle.py ONLY tapped up to post2 (and NO 'k' key!) -> ~147 GF(2) dimensions!
  - Legal BM_HEAD + BM taps (including post1 + k[0..2]) give 160 GF(2) dimensions (+13 EXTRA FREE DIMS!!).
  - Even MORE: check if we can also tap reg[1..10] or anything else before t=0! (Already in extract_full_legal_taps = 160!)
Strategy:
  1. Single 3.13M scan collects ALL points with min(s0, s1) < 105M (~1,300 pts) + 3,500 random anchors.
  2. Run BOTH-PARITY LP to find angle vectors (d_bp, b_bp) where the 155th smallest worse-parity slack is MAXIMIZED!
  3. At (d_bp, b_bp) AND at skip's (d0, b0), sort ALL working-set points by worse-parity slack ascending!
  4. Solve GF(2) to force the worst K points (K in {146, 150, 154, 158}) to their BETTER parity!
     This leaves (160 - K) free nullspace dimensions!
  5. Sample 250 exact solutions in the nullspace -> run the 0.03s exact working-set active-parity minimax LP
     on EVERY candidate (or fast pre-filter by min(sa) > 25M, then exact LP on top 80 candidates)!
  6. Take the TOP candidate (say margin = 45M-58M!!), run FULL 3,133,452 cutting-plane verification!
     If any unseen input is below target, add it to the working set and repeat!
  7. Also check pinning x <= 255 vs unpinned x <= 255!
"""
import os, sys, time, math, json
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from exception import adjust_pre_div2, offset
from folded import correction
from numeric import main as skip_main, reference
from router import observable
from angles import fit as angles_fit, WITNESS
from idle import TAPS as SKIP_TAPS
from probe_alternating_idle_angles import extract_full_legal_taps, taps_dict_to_vec, vec_to_taps_dict
from probe_fast_phase_boost import scan_3m, solve_lp_fast, solve_gf2_with_nullspace

N = 3133452
H_CORR = correction()

def phase_eq(m):
    eps = math.pi * max(1, m) / (2**64) / 33
    return 33 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def check_skip_taps_rank():
    """Measure exact GF(2) rank of skip's own used keys (without post1 and k) vs our full legal taps!"""
    rng = np.random.default_rng(77)
    rx = rng.integers(1, N + 1, 600, dtype=np.int64)
    kr, qr, Pr, _, _ = adjust_pre_div2(rx)
    ur = 2 * Pr + H_CORR[(Pr >> 7) + 2048]
    keys, Ar = extract_full_legal_taps(qr, ur, kr)
    def rk(cols):
        bas = {}
        for j in cols:
            w = int.from_bytes(np.packbits(Ar[:, j], bitorder="little"), "little")
            while w:
                p = w.bit_length() - 1
                if p not in bas: bas[p] = w; break
                w ^= bas[p]
        return len(bas)
    no_p1_k = [j for j, (st, _) in enumerate(keys) if st not in ("post1", "k")]
    no_p1   = [j for j, (st, _) in enumerate(keys) if st != "post1"]
    print(f"GF(2) tap rank: without (post1,k)={rk(no_p1_k)}, without post1={rk(no_p1)}, FULL legal={rk(range(len(keys)))}", flush=True)
    return keys

def main():
    t0 = time.time()
    keys = check_skip_taps_rank()
    n_taps = len(keys)
    fit0 = angles_fit()
    d0 = np.array(fit0["delta"], dtype=np.int64)
    b0 = int(fit0["bias"])
    tap0 = taps_dict_to_vec(SKIP_TAPS, keys)

    # 1. Single 3.13M scan collecting ALL points with min(s0, s1) < 105M!
    f0, m0, wx0, tight_x = scan_3m(tap0, keys, d0, b0, collect_thresh=105_000_000)
    print(f"[Init 3.13M] margin={m0} (x={wx0}), collected(<105M)={len(tight_x)} [{time.time()-t0:.1f}s]", flush=True)

    rng = np.random.default_rng(2026)
    ws_set = set(WITNESS) | set(range(1, 512)) | set(tight_x.tolist()) | set(rng.integers(1, N + 1, 3500, dtype=np.int64).tolist())

    cache = {}
    def build_ws(x_list):
        miss = [int(x) for x in x_list if int(x) not in cache]
        if miss:
            xm = np.array(miss, dtype=np.int64)
            km, qm, Pm, _, _ = adjust_pre_div2(xm)
            um = 2 * Pm + H_CORR[(Pm >> 7) + 2048]
            _, Am = extract_full_legal_taps(qm, um, km)
            y0m, _ = skip_main(qm, um & ~1)
            y1m, _ = skip_main(qm, um | 1)
            tm, tolm = reference(xm)
            ofm = offset(xm).astype(np.uint64) << 61
            o0 = observable(y0m, km); o1 = observable(y1m, km)
            e0 = ((o0.astype(np.uint64) << 28) + ofm - tm).view(np.int64)
            e1 = ((o1.astype(np.uint64) << 28) + ofm - tm).view(np.int64)
            A0 = ((o0[:, None] >> np.arange(33)) & 1).astype(np.uint8)
            A1 = ((o1[:, None] >> np.arange(33)) & 1).astype(np.uint8)
            u0_bit = (um & 1).astype(np.uint8)
            for i, x in enumerate(miss):
                cache[x] = (int(tolm[i]), int(e0[i]), int(e1[i]), A0[i], A1[i], Am[i], int(u0_bit[i]))
        xs = np.array(x_list, dtype=np.int64)
        tols = np.array([cache[x][0] for x in x_list], dtype=np.float64)
        e0s  = np.array([cache[x][1] for x in x_list], dtype=np.float64)
        e1s  = np.array([cache[x][2] for x in x_list], dtype=np.float64)
        A0s  = np.vstack([cache[x][3] for x in x_list]).astype(np.float64)
        A1s  = np.vstack([cache[x][4] for x in x_list]).astype(np.float64)
        Atap = np.vstack([cache[x][5] for x in x_list]).astype(np.uint8)
        u0b  = np.array([cache[x][6] for x in x_list], dtype=np.uint8)
        return xs, tols, e0s, e1s, A0s, A1s, Atap, u0b

    xs, tols, e0s, e1s, A0s, A1s, Atap, u0b = build_ws(sorted(ws_set))

    # 2. Check the worse-parity sorted distribution at (d0, b0) AND find an improved Both-Parity center (d_bp, b_bp)!
    def get_both_slacks(dv, bv):
        s0 = tols - np.abs(e0s + A0s @ dv + bv)
        s1 = tols - np.abs(e1s + A1s @ dv + bv)
        return s0, s1, np.maximum(s0, s1), np.minimum(s0, s1)

    s0, s1, sb, sw = get_both_slacks(d0, b0)
    sw_sorted = np.sort(sw)
    print(f"[At skip d0] worse slack at rank #140={sw_sorted[139]:.0f}, #150={sw_sorted[149]:.0f}, "
          f"#155={sw_sorted[154]:.0f}, #160={sw_sorted[159]:.0f}, #170={sw_sorted[169]:.0f}, #180={sw_sorted[179]:.0f}", flush=True)

    # Run 3 iterations of Both-Parity IRLS LP targeting M_soft = 45M (keeping M_hard = 42M on best parity!)
    # to push the 160th smallest worse-parity slack as HIGH as possible!!
    centers = [("skip_d0", d0.copy(), b0)]
    for m_hard_tgt, m_soft_tgt, cname in [(44_000_000.0, 44_000_000.0, "bp_44M"),
                                           (50_000_000.0, 50_000_000.0, "bp_50M")]:
        dv, bv = d0.copy(), b0
        for it in range(3):
            s0, s1, sb, sw = get_both_slacks(dv, bv)
            pick1 = s1 > s0
            Ab = np.where(pick1[:, None], A1s, A0s); eb = np.where(pick1, e1s, e0s)
            Aw = np.where(pick1[:, None], A0s, A1s); ew = np.where(pick1, e0s, e1s)
            soft_idx = np.flatnonzero(sw < m_soft_tgt + 20_000_000.0)
            K = len(soft_idx); M_all = len(xs); SC = 1e-8
            c_obj = np.zeros(34 + K)
            for ki, idx in enumerate(soft_idx):
                viol = max(0.0, m_soft_tgt - sw[idx])
                # Downweight hopelessly negative points (< -50M) since GF(2) MUST fix them anyway!
                c_obj[34 + ki] = 1.0 / (viol / 1e7 + 0.5) if sw[idx] > -50_000_000 else 0.01
            nrows = 2 * M_all + 2 * K
            rows = []; cols = []; vals = []; rhs = np.empty(nrows)
            r_p = np.arange(M_all); r_m = np.arange(M_all, 2 * M_all)
            nz_r, nz_c = np.nonzero(Ab)
            rows.extend([nz_r, r_p, nz_r + M_all, r_m])
            cols.extend([nz_c, np.full(M_all, 33), nz_c, np.full(M_all, 33)])
            vals.extend([np.ones(len(nz_r)), np.ones(M_all), -np.ones(len(nz_r)), -np.ones(M_all)])
            rhs[:M_all] = (tols - m_hard_tgt - eb) * SC
            rhs[M_all:2*M_all] = (tols - m_hard_tgt + eb) * SC
            Aw_s = Aw[soft_idx]; ew_s = ew[soft_idx]; tol_s = tols[soft_idx]
            r_sp = np.arange(2 * M_all, 2 * M_all + K)
            r_sm = np.arange(2 * M_all + K, 2 * M_all + 2 * K)
            z_cols = np.arange(34, 34 + K)
            nz_sr, nz_sc = np.nonzero(Aw_s)
            rows.extend([nz_sr + 2*M_all, r_sp, r_sp, nz_sr + 2*M_all + K, r_sm, r_sm])
            cols.extend([nz_sc, np.full(K, 33), z_cols, nz_sc, np.full(K, 33), z_cols])
            vals.extend([np.ones(len(nz_sr)), np.ones(K), -np.ones(K), -np.ones(len(nz_sr)), -np.ones(K), -np.ones(K)])
            rhs[2*M_all:2*M_all+K] = (tol_s - m_soft_tgt - ew_s) * SC
            rhs[2*M_all+K:] = (tol_s - m_soft_tgt + ew_s) * SC
            A_sp = csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nrows, 34 + K))
            res = linprog(c_obj, A_ub=A_sp, b_ub=rhs, bounds=[(None, None)] * 34 + [(0.0, None)] * K, method="highs")
            if not res.success: break
            dv = np.round(res.x[:33] / SC).astype(np.int64)
            bv = int(round(res.x[33] / SC))
        s0, s1, sb, sw = get_both_slacks(dv, bv)
        sws = np.sort(sw)
        print(f"[{cname}] min_best={sb.min():.0f}, worse #140={sws[139]:.0f}, #150={sws[149]:.0f}, "
              f"#155={sws[154]:.0f}, #160={sws[159]:.0f}, #170={sws[169]:.0f}, #180={sws[179]:.0f}", flush=True)
        centers.append((cname, dv, bv))

    # 3. For EACH center, solve GF(2) on the worst K points (leaving 160-K free nullspace dims!),
    #    sample 2000 nullspace combos -> pre-rank by min_slack -> run EXACT active-parity LP on the top 30!
    best_3m_margin = m0
    best_3m = (tap0.copy(), d0.copy(), b0, m0, wx0)

    for epoch in range(3):
        top_cands = []
        for cname, dv, bv in centers:
            s0, s1, sb, sw = get_both_slacks(dv, bv)
            want_best = ((s1 > s0).astype(np.uint8) ^ u0b)  # exact tap bit needed for BETTER parity!
            ord_w = np.argsort(sw)
            # Restrict fast pre-filter to worst 400 points
            sub400 = ord_w[:400]
            At_sub = Atap[sub400]; s0_sub = s0[sub400]; s1_sub = s1[sub400]; u0_sub = u0b[sub400]

            for max_pivs in (152, 156, 159, 160):
                # Solve Atap[ord_w] @ tap = want_best[ord_w] up to max_pivs independent constraints!
                part, nulls, sat, sk = solve_gf2_with_nullspace(Atap[ord_w], want_best[ord_w], n_taps, max_pivs=max_pivs)
                k_n = nulls.shape[0]
                # Test particular + 3000 nullspace combos!
                base_p = u0_sub ^ ((At_sub @ part) & 1)
                s_base = np.where(base_p == 1, s1_sub, s0_sub)
                local_best = [(float(s_base.min()), part)]
                if k_n > 0:
                    AN = (At_sub @ nulls.T) & 1
                    R = 3000
                    C_r = rng.integers(0, 2, size=(k_n, R), dtype=np.uint8)
                    pm = base_p[:, None] ^ ((AN @ C_r) & 1)
                    sm = np.where(pm == 1, s1_sub[:, None], s0_sub[:, None])
                    mins = sm.min(axis=0)
                    # Keep top 8 distinct highest-min solutions for exact LP!
                    top_i = np.argsort(mins)[::-1][:10]
                    for bi in top_i:
                        tv = (part ^ ((C_r[:, bi] @ nulls) & 1)).astype(np.uint8)
                        local_best.append((float(mins[bi]), tv))
                # Run exact active-parity LP on top 8 from this (cname, max_pivs)!
                for pre_m, tv in local_best[:8]:
                    p_act = u0b ^ ((Atap @ tv) & 1)
                    A_act = np.where(p_act[:, None] == 1, A1s, A0s)
                    e_act = np.where(p_act == 1, e1s, e0s)
                    res = solve_lp_fast(A_act, e_act, tols)
                    if res is None: continue
                    dn, bn, mn = res
                    # Check exact integer margin on ws
                    sn = tols - np.abs(e_act + A_act @ dn + bn)
                    m_ws = float(sn.min())
                    top_cands.append((m_ws, pre_m, cname, max_pivs, tv, dn, bn))

        top_cands.sort(key=lambda r: r[0], reverse=True)
        print(f"\n[Epoch {epoch}] Top 10 working-set LP champions (vs skip 38,669,880):", flush=True)
        for r in top_cands[:10]:
            print(f"  ws_margin={r[0]:10.0f} (pre={r[1]:10.0f}, {r[2]}, pivs={r[3]}) -> est dph={phase_eq(r[0])-phase_eq(m0):+.4f} T", flush=True)

        # Verify top 3 distinct candidates on ALL 3,133,452 inputs!
        improved = False
        new_pts = set()
        for idx, (m_ws, pre_m, cname, mpiv, tv, dn, bn) in enumerate(top_cands[:3]):
            if m_ws <= best_3m_margin + 100_000:
                continue
            # Do 1-2 cutting-plane passes for THIS fixed tv on 3.13M to get its TRUE global 3.13M margin!
            d_v, b_v = dn.copy(), bn
            for cp in range(3):
                f3, m3, wx3, tx3 = scan_3m(tv, keys, d_v, b_v, collect_thresh=max(95_000_000, int(m_ws + 20_000_000)))
                new_pts.update(tx3.tolist())
                print(f"    [Verify cand#{idx} cp={cp}] 3.13M fails={f3}, margin={m3} (x={wx3}), ws_m={m_ws:.0f} [{time.time()-t0:.1f}s]", flush=True)
                if f3 == 0 and m3 > best_3m_margin:
                    best_3m_margin = m3
                    best_3m = (tv.copy(), d_v.copy(), b_v, m3, wx3)
                    dph = phase_eq(m3) - phase_eq(m0)
                    print(f"    *** NEW 3.13M CHAMPION!! margin={m3} (x={wx3}), phase={phase_eq(m3):.4f} (dph={dph:+.4f} T = {dph*36:+.2f} pts)!! ***", flush=True)
                    Path(__file__).with_name("best_phase_boost_taps.json").write_text(
                        json.dumps({"margin": int(m3), "worst_x": int(wx3), "phase": phase_eq(m3), "dph": dph,
                                    "score_delta": dph * 36.0, "source": f"{cname}_piv{mpiv}",
                                    "taps": vec_to_taps_dict(tv, keys),
                                    "delta": [int(x) for x in d_v], "bias": int(b_v)}, indent=2)
                    )
                    improved = True
                if m3 >= m_ws - 20:
                    break
                # Add missed points and re-solve LP for this fixed tv!
                ws_set.update(tx3.tolist())
                xs, tols, e0s, e1s, A0s, A1s, Atap, u0b = build_ws(sorted(ws_set))
                p_act = u0b ^ ((Atap @ tv) & 1)
                A_act = np.where(p_act[:, None] == 1, A1s, A0s)
                e_act = np.where(p_act == 1, e1s, e0s)
                res = solve_lp_fast(A_act, e_act, tols)
                if res is None: break
                d_v, b_v, m_ws = res

        # Update centers with our best 3.13M champion angle vector for the next epoch!
        if new_pts - ws_set:
            ws_set.update(new_pts)
            xs, tols, e0s, e1s, A0s, A1s, Atap, u0b = build_ws(sorted(ws_set))
        if improved:
            centers.append((f"champ_ep{epoch}", best_3m[1].copy(), best_3m[2]))
        else:
            break

    dph = phase_eq(best_3m_margin) - phase_eq(m0)
    print(f"\n=== FINAL FREE PHASE CHAMPION: margin={best_3m_margin} (vs skip {m0}), dph={dph:+.4f} T ({dph*36:+.2f} pts) ===", flush=True)

if __name__ == "__main__":
    main()
