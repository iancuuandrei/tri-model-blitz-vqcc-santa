"""_diag_pass_abc.py — 30s Windows diagnostic for Passes A, B, C:
  1. Exact DIV1 & DIV2 row-by-row carry-pebbling audit (static vs dyn_cin vs constant muxes).
  2. Exact 3.13M wrap/margin/33r+32r LP for T12 HO: S_cut in {12, 13, 14} x H in {4, 5} x off in {-4, -2}.
  3. Bounded-support min-rank quadratic search for 255-row classifiers (f8, f9, c8, k9, k10) -> saves k_classifiers_t12_opt.json!
  4. Exact MAIN bool-net audit (main_bool_nets.json) + y5_post14 with f22..f20 + t=18..14 M_14(v7, N20) flip count!
"""
import gc, json, math, os, sys, time
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from fit_t12_angles_and_clfs import build_exact_end_word_v6_33r, eval_t8_cr
from synth_bool import BoolNet, BoolNode, solve_gf2_affine, _synth_shannon_esop


@lru_cache(maxsize=None)
def dp_cost(n: int, s: int, cin_tmp: bool = False) -> float:
    if n <= 0: return 0.0
    s = min(s, n)
    if s >= n and (not cin_tmp or s >= n + 1): return float(n)
    def settle(p, d): return d & ~p & ~(p << 1) & ~1
    def pred_on(p, pos): return pos == 0 or bool((p >> (pos - 1)) & 1)
    layer = [{} for _ in range(n + 1)]
    for v in range(n, -1, -1):
        full = 1 << v; val = layer[v]; states = []
        for p in range(full):
            if p.bit_count() > s: continue
            allowed = (full - 1) & ~(p | (p << 1) | 1)
            sub = allowed
            while True:
                if not (v == n and p == 0 and sub == 0): states.append((p, sub))
                val[(p, sub)] = 0.0
                if sub == 0: break
                sub = (sub - 1) & allowed
        for _ in range(5000):
            ch = 0.0
            for p, d in states:
                held = p.bit_count(); best = 1e18
                for pos in range(min(v + 1, n)):
                    on = bool((p >> pos) & 1)
                    if not on and held < s and pred_on(p, pos):
                        if not (cin_tmp and pos == 0 and held >= s - 1):
                            p2 = p | (1 << pos); v2 = max(v, pos + 1)
                            c = 1.0 + (1.0 if (cin_tmp and pos == 0) else 0.0) + layer[v2][(p2, settle(p2, d))]
                            if c < best: best = c
                    if on:
                        p2 = p & ~(1 << pos)
                        if pred_on(p, pos):
                            if not (cin_tmp and pos == 0 and held >= s):
                                c = (0.5 if (cin_tmp and pos == 0) else 0.0) + val[(p2, settle(p2, d))]
                                if c < best: best = c
                        else:
                            c = 0.5 * val[(p2, settle(p2, d))] + 0.5 * val[(p2, settle(p2, d | (1 << pos)))]
                            if c < best: best = c
                if abs(best - val[(p, d)]) > ch: ch = abs(best - val[(p, d)])
                val[(p, d)] = best
            if ch < 1e-11: break
    return layer[0][(0, 0)]


def audit_div12():
    print("=== 1. DIV1 & DIV2 ROW-BY-ROW AUDIT ===")
    low_map = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    d1_f = d1_c = d1_o = 0.0
    for j in range(1, 18):
        p = low_map.get(j, -5); L = (14 - j) - p
        def d1_ex(pos):
            if pos == 13 - j: return 1
            iq = pos - 6 + j
            if 0 <= iq <= 6: return ("v", iq)
            ib = 6 - j - pos
            if 1 <= ib <= j: return ("s", ib)
            return 0
        add = ([1] + ["w"] * (L - 1)) if j in (1, 2) else [d1_ex(pos) for pos in range(p, 14 - j)]
        cin = 0 if j in (1, 2) else (d1_ex(p - 1) if j <= 5 else ("w" if j <= 16 else d1_ex(-6)))
        c = cin; sp = 0
        for ai in add:
            if ai == 0 and c == 0: c = 0; sp += 1
            elif ai == 1 and c == 1: c = 1; sp += 1
            elif (ai == 1 and c == 0) or (ai == 0 and c == 1): c = "w"; sp += 1
            else: break
        rem = L - sp; nc = max(0, rem - 1)
        has_mux = (7 <= j <= 16)
        mux_real = 0
        if has_mux:
            e1, e2 = d1_ex(-7), d1_ex(-6)
            mux_real = 0 if (e1 == e2 or (isinstance(e1, int) and isinstance(e2, int))) else 1
        s_av = (5 if j <= 4 else (3 if j == 5 else (2 if j == 6 else 0))) + 4
        fj = (rem if rem >= 1 else 0) + mux_real
        if has_mux:
            du = dp_cost(nc, min(s_av, nc), cin_tmp=True) + (1 if rem >= 1 else 0) if (mux_real and nc >= 2) else 999.0
            su = mux_real + dp_cost(nc, min(s_av - (1 if mux_real else 0), nc), cin_tmp=False) + (1 if rem >= 1 else 0)
            cu = du if (nc >= 6 and mux_real) else su
            bu = min(du, su)
            print(f"  DIV1 j={j:2d}: L={L:2d} nc={nc:2d} s={s_av} mux={mux_real} ({d1_ex(-7)},{d1_ex(-6)}) | cur={cu:5.2f} dyn={du:5.2f} stat={su:5.2f} best={bu:5.2f}")
        else:
            cu = bu = dp_cost(nc, min(s_av, nc), cin_tmp=False) + (1 if rem >= 1 else 0)
        d1_f += fj; d1_c += cu; d1_o += bu
    print(f"  DIV1 sum (excl 2b-rebuild): fwd={d1_f:.2f}, cur_u={d1_c:.2f}, best_u={d1_o:.2f} (save={d1_c-d1_o:.2f})")

    d2_f = d2_c = d2_o = 0.0
    for j in range(1, 19):
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1); L = (18 - j) - p
        def d2_ex(pos):
            i = pos - (9 - j)
            if i == 0 or i == 8: return 1
            if 1 <= i <= 7: return ("v", i - 1)
            return 0
        add = [d2_ex(pos) for pos in range(p, 18 - j)]
        cin = 0 if j <= 9 else ("z" if j == 10 else (d2_ex(-1) if j == 11 else "mux"))
        c = cin; sp = 0
        for ai in add:
            if ai == 0 and c == 0: c = 0; sp += 1
            elif ai == 1 and c == 1: c = 1; sp += 1
            elif (ai == 1 and c == 0) or (ai == 0 and c == 1): c = "w"; sp += 1
            else: break
        rem = L - sp; nc = max(0, rem - 1)
        has_mux = (j >= 12)
        mux_real = 0
        if has_mux:
            e1, e2 = d2_ex(p - 1), d2_ex(p - 2)
            mux_real = 0 if (e1 == e2 or (isinstance(e1, int) and isinstance(e2, int))) else 1
        s_av = 6 if j <= 11 else 5
        fj = (rem if rem >= 1 else 0) + mux_real
        if has_mux:
            su = mux_real + dp_cost(nc, min(s_av - 1, nc), cin_tmp=False) + (1 if rem >= 1 else 0)
            du = dp_cost(nc, min(s_av, nc), cin_tmp=True) + (1 if rem >= 1 else 0) if (mux_real and nc >= 2) else 999.0
            no_c = dp_cost(nc, min(s_av, nc), cin_tmp=False) + (1 if rem >= 1 else 0) if mux_real == 0 else 999.0
            cu = su
            bu = min(su, du, no_c)
            print(f"  DIV2 j={j:2d}: L={L:2d} sp={sp} nc={nc:2d} s={s_av} mux={mux_real} ({d2_ex(p-1)},{d2_ex(p-2)}) | cur={cu:5.2f} dyn={du:5.2f} noc={no_c:5.2f} best={bu:5.2f}")
        else:
            cu = bu = dp_cost(nc, min(s_av, nc), cin_tmp=False) + (1 if rem >= 1 else 0)
        d2_f += fj; d2_c += cu; d2_o += bu
    print(f"  DIV2 sum (excl 1b-rebuild): fwd={d2_f:.2f}, cur_u={d2_c:.2f}, best_u={d2_o:.2f} (save={d2_c-d2_o:.2f})")


def quick_lp_33r_32r(xs, k, y, label):
    B33 = build_exact_end_word_v6_33r(k, y)
    ct_eighths = (
        (k >= 8).astype(np.int64) + 2 * (k == 9).astype(np.int64)
        - ((k == 9) & (y[3] == 1)).astype(np.int64) - 2 * (k == 10).astype(np.int64)
        - 2 * ((k == 10) & (y[3] == 1)).astype(np.int64) - ((k == 10) & (y[4] == 1)).astype(np.int64)
    )
    M64 = float(1 << 64)
    inv_sq = 1.0 / np.sqrt(xs.astype(np.float64))
    tol_u = np.floor((2.0 ** 40) * inv_sq).astype(np.float64)
    tgt_u = (inv_sq % 1.0) * M64
    N = len(xs)
    for nr in (33, 32):
        mask = (1 << nr) - 1
        C = (~B33) & mask
        nom_u = ct_eighths.astype(np.float64) * float(1 << 61)
        for j in range(nr):
            nom_u = nom_u + (((C >> j) & 1).astype(np.float64) * float(1 << (60 - j)))
        e0 = np.mod(nom_u - tgt_u + 0.5 * M64, M64) - 0.5 * M64
        shifts = np.arange(nr, dtype=np.int64)
        active = set(range(256))
        active.update(np.argpartition(e0 - tol_u, -2500)[-2500:].tolist())
        active.update(np.argpartition(-e0 - tol_u, -2500)[-2500:].tolist())
        dv = np.zeros(nr, dtype=np.float64); m_val = -1e18
        for rnd in range(8):
            act = np.array(sorted(active), dtype=np.int64)
            A = ((C[act, None] >> shifts[None, :]) & 1).astype(np.float64)
            ones = np.ones((len(act), 1), dtype=np.float64)
            res = linprog(np.array([0.0]*nr + [-1.0]), A_ub=np.vstack([np.hstack([A, ones]), np.hstack([-A, ones])]),
                          b_ub=np.concatenate([tol_u[act] - e0[act], tol_u[act] + e0[act]]), bounds=(-1e13, 1e13), method="highs")
            if not res.success: m_val = -1e18; break
            dv = res.x[:nr]; m_val = float(res.x[nr])
            new_rows = []
            for st in range(0, N, 500000):
                en = min(N, st + 500000); Cc = C[st:en]
                dp = np.zeros(en - st, dtype=np.float64)
                for j in range(nr):
                    if dv[j] != 0.0: dp += ((Cc >> j) & 1) * dv[j]
                viol = m_val - (tol_u[st:en] - np.abs(e0[st:en] + dp))
                bad = np.nonzero(viol > 100.0)[0]
                if len(bad) > 0:
                    if len(bad) > 1500: bad = bad[np.argpartition(viol[bad], -1500)[-1500:]]
                    new_rows.extend((st + bad).tolist())
            if not new_rows: break
            before = len(active); active.update(new_rows)
            if len(active) == before: break
        min_sl = 1e30
        for st in range(0, N, 500000):
            en = min(N, st + 500000); Cc = C[st:en]
            dp = np.zeros(en - st, dtype=np.float64)
            for j in range(nr):
                if dv[j] != 0.0: dp += ((Cc >> j) & 1) * dv[j]
            sl = tol_u[st:en] - np.abs(e0[st:en] + dp)
            ms = float(sl.min())
            if ms < min_sl: min_sl = ms
        if min_sl > 0:
            eps_m = math.pi * (min_sl / M64) / float(nr)
            c_rot = float(nr) * (28.798879 + 0.56 * math.log2(2.33396248e-13 / eps_m)) / 4.0
            print(f"    {label} [{nr}r]: PASS margin={min_sl:,.0f} ({min_sl/58803292:.2f}x 19ac), C_rot={c_rot:.3f}", flush=True)
        else:
            print(f"    {label} [{nr}r]: FAIL margin={min_sl:,.0f}", flush=True)


def min_rank_quad_synth(X: np.ndarray, y: np.ndarray, in_names: list[str], label: str, n_trials: int = 350):
    N, k = X.shape
    aff = solve_gf2_affine(X, y)
    if aff is not None:
        print(f"  {label:14s} (N={N:3d}, k={k:2d}): 0 ANDs (AFFINE!!)", flush=True)
        return {"k": k, "in_names": in_names, "nodes": [], "out_const": aff[0], "out_lin": list(aff[1])}
    rng = np.random.default_rng(12345)
    best_r = 999
    best_net = None
    m_min = max(3, int(math.ceil((math.sqrt(1 + 8 * N) - 1) / 2)) - 2)
    m_cands = sorted(set([m for m in range(min(k, m_min), min(k, 23) + 1)] + [k]))
    for sub_m in m_cands:
        tr_lim = 1 if sub_m == k else (80 if sub_m <= 18 else 40)
        for tr in range(tr_lim):
            cols = np.arange(k) if sub_m == k else np.sort(rng.choice(k, size=sub_m, replace=False))
            sub_pairs = [(a, b) for a in range(sub_m) for b in range(a + 1, sub_m)]
            nc = 1 + sub_m + len(sub_pairs)
            if nc < N and sub_m < k: continue
            p_perm = rng.permutation(len(sub_pairs))
            M = np.empty((N, nc + 1), dtype=np.uint8)
            M[:, 0] = 1
            M[:, 1 : 1 + sub_m] = X[:, cols]
            for ip, pi in enumerate(p_perm):
                a, b = sub_pairs[pi]
                M[:, 1 + sub_m + ip] = X[:, cols[a]] & X[:, cols[b]]
            M[:, -1] = y
            pivs = []; r = 0
            for c in range(nc):
                ones = np.nonzero(M[r:, c])[0]
                if len(ones) == 0: continue
                p = r + int(ones[0])
                if p != r: M[[r, p]] = M[[p, r]]
                others = np.nonzero(M[:, c])[0]; others = others[others != r]
                if len(others): M[others] ^= M[r]
                pivs.append((r, c)); r += 1
                if r == N: break
            if np.any(M[r:, -1]): continue
            sol = np.zeros(nc, dtype=np.uint8)
            for rr, cc in pivs: sol[cc] = M[rr, -1]
            Qm = np.zeros((sub_m, sub_m), dtype=np.uint8)
            for ip, pi in enumerate(p_perm):
                if sol[1 + sub_m + ip]:
                    a, b = sub_pairs[pi]; Qm[a, b] = 1; Qm[b, a] = 1
            Q_work = Qm.copy(); lv = sol[1 : 1 + sub_m].copy(); oc = int(sol[0])
            nodes = []
            while True:
                nz = np.argwhere(np.triu(Q_work, 1))
                if len(nz) == 0: break
                a, b = int(nz[0, 0]), int(nz[0, 1])
                ra = Q_work[a].copy(); rb = Q_work[b].copy()
                la = [int(cols[i]) for i in np.nonzero(ra)[0]]
                lb = [int(cols[i]) for i in np.nonzero(rb)[0]]
                nodes.append({"ca": 0, "la": la, "cb": 0, "lb": lb})
                Q_work ^= (np.outer(ra, rb) ^ np.outer(rb, ra)); np.fill_diagonal(Q_work, 0)
                lv ^= (ra & rb)
            if len(nodes) < best_r:
                best_r = len(nodes)
                ol = [int(cols[i]) for i in np.nonzero(lv)[0]] + [k + g for g in range(len(nodes))]
                net_d = {"k": k, "in_names": in_names, "nodes": nodes, "out_const": oc, "out_lin": ol}
                net = BoolNet(k, [BoolNode(nd["ca"], tuple(nd["la"]), nd["cb"], tuple(nd["lb"])) for nd in nodes], oc, tuple(ol))
                assert np.array_equal(net.eval(X), y)
                best_net = net_d
        if best_r <= (2 if N < 50 else 6): break
    print(f"  {label:14s} (N={N:3d}, k={k:2d}): BEST = {best_r} Depth-1 ANDs!", flush=True)
    return best_net


def main():
    t0 = time.perf_counter()
    audit_div12()

    print("\n=== 2. T12 HO VARIANTS (S=12,13,14 x H=4,5 x off=-4,-2) ===", flush=True)
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    v7 = Q - 128
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    del s1, z2; gc.collect()

    L_orig = P19 & 127
    Pu = P19 & ((1 << 19) - 1)
    z = [None, ((Pu >> 18) & 1).astype(np.int64)] + [(1 - ((Pu >> (19 - j)) & 1)).astype(np.int64) for j in range(2, 13)]
    W3 = sum((1 - (z[3] ^ z[9 - b])) << b for b in range(6))
    W4 = sum((1 - (z[4] ^ z[8 - b])) << b for b in range(4))
    W5_p = (1 - (z[5] ^ z[7])) + 2 * (1 - (z[5] ^ z[6]))
    Hc = P19 >> 14; Bc = (Hc << 14) + (1 << 13)
    cube5 = np.floor((Bc.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
    qc = cube5 >> 1
    max_s345 = int((L_orig + W5_p + (qc + 11) + W4 + 32 + W3 + 2).max())
    print(f"  T12-V2 exact max(L_orig + W5 + W4 + W3 + 2) over ALL 3.13M x = {max_s345} (must be < 256!)", flush=True)

    for S_cut, H, off in [(14, 5, -2), (13, 5, -2), (13, 4, -4), (12, 5, -2), (12, 4, -4)]:
        Cp = eval_t8_cr(P19, S_cut=S_cut, cube_bits=H, off=off)
        raw_N = 2 * P19 + Cp
        nw = int(np.sum((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
        if nw > 0:
            print(f"  S={S_cut} H={H} off={off}: WRAP={nw}!", flush=True)
            continue
        N20 = imodel._wrap(raw_N ^ f9, 20)
        y_tmp, _ = imodel.main_div(Q, N20, tail=7, top=18)
        quick_lp_33r_32r(xs, k, y_tmp, f"S={S_cut} H={H} off={off}")
        del y_tmp, N20; gc.collect()

    print("\n=== 3. MIN-RANK 255-ROW CLASSIFIER SEARCH (for S=14 H5 off=-2) ===", flush=True)
    Cp14 = eval_t8_cr(P19, S_cut=14, cube_bits=5, off=-2)
    N20 = imodel._wrap((2 * P19 + Cp14) ^ f9, 20)
    m255 = (xs <= 255)
    y_255, V_255 = imodel.main_div(Q[m255], N20[m255], tail=7, top=18)
    c8_255 = (k[m255] >= 8).astype(np.uint8)
    k9_255 = (k[m255] == 9).astype(np.uint8)
    k10_255 = (k[m255] == 10).astype(np.uint8)
    X_f8 = np.column_stack([((v7[m255] >> i) & 1) for i in range(7)] + [((D_div2[m255] >> i) & 1) for i in range(18)]).astype(np.uint8)
    n_f8 = [f"v{i}" for i in range(7)] + [f"d2_{i}" for i in range(18)]
    X_f9 = np.column_stack([((v7[m255] >> i) & 1) for i in range(7)] + [((N20[m255] >> i) & 1) for i in range(20)]).astype(np.uint8)
    n_f9 = [f"v{i}" for i in range(7)] + [f"n{i}" for i in range(20)]
    X_end = np.column_stack([((v7[m255] >> i) & 1) for i in range(4)] + [y_255[j] for j in range(3, 28)] + [(V_255 & 1), ((V_255 >> 1) & 1)]).astype(np.uint8)
    n_end = [f"v{i}" for i in range(4)] + [f"y{j}" for j in range(3, 28)] + ["rem0", "rem1"]
    X_pre = np.column_stack([((v7[m255] >> i) & 1) for i in range(7)] + [y_255[j] for j in range(6, 28)] + [(V_255 & 1), ((V_255 >> 1) & 1)]).astype(np.uint8)
    n_pre = [f"v{i}" for i in range(7)] + [f"y{j}" for j in range(6, 28)] + ["rem0", "rem1"]

    clf_f8 = min_rank_quad_synth(X_f8, f8[m255].astype(np.uint8), n_f8, "f8_div2")
    clf_f9 = min_rank_quad_synth(X_f9, f9[m255].astype(np.uint8), n_f9, "f9_ho")
    clf_c8 = min_rank_quad_synth(X_end, c8_255, n_end, "c8_end")
    clf_c8_pre = min_rank_quad_synth(X_pre, c8_255, n_pre, "c8_pre_y35")
    clf_k9 = min_rank_quad_synth(X_end[c8_255 == 1], k9_255[c8_255 == 1], n_end, "k9_given_c8")
    clf_k10 = min_rank_quad_synth(X_end[c8_255 == 1], k10_255[c8_255 == 1], n_end, "k10_given_c8")
    with open(os.path.join(BASE, "k_classifiers_t12_opt.json"), "w") as fp:
        json.dump({"f8_div2": clf_f8, "f9_ho": clf_f9, "c8_end": clf_c8, "c8_pre_y35": clf_c8_pre,
                   "k9_given_c8": clf_k9, "k10_given_c8": clf_k10}, fp, indent=2)
    print("  Saved k_classifiers_t12_opt.json!", flush=True)

    print("\n=== 4. MAIN BOOL-NETS & t=18..14 AUDIT ===", flush=True)
    mn = json.load(open(os.path.join(BASE, "main_bool_nets.json")))
    for nm, nd in mn.items():
        print(f"  main_bool_nets[{nm:16s}]: k={nd['k']:2d}, nodes={len(nd['nodes']):2d}, inputs={nd['in_names']}")
    idx_s = np.concatenate([np.arange(0, 50000), np.linspace(50000, len(xs) - 1, 200000, dtype=np.int64)])
    ys, _ = imodel.main_div(Q[idx_s], N20[idx_s], tail=7, top=18)
    v7s = v7[idx_s]; N20s = N20[idx_s]
    n_flip_3 = n_flip_4 = n_flip_5 = 0
    for vv in range(128):
        mk = (v7s == vv)
        if len(np.unique(ys[3][mk])) > 1: n_flip_3 += 1
        if len(np.unique(ys[4][mk])) > 1: n_flip_4 += 1
        if len(np.unique(ys[5][mk])) > 1: n_flip_5 += 1
    print(f"  v7 values (out of 128) where y[k] varies with N20: y3={n_flip_3}, y4={n_flip_4}, y5={n_flip_5}", flush=True)
    ds = (257 + 2 * v7s).astype(np.int64)
    V14_f = N20s.copy() & ((1 << 24) - 1)
    V14_f = (V14_f + ((253 - 6 * v7s) << 17)) & ((1 << 24) - 1)
    for yk, sh in [(ys[3], 16), (ys[4], 15), (ys[5], 14)]:
        V14_f = np.where(yk == 0, ((~V14_f) + (ds << sh)) ^ ((1 << 24) - 1), V14_f + (ds << sh)) & ((1 << 24) - 1)
    match_y6 = float(np.mean(((V14_f >> 23) & 1) == ys[6]))
    print(f"  Check V14_f[23] == y[6]: {match_y6:.6f} (1.000 = exact!)", flush=True)
    keys = (v7s << 4) | ((V14_f >> 20) & 15)
    uk, ui = np.unique(keys, return_index=True)
    X_y5_ext = np.column_stack([((v7s[ui] >> i) & 1) for i in range(7)] + [((V14_f[ui] >> b) & 1) for b in (23, 22, 21, 20)]).astype(np.uint8)
    y5_u = ys[5][ui].astype(np.uint8)
    for use_cols, tag in [(list(range(8)), "v0..6+f23 (8b)"), (list(range(9)), "v0..6+f23,22 (9b)"), (list(range(11)), "v0..6+f23..20 (11b)")]:
        sub_k = np.zeros(len(uk), dtype=np.int64)
        for ci, c in enumerate(use_cols): sub_k |= (X_y5_ext[:, c].astype(np.int64) << ci)
        u2, i2 = np.unique(sub_k, return_index=True)
        net = _synth_shannon_esop(X_y5_ext[i2][:, use_cols], y5_u[i2])
        ok = np.array_equal(net.eval(X_y5_ext[:, use_cols]), y5_u)
        print(f"  Shannon y5_post14 on {tag}: {len(net.nodes)} ANDs (exact={ok}, rows={len(u2)})", flush=True)
    print(f"Total diag time: {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
