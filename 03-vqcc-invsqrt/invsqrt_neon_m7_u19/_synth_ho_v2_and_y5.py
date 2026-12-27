"""_synth_ho_v2_and_y5.py — Fixed (sum_w2=5453 -> W_cube = g1s + 2*g2s + 8 + 32!) T12-V2 verification
over ALL 3,133,452 x, writes `ho_t12_v2_nets.json`, AND Depth-1 quadratic / PySAT compression of ALL
`main_bool_nets.json` functions -> writes `main_bool_nets_v2.json`!
"""
import gc, json, math, os, sys, time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from fit_t12_angles_and_clfs import eval_t8_cr
from synth_bool import BoolNet, BoolNode, _synth_shannon_esop, solve_gf2_affine


def _dedup(X: np.ndarray, y: np.ndarray):
    k = X.shape[1]
    keys = np.zeros(len(X), dtype=np.int64)
    for i in range(k):
        keys |= (X[:, i].astype(np.int64) << i)
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]; ys = y[order]
    same = (ks[1:] == ks[:-1])
    if np.any(same & (ys[1:] != ys[:-1])):
        return None, None, int(np.sum(same & (ys[1:] != ys[:-1])))
    first = np.concatenate([[True], ~same])
    idx = order[first]
    return X[idx], y[idx], 0


def _try_depth1_quad(Xu: np.ndarray, yu: np.ndarray, in_names: list[str], n_trials: int = 80):
    """Find minimal-AND Depth-1 quadratic BoolNet (0.00-Toffoli HMR+CZ erase!) if degree <= 2 exists."""
    N, k = Xu.shape
    aff = solve_gf2_affine(Xu, yu)
    if aff is not None:
        return {"k": k, "in_names": in_names, "nodes": [], "out_const": aff[0], "out_lin": list(aff[1]), "depth1": True}
    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    nc = 1 + k + len(pairs)
    rng = np.random.default_rng(2026)
    best_r = 999; best_net = None

    def _solve_perm(cols_idx, perm_pairs):
        m = len(cols_idx)
        sp = [(a, b) for a in range(m) for b in range(a + 1, m)]
        nc2 = 1 + m + len(sp)
        M = np.empty((N, nc2 + 1), dtype=np.uint8)
        M[:, 0] = 1
        M[:, 1 : 1 + m] = Xu[:, cols_idx]
        for ip, pi in enumerate(perm_pairs):
            a, b = sp[pi]
            M[:, 1 + m + ip] = Xu[:, cols_idx[a]] & Xu[:, cols_idx[b]]
        M[:, -1] = yu
        pivs = []; r = 0
        for c in range(nc2):
            ones = np.nonzero(M[r:, c])[0]
            if len(ones) == 0: continue
            p = r + int(ones[0])
            if p != r: M[[r, p]] = M[[p, r]]
            others = np.nonzero(M[:, c])[0]; others = others[others != r]
            if len(others): M[others] ^= M[r]
            pivs.append((r, c)); r += 1
            if r == N: break
        if np.any(M[r:, -1]): return None
        sol = np.zeros(nc2, dtype=np.uint8)
        for rr, cc in pivs: sol[cc] = M[rr, -1]
        Qm = np.zeros((m, m), dtype=np.uint8)
        for ip, pi in enumerate(perm_pairs):
            if sol[1 + m + ip]:
                a, b = sp[pi]; Qm[a, b] = 1; Qm[b, a] = 1
        Qw = Qm.copy(); lv = sol[1 : 1 + m].copy(); oc = int(sol[0])
        nodes = []
        while True:
            nz = np.argwhere(np.triu(Qw, 1))
            if len(nz) == 0: break
            a, b = int(nz[0, 0]), int(nz[0, 1])
            ra = Qw[a].copy(); rb = Qw[b].copy()
            la = [int(cols_idx[i]) for i in np.nonzero(ra)[0]]
            lb = [int(cols_idx[i]) for i in np.nonzero(rb)[0]]
            nodes.append({"ca": 0, "la": la, "cb": 0, "lb": lb})
            Qw ^= (np.outer(ra, rb) ^ np.outer(rb, ra)); np.fill_diagonal(Qw, 0)
            lv ^= (ra & rb)
        ol = [int(cols_idx[i]) for i in np.nonzero(lv)[0]] + [k + g for g in range(len(nodes))]
        return {"k": k, "in_names": in_names, "nodes": nodes, "out_const": oc, "out_lin": ol, "depth1": True}

    # First check full k with identity + random pair orders
    all_c = np.arange(k)
    res0 = _solve_perm(all_c, np.arange(len(pairs)))
    if res0 is None:
        return None
    best_net = res0; best_r = len(res0["nodes"])
    for tr in range(n_trials):
        r2 = _solve_perm(all_c, rng.permutation(len(pairs)))
        if r2 is not None and len(r2["nodes"]) < best_r:
            best_r = len(r2["nodes"]); best_net = r2
            if best_r <= 2: break
    # Verify
    net = BoolNet(k, [BoolNode(nd["ca"], tuple(nd["la"]), nd["cb"], tuple(nd["lb"])) for nd in best_net["nodes"]],
                  best_net["out_const"], tuple(best_net["out_lin"]))
    assert np.array_equal(net.eval(Xu), yu)
    return best_net


def _synth_best(X: np.ndarray, y: np.ndarray, in_names: list[str], label: str, try_sat_max: int = 5):
    Xu, yu, conf = _dedup(X, y)
    if conf > 0:
        print(f"  {label:20s}: INCONSISTENT ({conf} conflicts) on {in_names}", flush=True)
        return None
    k = Xu.shape[1]
    aff = solve_gf2_affine(Xu, yu)
    if aff is not None:
        print(f"  {label:20s}: 0 ANDs (AFFINE!) on {len(Xu)} rows, k={k}", flush=True)
        return {"k": k, "in_names": in_names, "nodes": [], "out_const": aff[0], "out_lin": list(aff[1])}

    # 1. Try Depth-1 quadratic (0-Tof HMR+CZ erase!)
    d1 = _try_depth1_quad(Xu, yu, in_names, n_trials=60)
    d1_str = f"D1-quad={len(d1['nodes'])}" if d1 is not None else "D1-quad=None"

    # 2. Try randomized Shannon-ESOP
    rng = np.random.default_rng(77)
    best = _synth_shannon_esop(Xu, yu)
    for _ in range(25):
        perm = rng.permutation(k)
        net_p = _synth_shannon_esop(Xu[:, perm], yu)
        if len(net_p.nodes) < len(best.nodes):
            inv_p = [int(perm[i]) for i in range(k)]
            nodes_b = [BoolNode(nd.const_a, tuple(inv_p[j] if j < k else j for j in nd.lin_a),
                                nd.const_b, tuple(inv_p[j] if j < k else j for j in nd.lin_b)) for nd in net_p.nodes]
            ol_b = tuple(inv_p[j] if j < k else j for j in net_p.out_lin)
            nb = BoolNet(k, nodes_b, net_p.out_const, ol_b)
            assert np.array_equal(nb.eval(Xu), yu)
            best = nb

    # 3. Try PySAT for small tables (N <= 160, G <= try_sat_max)
    try:
        from pysat.solvers import Cadical153
        has_sat = True
    except Exception:
        has_sat = False
    if has_sat and len(Xu) <= 160 and len(best.nodes) >= 3:
        N_r = len(Xu)
        def _try_sat_g(G: int):
            nxt = [1]
            def nv(): v = nxt[0]; nxt[0] += 1; return v
            ca = [nv() for _ in range(G)]; cb = [nv() for _ in range(G)]
            la = [[nv() for _ in range(k + g)] for g in range(G)]
            lb = [[nv() for _ in range(k + g)] for g in range(G)]
            co = nv(); lo = [nv() for _ in range(k + G)]
            s = Cadical153()
            def add_xor(lits, rhs):
                if not lits:
                    if rhs: s.add_clause([])
                    return
                cur = lits[0]
                for x in lits[1:]:
                    z = nv()
                    s.add_clause([-cur, -x, -z]); s.add_clause([cur, x, -z])
                    s.add_clause([cur, -x, z]); s.add_clause([-cur, x, z])
                    cur = z
                s.add_clause([cur if rhs else -cur])
            for r in range(N_r):
                v_r = [int(Xu[r, i]) for i in range(k)]
                v_var = [None] * k
                for g in range(G):
                    av = nv(); bv = nv(); gv = nv()
                    a_terms = [ca[g]] + [la[g][j] for j in range(k) if v_r[j]]
                    b_terms = [cb[g]] + [lb[g][j] for j in range(k) if v_r[j]]
                    for j in range(k, k + g):
                        pa = nv(); s.add_clause([-pa, la[g][j]]); s.add_clause([-pa, v_var[j]]); s.add_clause([pa, -la[g][j], -v_var[j]]); a_terms.append(pa)
                        pb = nv(); s.add_clause([-pb, lb[g][j]]); s.add_clause([-pb, v_var[j]]); s.add_clause([pb, -lb[g][j], -v_var[j]]); b_terms.append(pb)
                    add_xor(a_terms + [av], 0); add_xor(b_terms + [bv], 0)
                    s.add_clause([-gv, av]); s.add_clause([-gv, bv]); s.add_clause([gv, -av, -bv])
                    v_var.append(gv)
                o_terms = [co] + [lo[j] for j in range(k) if v_r[j]]
                for j in range(k, k + G):
                    po = nv(); s.add_clause([-po, lo[j]]); s.add_clause([-po, v_var[j]]); s.add_clause([po, -lo[j], -v_var[j]]); o_terms.append(po)
                add_xor(o_terms, int(yu[r]))
            s.conf_budget(80000)
            ok = s.solve_limited()
            if ok is True:
                mod = set(s.get_model())
                nodes_s = [BoolNode(1 if ca[g] in mod else 0, tuple(j for j in range(k+g) if la[g][j] in mod),
                                    1 if cb[g] in mod else 0, tuple(j for j in range(k+g) if lb[g][j] in mod)) for g in range(G)]
                ns = BoolNet(k, nodes_s, 1 if co in mod else 0, tuple(j for j in range(k+G) if lo[j] in mod))
                s.delete()
                if np.array_equal(ns.eval(Xu), yu): return ns
            else:
                s.delete()
            return None

        g_lim = min(try_sat_max, len(best.nodes) - 1, 5 if N_r <= 128 else 4)
        for G in range(1, g_lim + 1):
            ns = _try_sat_g(G)
            if ns is not None:
                best = ns; break

    # Prefer D1-quad if D1-quad ANDs <= 1.35 * len(best.nodes) (because D1-quad has 0.00-Tof HMR+CZ erase!)
    out_sh = {
        "k": k, "in_names": in_names,
        "nodes": [{"ca": nd.const_a, "la": list(nd.lin_a), "cb": nd.const_b, "lb": list(nd.lin_b)} for nd in best.nodes],
        "out_const": best.out_const, "out_lin": list(best.out_lin),
    }
    print(f"  {label:20s}: Shannon/SAT={len(best.nodes):2d} ANDs | {d1_str:12s} (rows={len(Xu):3d}, k={k:2d})", flush=True)
    if d1 is not None and len(d1["nodes"]) <= len(best.nodes) + 1:
        return d1
    return out_sh


def main():
    t0 = time.perf_counter()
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
    del s1, z2, D_div2; gc.collect()

    # 1. Verify EXACT T12-V2 algebra across ALL 3,133,452 x (sum_w2 = 5453 -> W_cube = g1s + 2*g2s + 8 + 32!)
    Cp = eval_t8_cr(P19, S_cut=14, cube_bits=5, off=-2)
    Pu = P19 & ((1 << 19) - 1)
    L_old = Pu & 127
    T_old = (Pu >> 7) & 4095
    z = [None, (T_old >> 11) & 1] + [1 - ((T_old >> (12 - j)) & 1) for j in range(2, 13)]
    eq = lambda i, j: 1 - (z[i] ^ z[j])
    a0, a1, a2, a3, a4 = eq(2,12), eq(3,11), eq(4,10), eq(5,9), eq(6,8)
    b0, b1, b2, b3, b4, b5 = eq(1,12), eq(2,11), eq(3,10), eq(4,9), eq(5,8), eq(6,7)
    c01 = (a0 & a1) | (a0 & a2) | (a1 & a2); s01 = a0 ^ a1 ^ a2
    c02 = (s01 & a3) | (s01 & a4) | (a3 & a4)
    c11 = (b0 & b1) | (b0 & b2) | (b1 & b2); s11 = b0 ^ b1 ^ b2
    c12 = (b3 & b4) | (b3 & b5) | (b4 & b5); s12 = b3 ^ b4 ^ b5
    cm1 = (c01 & c02) | (c01 & s11) | (c02 & s11); sm1 = c01 ^ c02 ^ s11
    ca3, ca2, ca1, ca0 = eq(1,2), eq(1,3), eq(1,4), eq(1,5)
    f_lut = np.array([0,0,0,0,0,0,1,1,1,2,2,3,4,5,6,7], dtype=np.int64)
    fv = f_lut[(ca3 << 3) | (ca2 << 2) | (ca1 << 1) | ca0]
    g2 = (fv >> 2) & 1; g1 = (fv >> 1) & 1; g0 = fv & 1
    s_sgn = (T_old >> 11) & 1
    cm2 = (sm1 & s12) | (sm1 & g0) | (s12 & g0)

    g1s = g1 ^ s_sgn; g2s = g2 ^ s_sgn
    W_cube = g1s + 2*g2s + 8 + 32                          # EXACT 40 + g1s + 2*g2s (cin=0!)
    W_5 = eq(5,7) + 2*eq(5,6) + 4*(1 - s_sgn) + (s_sgn & (1 - g0))
    W_4 = sum(eq(4, 8 - b) << b for b in range(4)) + cm2
    W_3 = sum(eq(3, 9 - b) << b for b in range(6)) + cm1
    W_2 = sum(eq(2, 10 - b) << b for b in range(7)) + c12
    W_1 = sum(eq(1, 11 - b) << b for b in range(7)) + c11
    H_pair = eq(1,4) + eq(2,3) + 2*eq(1,3) + 4*eq(1,2)

    s_345 = L_old + W_cube + W_5 + W_4 + W_3
    s_all = s_345 + W_2 + W_1
    c_L = s_all >> 7; L_new = s_all & 127
    H_add = c_L + H_pair - 3
    T_new = (T_old + H_add) & 4095
    P19_new_got = (T_new << 7) | L_new
    P19_new_exp = (Pu + (Cp >> 1)) & ((1 << 19) - 1)
    n_bad = int(np.count_nonzero(P19_new_got != P19_new_exp))
    if n_bad > 0:
        bad_i = int(np.nonzero(P19_new_got != P19_new_exp)[0][0])
        print(f"DEBUG mismatch {n_bad}: idx={bad_i}, P19={P19[bad_i]}, got={P19_new_got[bad_i]}, exp={P19_new_exp[bad_i]}, diff={(P19_new_got[bad_i]-P19_new_exp[bad_i]) & ((1<<19)-1)}")
        raise AssertionError("mismatch")
    print(f"=== 1. T12-V2 ALGEBRA 100.000% EXACT OVER ALL 3,133,452 x! ===", flush=True)
    print(f"  max(L+Wcube+W5+W4+W3)={int(s_345.max())} (<256!), c_L in [{int(c_L.min())},{int(c_L.max())}], H_add in [{int(H_add.min())},{int(H_add.max())}]", flush=True)

    # 2. Synthesize exact T12-V2 HO nets!
    print("\n=== 2. SYNTHESIZING T12-V2 HO NETS -> ho_t12_v2_nets.json ===", flush=True)
    h0 = (H_add & 1).astype(np.uint8)
    h1 = ((H_add >> 1) & 1).astype(np.uint8)
    h2 = ((H_add >> 2) & 1).astype(np.uint8)
    h3 = ((H_add >> 3) & 1).astype(np.uint8)
    assert np.array_equal(h0, ((T_new ^ T_old) & 1).astype(np.uint8))

    out_nets = {}
    X_rc = np.column_stack([((np.arange(16) >> i) & 1) for i in range(4)]).astype(np.uint8)
    out_nets["r_c"] = _synth_best(X_rc, (f_lut & 1).astype(np.uint8), ["a0", "a1", "a2", "a3"], "r_c")

    for lo_b in (7, 6):
        X_pre = np.column_stack([((T_old >> b) & 1) for b in range(lo_b, 12)] + [h0, h1]).astype(np.uint8)
        nm_pre = [f"to{b}" for b in range(lo_b, 12)] + ["h0", "h1"]
        n2 = _synth_best(X_pre, h2, nm_pre, f"h2_pre(T{lo_b}..11)")
        n3 = _synth_best(X_pre, h3, nm_pre, f"h3_pre(T{lo_b}..11)")
        if n2 is not None and n3 is not None:
            out_nets["h2_pre"] = n2; out_nets["h3_pre"] = n3; break

    for lo_b in (7, 6, 5):
        X_p3 = np.column_stack([((T_new >> b) & 1) for b in range(lo_b, 12)] + [h0, h1]).astype(np.uint8)
        nm_p3 = [f"tn{b}" for b in range(lo_b, 12)] + ["h0", "h1"]
        n3p = _synth_best(X_p3, h3, nm_p3, f"h3_post(T{lo_b}..11)")
        if n3p is not None:
            out_nets["h3_post"] = n3p; break

    for lo_b in (7, 6, 5, 4):
        X_p1 = np.column_stack([((T_new >> b) & 1) for b in range(lo_b, 12)] + [h0]).astype(np.uint8)
        nm_p1 = [f"tn{b}" for b in range(lo_b, 12)] + ["h0"]
        n1p = _synth_best(X_p1, h1, nm_p1, f"h1_post(T{lo_b}..11)")
        if n1p is not None:
            out_nets["h1_post"] = n1p; break

    with open(os.path.join(BASE, "ho_t12_v2_nets.json"), "w") as fp:
        json.dump(out_nets, fp, indent=2)
    print("  Saved ho_t12_v2_nets.json!", flush=True)

    # 3. Synthesize Depth-1 quadratic / PySAT upgrades for ALL MAIN & Y35 nets!
    print("\n=== 3. MAIN & Y35 DEPTH-1 QUADRATIC / PYSAT COMPRESSION ===", flush=True)
    N20 = imodel._wrap((2 * P19 + Cp) ^ f9, 20)
    del P19, Cp, Pu, L_old, T_old, T_new; gc.collect()
    y_all, _ = imodel.main_div(Q, N20, tail=7, top=18)
    ds = (257 + 2 * v7).astype(np.int64)
    # Exact V17, V16, V15, V14 mod 2^24 over ALL 3,133,452 x!
    V17 = (N20 + ((253 - 6 * v7) << 17)) & ((1 << 24) - 1)
    V16 = np.where(y_all[3] == 0, ((~V17) + (ds << 16)) ^ ((1 << 24) - 1), V17 + (ds << 16)) & ((1 << 24) - 1)
    V15 = np.where(y_all[4] == 0, ((~V16) + (ds << 15)) ^ ((1 << 24) - 1), V16 + (ds << 15)) & ((1 << 24) - 1)
    V14 = np.where(y_all[5] == 0, ((~V15) + (ds << 14)) ^ ((1 << 24) - 1), V15 + (ds << 14)) & ((1 << 24) - 1)

    mn = json.load(open(os.path.join(BASE, "main_bool_nets.json")))
    print("  Current y6_from_v7_y78:", json.dumps(mn["y6_from_v7_y78"]), flush=True)
    mn_v2 = dict(mn)

    # Check Depth-1 / PySAT for y3_pre16, y3_xor_y4_pre15, y4_xor_y5_pre14, y5_post14 (using v0..6 + f23..20!)
    for name, V_st, tgt in [
        ("y3_pre16", V17, y_all[3]),
        ("y3_xor_y4_pre15", V16, y_all[3] ^ y_all[4]),
        ("y4_xor_y5_pre14", V15, y_all[4] ^ y_all[5]),
        ("y5_post14", V14, y_all[5]),
    ]:
        X_full = np.column_stack([((v7 >> i) & 1) for i in range(7)] + [((V_st >> b) & 1) for b in (23, 22, 21, 20)]).astype(np.uint8)
        nm_full = [f"v{i}" for i in range(7)] + ["f23", "f22", "f21", "f20"]
        # Test minimal high-bit subsets (like Astra Blitz's v3..6 + f23!) AND full 8b..11b!
        best_cand = None
        for cols, tag in [
            ([3,4,5,6,7], "v3..6+f23"),
            ([2,3,4,5,6,7], "v2..6+f23"),
            (list(range(8)), "v0..6+f23"),
            (list(range(9)), "v0..6+f23,22"),
            (list(range(11)), "v0..6+f23..20"),
        ]:
            c_net = _synth_best(X_full[:, cols], tgt.astype(np.uint8), [nm_full[c] for c in cols], f"{name}[{tag}]", try_sat_max=5)
            if c_net is not None:
                # Score: Depth-1 costs 1.0*ANDs; general costs ~1.5*ANDs
                sc = len(c_net["nodes"]) * (1.0 if c_net.get("depth1") else 1.5)
                if best_cand is None or sc < best_cand[0]:
                    best_cand = (sc, c_net)
        if best_cand is not None:
            mn_v2[name] = best_cand[1]

    # Also test Depth-1 quadratic for y4_end_first, v5_xor_y5, ret_v4, y6_from_v7_y78 over ALL 3.13M x!
    X_y4e = np.column_stack([((v7 >> i) & 1) for i in range(7)] + [y_all[j] for j in range(6, 12)]).astype(np.uint8)
    nm_y4e = [f"v{i}" for i in range(7)] + [f"y{j}" for j in range(6, 12)]
    for nc in (8, 9, 10, 13):
        c_net = _synth_best(X_y4e[:, :nc], y_all[4].astype(np.uint8), nm_y4e[:nc], f"y4_end_first({nc}b)", try_sat_max=5)
        if c_net is not None and c_net.get("depth1") and len(c_net["nodes"]) <= 6:
            mn_v2["y4_end_first"] = c_net; break

    X_v5y5 = np.column_stack([y_all[3], y_all[4]] + [y_all[j] for j in range(6, 12)] + [((v7 >> i) & 1) for i in range(5)]).astype(np.uint8)
    nm_v5y5 = ["y3", "y4"] + [f"y{j}" for j in range(6, 12)] + [f"v{i}" for i in range(5)]
    c_v5 = _synth_best(X_v5y5, (((v7 >> 5) & 1) ^ y_all[5]).astype(np.uint8), nm_v5y5, "v5_xor_y5(13b)", try_sat_max=5)
    if c_v5 is not None and c_v5.get("depth1") and len(c_v5["nodes"]) <= 8:
        mn_v2["v5_xor_y5"] = c_v5

    # Check y6_from_v7_y78 on its exact inputs (v0..6, y7, y8)!
    X_y6 = np.column_stack([((v7 >> i) & 1) for i in range(7)] + [y_all[7], y_all[8]]).astype(np.uint8)
    nm_y6 = [f"v{i}" for i in range(7)] + ["y7", "y8"]
    c_y6 = _synth_best(X_y6, y_all[6].astype(np.uint8), nm_y6, "y6_from_v7_y78", try_sat_max=5)
    if c_y6 is not None and c_y6.get("depth1") and len(c_y6["nodes"]) <= 9:
        mn_v2["y6_from_v7_y78"] = c_y6

    with open(os.path.join(BASE, "main_bool_nets_v2.json"), "w") as fp:
        json.dump(mn_v2, fp, indent=2)
    print(f"Saved main_bool_nets_v2.json! Total time: {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
