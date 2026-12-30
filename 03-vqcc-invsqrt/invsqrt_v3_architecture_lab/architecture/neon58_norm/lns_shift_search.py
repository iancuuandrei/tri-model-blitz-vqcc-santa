"""Large Neighborhood Search (LNS) with CaDiCaL195 on NET10 (15->14->13) and NET11 (17->16->15->14)!
Also tests our new L=8 K=7 (11-swap) network embedded in L=10/L=11, AND tests span(U)/span(U6) for Reverse NORM!"""
import time, random, json
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def butterfly_net(L, K):
    nst = max(1, K.bit_length())
    raw = []
    for j in range(nst):
        d = 1 << j
        for p in range(L):
            q = p + d
            if (p & d) == 0 and q < L:
                m = 1 << j
                truth = sum((((k >> j) & 1) ^ int((p % m) < (k % m))) << k for k in range(K + 1))
                raw.append([j, p, q, truth, False])
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for op in raw:
            if (op[3] >> k) & 1:
                a, b = op[1], op[2]
                if st[a] is not None or st[b] is not None:
                    op[4] = True
                st[a], st[b] = st[b], st[a]
    return [(j, a, b, truth) for j, a, b, truth, live in raw if live]

def lns_subproblem(L, K, prefix_sws, suffix_sws, D_mid, max_mid_sw, span_U=False, span_U6=False, conf_budget=150000):
    """Given fixed prefix_sws and fixed suffix_sws (with their masks), find D_mid stages of <= max_mid_sw swaps
    that connect the state after prefix_sws to the state before suffix_sws for every k in 1..K!"""
    # Compute start and target positions for every k in 1..K and live item i in 0..L-1-k!
    reqs = {}
    for k in range(1, K + 1):
        # Forward through prefix
        st0 = list(range(L - k)) + [None] * k
        for _, a, b, tr in prefix_sws:
            if (tr >> k) & 1:
                st0[a], st0[b] = st0[b], st0[a]
        # Backward through suffix from target [None*k, 0..L-1-k]
        st1 = [None] * k + list(range(L - k))
        for _, a, b, tr in reversed(suffix_sws):
            if (tr >> k) & 1:
                st1[a], st1[b] = st1[b], st1[a]
        pos0 = {v: p for p, v in enumerate(st0) if v is not None}
        pos1 = {v: p for p, v in enumerate(st1) if v is not None}
        pairs_req = [(pos0[v], pos1[v]) for v in range(L - k)]
        if any(s != d for s, d in pairs_req):
            reqs[k] = pairs_req

    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    pair_id = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv
        nv += 1
        return nv

    y = [[new_v() for _ in range(P)] for _ in range(D_mid)]
    clauses = []
    for s in range(D_mid):
        for w in range(L):
            inc = [y[s][pair_id[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            for a_i in range(len(inc)):
                for b_i in range(a_i + 1, len(inc)):
                    clauses.append([-inc[a_i], -inc[b_i]])
    all_y = [y[s][p] for s in range(D_mid) for p in range(P)]
    ce = CardEnc.atmost(lits=all_y, bound=max_mid_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv)
    clauses.extend(ce.clauses)

    ks = list(range(1, K + 1)) if span_U else sorted(reqs.keys())
    act = {}
    for k in ks:
        act[k] = [[new_v() for _ in range(P)] for _ in range(D_mid)]
        for s in range(D_mid):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])

    def add_xor_zero(lits):
        cur = lits[0]
        for nxt in lits[1:-1]:
            aux = new_v()
            clauses.append([-cur, -nxt, -aux]); clauses.append([-cur, nxt, aux])
            clauses.append([cur, -nxt, aux]); clauses.append([cur, nxt, -aux])
            cur = aux
        last = lits[-1]
        clauses.append([-cur, last]); clauses.append([cur, -last])

    if span_U and K == 9:
        for s in range(D_mid):
            for p in range(P):
                add_xor_zero([act[k][s][p] for k in range(1, 8)])
                add_xor_zero([act[9][s][p], act[8][s][p], act[1][s][p]])
                if span_U6:
                    add_xor_zero([act[5][s][p], act[4][s][p], act[1][s][p]])

    for k, plist in reqs.items():
        for src, dst in plist:
            pos = [[None]*L for _ in range(D_mid + 1)]
            for w in range(L):
                pos[0][w] = (w == src)
                pos[D_mid][w] = (w == dst)
            for s in range(1, D_mid):
                for w in range(L):
                    pos[s][w] = new_v()
                clauses.append(list(pos[s]))
                for a_i in range(L):
                    for b_i in range(a_i + 1, L):
                        clauses.append([-pos[s][a_i], -pos[s][b_i]])
            for s in range(D_mid):
                for w in range(L):
                    p_cur = pos[s][w]
                    if p_cur is False:
                        continue
                    touch = []
                    for u in range(L):
                        if u == w:
                            continue
                        av = act[k][s][pair_id[(min(w, u), max(w, u))]]
                        touch.append(av)
                        p_nxt = pos[s + 1][u]
                        if p_nxt is True:
                            continue
                        elif p_nxt is False:
                            clauses.append([-av] if p_cur is True else [-p_cur, -av])
                        else:
                            clauses.append([-av, p_nxt] if p_cur is True else [-p_cur, -av, p_nxt])
                    p_stay = pos[s + 1][w]
                    if p_stay is True:
                        continue
                    elif p_stay is False:
                        clauses.append(list(touch) if p_cur is True else [-p_cur] + touch)
                    else:
                        clauses.append([p_stay] + touch if p_cur is True else [-p_cur, p_stay] + touch)

    t0 = time.time()
    with Solver(name='cadical195', bootstrap_with=clauses) as slv:
        slv.conf_budget(conf_budget)
        res = slv.solve_limited()
        dt = time.time() - t0
        if res is True:
            m = set(slv.get_model())
            mid = []
            for s in range(D_mid):
                for p_idx, (a, b) in enumerate(pairs):
                    if y[s][p_idx] in m:
                        km = sum((1 << k) for k in ks if act[k][s][p_idx] in m)
                        if km:
                            mid.append((s, a, b, km))
            full = [(0, a, b, tr) for _, a, b, tr in prefix_sws] + mid + [(99, a, b, tr) for _, a, b, tr in suffix_sws]
            for k in range(K + 1):
                st = list(range(L - k)) + [None] * k
                for _, a, b, tr in full:
                    if (tr >> k) & 1:
                        st[a], st[b] = st[b], st[a]
                assert st == [None] * k + list(range(L - k))
            return "SAT", dt, len(full), full
        elif res is False:
            return "UNSAT", dt, None, None
        return "TIMEOUT", dt, None, None

def try_lns(L, K):
    net = butterfly_net(L, K)
    print(f"\n=== LNS on L={L}, K={K} (start={len(net)} swaps) ===", flush=True)
    # Group by stage j=0..3
    stages = [[op for op in net if op[0] == j] for j in range(4)]
    # Try replacing every window of 2 or 3 consecutive stages with fewer swaps!
    best = (len(net), net)
    for i0 in range(4):
        for i1 in range(i0 + 2, 5):
            pref = [op for j in range(0, i0) for op in stages[j]]
            mid_orig = [op for j in range(i0, i1) for op in stages[j]]
            suff = [op for j in range(i1, 4) for op in stages[j]]
            D_mid = (i1 - i0) + 1
            target = len(mid_orig) - 1
            st, dt, cnt, full = lns_subproblem(L, K, pref, suff, D_mid, target, conf_budget=120000)
            print(f"  window [{i0}:{i1}] orig={len(mid_orig)} -> target={target} (D={D_mid}): {st:7s} ({dt:.2f}s) tot={cnt}", flush=True)
            if st == "SAT" and cnt < best[0]:
                best = (cnt, full)
                with open(f'architecture/neon58_norm/lns_L{L}_K{K}.json', 'w') as f:
                    json.dump({'L': L, 'K': K, 'count': cnt, 'sws': full}, f, indent=2)
    return best

try_lns(10, 9)
try_lns(11, 9)
