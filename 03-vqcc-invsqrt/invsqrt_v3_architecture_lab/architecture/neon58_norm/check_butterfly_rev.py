"""Check ALL 6 offset-labeled butterfly networks (L=11, K=9) in reverse for:
1. How many switches lie outside 7-dim span(U) (and 6-dim span(U6))!
2. Whether (a_c, b_c) disjoint-support switch records exist for c=1..8 (killing 2.75 T HMR repairs -> 0 T!).
"""
import itertools

def offset_butterflies(L=11, K=9):
    N = 16; nst = 4
    nets = []
    for c in range(N - L + 1):
        for perm in itertools.permutations(range(nst)):
            valid = set(range(c, c + L))
            sw_truth = [{} for _ in range(nst)]
            ok = True
            for k in range(K + 1):
                sw_set = [{} for _ in range(nst)]
                conflict = False
                for i in range(L - k):
                    cur = i + c; dst = i + k + c
                    for s_idx, j in enumerate(perm):
                        d = 1 << j
                        want = ((cur ^ dst) >> j) & 1
                        nxt = cur ^ (d if want else 0)
                        if nxt not in valid: conflict = True; break
                        a, b = min(cur, cur ^ d), max(cur, cur ^ d)
                        if want:
                            key = (a - c, b - c)
                            if key in sw_set[s_idx] and sw_set[s_idx][key] != 1: conflict = True; break
                            sw_set[s_idx][key] = 1
                        else:
                            if (cur ^ d) in valid:
                                key = (a - c, b - c)
                                if key in sw_set[s_idx] and sw_set[s_idx][key] != 0: conflict = True; break
                                sw_set[s_idx][key] = 0
                        cur = nxt
                    if conflict: break
                if conflict: ok = False; break
                for s_idx in range(nst):
                    for key, val in sw_set[s_idx].items():
                        if val: sw_truth[s_idx][key] = sw_truth[s_idx].get(key, 0) | (1 << k)
            if ok:
                sws = [(perm[s], a, b, tr) for s in range(nst) for (a, b), tr in sorted(sw_truth[s].items()) if tr]
                nets.append((c, perm, sws))
    return nets

def lane_sym_rev(sws, L=11, K=9):
    """Run sws in REVERSE order on [0*k, 1<<0..1<<(L-1-k)] -> [1<<0..1<<(L-1-k), 0*k]."""
    sw_sym = [[0]*(K+1) for _ in range(len(sws))]
    for k in range(K + 1):
        st = [0]*k + [1 << i for i in range(L - k)]
        for idx in range(len(sws) - 1, -1, -1):
            _, a, b, tr = sws[idx]
            if (tr >> k) & 1:
                sw_sym[idx][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
        assert st == [1 << i for i in range(L - k)] + [0]*k
    x_sym = [[(1 << p) if p < L - k else 0 for k in range(K + 1)] for p in range(L)]
    return x_sym, sw_sym

def check_c(x_sym, sw_sym, c_cls, zero_ks):
    cols = x_sym + sw_sym
    check_ks = list(zero_ks) + list(range(c_cls, 10))
    col_pk = []
    for col in cols:
        v = 0
        for idx_k, k in enumerate(check_ks):
            v |= col[k] << (11 * idx_k)
        col_pk.append(v)
    tgt = 0
    for idx_k, k in enumerate(check_ks):
        if k == c_cls:
            tgt |= (1 << (10 - c_cls)) << (11 * idx_k)
    basis = {}
    for j, w in enumerate(col_pk):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m); break
            a, b = basis[p]
            w ^= a; m ^= b
    sol = 0; z = tgt
    while z:
        p = z.bit_length() - 1
        if p not in basis: return None
        a, b = basis[p]
        sol ^= b; z ^= a
    return sol

# Check U-span dimension for each offset butterfly
def u_dim(sws):
    # Check how many dimensions outside span(f0,f1,f2,f3,f0f1,f0f2,f1f2)
    def u_vec(k):
        f0, f1, f2, f3 = k & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1
        return [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
    u_masks = [sum(u_vec(k)[j] << k for k in range(10)) for j in range(7)]
    basis = {}
    for w in u_masks:
        while w:
            p = w.bit_length() - 1
            if p not in basis: basis[p] = w; break
            w ^= basis[p]
    extra = set()
    for _, a, b, tr in sws:
        z = tr
        while z:
            p = z.bit_length() - 1
            if p not in basis: break
            z ^= basis[p]
        if z: extra.add(tr)
    return len(extra), extra

nets = offset_butterflies(11, 9)
print(f"Found {len(nets)} offset butterflies for L=11, K=9")
for idx, (c, perm, sws) in enumerate(nets):
    n_ex, ex_set = u_dim(sws)
    xs, ss = lane_sym_rev(sws)
    # Check for which c_cls in 1..8 there exists a SINGLE lane record vanishing on ALL k < c_cls!
    # (Remember: if a_c vanishes on ALL k < c_cls, we don't even need b_c, just X[21-2c]!!)
    # Also check pairs across two butterflies (even=idx, odd=jdx)!
    zero_all = []
    for c_cls in range(1, 9):
        sol = check_c(xs, ss, c_cls, list(range(c_cls)))
        if sol is not None:
            zero_all.append(c_cls)
    print(f"  net {idx}: c={c} perm={perm} len={len(sws)} out_of_U={n_ex} single_lane_zero_all_c={zero_all}")

# Check pairs (net i for even, net j for odd) for disjoint-support records for ALL c=1..8!
print("\n=== Checking ALL pairs (even=net_i, odd=net_j) for disjoint-support coverage of c=1..8 ===")
syms = [lane_sym_rev(sws) for _, _, sws in nets]
for i in range(len(nets)):
    for j in range(i, len(nets)):
        ex, es = syms[i]
        ox, os = syms[j]
        cov = []
        for c_cls in range(1, 9):
            ok = False
            for mask in range(1 << c_cls):
                ze = [k for k in range(c_cls) if (mask >> k) & 1]
                zo = [k for k in range(c_cls) if not ((mask >> k) & 1)]
                if check_c(ex, es, c_cls, ze) is not None and check_c(ox, os, c_cls, zo) is not None:
                    ok = True; break
            if ok: cov.append(c_cls)
        if len(cov) >= 4:
            print(f"  pair ({i},{j}): covered c={cov}")
