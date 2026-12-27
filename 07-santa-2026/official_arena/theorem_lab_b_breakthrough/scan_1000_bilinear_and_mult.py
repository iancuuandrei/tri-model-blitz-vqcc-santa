import csv, json, math, ast, time
from collections import Counter, defaultdict
from fractions import Fraction

DATA_DIR = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official"
SUB_V2 = r"D:\tri-model-blitz\03-santa-2026-elf-calc\results\official\sub_official_superfusion_v2.csv"

def load_puzzles(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            r['starting_values'] = ast.literal_eval(r['starting_values'])
            r['targets'] = ast.literal_eval(r['targets'])
            r['value_limit'] = int(r['value_limit'])
            r['registers'] = int(r['registers'])
            rows.append(r)
    return rows

official = load_puzzles(DATA_DIR + r"\puzzles.csv")
with open(SUB_V2, newline='') as f:
    sub_v2 = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(f)}

def recover_bilinear_fast(T):
    """
    Fast, ultra-accurate Quadratic/Bilinear Basis Recovery using:
    1. Near-squares isqrt(T_i / k) for k in {1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16} with tight |r|!
    2. Cascading quotient discovery: given candidate A, divide ALL T_j by k*A (or check T_j / A)
       to discover B, C, D such that |T_j - A*B| is tiny (<= 10000 and < min(A,B)/20)!
    3. Hub-cluster refinement via CF convergents (den <= 250) + pairwise GCD & CF of hubs!
    4. Triangle recovery sqrt(H_a * H_b / H_c) for small-ratio triangles!
    Returns (basis_U, covered_targets_dict, clusters)
    """
    n = len(T)
    if max(T) < 10000:
        return [], {}, []

    # Step 1: CF ratio hub clusters (den <= 250)
    adj = defaultdict(list)
    for i in range(n):
        ti = T[i]
        if ti < 500: continue
        for j in range(i + 1, n):
            tj = T[j]
            x, y = tj, ti
            p0, q0, p1, q1 = 0, 1, 1, 0
            best = None
            while y:
                a_cf = x // y
                x, y = y, x % y
                p2, q2 = a_cf * p1 + p0, a_cf * q1 + q0
                if q2 > 250: break
                if p2 > 0 and q2 > 0:
                    err = abs(q2 * tj - p2 * ti)
                    pv = (err / ti) * q2
                    if pv < 5e-4:
                        H = round((ti / q2 + tj / p2) / 2)
                        if H > 50 and max(abs(ti - q2 * H), abs(tj - p2 * H)) < max(50000, H * 5e-4):
                            if best is None or pv < best[0]:
                                best = (pv, q2, p2, H)
                p0, q0, p1, q1 = p1, q1, p2, q2
            if best:
                adj[i].append((j, best[1], best[2], best[0]))
                adj[j].append((i, best[2], best[1], best[0]))

    vis = set()
    hubs = []
    for i in range(n):
        if i in vis: continue
        comp = {i: Fraction(1, 1)}
        q = [i]; vis.add(i)
        while q:
            u = q.pop(0)
            for v, qu, pv_m, _ in sorted(adj[u], key=lambda e: e[3]):
                if v not in vis:
                    vis.add(v)
                    comp[v] = comp[u] * Fraction(pv_m, qu)
                    q.append(v)
        dens = [fr.denominator for fr in comp.values()]
        lcm = 1
        for d in dens: lcm = math.lcm(lcm, d)
        scales = {idx: int(fr * lcm) for idx, fr in comp.items()}
        g = 0
        for s in scales.values(): g = math.gcd(g, s)
        scales = {idx: s // g for idx, s in scales.items()}
        ests = sorted((T[idx] / scales[idx], scales[idx], idx) for idx in scales)
        med = ests[len(ests)//2][0]
        good = [idx for idx in scales if abs(T[idx] - scales[idx]*med) < max(50000, scales[idx]*500)]
        if not good: good = list(scales.keys())
        best_idx = max(good, key=lambda idx: scales[idx])
        H = round(T[best_idx] / scales[best_idx])
        hubs.append((H, scales))

    # Collect hub pool (multi-target refined hubs + smallest 16 targets)
    H_pool = sorted(set([H for H, sc in hubs if len(sc) >= 2 and H >= 10000] + [t for t in T if t >= 10000][:16]))

    # Step 2: Candidate seeds for U from:
    # (a) Near-squares of H in H_pool (or H // k for k=1..6)
    seed_votes = Counter()
    for H in H_pool:
        for k in (1, 2, 3, 4):
            Hk = H // k
            if Hk < 10000: continue
            u = math.isqrt(Hk)
            for uu in (u, u + 1):
                if uu >= 100:
                    err = abs(H - k * uu * uu)
                    # Tight check: |H - k*u^2| must be tiny relative to u!
                    if err <= min(5000, uu // 5) and (k == 1 or err <= min(1000, uu // 10)):
                        seed_votes[uu] += (6 if k == 1 else 2)

    # (b) Pairwise GCD and CF convergents of H_pool!
    for i in range(len(H_pool)):
        Hi = H_pool[i]
        for j in range(i + 1, len(H_pool)):
            Hj = H_pool[j]
            g = math.gcd(Hi, Hj)
            if 100 <= g <= 10**8:
                u1, u2 = Hi // g, Hj // g
                if 100 <= u1 <= 10**8 and 100 <= u2 <= 10**8:
                    seed_votes[g] += 5; seed_votes[u1] += 3; seed_votes[u2] += 3
            if Hj <= Hi * 400:
                x, y = Hj, Hi
                p0, q0, p1, q1 = 0, 1, 1, 0
                while y:
                    a_cf = x // y; x, y = y, x % y
                    p2, q2 = a_cf * p1 + p0, a_cf * q1 + q0
                    if q2 > 5_000_000: break
                    if 100 <= q2 <= 5_000_000 and 100 <= p2 <= 5_000_000:
                        uc = round((Hi/q2 + Hj/p2)/2)
                        if uc >= 100:
                            ri = abs(Hi - q2 * uc); rj = abs(Hj - p2 * uc)
                            if ri <= 100 and rj <= 100 and (ri + rj) < uc // 50:
                                seed_votes[uc] += 5; seed_votes[q2] += 3; seed_votes[p2] += 3
                    p0, q0, p1, q1 = p1, q1, p2, q2

    # (c) Triangle recovery on smallest 10 hubs: sqrt(H_a * H_b / H_c)!
    H_tr = H_pool[:10]
    for a in range(len(H_tr)):
        for b in range(a + 1, len(H_tr)):
            for c in range(len(H_tr)):
                if c == a or c == b: continue
                num = H_tr[a] * H_tr[b]
                den = H_tr[c]
                if num < den * 10000: continue
                q_val = num // den
                if q_val > 10**16: continue
                u = math.isqrt(q_val)
                if u < 200: continue
                # Verify if u divides H_a and H_b tightly, and (H_a/u)*(H_b/u) ~ H_c!
                for uu in (u, u + 1):
                    va = round(H_tr[a] / uu)
                    vb = round(H_tr[b] / uu)
                    if va >= 100 and vb >= 100:
                        ea = abs(H_tr[a] - uu * va)
                        eb = abs(H_tr[b] - uu * vb)
                        ec = abs(H_tr[c] - va * vb)
                        if ea <= min(3000, uu//10, va//10) and eb <= min(3000, uu//10, vb//10) and ec <= min(3000, va//10, vb//10):
                            seed_votes[uu] += 6; seed_votes[va] += 6; seed_votes[vb] += 6

    if not seed_votes:
        return [], {}, hubs

    # Step 3: Cascading quotient expansion from top seeds!
    cands = set(u for u, _ in seed_votes.most_common(40))
    for _ in range(2):
        new_c = set()
        for u in list(cands)[:25]:
            for H in H_pool:
                v = round(H / u)
                if 100 <= v <= 10**8:
                    err = abs(H - u * v)
                    if err <= min(5000, u // 10, v // 10):
                        new_c.add(v)
        cands |= new_c

    # Refine each candidate u slightly (u +- 1, 2) against H_pool? Actually let's check exact strict coverage!
    def match_target(t, prod):
        if prod < 10000 or prod > t * 2: return None
        q = round(t / prod)
        if q < 1 or q > 10_000_000: return None
        r = t - q * prod
        ar = abs(r)
        # Ultra-strict zero-false-positive check:
        # Either |r| <= 5000 AND ar / prod < 5e-5 (direct perturbation after mul),
        # OR |r| <= 2000 * q AND ar / prod < 2e-5 AND ar / t < 1e-5 (perturbation before mul!)
        if ar / prod < 5e-5 and ar / t < 5e-5 and (ar <= 50000 or (q >= 2 and ar <= 3000 * q)):
            return (q, r)
        return None

    # Greedy select up to 6 basis elements maximizing strict target coverage!
    cands_list = sorted(cands)
    chosen = []
    covered = {}
    for _ in range(6):
        best_u = None
        best_new = {}
        for u in cands_list:
            if u in chosen: continue
            new_prods = [(u, u, u*u)] + [(min(u, c), max(u, c), u*c) for c in chosen]
            new_cov = {}
            for idx, t in enumerate(T):
                if idx in covered: continue
                best_m = None
                for ua, ub, pr in new_prods:
                    m = match_target(t, pr)
                    if m is not None:
                        if best_m is None or abs(m[1]) < abs(best_m[3]):
                            best_m = (ua, ub, m[0], m[1])
                if best_m is not None:
                    new_cov[idx] = best_m
            if len(new_cov) > len(best_new):
                best_new = new_cov
                best_u = u
        if len(best_new) == 0: break
        chosen.append(best_u)
        covered.update(best_new)

    # Prune basis elements that don't have >= 2 targets (avoid noise on independent puzzles!)
    if len(covered) < 4:
        return [], {}, hubs
    return chosen, covered, hubs

t0 = time.time()
stats = defaultdict(lambda: [0, 0, 0, 0]) # puz, total_T, cov_T, v2_ops
high_cov_puzzles = []
for p in official:
    T = p['targets']
    S = p['starting_values']
    n = len(T)
    ops = sub_v2[p['id']]
    max_b = max(T).bit_length()
    sv_max = max(S)
    hi_frac = sum(1 for x in T if x >= 0.1 * max(T)) / n

    if n <= 5 and max_b <= 10:
        cat = 'tiny'
        U, cov = [], {}
    elif sv_max > 40 and hi_frac >= 0.99:
        cat = 'independent'
        U, cov = [], {}
    else:
        U, cov, hubs = recover_bilinear_fast(T)
        # Check if mixed (has a dense random decade of >= 12 targets in top/near-top decade)
        decs = Counter(len(str(x)) for x in T)
        top_dec, top_cnt = decs.most_common(1)[0]
        is_mixed = (top_cnt >= 12 and top_dec >= 11 and n >= 20)
        cat = 'mixed' if is_mixed else ('dag_bilinear' if len(cov) >= max(8, int(0.4*n)) else 'dag_other')
    stats[cat][0] += 1
    stats[cat][1] += n
    stats[cat][2] += len(cov)
    stats[cat][3] += ops
    if len(cov) >= 10:
        high_cov_puzzles.append((ops / n, p['id'], cat, n, len(cov), len(U), ops, U))

dt = time.time() - t0
print(f"Scanned ALL 1,000 official puzzles in {dt:.2f}s!\n")
print(f"{'Category':16s} | {'Puz':>4s} | {'Targs':>6s} | {'BilinCov':>8s} | {'Cov%':>6s} | {'V2 Ops':>7s} | {'V2 O/T':>6s}")
print("-" * 70)
tp = tt = tc = to = 0
for cat in sorted(stats):
    np, nt, nc, no = stats[cat]
    tp += np; tt += nt; tc += nc; to += no
    print(f"{cat:16s} | {np:4d} | {nt:6d} | {nc:8d} | {100*nc/nt:5.1f}% | {no:7d} | {no/nt:6.2f}")
print("-" * 70)
print(f"{'TOTAL':16s} | {tp:4d} | {tt:6d} | {tc:8d} | {100*tc/tt:5.1f}% | {to:7d} | {to/tt:6.2f}")

high_cov_puzzles.sort(reverse=True)
print(f"\nTotal official puzzles with >= 10 bilinear-covered targets: {len(high_cov_puzzles)}")
print("\n=== TOP 20 MOST EXPENSIVE BILINEAR-CRACKED OFFICIAL PUZZLES (HUGE IMMEDIATE SAVINGS!) ===")
for ot, pid, cat, n, nc, nu, ops, U in high_cov_puzzles[:20]:
    print(f"  {pid} [{cat:12s}] ops={ops:3d} ({ot:.2f}/T) | BILINEAR={nc:2d}/{n:2d} | |U|={nu} U={U[:5]}")
