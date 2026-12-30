import csv, math, ast
from collections import Counter, defaultdict
from fractions import Fraction

DATA_DIR = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official"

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

practice = load_puzzles(DATA_DIR + r"\practice_puzzles.csv")

def refine_hubs(T, max_den=200):
    n = len(T)
    adj = defaultdict(list)
    for i in range(n):
        for j in range(i + 1, n):
            x, y = T[j], T[i]
            p0, q0, p1, q1 = 0, 1, 1, 0
            best = None
            while y:
                a_cf = x // y
                x, y = y, x % y
                p2, q2 = a_cf * p1 + p0, a_cf * q1 + q0
                if q2 > max_den: break
                if p2 > 0 and q2 > 0:
                    err = abs(q2 * T[j] - p2 * T[i])
                    pv = (err / T[i]) * q2
                    if pv < 5e-4:
                        H = round((T[i]/q2 + T[j]/p2) / 2)
                        if H > 100 and max(abs(T[i]-q2*H), abs(T[j]-p2*H)) < max(50000, H * 5e-4):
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
        # Best H estimate: weighted by scale^2 (largest scale has smallest noise/scale!)
        # Actually use weighted median or largest scale that's consistent with median!
        ests = sorted((T[idx] / scales[idx], scales[idx], idx) for idx in scales)
        med = ests[len(ests)//2][0]
        # Filter outliers (in case a bad edge merged two hubs)
        good = [idx for idx in scales if abs(T[idx] - scales[idx]*med) < max(50000, scales[idx]*100)]
        if not good: good = list(scales.keys())
        best_idx = max(good, key=lambda idx: scales[idx])
        H = round(T[best_idx] / scales[best_idx])
        hubs.append((H, scales))
    return hubs

def recover_bilinear_basis_acd(T):
    """
    Recover hidden bilinear basis U = [u0, u1, ...] using ALL THREE algebraic methods:
    (1) Exact/Near-exact GCD of refined hubs H_a, H_b
    (2) Continued fraction convergents of H_a / H_b (recovers u_b / u_a -> u_c = round(H_a / u_a)!)
    (3) Near-squares H_a ~ k * u^2 (for k=1..20)
    (4) Triangle formula sqrt(H_a * H_b / H_c)
    """
    hubs = refine_hubs(T)
    # Candidate H values: all multi-target hubs + smallest 15 targets
    H_list = sorted(set([H for H, sc in hubs if len(sc) >= 2 and H >= 10000] + [t for t in T if t >= 10000][:15]))
    
    # Vote counter for candidate U values!
    u_votes = Counter()
    
    # Method 1: Pairwise GCDs of H_a, H_b (and H_a +- small? No, refined H from big scale is exact!)
    for i in range(len(H_list)):
        for j in range(i+1, len(H_list)):
            g = math.gcd(H_list[i], H_list[j])
            if 200 <= g <= 10**9:
                # Could be u or k*u; also check H_list[i]//g and H_list[j]//g!
                u1, u2 = H_list[i]//g, H_list[j]//g
                if 200 <= u1 <= 10**8 and 200 <= u2 <= 10**8:
                    u_votes[g] += 5; u_votes[u1] += 3; u_votes[u2] += 3

    # Method 2: Continued fraction convergents of H_j / H_i (recovers U_j / U_i when H_i=U_i*U_k, H_j=U_j*U_k!)
    for i in range(len(H_list)):
        for j in range(i+1, len(H_list)):
            Hi, Hj = H_list[i], H_list[j]
            if Hj > Hi * 500: continue
            x, y = Hj, Hi
            p0, q0, p1, q1 = 0, 1, 1, 0
            while y:
                a_cf = x // y
                x, y = y, x % y
                p2, q2 = a_cf * p1 + p0, a_cf * q1 + q0
                if q2 > 5_000_000: break
                if 200 <= q2 <= 5_000_000 and 200 <= p2 <= 5_000_000:
                    # Check if Hi/q2 ~ Hj/p2 is an integer U_common >= 200 with TINY residuals!
                    uc = round((Hi/q2 + Hj/p2)/2)
                    if uc >= 200:
                        ri = abs(Hi - q2 * uc)
                        rj = abs(Hj - p2 * uc)
                        if ri <= 50 and rj <= 50 and (ri + rj) < uc // 100:
                            # STRONG HIT! (q2, p2, uc) all share a bilinear factor!
                            u_votes[uc] += 4; u_votes[q2] += 2; u_votes[p2] += 2
                p0, q0, p1, q1 = p1, q1, p2, q2

    # Method 3: Near-squares H ~ u^2 (very tight: |H - u^2| <= 5000 and < u/10)
    for H in H_list:
        u = math.isqrt(H)
        for uu in (u, u+1):
            if uu >= 200 and abs(H - uu*uu) <= min(3000, uu // 10):
                u_votes[uu] += 4

    if not u_votes:
        return [], 0, []

    # Take top candidate U's, merge close ones, and greedily select a minimal basis U (size <= 6)
    # that explains the most targets via T_i = q * U_a * U_b + r with STRICT residual:
    # |r| <= 50000 (or |r| / q <= 2000 AND |r| / T_i < 1e-5)!
    top_u = [u for u, c in u_votes.most_common(60)]
    # Expand: for top 10 u's, also add round(H / u) if |H - u*v| <= 5000!
    extra = []
    for u in top_u[:15]:
        for H in H_list:
            v = round(H / u)
            if 200 <= v <= 10**8 and abs(H - u * v) <= min(3000, u//5, v//5):
                extra.append(v)
    cands = sorted(set(top_u + extra))

    # Score each pair (u_a, u_b) on how many targets it strictly explains!
    def strict_match(t, prod):
        if prod > t * 2: return False
        q = round(t / prod)
        if q < 1 or q > 10_000_000: return False
        r = abs(t - q * prod)
        # Strict: either |r| <= 5000, OR |r| <= 2000 * q AND r / t < 1e-6 (for perturbed-before-mul!)
        # Wait: make sure it's statistically impossible by chance!
        # Chance for a fixed prod is ~ 2 * thresh / prod. Require thresh / prod < 1e-5!
        if r / prod < 1e-5 and (r <= 100000 or r <= 5000 * q) and r / t < 1e-5:
            return True
        return False

    # Greedy build U up to 6 elements
    chosen = []
    covered = set()
    for _ in range(6):
        best_u = None
        best_gain = 0
        best_new = set()
        for u in cands:
            if u in chosen: continue
            # New products involving u: u*u and u*c for c in chosen
            new_prods = [u * u] + [u * c for c in chosen]
            new_cov = set()
            for idx, t in enumerate(T):
                if idx in covered: continue
                for pr in new_prods:
                    if strict_match(t, pr):
                        new_cov.add(idx); break
            if len(new_cov) > best_gain:
                best_gain = len(new_cov)
                best_u = u
                best_new = new_cov
        if best_gain == 0: break
        chosen.append(best_u)
        covered |= best_new
    return chosen, len(covered), hubs

print("=== STRICT ACD BILINEAR RECOVERY ACROSS ALL 200 PRACTICE PUZZLES ===")
for fam in ['shared', 'multiplicative', 'mixed', 'independent']:
    ps = [p for p in practice if p['family'] == fam and p['design_tier'] == 'hard']
    covs = []
    u_lens = []
    full_hits = 0
    for p in ps:
        U, cov, hubs = recover_bilinear_basis_acd(p['targets'])
        covs.append(cov / len(p['targets']))
        u_lens.append(len(U))
        if cov >= len(p['targets']) * 0.8: full_hits += 1
    print(f"  {fam:15s} (hard n={len(ps):2d}): avg_strict_bilinear_cov={sum(covs)/len(ps):.3f} "
          f"(min={min(covs):.2f}, max={max(covs):.2f}) | >=80%={full_hits:2d}/{len(ps):2d} | avg|U|={sum(u_lens)/len(ps):.1f}")

print("\n=== SAMPLE RESULTS ON SHARED (first 12) ===")
for p in [x for x in practice if x['family']=='shared' and x['design_tier']=='hard'][:12]:
    U, cov, hubs = recover_bilinear_basis_acd(p['targets'])
    print(f"  {p['id']} ({len(p['targets']):2d}T): cov={cov:2d}/{len(p['targets']):2d} | |U|={len(U)} U={U}")

print("\n=== SAMPLE RESULTS ON MIXED (first 12) ===")
for p in [x for x in practice if x['family']=='mixed' and x['design_tier']=='hard'][:12]:
    U, cov, hubs = recover_bilinear_basis_acd(p['targets'])
    decs = Counter(len(str(x)) for x in p['targets'])
    top_dec_cnt = decs.most_common(1)[0][1]
    print(f"  {p['id']} ({len(p['targets']):2d}T, top_dec={top_dec_cnt:2d}): cov={cov:2d}/{len(p['targets']):2d} | |U|={len(U)} U={U}")

print("\n=== SAMPLE RESULTS ON MULTIPLICATIVE (first 12) ===")
for p in [x for x in practice if x['family']=='multiplicative' and x['design_tier']=='hard'][:12]:
    U, cov, hubs = recover_bilinear_basis_acd(p['targets'])
    print(f"  {p['id']} ({len(p['targets']):2d}T): cov={cov:2d}/{len(p['targets']):2d} | |U|={len(U)} U={U}")
