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

def find_clusters(T, max_den=120):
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
                    # Statistical significance: random err/T[i] ~ 1/(2*q2), so (err/T[i])*q2 ~ 0.5
                    # Require < 1e-4 AND small implied residual
                    pv = (err / T[i]) * q2
                    if pv < 5e-4:
                        H = round((T[i]/q2 + T[j]/p2) / 2)
                        if H > 50 and max(abs(T[i]-q2*H), abs(T[j]-p2*H)) < max(50000, H * 1e-3):
                            if best is None or pv < best[0]:
                                best = (pv, q2, p2, H)
                p0, q0, p1, q1 = p1, q1, p2, q2
            if best:
                adj[i].append((j, best[1], best[2], best[0]))
                adj[j].append((i, best[2], best[1], best[0]))
    # Connected components with consistent rational scales
    vis = set()
    comps = []
    for i in range(n):
        if i in vis: continue
        # BFS
        comp = {i: Fraction(1, 1)}
        q = [i]
        vis.add(i)
        while q:
            u = q.pop(0)
            for v, qu, pv_mult, _ in sorted(adj[u], key=lambda e: e[3]):
                if v not in vis:
                    vis.add(v)
                    comp[v] = comp[u] * Fraction(pv_mult, qu)
                    q.append(v)
        # Normalize scales so smallest integer multiples
        dens = [fr.denominator for fr in comp.values()]
        lcm = 1
        for d in dens: lcm = math.lcm(lcm, d)
        scales = {idx: int(fr * lcm) for idx, fr in comp.items()}
        g = 0
        for s in scales.values(): g = math.gcd(g, s)
        scales = {idx: s // g for idx, s in scales.items()}
        # Estimate H as median of T[idx]/scales[idx]
        ests = sorted(T[idx] / scales[idx] for idx in scales)
        H = round(ests[len(ests)//2])
        # Refine H by minimizing sum of |T[idx] - scales[idx]*H|? Actually largest scale pins H tightest!
        max_idx = max(scales, key=lambda idx: scales[idx])
        H_tight = round(T[max_idx] / scales[max_idx])
        # Check if H_tight fits all members well!
        errs = [abs(T[idx] - scales[idx]*H_tight) for idx in scales]
        if max(errs) > max(abs(T[idx] - scales[idx]*H) for idx in scales):
            H_tight = H
        comps.append((H_tight, scales))
    return comps

# Test bilinear U_i * U_j discovery on hubs!
def discover_basis_U(T, comps):
    # Extract candidate U values from:
    # (a) sqrt(H) or sqrt(H / k) for k in 1..40 where H is near k*U^2!
    # (b) pairwise ratios / cross-ratios H_a, H_b, H_c where H_b^2 / (H_a * H_c) ~ small rational
    # (c) direct sqrt of individual targets T[i] / k for small k in 1..10
    hubs = [H for H, sc in comps if H >= 10000]
    cand_U = []
    # Check perfect square hubs (H ~ U^2, err < 5000 and err < U/5)
    for H, sc in comps:
        if H < 10000: continue
        for k in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16]:
            if H % k == 0 or len(sc) >= 1:
                u = round(math.isqrt(H // k))
                if u < 50: continue
                for uu in (u - 1, u, u + 1):
                    err = abs(H - k * uu * uu)
                    if err < min(5000, uu // 5):
                        cand_U.append((uu, k, H, err))
    # Deduplicate close U's and test how many targets are explained by q * U_a * U_b + r!
    # Better yet: from ANY single candidate U0, divide EVERY hub H_j by U0 -> candidate U_j = round(H_j / U0)!
    best_U = []
    best_cov = 0
    # Try each unique candidate U0 from square hubs (especially k=1!)
    seeds = sorted(set(u for u, k, H, err in cand_U if k == 1))
    if not seeds:
        seeds = sorted(set(u for u, k, H, err in cand_U))[:20]
    # Also try sqrt of smallest 10 targets directly
    for t in T[:10]:
        if t >= 10000:
            u = math.isqrt(t)
            if abs(t - u*u) < min(3000, u // 5):
                seeds.append(u)
            if abs(t - (u+1)*(u+1)) < min(3000, u // 5):
                seeds.append(u+1)
    seeds = sorted(set(seeds))

    # For each seed U0, infer other U_j from H / U0 and check if U_j * U_k also matches OTHER hubs!
    for u0 in seeds:
        # Collect U candidates from H_j / (m * u0) for m=1..20 (mainly m=1!)
        U_set = [u0]
        for H, sc in comps:
            # Check if H ~ u0 * v (with v > 50 and err small)
            v = round(H / u0)
            if v < 50: continue
            # Check if H - u0*v is tiny!
            if abs(H - u0 * v) < min(3000, u0 // 5, v // 5):
                if all(abs(v - x) > 5 for x in U_set):
                    U_set.append(v)
        # Keep only U's that actually participate in >= 2 targets or a square!
        # Score how many targets T are within rel_err < 1e-4 of q * U_a * U_b (with small/medium q and small |r| < max(10000, t*1e-5))
        if len(U_set) > 12: U_set = U_set[:12]
        prods = [U_set[a]*U_set[b] for a in range(len(U_set)) for b in range(a, len(U_set))]
        cov = 0
        for t in T:
            ok = False
            for pr in prods:
                q = round(t / pr)
                if 1 <= q <= 1000000:
                    r = abs(t - q * pr)
                    if r < max(5000, q * 2000) and r / t < 5e-4:
                        ok = True; break
            if ok: cov += 1
        if cov > best_cov:
            best_cov = cov
            best_U = U_set
    return best_cov, best_U

# Run across ALL practice families!
print("=== TESTING BILINEAR BASIS & CLUSTER RECOVERY ACROSS ALL 200 PRACTICE PUZZLES ===")
for fam in ['shared', 'multiplicative', 'mixed', 'independent']:
    ps = [p for p in practice if p['family'] == fam and p['design_tier'] == 'hard']
    covs = []
    clust_covs = []
    sq_hits = 0
    for p in ps:
        T = p['targets']
        comps = find_clusters(T)
        c_linked = sum(len(sc) for H, sc in comps if len(sc) >= 2)
        clust_covs.append(c_linked / len(T))
        cov, U = discover_basis_U(T, comps)
        covs.append(cov / len(T))
        if len(U) >= 2 and cov >= len(T) * 0.4:
            sq_hits += 1
    print(f"  {fam:15s} (hard n={len(ps):2d}): "
          f"cluster_cov={sum(clust_covs)/len(ps):.2f} | "
          f"bilinear_U_cov={sum(covs)/len(ps):.2f} (max={max(covs):.2f}) | "
          f"puzzles_with>=40%_bilinear={sq_hits}/{len(ps)}")

# Print detailed examples of 'shared' and 'mixed' and 'multiplicative' where bilinear worked vs didn't!
print("\n=== DETAILED EXAMPLES OF BILINEAR DISCOVERY ===")
for fam in ['shared', 'mixed', 'multiplicative']:
    ps = [p for p in practice if p['family'] == fam and p['design_tier'] == 'hard'][:8]
    print(f"\n--- Family: {fam} ---")
    for p in ps:
        T = p['targets']
        comps = find_clusters(T)
        cov, U = discover_basis_U(T, comps)
        n_cl = sum(1 for H, sc in comps if len(sc) >= 2)
        cl_sz = sorted([len(sc) for H, sc in comps if len(sc) >= 2], reverse=True)
        print(f"  {p['id']} n={len(T):2d} S={str(p['starting_values']):18s} | cl_sizes={str(cl_sz):22s} | bilinear={cov:2d}/{len(T):2d} U={U[:5]}")
