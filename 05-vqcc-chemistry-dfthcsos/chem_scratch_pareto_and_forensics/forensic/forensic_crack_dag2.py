import csv, math, ast
from collections import defaultdict, Counter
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

practice = {p['id']: p for p in load_puzzles(DATA_DIR + r"\practice_puzzles.csv")}

def is_prime(n):
    if n < 2: return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n == p: return True
        if n % p == 0: return False
    d, s = n - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0: continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1: break
        else: return False
    return True

def pollard_rho(n):
    if n % 2 == 0: return 2
    for c in range(1, 30):
        x, y, d = 2, 2, 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
        if d != n: return d
    return n

def factor(n):
    if n <= 1: return []
    res = []
    d = 2
    while d * d <= n and d <= 10000:
        while n % d == 0: res.append(d); n //= d
        d += 1 if d == 2 else 2
    stack = [n] if n > 1 else []
    while stack:
        x = stack.pop()
        if x == 1: continue
        if is_prime(x): res.append(x)
        else:
            f = pollard_rho(x)
            stack.append(f); stack.append(x // f)
    return sorted(res)

def fstr(n):
    if n <= 1: return str(n)
    c = Counter(factor(n))
    return "*".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(c.items()))

def analyze(pid):
    p = practice[pid]
    T = p['targets']
    S = p['starting_values']
    n = len(T)
    print(f"\n{'='*90}")
    print(f"{pid} | family={p['family']} | tier={p['design_tier']} | S={S} | n={n}")
    print(f"{'='*90}")
    # 1. All pairwise near-rational ratios T[j]/T[i] ~ a/b with SMALL relative error (< 1e-4) and b <= 200
    clusters = defaultdict(list)
    # Use union-find on strong ratio links
    parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y): parent[find(x)] = find(y)

    links = []
    for i in range(n):
        for j in range(i + 1, n):
            # Try continued fraction convergents of T[j]/T[i]
            # Check all convergents with b <= 500
            x, y = T[j], T[i]
            p0, q0 = 0, 1
            p1, q1 = 1, 0
            best = None
            while y:
                a_cf = x // y
                x, y = y, x % y
                p2, q2 = a_cf * p1 + p0, a_cf * q1 + q0
                if q2 > 500: break
                # Check approximation p2/q2 to T[j]/T[i]
                # Error in H = T[i]/q2 vs T[j]/p2: |q2*T[j] - p2*T[i]| / (p2*q2)
                if p2 > 0 and q2 > 0:
                    err_num = abs(q2 * T[j] - p2 * T[i])
                    # Relative error of T[j]/T[i] vs p2/q2 is err_num / (q2 * T[j])
                    # Wait: we want the implied residual r = |T[i] - q2*H| and |T[j] - p2*H| to be tiny!
                    # Notice |q2*T[j] - p2*T[i]| = |q2*r_j - p2*r_i|
                    H = round((T[i]/q2 + T[j]/p2)/2)
                    if H > 20:
                        ri = T[i] - q2 * H
                        rj = T[j] - p2 * H
                        # Score: ratio of max(|ri|, |rj|) to H, penalized by p2*q2
                        rel = max(abs(ri), abs(rj)) / H
                        # Random chance of rel < eps for given q2 is ~ 2 * q2 * eps (since p2 is determined)
                        # Wait: |q2*T[j] - p2*T[i]| <= T[i]/2 naturally; so ratio err_num / T[i] ~ 1/q2 on average!
                        # True planted signal has err_num / T[i] << 1 / (q2 * 100) AND |ri| << H
                        p_val_proxy = (err_num / T[i]) * q2
                        if p_val_proxy < 1e-3 and rel < 1e-2:
                            if best is None or p_val_proxy < best[0]:
                                best = (p_val_proxy, p2, q2, H, ri, rj, err_num)
                p0, q0, p1, q1 = p1, q1, p2, q2
            if best:
                links.append((best[0], i, j, best[2], best[1], best[3], best[4], best[5]))
    links.sort()
    print(f"Found {len(links)} strong rational-ratio links (p_val < 1e-3):")
    for pv, i, j, qi, pj, H, ri, rj in links[:30]:
        union(i, j)
        print(f"  pv={pv:.2e} | T[{i:2d}]={qi:4d}*H{ri:+8d} | T[{j:2d}]={pj:6d}*H{rj:+8d} | H={H:15d} = {fstr(H)}")

    # Show connected components!
    comps = defaultdict(list)
    for i in range(n): comps[find(i)].append(i)
    print("\nConnected components under linear ratio links:")
    for root, idxs in sorted(comps.items(), key=lambda kv: -len(kv[1])):
        if len(idxs) > 1:
            print(f"  Component (size {len(idxs)}): {idxs}")
            # Estimate exact common hub H_comp using smallest element & ratios!
            # Better: print T[i] for i in idxs
            for idx in idxs:
                print(f"    T[{idx:2d}] = {T[idx]:20d} = {fstr(T[idx])}")
        else:
            idx = idxs[0]
            print(f"  Singleton T[{idx:2d}] = {T[idx]:20d} = {fstr(T[idx])}")

    # 2. Check EXACT / NEAR-EXACT products T[k] ~ T[i] * T[j] / c or c * T[i] * T[j] (c <= 100)
    print("\nNonlinear product links T[k] ~ (a/b)*T[i]*T[j] with a,b <= 50 and rel_err < 1e-4:")
    nl = []
    for k in range(n):
        for i in range(k):
            for j in range(i, k):
                prod = T[i] * T[j]
                if prod > T[k] * 50 or T[k] > prod * 50: continue
                fr = Fraction(T[k], prod).limit_denominator(50)
                a, b = fr.numerator, fr.denominator
                if a <= 50 and b <= 50:
                    err = abs(b * T[k] - a * prod)
                    rel = err / (b * T[k])
                    if rel < 1e-4:
                        nl.append((rel, k, i, j, a, b, T[k] - (a*prod)//b))
    nl.sort()
    for rel, k, i, j, a, b, diff in nl[:25]:
        print(f"  rel={rel:.2e} | T[{k:2d}] ~ ({a}/{b}) * T[{i:2d}] * T[{j:2d}]  (diff={diff:+d})")

    # 3. Check 3-term additive links: T[k] = T[i] + T[j] +- small!
    print("\nAdditive links T[k] ~ T[i] + T[j] (|err| < 5000 or rel < 1e-4):")
    adds = []
    for k in range(n):
        for i in range(k):
            for j in range(i, k):
                d = T[k] - (T[i] + T[j])
                if abs(d) < 5000 or abs(d) < T[k] * 1e-5:
                    adds.append((abs(d), k, i, j, d))
    adds.sort()
    for _, k, i, j, d in adds[:20]:
        print(f"  T[{k:2d}] = T[{i:2d}] + T[{j:2d}] {d:+d}")

for pid in ['practice_0170', 'practice_0001', 'practice_0004', 'practice_0015', 'practice_0003']:
    analyze(pid)
