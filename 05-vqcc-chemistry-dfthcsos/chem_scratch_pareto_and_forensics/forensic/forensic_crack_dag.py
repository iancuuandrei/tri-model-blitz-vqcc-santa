import csv, math, ast
from collections import defaultdict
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

def pollard_rho(n):
    if n % 2 == 0: return 2
    for c in range(1, 20):
        x, y, d = 2, 2, 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
        if d != n:
            return d
    return n

def is_prime(n):
    if n < 2: return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n == p: return True
        if n % p == 0: return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2; s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0: continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1: break
        else:
            return False
    return True

def factor(n):
    if n <= 1: return []
    res = []
    d = 2
    while d * d <= n and d <= 10000:
        while n % d == 0:
            res.append(d); n //= d
        d += 1 if d == 2 else 2
    stack = [n] if n > 1 else []
    while stack:
        x = stack.pop()
        if x == 1: continue
        if is_prime(x):
            res.append(x)
        else:
            f = pollard_rho(x)
            stack.append(f); stack.append(x // f)
    return sorted(res)

def factor_str(n):
    fs = factor(n)
    from collections import Counter
    c = Counter(fs)
    return " * ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(c.items()))

def analyze_ratios_and_hubs(pid, max_den=500):
    p = practice[pid]
    T = p['targets']
    S = p['starting_values']
    n = len(T)
    print(f"\n{'#'*85}")
    print(f"DEEP CRACK: {pid} (family={p['family']}, tier={p['design_tier']}) S={S}")
    print(f"{'#'*85}")

    # 1. Factor ALL targets for small/medium puzzles or show factors
    if max(T) < 10**18:
        print("\n--- Prime factorizations of targets (first 15 or all if <=15) ---")
        for i, t in enumerate(T):
            fs = factor(t)
            # Check nearby t +- delta for very smooth numbers!
            best_sm = (max(fs) if fs else 1, 0, t, fs)
            if max(fs) > 10000:
                for delta in range(-2000, 2001):
                    if delta == 0: continue
                    val = t + delta
                    if val <= 1: continue
                    # Quick smoothness check: divide out primes <= 500
                    tmp = val
                    for pr in (2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127):
                        while tmp % pr == 0: tmp //= pr
                    if tmp < 100000:
                        f2 = factor(val)
                        if max(f2) < best_sm[0]:
                            best_sm = (max(f2), delta, val, f2)
            sm_note = f"  [NEAR SMOOTH: T{best_sm[1]:+d} = {factor_str(best_sm[2])}]" if best_sm[1] != 0 and best_sm[0] < 5000 else ""
            print(f"  T[{i:2d}] = {t:20d} = {factor_str(t):45s}{sm_note}")

    # 2. Pairwise approximate rational ratios T[j]/T[i] ~ a/b (finding hidden shared hub H ~ T[i]/b ~ T[j]/a)
    print("\n--- Hidden Hub Clusters via Continued Fraction Ratios (T[j]/T[i] ~ a/b) ---")
    # Build edges between (i, j) where |b*T[j] - a*T[i]| / max(T[i], T[j]) < 1e-4 and a,b relatively small
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            fr = Fraction(T[j], T[i]).limit_denominator(max_den)
            a, b = fr.numerator, fr.denominator
            if b <= max_den and a <= 100000:
                # Estimated H = round(T[i] / b)
                H = round((T[i] / b + T[j] / a) / 2)
                if H < 50: continue
                r_i = T[i] - b * H
                r_j = T[j] - a * H
                # Check if errors are TINY relative to H!
                if abs(r_i) < H * 1e-3 and abs(r_j) < H * 1e-3 and abs(r_i) < max(100000, H // 1000) and abs(r_j) < max(100000, H // 1000):
                    # Also check relative error
                    rel = max(abs(r_i)/max(1,b), abs(r_j)/max(1,a)) / H
                    if rel < 1e-4 or (H < 100000 and abs(r_i) <= 50 and abs(r_j) <= 50):
                        edges.append((rel, i, j, b, a, H, r_i, r_j))
    edges.sort()
    shown = 0
    hub_votes = defaultdict(list)
    for rel, i, j, b, a, H, ri, rj in edges[:45]:
        print(f"  T[{i:2d}] ~ {b:4d}*H{ri:+8d} | T[{j:2d}] ~ {a:6d}*H{rj:+8d} | H ~ {H:16d} (rel={rel:.2e}) | fac(H)={factor_str(H)}")
        shown += 1

    # 3. Check EXACT 2-target products / divisions / sums: T[k] ~ T[i] * T[j] / d or T[i] * T[j] +- small!
    print("\n--- Checking Nonlinear Relations: T[k] ~ T[i] * T[j] / c or T[i]^2 / c ---")
    for k in range(n):
        for i in range(k):
            for j in range(i, k):
                prod = T[i] * T[j]
                if prod < T[k] // 2: continue
                if prod > T[k] * 10000: continue
                fr = Fraction(prod, T[k]).limit_denominator(200)
                a, b = fr.numerator, fr.denominator
                # prod / T[k] ~ a / b  =>  T[k] ~ (b/a) * T[i] * T[j]
                approx = (b * prod) // a
                diff = T[k] - approx
                if abs(diff) < max(1000, T[k] // 1000000):
                    print(f"  T[{k:2d}] ~ ({b}/{a}) * T[{i:2d}] * T[{j:2d}]  (diff={diff:+d})")

for pid in ['practice_0006', 'practice_0170', 'practice_0015', 'practice_0001', 'practice_0004']:
    analyze_ratios_and_hubs(pid)
