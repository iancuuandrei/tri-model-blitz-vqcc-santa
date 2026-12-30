import csv, math, ast
from collections import Counter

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

# 1. Check ALL 31 targets of practice_0015 against U = [163451, 284818, 522040, 750700]
print("=== PRACTICE_0015 COMPLETE DECOMPOSITION ===")
p15 = practice['practice_0015']
T15 = p15['targets']
U = [163451, 284818, 522040, 750700]
print("Basis U:", [(u, fstr(u)) for u in U])
# Also check U_i +- small for smooth!
for u in U:
    near = []
    for d in range(-100, 101):
        fs = factor(u + d)
        if fs and max(fs) <= 200:
            near.append((d, u+d, fstr(u+d)))
    print(f"  Near smooth for {u}: {near[:5]}")

pairs = []
for i in range(len(U)):
    for j in range(i, len(U)):
        pairs.append((f"U{i}*U{j}", U[i]*U[j]))

for idx, t in enumerate(T15):
    best = None
    for name, val in pairs:
        q = round(t / val)
        if q >= 1:
            r = t - q * val
            rel = abs(r) / t
            if best is None or rel < best[0]:
                best = (rel, name, q, r, val)
    rel, name, q, r, val = best
    # Also check exact division or higher powers / products of 3 U's!
    extra = ""
    if rel > 1e-5:
        for i in range(len(U)):
            for j in range(i, len(U)):
                for k in range(j, len(U)):
                    val3 = U[i]*U[j]*U[k]
                    q3 = round(t / val3)
                    if q3 >= 1:
                        r3 = t - q3 * val3
                        if abs(r3) / t < 1e-5:
                            extra = f" | TRIPLE: {q3}*U{i}*U{j}*U{k} {r3:+d}"
                    elif val3 > t:
                        # check fraction
                        d3 = round(val3 / t)
                        if d3 >= 2 and abs(val3 - d3*t)/val3 < 1e-5:
                            extra = f" | DIV: (U{i}*U{j}*U{k})/{d3}"
    print(f"  T[{idx:2d}] = {t:18d} | best={q:7d} * {name} {r:+12d} (rel={rel:.2e}, fac(q)={fstr(q)}){extra}")

# 2. Check PRACTICE_0004: we saw T[25] = 2^6*5*17*59*919^2! Look at sqrt of targets and pairwise hubs!
print("\n=== PRACTICE_0004 HIDDEN BASIS CHECK ===")
p4 = practice['practice_0004']
T4 = p4['targets']
# Notice in practice_0004: T[25] = 271070298560 = 5 * 54214059712 = 5 * 2^6 * 17 * 59 * 919^2
# Wait: 2^6 * 919^2 = (8 * 919)^2 = 7352^2! And 17*59 = 1003!
# Let's check exact squares/products among the clusters of practice_0004!
# Clusters in p4:
# T0 ~ 1,867,940; T2 ~ 10,049,962; T4 ~ 10,974,640; T9 ~ 59,021,880; T15 ~ 301,474,421; T23 ~ 19,850,225,879; T24 ~ 54,214,059,697
c4_approx = [
    ('T0', 1867940), ('T2', 10049962), ('T4', 10974640), ('T9', 59021880),
    ('T15', 301474421), ('T23', 19850225879), ('T24', 54214059712), ('T27', 570788212302), ('T28', 2749056404250)
]
for i in range(len(c4_approx)):
    n1, v1 = c4_approx[i]
    sq = math.isqrt(v1)
    print(f"  {n1:4s} = {v1:15d} | sqrt={sq:10d} (err={v1-sq*sq:+d})")
    for j in range(i+1, len(c4_approx)):
        n2, v2 = c4_approx[j]
        # Check if sqrt(v1*v2) is close to an integer OR if v1/v2 has a square-root rational!
        # Wait: if v1 = a*U^2 and v2 = b*U*V and v3 = c*V^2, then v2^2 / (v1*v3) = b^2/(a*c) is a TINY RATIONAL!
from fractions import Fraction
print("Cross-ratios (v_j^2) / (v_i * v_k) ~ tiny rational:")
for i in range(len(c4_approx)):
    for j in range(len(c4_approx)):
        for k in range(i, len(c4_approx)):
            if j == i or j == k: continue
            n1, v1 = c4_approx[i]; n2, v2 = c4_approx[j]; n3, v3 = c4_approx[k]
            fr = Fraction(v2*v2, v1*v3).limit_denominator(200)
            a, b = fr.numerator, fr.denominator
            if a <= 200 and b <= 200 and a > 0:
                rel = abs(b * v2*v2 - a * v1*v3) / (b * v2*v2)
                if rel < 1e-4:
                    print(f"  {n2}^2 / ({n1}*{n3}) ~ {a}/{b} (rel={rel:.2e})")
