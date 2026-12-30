import csv, json, math, ast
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

# Wait! Let's inspect 5 'shared', 5 'multiplicative', and 5 'mixed' puzzles in detail!
# Specifically, let's test the BILINEAR BASIS hypothesis (T_i = q_i * U_a * U_b + r_i)
# AND let's test the MULTIPLICATIVE-CHAIN / GENERAL-DAG hypothesis on 'multiplicative' and 'mixed'!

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
    for c in range(1, 40):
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
    while d * d <= n and d <= 5000:
        while n % d == 0: res.append(d); n //= d
        d += 1 if d == 2 else 2
    stack = [n] if n > 1 else []
    while stack:
        x = stack.pop()
        if x == 1: continue
        if is_prime(x): res.append(x)
        else:
            f = pollard_rho(x)
            if f == x: res.append(x)
            else: stack.append(f); stack.append(x // f)
    return sorted(res)

def fstr(n):
    if n <= 1: return str(n)
    c = Counter(factor(n))
    return "*".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(c.items()))

# CHECK 1: Look closely at practice_0007 (multiplicative, small targets 2563..934599600!)
# and practice_0010, practice_0011, practice_0020 (multiplicative!)
print("=== DEEP LOOK AT MULTIPLICATIVE PUZZLES ===")
for pid in ['practice_0007', 'practice_0010', 'practice_0011', 'practice_0020']:
    p = [x for x in practice if x['id'] == pid][0]
    T = p['targets']
    S = p['starting_values']
    print(f"\n--- {pid} (multiplicative) S={S} n={len(T)} ---")
    # Check smooth targets and near-smooth targets (T +- small where all prime factors <= 100 or <= 1000)
    # Also check ALL exact/near pairwise products T_k ~ a*T_i + b*T_j, or T_k ~ T_i * T_j / c, or T_k ~ c * T_i +- r
    for idx, t in enumerate(T):
        # Find best near-multiple of any earlier T_i (with small q <= 1000)
        best_m = None
        for i in range(idx):
            q = round(t / T[i])
            if 1 <= q <= 2000:
                r = t - q * T[i]
                if best_m is None or abs(r) < abs(best_m[2]):
                    best_m = (i, q, r)
        # Find best near-product of two earlier T_i * T_j (or / d)
        best_p = None
        for i in range(idx):
            for j in range(i, idx):
                pr = T[i] * T[j]
                if pr > t * 20: continue
                if pr < t // 20: continue
                # Check q*pr or pr/d
                if pr <= t:
                    q = round(t / pr)
                    r = t - q * pr
                    if best_p is None or abs(r) < abs(best_p[3]):
                        best_p = (f"{q}*T[{i}]*T[{j}]", i, j, r)
                else:
                    d = round(pr / t)
                    if d >= 2 and d <= 20:
                        r = t - pr // d
                        if best_p is None or abs(r) < abs(best_p[3]):
                            best_p = (f"T[{i}]*T[{j}]/{d}", i, j, r)
        m_s = f"{best_m[1]}*T[{best_m[0]}]{best_m[2]:+d}" if best_m and abs(best_m[2]) < max(500, t//1000) else ""
        p_s = f"{best_p[0]}{best_p[3]:+d}" if best_p and abs(best_p[3]) < max(500, t//1000) else ""
        print(f"  T[{idx:2d}] = {t:14d} = {fstr(t):36s} | {m_s:24s} | {p_s}")

# CHECK 2: Look closely at practice_0002, practice_0003, practice_0012 (mixed!)
print("\n=== DEEP LOOK AT MIXED PUZZLES (splitting DAG half vs Random half!) ===")
for pid in ['practice_0002', 'practice_0003', 'practice_0012', 'practice_0023', 'practice_0025']:
    p = [x for x in practice if x['id'] == pid][0]
    T = p['targets']
    S = p['starting_values']
    # Find where the uniform [10^(d-1), 10^d] block starts!
    d_max = len(str(max(T)))
    # Actually check if top target is > 10^d (a DAG target that grew larger than the random decade!)
    # Count targets in each decimal decade!
    decs = Counter(len(str(x)) for x in T)
    print(f"\n--- {pid} (mixed) S={S} n={len(T)} decades={sorted(decs.items())} ---")
    # Look at the SMALL targets (not in the crowded top decade!)
    top_dec = decs.most_common(1)[0][0]
    small_T = [(i, x) for i, x in enumerate(T) if len(str(x)) < top_dec]
    big_T = [(i, x) for i, x in enumerate(T) if len(str(x)) == top_dec]
    extra_T = [(i, x) for i, x in enumerate(T) if len(str(x)) > top_dec]
    print(f"  Below top dec ({top_dec} digits): {len(small_T)} targets | In top dec: {len(big_T)} targets | Above: {len(extra_T)}")
    # Check ratios among small_T!
    for a_idx in range(len(small_T)):
        i, ti = small_T[a_idx]
        rels = []
        for b_idx in range(a_idx):
            j, tj = small_T[b_idx]
            fr = Fraction(ti, tj).limit_denominator(200)
            a, b = fr.numerator, fr.denominator
            if b <= 200 and a <= 10000:
                err = abs(b * ti - a * tj)
                if (err / tj) * b < 1e-4:
                    rels.append(f"({a}/{b})*T[{j}]")
        # Also check sqrt(ti) and product with earlier small_T
        sq = math.isqrt(ti)
        sq_s = f"sqrt~{sq}(err={ti-sq*sq:+d})" if abs(ti - sq*sq) < 50000 else ""
        print(f"    T[{i:2d}] = {ti:20d} | {sq_s:26s} | {', '.join(rels[:3])}")
