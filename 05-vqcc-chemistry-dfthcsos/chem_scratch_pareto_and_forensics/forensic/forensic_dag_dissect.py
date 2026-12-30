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

def small_factors(n, bound=10000):
    if n <= 1: return []
    f = []
    d = 2
    while d * d <= n and d <= bound:
        if n % d == 0:
            c = 0
            while n % d == 0:
                n //= d
                c += 1
            f.append((d, c))
        d += 1 if d == 2 else 2
    if n > 1:
        f.append((n, 1))
    return f

def dissect_puzzle(p):
    T = p['targets']
    S = p['starting_values']
    n = len(T)
    print(f"\n{'='*80}")
    print(f"ID={p['id']} family={p.get('family')} tier={p.get('design_tier')} S={S} limit={p['value_limit']} (ratio={p['value_limit']/max(T):.3f})")
    print(f"Targets ({n}):")
    for idx, t in enumerate(T):
        facs = small_factors(t, 2000)
        rem = facs[-1][0] if facs and facs[-1][0] > 2000 else 1
        smooth_part = t // rem
        # Check relations to earlier targets
        rels = []
        # 1. Close difference
        for i in range(idx):
            d = t - T[i]
            if d < 100000:
                rels.append(f"T[{i}]+{d}")
        # 2. Exact sum/prod of two earlier
        tset = {T[i]: i for i in range(idx)}
        for i in range(idx):
            if (t - T[i]) in tset and tset[t - T[i]] >= i:
                rels.append(f"T[{i}]+T[{tset[t-T[i]]}]")
            if t % T[i] == 0:
                q = t // T[i]
                if q in tset:
                    rels.append(f"T[{i}]*T[{tset[q]}]")
                elif q <= 10000:
                    rels.append(f"T[{i}]*{q}")
        # 3. Best near-multiple T[i]*q + r
        best_nm = None
        for i in range(idx):
            q = round(t / T[i])
            if 1 <= q <= 100000:
                r = t - q * T[i]
                if best_nm is None or abs(r) < abs(best_nm[2]):
                    best_nm = (i, q, r)
        if best_nm and abs(best_nm[2]) < max(10000, t // 100000):
            i, q, r = best_nm
            rels.append(f"~{q}*T[{i}]{r:+d}")
        # 4. Best small rational p/q * T[i] (1 < q <= 50, 1 <= p <= 200)
        best_rat = None
        for i in range(idx):
            fr = Fraction(t, T[i]).limit_denominator(60)
            p_num, q_den = fr.numerator, fr.denominator
            if q_den > 1 and p_num <= 500:
                err = t * q_den - T[i] * p_num
                if abs(err) < max(50000, t // 100000):
                    if best_rat is None or abs(err) < abs(best_rat[3]):
                        best_rat = (i, p_num, q_den, err)
        if best_rat:
            i, pn, qd, err = best_rat
            rels.append(f"~({pn}/{qd})*T[{i}] (q*err={err:+d})")
        # 5. Pairwise large GCD with earlier targets
        best_gcd = (1, -1)
        for i in range(idx):
            g = math.gcd(t, T[i])
            if g > best_gcd[0]:
                best_gcd = (g, i)
        g_str = f"gcd(T[{best_gcd[1]}])={best_gcd[0]}" if best_gcd[0] > 100 else ""
        print(f"  T[{idx:2d}] = {t:20d} ({t.bit_length():2d}b) | sm={smooth_part:<10d} | {g_str:24s} | {', '.join(rels[:4])}")

# Dissect 2 multiplicative, 2 shared, 2 mixed!
for fam in ['multiplicative', 'shared', 'mixed']:
    ps = [p for p in practice if p['family'] == fam and p['design_tier'] == 'hard'][:2]
    for p in ps:
        dissect_puzzle(p)
    ps_med = [p for p in practice if p['family'] == fam and p['design_tier'] == 'medium'][:1]
    for p in ps_med:
        dissect_puzzle(p)
