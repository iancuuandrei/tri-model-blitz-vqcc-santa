import csv, json, math, ast
from collections import Counter, defaultdict

DATA_DIR = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official"
SUB_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\competitors\neon_gen2_mitm_lll\submission_official_1000_p2_170626.csv"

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
official = load_puzzles(DATA_DIR + r"\puzzles.csv")
with open(SUB_PATH, newline='') as f:
    sub = {r['id']: json.loads(r['program']) for r in csv.DictReader(f)}

# 1. Check U0..U3 of practice_0015 against small multipliers!
print("=== CHECKING U0..U3 OF practice_0015 ===")
U = [163451, 284818, 522040, 750700]
for u in U:
    hits = []
    for d in [14, 16, 30, 31, 62, 63, 127, 254, 255, 480, 496, 509, 992, 1019]:
        q, r = divmod(u, d)
        if r > d // 2: r -= d; q += 1
        if abs(r) <= 30:
            hits.append(f"{q}*{d}{r:+d}")
    print(f"  U={u:7d} (sqrt={math.isqrt(u):4d}, err={u-math.isqrt(u)**2:+d}) | {hits[:6]}")

# Wait: check ALL pairs of U_i: are U_i themselves products of two ~3-digit numbers?
print("Checking exact/near factorizations of U0..U3:")
for u in U:
    for d in range(100, 1000):
        q, r = divmod(u, d)
        if r > d//2: r -= d; q += 1
        if abs(r) <= 1 and 100 <= q <= 2000:
            print(f"  {u} = {d} * {q} {r:+d}")

# 2. CLASSIFY ALL 1,000 OFFICIAL PUZZLES AND AUDIT THE 170,626 SUBMISSION!
print("\n=== CLASSIFYING PRACTICE vs OFFICIAL PUZZLES & AUDITING 170,626 SUBMISSION ===")
def features(p):
    T = p['targets']
    S = p['starting_values']
    n = len(T)
    max_t = max(T)
    min_t = min(T)
    sv_max = max(S)
    hi_frac = sum(1 for x in T if x >= 0.1 * max_t) / n
    # Count how many targets have a strong rational ratio link (p_val < 1e-3, den <= 200) to another target
    linked = set()
    for i in range(n):
        for j in range(i + 1, n):
            x, y = T[j], T[i]
            p0, q0 = 0, 1
            p1, q1 = 1, 0
            while y:
                a_cf = x // y
                x, y = y, x % y
                p2, q2 = a_cf * p1 + p0, a_cf * q1 + q0
                if q2 > 200: break
                if p2 > 0 and q2 > 0:
                    err_num = abs(q2 * T[j] - p2 * T[i])
                    if (err_num / T[i]) * q2 < 1e-3:
                        H = round((T[i]/q2 + T[j]/p2)/2)
                        if H > 20 and max(abs(T[i]-q2*H), abs(T[j]-p2*H)) < H * 1e-2:
                            linked.add(i); linked.add(j)
                            break
                p0, q0, p1, q1 = p1, q1, p2, q2
    # Also check how many targets are in top decade [0.1*10^d, 10^d] vs lower
    # Check "gap" between DAG part and random part (for mixed!)
    # In independent, all targets are in [0.1*10^d, 10^d] AND sv_max > 34 (except tiny!)
    return {
        'n': n, 'sv_max': sv_max, 'max_b': max_t.bit_length(), 'min_b': min_t.bit_length(),
        'hi_frac': hi_frac, 'linked': len(linked), 'linked_frac': len(linked)/n
    }

# Verify classifier on practice!
def classify(p, f):
    if f['n'] <= 5 and f['max_b'] <= 10:
        return 'tiny'
    if f['sv_max'] > 40 and f['hi_frac'] >= 0.99:
        # Independent! Sub-classify by bit length of max(T)
        if f['max_b'] >= 55: return 'indep_60b'
        elif f['max_b'] >= 45: return 'indep_50b'
        elif f['max_b'] >= 35: return 'indep_40b'
        else: return 'indep_small'
    # Non-independent (sv_max <= 35): distinguish shared, multiplicative, mixed!
    # In mixed, ~half targets are uniform in [0.1*10^d, 10^d] (with max_t ~ 10^d) and UNLINKED!
    # Wait: let's see practice feature distributions first!
    return 'dag_other'

print("\nPractice feature distribution by TRUE family:")
for fam in ['tiny', 'independent', 'shared', 'multiplicative', 'mixed']:
    ps = [p for p in practice if p['family'] == fam]
    fs = [features(p) for p in ps]
    print(f"  {fam:15s} (n={len(ps):2d}): sv_max={min(f['sv_max'] for f in fs):4d}-{max(f['sv_max'] for f in fs):4d} | "
          f"hi_frac={min(f['hi_frac'] for f in fs):.2f}-{max(f['hi_frac'] for f in fs):.2f} | "
          f"linked_frac={min(f['linked_frac'] for f in fs):.2f}-{max(f['linked_frac'] for f in fs):.2f} (avg {sum(f['linked_frac'] for f in fs)/len(fs):.2f}) | "
          f"min_b={min(f['min_b'] for f in fs):2d}-{max(f['min_b'] for f in fs):2d} max_b={min(f['max_b'] for f in fs):2d}-{max(f['max_b'] for f in fs):2d}")

# Better discriminator between mixed, shared, multiplicative on practice!
print("\nTesting sharper discriminator on practice (shared vs multiplicative vs mixed):")
for fam in ['shared', 'multiplicative', 'mixed']:
    ps = [p for p in practice if p['family'] == fam and p['design_tier'] == 'hard']
    stats = []
    for p in ps:
        T = p['targets']
        n = len(T)
        # Count unlinked targets in top decade [10^(d-1), 10^d]
        d = len(str(max(T)))
        in_top_dec = sum(1 for x in T if 10**(d-1) <= x < 10**d)
        # Check max log-gap between consecutive targets
        max_ratio = max(T[i+1]/T[i] for i in range(n-1))
        # Count targets with close neighbor (T[i+1]-T[i] < 10000)
        close = sum(1 for i in range(n-1) if T[i+1]-T[i] < 10000)
        # Count fraction of targets >= 0.1 * 10^d that have T[i+1]/T[i] < 2 (dense cluster at top!)
        top_dense = sum(1 for x in T if x >= 0.1 * max(T))
        # Check bit spread max_b - min_b
        spread = max(T).bit_length() - min(T).bit_length()
        # Check median bit length relative to max_b
        med_b = T[n//2].bit_length()
        stats.append((top_dense/n, close, spread, max(T).bit_length() - med_b, min(T).bit_length()))
    print(f"  {fam:15s} (hard n={len(ps):2d}): "
          f"top_dense={min(s[0] for s in stats):.2f}-{max(s[0] for s in stats):.2f} (avg {sum(s[0] for s in stats)/len(stats):.2f}) | "
          f"close={min(s[1] for s in stats):2d}-{max(s[1] for s in stats):2d} (avg {sum(s[1] for s in stats)/len(stats):.1f}) | "
          f"max_b-med_b={min(s[3] for s in stats):2d}-{max(s[3] for s in stats):2d} (avg {sum(s[3] for s in stats)/len(stats):.1f}) | "
          f"min_b={min(s[4] for s in stats):2d}-{max(s[4] for s in stats):2d}")

# Now audit the 1,000 official puzzles AND 170,626 submission!
print("\n=== OFFICIAL 1,000 PUZZLES BREAKDOWN & 170,626 SUBMISSION AUDIT ===")
buckets = defaultdict(list)
for p in official:
    f = features(p)
    T = p['targets']
    n = len(T)
    ops = len(sub[p['id']])
    if f['n'] <= 5 and f['max_b'] <= 10:
        b = 'tiny'
    elif f['sv_max'] > 40 and f['hi_frac'] >= 0.99:
        if f['max_b'] >= 55: b = 'indep_60b'
        elif f['max_b'] >= 45: b = 'indep_50b'
        elif f['max_b'] >= 35: b = 'indep_40b'
        else: b = 'indep_med'
    else:
        # Distinguish mixed vs shared/mult using top_dense & linked_frac!
        top_dense = sum(1 for x in T if x >= 0.1 * max(T)) / n
        max_b_minus_med = max(T).bit_length() - T[n//2].bit_length()
        if top_dense >= 0.40 and max_b_minus_med <= 4 and n >= 20:
            b = f"mixed_like_{'60b' if f['max_b']>=55 else '50b' if f['max_b']>=45 else '40b'}"
        elif f['linked_frac'] >= 0.50:
            b = f"dag_highlink_{'big' if f['max_b']>=45 else 'med'}"
        else:
            b = f"dag_lowlink_{'big' if f['max_b']>=45 else 'med'}"
    buckets[b].append((p, f, ops))

tot_p, tot_t, tot_ops = 0, 0, 0
print(f"{'Bucket':20s} | {'Puz':>4s} | {'Targs':>6s} | {'Ops':>7s} | {'Ops/T':>6s} | {'LinkF':>5s} | {'AvgMaxB':>7s}")
print("-" * 75)
for b in sorted(buckets.keys()):
    items = buckets[b]
    np = len(items)
    nt = sum(x[1]['n'] for x in items)
    no = sum(x[2] for x in items)
    lf = sum(x[1]['linked_frac'] for x in items) / np
    mb = sum(x[1]['max_b'] for x in items) / np
    tot_p += np; tot_t += nt; tot_ops += no
    print(f"{b:20s} | {np:4d} | {nt:6d} | {no:7d} | {no/nt:6.2f} | {lf:5.2f} | {mb:7.1f}")
print("-" * 75)
print(f"{'TOTAL':20s} | {tot_p:4d} | {tot_t:6d} | {tot_ops:7d} | {tot_ops/tot_t:6.2f} |")
