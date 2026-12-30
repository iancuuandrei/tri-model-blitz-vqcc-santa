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

def load_sub(path):
    res = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            res[r['id']] = json.loads(r['program'])
    return res

practice = load_puzzles(DATA_DIR + r"\practice_puzzles.csv")
official = load_puzzles(DATA_DIR + r"\puzzles.csv")
sub = load_sub(SUB_PATH)

print(f"Practice: {len(practice)} puzzles, total targets={sum(len(p['targets']) for p in practice)}")
print(f"Official: {len(official)} puzzles, total targets={sum(len(p['targets']) for p in official)}")
print(f"Sub total ops: {sum(len(v) for v in sub.values())}")

print("\n=== PRACTICE FAMILIES & TIERS ===")
fam_tier = Counter((p['family'], p['design_tier']) for p in practice)
for k, v in sorted(fam_tier.items()):
    ps = [p for p in practice if (p['family'], p['design_tier']) == k]
    sv_max = [max(p['starting_values']) for p in ps]
    sv_len = [len(p['starting_values']) for p in ps]
    t_len = [len(p['targets']) for p in ps]
    t_min_bits = [min(p['targets']).bit_length() for p in ps]
    t_max_bits = [max(p['targets']).bit_length() for p in ps]
    ratio_max_min = [max(p['targets']) / max(1, min(p['targets'])) for p in ps]
    vl_ratio = [p['value_limit'] / max(p['targets']) for p in ps]
    print(f"  {k[0]:15s} {k[1]:8s} n={v:3d} | sv_cnt={min(sv_len)}-{max(sv_len)} sv_max={min(sv_max)}-{max(sv_max)} | "
          f"T_cnt={min(t_len)}-{max(t_len)} | T_min_b={min(t_min_bits)}-{max(t_min_bits)} T_max_b={min(t_max_bits)}-{max(t_max_bits)} | "
          f"max/min={min(ratio_max_min):.1f}-{max(ratio_max_min):.1e} | vl/maxT={min(vl_ratio):.3f}-{max(vl_ratio):.3f}")

print("\n=== PRACTICE REGISTER COUNTS & VALUE LIMITS ===")
print("Practice registers:", Counter(p['registers'] for p in practice))
print("Official registers:", Counter(p['registers'] for p in official))

# Look closely at starting values, bit lengths, and target distributions in practice!
print("\n=== CHECKING EXACT DISTINGUISHING SIGNATURES OF PRACTICE FAMILIES ===")
for fam in sorted(set(p['family'] for p in practice)):
    ps = [p for p in practice if p['family'] == fam]
    # Check close pairs (diff < 10^5), small ratios (T_j / T_i near integer), GCDs, etc.
    close_counts = []
    near_mult_counts = []
    exact_mult_counts = []
    unif_hi_frac = []
    for p in ps:
        T = p['targets']
        n = len(T)
        close = sum(1 for i in range(n-1) if T[i+1] - T[i] < 100000)
        # Check T[j] = k*T[i] + r with small k and small |r|
        nm = 0
        em = 0
        for j in range(n):
            found_nm = False
            found_em = False
            for i in range(j):
                q, r = divmod(T[j], T[i])
                r_signed = r if r <= T[i]//2 else r - T[i]
                q_signed = q if r <= T[i]//2 else q + 1
                if r == 0:
                    found_em = True
                if abs(r_signed) < 100000 and 1 <= q_signed <= 1000:
                    found_nm = True
            if found_nm: nm += 1
            if found_em: em += 1
        close_counts.append(close)
        near_mult_counts.append(nm)
        exact_mult_counts.append(em)
        # Fraction of targets > 0.1 * max(T)
        hi = sum(1 for x in T if x >= 0.1 * max(T))
        unif_hi_frac.append(hi / n)
    print(f"Family {fam:15s} (n={len(ps):3d}): close_pairs={sum(close_counts)/len(ps):.2f}, "
          f"near_mult={sum(near_mult_counts)/len(ps):.2f}, exact_mult={sum(exact_mult_counts)/len(ps):.2f}, "
          f"hi_frac={min(unif_hi_frac):.2f}-{max(unif_hi_frac):.2f}")
