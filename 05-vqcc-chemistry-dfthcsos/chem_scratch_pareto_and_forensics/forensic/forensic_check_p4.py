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

practice = load_puzzles(DATA_DIR + r"\practice_puzzles.csv")

# Test 1: Check how practice_0004's U = [1367, 7352, 8028, ...] covers ALL 29 targets of practice_0004!
p4 = [p for p in practice if p['id'] == 'practice_0004'][0]
print("=== PRACTICE_0004 CHECK WITH U=[1367, 7352, 8028] ===")
U4 = [1367, 7352, 8028]
# Check if there is a 4th U in p4!
# Look at T15 = 301,474,421; T18 = 452,220,690 (3/2 * T15); T27 = 570,788,212,302; T28 = 2,749,056,404,250
# Wait: T15 / 1367 = 220537; T15 / 7352 = 41005.77; T15 / 8028 = 37552.87
# Wait: T15 / 2 = 150,737,210 -> / 1367 = 110268.6 -> / 8028 = 18776.4
# What is T28 / T0? 2749056404250 / 1868689 = 1,471,115 -> wait: T28 = 2749056404250
# Wait: 2749056404250 / (7352*8028) = 46576.9! / 8028^2 = 42654.9!
for idx, t in enumerate(p4['targets']):
    best = None
    for i in range(len(U4)):
        for j in range(i, len(U4)):
            p = U4[i] * U4[j]
            q = round(t / p)
            if q >= 1:
                r = t - q * p
                if best is None or abs(r)/t < best[0]:
                    best = (abs(r)/t, f"U{i}*U{j}", q, r)
    # Also check triple products U_i * U_j * U_k!
    for i in range(len(U4)):
        for j in range(i, len(U4)):
            for k in range(j, len(U4)):
                p = U4[i] * U4[j] * U4[k]
                q = round(t / p)
                if q >= 1:
                    r = t - q * p
                    if abs(r)/t < best[0]:
                        best = (abs(r)/t, f"U{i}*U{j}*U{k}", q, r)
    # Also check U_i * small!
    print(f"  T[{idx:2d}] = {t:15d} | best={best[2]:8d} * {best[1]:9s} {best[3]:+12d} (rel={best[0]:.2e})")

# Wait! In practice_0004, check T15 = 301474421 / 1868689 = 161.33! Wait: 3*T15 = 904,423,263; / 1868689 = 484.000!!
# OH!! 484/3 * 1367^2!! Wait: 484 = 22^2!! AND 22 IS IN S=[5, 9, 22, 30, 32]!!
# WAIT A SECOND!! 484/3 * 1367^2 = (22 * 1367)^2 / 3!!
# Check T24 = 54214059682 / 7352^2 = 1003.000!! (1003 = 17*59!)
# Check T28 = 2749056404250 / (1367*7352*8028) = 34.07? Wait: 1367*7352*8028 = 80,682,877,152!
# Wait: T28 / 164614427 (T13 = 15*U0*U2) = 16700!
# Let's check exact ratios of T27, T28, T15, T18, T20, T11, T16, T17 to U_i*U_j AND U_i*U_j*U_k!
print("\nChecking T15, T18, T20, T27, T28 in practice_0004:")
for idx in [11, 15, 16, 17, 18, 20, 23, 24, 25, 27, 28]:
    t = p4['targets'][idx]
    matches = []
    for i in range(len(U4)):
        for j in range(i, len(U4)):
            p = U4[i]*U4[j]
            fr = Fraction(t, p).limit_denominator(20)
            a, b = fr.numerator, fr.denominator
            err = abs(b*t - a*p) / (b*t)
            if err < 1e-4:
                matches.append((err, f"({a}/{b})*U{i}*U{j}", b*t - a*p))
    matches.sort()
    print(f"  T[{idx:2d}] = {t:15d} -> {matches[:3]}")
