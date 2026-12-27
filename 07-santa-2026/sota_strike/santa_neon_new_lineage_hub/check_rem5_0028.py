import csv, json, math

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

init, targ, vlim = puzzles['scored_0028']
t = sorted(targ)
# Check T[18], T[24], T[25], T[29], T[30]
rem_idx = [18, 24, 25, 29, 30]
print("=== Unexplained 5 targets of scored_0028 ===")
for i in rem_idx:
    x = t[i]
    # Check ratios to ALL smaller targets and products of A,B,C,D
    print(f"T[{i}] = {x} (bits={x.bit_length()}, gcd with 1252={math.gcd(x,1252)}, gcd with 31741={math.gcd(x,31741)}, gcd with 513059={math.gcd(x,513059)})")
    # Check exact div by small ints / powers of 2
    tz = (x & -x).bit_length() - 1
    print(f"   trailing_zeros={tz}, x>>tz = {x>>tz}")
    # Check against T[j] for all j < i: T[i] = q * (T[j] + s) + r!
    for j in range(i):
        q = round(x / t[j])
        if 1 <= q <= 100000:
            diff = x - q * t[j]
            s, r = divmod(diff, q)
            if r > q // 2: s += 1; r -= q
            if abs(s) <= 20000 and abs(r) <= 500:
                print(f"   T[{i}] = {q} * (T[{j}] + {s:+d}) + {r:+d}")
    # Check sqrt / c*u^2
    for c in [1,2,3,4,5,6,7,8,9,10,12,15,20,33]:
        u = math.isqrt(x // c)
        for cand in (u, u+1):
            if abs(x - c*cand*cand) <= 100000:
                print(f"   near-sq: {c} * {cand}^2 + {x - c*cand*cand:+d}")

# Also check T[i] / 1248, 1252, 5008, 1562496, 195312!
for i in rem_idx:
    x = t[i]
    for m in [313, 624, 626, 1248, 1252, 2504, 5008, 10000, 195312, 1562496]:
        q, r = divmod(x, m)
        if r > m // 2: q += 1; r -= m
        if abs(r) <= 100:
            print(f"   T[{i}] = {m} * {q} + {r:+d}")
    # Check T[i] / (T[j] * T[k]) or T[i] / (u * v) with larger |r|!
    base = {'A': 31741, 'B': 473240, 'C': 513059, 'D': 641103}
    for n1, v1 in base.items():
        for n2, v2 in base.items():
            if n1 > n2: continue
            pv = v1 * v2
            q, r = divmod(x, pv)
            if r > pv // 2: q += 1; r -= pv
            if q >= 1 and abs(r) <= pv // 1000:
                print(f"   approx {n1}*{n2}: q={q}, r={r:+d} (r/q={r/q:.2f})")
