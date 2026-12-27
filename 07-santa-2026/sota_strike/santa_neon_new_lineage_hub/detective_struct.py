import csv, json, math, os

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
PUZ_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
P = {}
with open(PUZ_PATH, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))

def small_factors(x):
    fs = []
    for p in range(2, 5000):
        if p * p > x: break
        while x % p == 0:
            fs.append(p); x //= p
    return fs, x

for pid in ["scored_0770", "scored_0577", "scored_0355", "scored_0486", "scored_0430"]:
    sv, tg, lim, regs = P[pid]
    T = sorted(tg)
    print(f"\n================ {pid} (n={len(T)}, sv={sv}, lim_b={lim.bit_length()}) ================")
    for i, t in enumerate(T):
        fs, rem = small_factors(t)
        print(f"  T[{i:2d}] = {t:20d} ({t.bit_length():2d}b) | small_fac={fs[:10]} rem={rem} ({rem.bit_length()}b)")
    # Also check ratios T[j]/T[i] and ALL pairwise gcds!
    print("  Pairwise GCDs >= 1000:")
    seen = set()
    for i in range(len(T)):
        for j in range(i+1, len(T)):
            g = math.gcd(T[i], T[j])
            if g >= 1000 and g not in seen:
                seen.add(g)
                cnt = sum(1 for x in T if x % g == 0)
                print(f"    gcd={g} ({g.bit_length()}b) divides {cnt} targets")
    # Check continued fraction / approximate ratios between ALL T[i], T[j] with small p, q <= 100
    print("  Near rational ratios p*T[i] - q*T[j] small (p,q <= 64):")
    hits = 0
    for i in range(len(T)):
        for j in range(i+1, len(T)):
            # CF of T[j]/T[i]
            a, b = T[j], T[i]
            p0, q0, p1, q1 = 0, 1, 1, 0
            while b:
                c = a // b
                a, b = b, a - c * b
                np, nq = c * p1 + p0, c * q1 + q0
                if nq > 64 or np > 256: break
                p0, q0, p1, q1 = p1, q1, np, nq
                err = abs(q1 * T[j] - p1 * T[i])
                if err < T[i] // 10000 and hits < 25:
                    print(f"    {q1}*T[{j}] - {p1}*T[{i}] = {q1*T[j] - p1*T[i]:+d} (err_b={err.bit_length()})")
                    hits += 1
                    break
