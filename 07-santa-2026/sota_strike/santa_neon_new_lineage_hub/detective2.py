import csv, json, math, os

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
PUZ_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
P = {}
with open(PUZ_PATH, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))

def small_factors(x):
    fs = []
    for p in range(2, 10000):
        if p * p > x: break
        while x % p == 0:
            fs.append(p); x //= p
    return fs, x

for pid in ["scored_0731", "scored_0007", "scored_0355", "scored_0577"]:
    sv, tg, lim, regs = P[pid]
    T = sorted(tg)
    print(f"\n================ {pid} (n={len(T)}, sv={sv}, lim_b={lim.bit_length()}) ================")
    smooth_cnt = 0
    near_sq = []
    for i, t in enumerate(T):
        fs, rem = small_factors(t)
        if rem < 100000: smooth_cnt += 1
        s = math.isqrt(t)
        r1 = min(t - s*s, (s+1)*(s+1) - t)
        if r1 <= max(100000, t // 1000000):
            near_sq.append((i, t, s if t - s*s <= (s+1)*(s+1)-t else s+1, t - (s*s if t-s*s <= (s+1)*(s+1)-t else (s+1)*(s+1))))
        if i < 12 or i >= len(T) - 6:
            print(f"  T[{i:2d}] = {t:20d} ({t.bit_length():2d}b) | fac={fs[:8]} rem={rem} ({rem.bit_length()}b)")
    print(f"  smooth (rem<1e5): {smooth_cnt}/{len(T)}, near_sq: {near_sq}")
    # Check pairwise GCDs >= 1000
    gcds = {}
    for i in range(len(T)):
        for j in range(i+1, len(T)):
            g = math.gcd(T[i], T[j])
            if g >= 500: gcds[g] = gcds.get(g, 0) + 1
    topg = sorted(gcds.items(), key=lambda kv: -(kv[0].bit_length() * kv[1]))[:10]
    print(f"  top pairwise gcds: {[(g, g.bit_length(), c) for g, c in topg]}")
    # Check small ratios T[j] / T[i] or T[j] - T[i]
    rel_cnt = 0
    for j in range(len(T)):
        for i in range(j):
            q = round(T[j] / T[i])
            if q >= 1:
                r = T[j] - q * T[i]
                if abs(r) <= max(50000, T[j] >> 20):
                    rel_cnt += 1
                    if rel_cnt <= 12:
                        s_in = round(r / q) if q > 0 else 0
                        r_out = r - q * s_in
                        print(f"    T[{j:2d}] = {q} * (T[{i:2d}] {s_in:+d}) {r_out:+d}   [raw_r={r:+d}]")
    print(f"  total tight affine pairs: {rel_cnt}")
    # Check if T[k] = T[i] * T[j] / d or T[k] ~ T[i] * T[j]
    prod_hits = 0
    for k in range(len(T)):
        for i in range(k):
            if T[i]*T[i] > T[k]*4: break
            for j in range(i, k):
                p = T[i]*T[j]
                if p > lim*2: break
                if abs(T[k] - p) <= max(100000, T[k] >> 16):
                    print(f"    PROD: T[{k}] = T[{i}]*T[{j}] + ({T[k]-p:+d})")
                    prod_hits += 1
                elif p > T[k]:
                    q = round(p / T[k])
                    if 2 <= q <= 256 and abs(p - q*T[k]) <= max(100000, p >> 18):
                        print(f"    DIVPROD: T[{k}] = T[{i}]*T[{j}]/{q} + ({T[k]-p//q:+d})")
                        prod_hits += 1
    # Check if any T[k] is a 2-variable linear combo of small T's, or check log ratios!
    # Wait: check if targets have a COMMON HIDDEN GENERATOR B via GCD of (T[j] mod T[i]) or LLL-style small ratio!
    # Check T[j] / T[i] exact or near rational with denom <= 2000
    rat_hits = 0
    for i in range(len(T)):
        for j in range(i+1, len(T)):
            a, b = T[j], T[i]
            p0, q0, p1, q1 = 0, 1, 1, 0
            while b:
                c = a // b
                a, b = b, a - c * b
                np, nq = c * p1 + p0, c * q1 + q0
                if nq > 512 or np > 4096: break
                p0, q0, p1, q1 = p1, q1, np, nq
                err = abs(q1 * T[j] - p1 * T[i])
                if q1 >= 2 and err <= max(100000, (q1 * T[j]) >> 22):
                    if rat_hits < 12:
                        B = round(T[i] / q1)
                        print(f"    RAT: T[{j}]/T[{i}] ~ {p1}/{q1} => B~{B} ({B.bit_length()}b) err_i={T[i]-q1*B:+d} err_j={T[j]-p1*B:+d}")
                    rat_hits += 1
                    break
    print(f"  total rat_hits: {rat_hits}, prod_hits: {prod_hits}")
