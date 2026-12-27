import csv, json, math, os

BASE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"
PUZ_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
P = {}
with open(PUZ_PATH, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))

def analyze(pid):
    sv, tg, lim, regs = P[pid]
    T = sorted(tg)
    n = len(T)
    print(f"\n================ {pid} (n={n}, sv={sv}, lim_b={lim.bit_length()}) ================")
    # 1. Exact/near t_j = q * t_i +- r
    edges = []
    for j in range(n):
        best = None
        for i in range(j):
            q = round(T[j] / T[i])
            if q >= 1:
                r = abs(T[j] - q * T[i])
                score = r.bit_length() + q.bit_length()
                if best is None or score < best[0]:
                    best = (score, i, q, T[j] - q * T[i])
        if best and best[0] <= T[j].bit_length() - 6:
            score, i, q, r = best
            edges.append((j, i, q, r, T[j].bit_length() - score))
    print(f"  Affine edges t_j = q*t_i + r saving >=6 bits: {len(edges)}/{n}")
    for j, i, q, r, sav in edges[:15]:
        print(f"    T[{j:2d}] ({T[j].bit_length():2d}b) = {q} * T[{i:2d}] ({T[i].bit_length():2d}b) + ({r:+d})   [saves {sav}b]")
    # 2. Product edges t_k ≈ t_i * t_j
    pedges = []
    for k in range(n):
        best = None
        for i in range(k):
            if T[i] * T[i] > T[k] * 2: break
            for j in range(i, k):
                p = T[i] * T[j]
                if p > lim: break
                r = abs(T[k] - p)
                if r == 0 or r.bit_length() <= T[k].bit_length() - 10:
                    if best is None or r < best[0]:
                        best = (r, i, j, T[k] - p)
        if best:
            pedges.append((k, best[1], best[2], best[3]))
    print(f"  Product edges t_k = t_i*t_j + r saving >=10 bits: {len(pedges)}/{n}")
    for k, i, j, r in pedges[:10]:
        print(f"    T[{k:2d}] ({T[k].bit_length():2d}b) = T[{i:2d}] * T[{j:2d}] + ({r:+d})")
    # 3. Check t_k ≈ a*t_i + b*t_j for small |a|,|b| <= 4
    lin_edges = 0
    for k in range(n):
        found = False
        for i in range(k):
            if found: break
            for j in range(i+1, k):
                for sgn in (1, -1):
                    v = T[j] + sgn * T[i]
                    if v > 0 and abs(T[k] - v).bit_length() <= T[k].bit_length() - 12:
                        lin_edges += 1; found = True; break
    print(f"  Sum/diff edges t_k ≈ t_j +- t_i saving >=12 bits: {lin_edges}/{n}")

for pid in ["scored_0193", "scored_0428", "scored_0012", "scored_0403", "scored_0430", "scored_0770", "scored_0577"]:
    analyze(pid)
