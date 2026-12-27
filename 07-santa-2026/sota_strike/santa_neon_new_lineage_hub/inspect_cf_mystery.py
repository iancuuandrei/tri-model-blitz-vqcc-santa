import csv, json, math
from collections import Counter, defaultdict

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

def cf_convergents(a, b, max_den=48):
    p0, q0 = 0, 1; p1, q1 = 1, 0; res = []
    while b > 0:
        k = a // b; a, b = b, a - k * b
        p2, q2 = k * p1 + p0, k * q1 + q0
        if q2 > max_den: break
        res.append((p2, q2)); p0, q0, p1, q1 = p1, q1, p2, q2
    return res

for pid in ['scored_0007', 'scored_0891', 'scored_0219', 'scored_0577', 'scored_0205', 'scored_0206']:
    init, targ, vlim = puzzles[pid]
    t = sorted(targ)
    n = len(t)
    print(f"\n=== {pid} init={init} bits={t[0].bit_length()}..{t[-1].bit_length()} ===")
    pair_hits = []
    for i in range(n):
        if t[i] < 10000: continue
        for j in range(i + 1, n):
            for p, q in cf_convergents(t[j], t[i], max_den=48):
                if p == 0 or q == 0 or p > 200000 or math.gcd(p, q) != 1: continue
                err = abs(p * t[i] - q * t[j])
                if err * q * 1000 < t[i] and err <= max(p, q) * 25000:
                    P_est = (t[j] + p // 2) // p
                    if P_est >= 10000:
                        pair_hits.append((i, j, p, q, P_est, err / max(p, q)))
                        break
    par = list(range(n))
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for i, j, p, q, P_est, re in pair_hits: par[find(i)] = find(j)
    cl = defaultdict(list)
    for i in range(n): cl[find(i)].append(i)
    P_list = []
    for c in sorted(cl.values(), key=lambda c: -len(c)):
        if len(c) < 2: continue
        cs = set(c)
        cp = [h for h in pair_hits if h[0] in cs and h[1] in cs]
        cp.sort(key=lambda h: (-h[2], h[5]))
        i, j, p, q, P_est, re = cp[0]
        # Also print T[c[0]]!
        print(f"  Cluster sz={len(c):2d} targs={c[:8]} | T[min]={t[c[0]]} ({t[c[0]].bit_length()}b) | best ({i},{j}) {p}/{q} P_est={P_est} ({P_est.bit_length()}b) err={re:.1f}")
        P_list.append((P_est, t[c[0]], c))
    # Check ratios AND differences between P_est values (or T[min] values) across clusters!
    for a in range(len(P_list)):
        for b in range(a+1, len(P_list)):
            Pa, Pb = sorted((P_list[a][0], P_list[b][0]))
            g = math.gcd(Pa, Pb)
            q, r = divmod(Pb, Pa)
            if r > Pa // 2: q += 1; r -= Pa
            if abs(r) <= 100000 or g >= 100:
                print(f"    P_rel ({a},{b}): Pb={q}*Pa + {r:+d}, gcd={g}")
    # Also check ALL pairwise T[j] = q*T[i] + r OR T[j] = u*v + r for T[0..5]!
    print("  first 8 targets:", t[:8])
