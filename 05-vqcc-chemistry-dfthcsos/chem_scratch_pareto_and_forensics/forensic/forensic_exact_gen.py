import csv, json, math, ast
from collections import Counter, defaultdict
from fractions import Fraction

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
official = {p['id']: p for p in load_puzzles(DATA_DIR + r"\puzzles.csv")}
with open(SUB_PATH, newline='') as f:
    sub = {r['id']: json.loads(r['program']) for r in csv.DictReader(f)}

# 1. Inspect the EXACT structure of practice_0019 (shared), practice_0016 (shared), practice_0002 (mixed)
def inspect_clusters_strict(p):
    T = p['targets']
    n = len(T)
    print(f"\n=== {p['id']} ({p.get('family','?')}, S={p['starting_values']}, n={n}) ===")
    # Find ALL pairs (i, j) with small rational ratio T[j]/T[i] ~ a/b (b <= 200) and VERY tight residual!
    adj = defaultdict(list)
    for i in range(n):
        for j in range(i + 1, n):
            x, y = T[j], T[i]
            p0, q0, p1, q1 = 0, 1, 1, 0
            best = None
            while y:
                a_cf = x // y
                x, y = y, x % y
                p2, q2 = a_cf * p1 + p0, a_cf * q1 + q0
                if q2 > 200: break
                if p2 > 0 and q2 > 0:
                    err = abs(q2 * T[j] - p2 * T[i])
                    pv = (err / T[i]) * q2
                    if pv < 1e-4:
                        H = round((T[i]/q2 + T[j]/p2) / 2)
                        if H > 100 and max(abs(T[i]-q2*H), abs(T[j]-p2*H)) < max(50000, H * 1e-4):
                            if best is None or pv < best[0]:
                                best = (pv, q2, p2, H)
                p0, q0, p1, q1 = p1, q1, p2, q2
            if best:
                adj[i].append((j, best[1], best[2], best[0]))
                adj[j].append((i, best[2], best[1], best[0]))
    vis = set()
    hubs = []
    for i in range(n):
        if i in vis: continue
        comp = {i: Fraction(1, 1)}
        q = [i]; vis.add(i)
        while q:
            u = q.pop(0)
            for v, qu, pv_m, _ in sorted(adj[u], key=lambda e: e[3]):
                if v not in vis:
                    vis.add(v)
                    comp[v] = comp[u] * Fraction(pv_m, qu)
                    q.append(v)
        dens = [fr.denominator for fr in comp.values()]
        lcm = 1
        for d in dens: lcm = math.lcm(lcm, d)
        scales = {idx: int(fr * lcm) for idx, fr in comp.items()}
        g = 0
        for s in scales.values(): g = math.gcd(g, s)
        scales = {idx: s // g for idx, s in scales.items()}
        max_idx = max(scales, key=lambda idx: scales[idx])
        H = round(T[max_idx] / scales[max_idx])
        hubs.append((H, scales))
    hubs.sort(key=lambda x: -len(x[1]))
    for H, sc in hubs:
        if len(sc) >= 2:
            items = ", ".join(f"T[{i}]={s}*H{T[i]-s*H:+d}" for i, s in sorted(sc.items()))
            sq = math.isqrt(H)
            sq_s = f" (NEAR SQ {sq}^2{H-sq*sq:+d})" if abs(H - sq*sq) < max(5000, sq) else ""
            print(f"  HUB H={H:16d}{sq_s} (sz={len(sc):2d}): {items}")
        else:
            i = next(iter(sc))
            sq = math.isqrt(T[i])
            sq_s = f" (NEAR SQ {sq}^2{T[i]-sq*sq:+d})" if abs(T[i] - sq*sq) < max(5000, sq) else ""
            print(f"  SINGLE T[{i:2d}] = {T[i]:20d}{sq_s}")

for pid in ['practice_0019', 'practice_0016', 'practice_0002', 'practice_0003']:
    p = [x for x in practice if x['id'] == pid][0]
    inspect_clusters_strict(p)

# 2. Replay our 170,626 submission on scored_0006 (dag_highlink), scored_0003 (mixed), scored_0002 (indep_60b)
# to see WHAT the current solver did and how many ops each target cost!
def replay_summary(pid):
    p = official[pid]
    prog = sub[pid]
    regs = list(p['starting_values']) + [0]*(48 - len(p['starting_values']))
    tset = set(p['targets'])
    hit_pc = {}
    ops_cnt = Counter(inst[0] for inst in prog)
    for pc, (op, i, j, k) in enumerate(prog):
        a, b = regs[i], regs[j]
        if op == '+': v = a + b
        elif op == '-': v = a - b
        elif op == '*': v = a * b
        elif op == '/': v = a // b
        regs[k] = v
        if v in tset and v not in hit_pc:
            hit_pc[v] = pc + 1
    pcs = sorted((pc, val) for val, pc in hit_pc.items())
    gaps = [pcs[0][0]] + [pcs[i][0] - pcs[i-1][0] for i in range(1, len(pcs))]
    print(f"\n=== REPLAY {pid} | total_ops={len(prog)} | n_targets={len(tset)} | ops/T={len(prog)/len(tset):.2f} | op_counts={dict(ops_cnt)} ===")
    print(f"  First target at pc={pcs[0][0]}, gaps per target: {gaps}")
    print(f"  Avg gap after first target: {sum(gaps[1:])/max(1,len(gaps)-1):.2f}")

for pid in ['scored_0006', 'scored_0007', 'scored_0011', 'scored_0003', 'scored_0002', 'scored_0001']:
    replay_summary(pid)
