import csv, json, math
from collections import Counter, defaultdict

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
V12_OUT = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub\test_v12_out.txt"
REF     = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"

puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']), int(r['registers']))

ref_len = {}
with open(REF, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        ref_len[r['id']] = len(json.loads(r['program']))

# PART A: Inspect our OWN V12 solutions for scored_0232 (176 vs 149) and scored_0974 (245 vs 213)!
def load_r_progs(path):
    res = {}
    cur_id = None; cur = []
    for ln in open(path):
        if ln.startswith("R "):
            if cur_id: res[cur_id] = cur
            cur_id = ln.split()[1]; cur = []
        elif cur_id and ln[0] in "+-*/":
            op, a, b, d = ln.split()
            cur.append((op, int(a), int(b), int(d)))
    if cur_id: res[cur_id] = cur
    return res

progs = load_r_progs(V12_OUT)
for pid in ['scored_0232', 'scored_0974', 'scored_0486']:
    starts, targets, L, regs = puzzles[pid]
    prog = progs[pid]
    R = {i: v for i, v in enumerate(starts)}
    tset = set(targets)
    vals = []
    op_cnt = Counter()
    bits_hist = Counter()
    use_cnt = Counter()
    prod_step = {}
    for step, (op, a, b, d) in enumerate(prog):
        va, vb = R[a], R[b]
        v = va + vb if op == '+' else (va - vb if op == '-' else (va * vb if op == '*' else va // vb))
        R[d] = v
        vals.append((step, op, va, vb, v, v in tset))
        op_cnt[op] += 1
        bits_hist[(v.bit_length() // 8) * 8] += 1
        use_cnt[va] += 1; use_cnt[vb] += 1
        if v not in prod_step: prod_step[v] = step
    # Count how many steps have use_cnt == 1 (private to a single target!) vs >= 2 (shared!)
    non_t = [v for _, _, _, _, v, is_t in vals if not is_t]
    priv = sum(1 for v in non_t if use_cnt[v] <= 1)
    sh2  = sum(1 for v in non_t if use_cnt[v] == 2)
    sh3  = sum(1 for v in non_t if use_cnt[v] >= 3)
    first_t = min(s for s, _, _, _, _, is_t in vals if is_t)
    med_t   = sorted(s for s, _, _, _, _, is_t in vals if is_t)[len(targets)//2]
    print(f"\n=== OWN V12 SOLUTION ANATOMY: {pid} (clean={len(prog)} vs ref={ref_len[pid]}) ===")
    print(f"  ops={dict(op_cnt)} | non-target helpers={len(non_t)} (priv={priv}, use2={sh2}, use3+={sh3}) | first_T={first_t}, med_T={med_t}")
    print(f"  bit_buckets(8b): {sorted(bits_hist.items())}")
    # Show per-target private step count (reverse trace stops at shared or start)
    # Count how many non-target values have bitlen in 1..16 vs 17..32 vs 33..60
    b_lo = sum(1 for v in non_t if v.bit_length() <= 16)
    b_md = sum(1 for v in non_t if 17 <= v.bit_length() <= 32)
    b_hi = sum(1 for v in non_t if v.bit_length() >= 33)
    print(f"  helper bit bands: <=16b:{b_lo}, 17..32b:{b_md}, >=33b:{b_hi}")

# PART B: Check scored_0025, scored_0297, scored_0891, scored_0351, scored_0479 target structures!
print("\n=== PART B: STRUCTURE CHECK ON 5 REMAINING +19..24% NON-INDEP PUZZLES ===")
for pid in ['scored_0025', 'scored_0297', 'scored_0891', 'scored_0351', 'scored_0479']:
    starts, targets, L, regs = puzzles[pid]
    t = sorted(targets)
    print(f"\n{pid}: init={starts} nT={len(t)} bits={t[0].bit_length()}..{t[-1].bit_length()} ref={ref_len[pid]}")
    print("  first 10:", t[:10])
    # Check if targets are u*v + r with |r| up to 5000, or if targets are close to powers/products of SMALL ints!
    # Check pairwise T[j] - q*T[i] for q=1..32 with |r| <= 5000
    rels = []
    for j in range(len(t)):
        for i in range(j):
            q = round(t[j] / t[i])
            if 1 <= q <= 64:
                r = t[j] - q * t[i]
                if abs(r) <= 5000:
                    rels.append((j, i, q, r))
    print(f"  direct q*T[i]+r (q<=64, |r|<=5000): {len(rels)} hits, sample={rels[:8]}")
    # Check T[j] = T[a] * T[b] + r or T[j] = c * T[a] * T[b] + r!
    # Wait: check if targets are related by T[j] = q * (T[i] + s) + r!
    sh_rels = []
    for j in range(len(t)):
        for i in range(j):
            if t[i] < 10000: continue
            q = round(t[j] / t[i])
            if 2 <= q <= 512:
                diff = t[j] - q * t[i]
                s, r = divmod(diff, q)
                if r > q // 2: s += 1; r -= q
                if abs(s) <= 2000 and abs(r) <= 64:
                    sh_rels.append((j, i, q, s, r))
    print(f"  shifted q*(T[i]+s)+r (q<=512, |s|<=2000, |r|<=64): {len(sh_rels)} hits, sample={sh_rels[:8]}")
    # Check T[j] = u*v + r where u is one of the SMALLEST targets T[0..10]!
    t_mul = []
    for j in range(len(t)):
        for i in range(j):
            if t[i] < 1000 or t[i] > (1 << 24): continue
            q, r = divmod(t[j], t[i])
            if r > t[i] // 2: q += 1; r -= t[i]
            if q >= 200 and abs(r) <= 500:
                t_mul.append((j, i, q, r))
    print(f"  T[j] = q*T[i]+r (q>=200, |r|<=500): {len(t_mul)} hits, sample={t_mul[:8]}")
