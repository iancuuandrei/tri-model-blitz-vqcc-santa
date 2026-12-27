import csv, json, collections

off = {}
with open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv', 'r', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        off[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

def load_sub(path):
    d = {}
    with open(path, 'r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            d[r['id']] = len(json.loads(r['program']))
    return d

s1 = load_sub(r'D:\tri-model-blitz\03-santa-2026-elf-calc\results\official\sub_official_fused_v1.csv')
s2 = load_sub(r'D:\tri-model-blitz\03-santa-2026-elf-calc\results\official\sub_neon_g2_official.csv')
smin = {k: min(s1[k], s2[k]) for k in off}
print(f'v1={sum(s1.values())}, g2={sum(s2.values())}, min(v1,g2)={sum(smin.values())}')

buckets = collections.defaultdict(list)
for pid, (ss, ts, lim) in off.items():
    mx_t = max(ts)
    decs = collections.Counter(len(str(t)) for t in ts)
    top_dec_frac = max(decs.values()) / len(ts)
    if mx_t <= 100:
        cls = 'tiny'
    elif max(ss) > 35:
        cls = 'independent'
    elif top_dec_frac >= 0.40 and len(ts) >= 15:
        cls = 'mixed'
    else:
        close = sum(1 for i in range(len(ts)) for j in range(i+1, len(ts)) if ts[j]-ts[i] < max(50000, ts[i]//100000))
        cls = 'shared' if close >= 2 else 'multiplicative'
    buckets[cls].append((pid, len(ts), smin[pid], mx_t.bit_length()))

for cls in ['tiny', 'independent', 'mixed', 'shared', 'multiplicative']:
    its = buckets[cls]
    ops = sum(x[2] for x in its)
    nt = sum(x[1] for x in its)
    print(f'  {cls:15s}: n={len(its):4d}, tgts={nt:6d}, warm_ops={ops:7d} ({ops/nt:.2f}/tgt)')

print('\nIndependent by digits:')
for dig in [6, 9, 12, 15, 18]:
    its = [x for x in buckets['independent'] if len(str(max(off[x[0]][1]))) == dig]
    if its:
        ops = sum(x[2] for x in its)
        nt = sum(x[1] for x in its)
        print(f'  dig={dig:2d}: n={len(its):3d}, tgts={nt:5d}, warm_ops={ops:6d} ({ops/nt:.2f}/tgt)')
