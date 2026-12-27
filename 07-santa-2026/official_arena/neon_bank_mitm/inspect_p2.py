import csv, json, collections

off = {}
with open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv', 'r', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        off[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

def load_sub(path):
    d = {}
    with open(path, 'r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            d[r['id']] = json.loads(r['program'])
    return d

p2 = load_sub(r'D:\tri-model-blitz\03-santa-2026-elf-calc\competitors\neon_gen2_mitm_lll\submission_official_1000_p2_170626.csv')
print(f'p2 total = {sum(len(v) for v in p2.values())}')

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
        cls = 'planted_dag'
    buckets[cls].append((pid, len(ts), len(p2[pid]), mx_t.bit_length()))

for cls in ['tiny', 'independent', 'mixed', 'planted_dag']:
    its = buckets[cls]
    ops = sum(x[2] for x in its)
    nt = sum(x[1] for x in its)
    print(f'  {cls:15s}: n={len(its):4d}, tgts={nt:6d}, p2_ops={ops:7d} ({ops/nt:.2f}/tgt)')

print('\nIndependent by digits in p2:')
for dig in [6, 9, 12, 15, 18]:
    its = [x for x in buckets['independent'] if len(str(max(off[x[0]][1]))) == dig]
    if its:
        ops = sum(x[2] for x in its)
        nt = sum(x[1] for x in its)
        print(f'  dig={dig:2d}: n={len(its):3d}, tgts={nt:5d}, p2_ops={ops:6d} ({ops/nt:.2f}/tgt)')

print('\nFirst 10 puzzles in p2:')
for i in range(1, 11):
    pid = f'scored_{i:04d}'
    ss, ts, lim = off[pid]
    prog = p2[pid]
    print(f'  {pid}: len={len(prog):3d} ({len(prog)/len(ts):.2f}/tgt), nt={len(ts)}, bits={max(ts).bit_length()}, starts={ss}')
