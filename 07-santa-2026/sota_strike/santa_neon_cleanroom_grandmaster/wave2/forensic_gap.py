import csv, json, math

puz = {r['id']: (json.loads(r['starting_values']), set(json.loads(r['targets'])), int(r['value_limit']), int(r['registers']))
       for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}
a = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_cleanroom_grandmaster\wave2\seed_134707.csv'))}
b = {r['id']: json.loads(r['program']) for r in csv.DictReader(open(r'D:\tri-model-blitz\00-alphaevolve-arena\corroborated_final\santa_cleanroom_corroborated.csv'))}
ref = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open(r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'))}

def stats(pid, prog):
    st, tset, vl, nreg = puz[pid]
    regs = {i: v for i, v in enumerate(st)}
    ops_cnt = {'+':0, '-':0, '*':0, '/':0}
    vals = []
    nodes = {v: (0, None, None, None) for v in st}
    users = {v: 0 for v in st}
    for op, i, j, k in prog:
        x, y = regs[i], regs[j]
        v = x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        regs[k] = v; ops_cnt[op] += 1
        if v not in nodes:
            nodes[v] = (len(vals)+1, x, y, op)
            users[v] = 0; users[x] += 1
            if y != x: users[y] += 1
            vals.append(v)
    bits = [0]*6
    for v in vals: bits[min(5, v.bit_length()//10)] += 1
    shared = sum(1 for v in vals if users[v] >= 2)
    maxT = max(tset); minT = min(tset)
    return len(prog), ops_cnt, bits, shared, len(tset), minT.bit_length(), maxT.bit_length(), vl.bit_length()

for pid in ['scored_0893', 'scored_0833', 'scored_0335', 'scored_0154', 'scored_0332', 'scored_0380', 'scored_0502', 'scored_0744']:
    sa = stats(pid, a[pid])
    sb = stats(pid, b[pid])
    print(f'=== {pid} (nT={sa[4]}, Tbits={sa[5]}..{sa[6]}, vl={sa[7]}b, ref={ref[pid]}) ===')
    print(f'  OLD ({sa[0]}): ops={sa[1]} shared={sa[3]} bits(0..50+)={sa[2]}')
    if sb[0] != sa[0]:
        print(f'  NEW ({sb[0]}): ops={sb[1]} shared={sb[3]} bits(0..50+)={sb[2]}')

# Also check gap distribution across ALL 1000 puzzles in 134560 by Tbits and length!
buckets = {}
for pid in puz:
    st, tset, vl, nreg = puz[pid]
    L = len(b[pid]); gap = L - ref[pid]
    if gap <= 0: continue
    tb = max(tset).bit_length()
    bk = f'Tbits={(tb//10)*10:02d}-{(tb//10)*10+9:02d}'
    if bk not in buckets: buckets[bk] = [0, 0, 0]
    buckets[bk][0] += 1; buckets[bk][1] += gap; buckets[bk][2] += L
print('\nREMAINING GAP BY TARGET BIT-WIDTH:')
for k in sorted(buckets):
    c, g, l = buckets[k]
    print(f'  {k}: count={c:3d}, total_gap={g:5d}, avg_gap={g/c:5.1f}, avg_len={l/c:5.1f}')
