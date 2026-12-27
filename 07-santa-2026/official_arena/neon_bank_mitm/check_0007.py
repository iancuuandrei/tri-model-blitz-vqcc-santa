import csv, json, math

off = {r['id']: (json.loads(r['starting_values']), json.loads(r['targets'])) for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}

for pid in ['scored_0007', 'scored_0008', 'scored_0011', 'scored_0016']:
    ss, ts = off[pid]
    print(f'\n=== {pid} starts={ss} ===')
    for i in range(min(12, len(ts))):
        s = math.isqrt(ts[i])
        d = ts[i] - s*s
        d2 = ts[i] - (s+1)*(s+1)
        bd = d if abs(d) < abs(d2) else d2
        bs = s if abs(d) < abs(d2) else s+1
        print(f'  T[{i:2d}]={ts[i]:15d}  nearest_sq={bs}^2 {bd:+10d}')
    # Check ALL cross-ratio identities T[a]*T[b] ~= T[c]*T[d] (rank-1 bilinear table!)
    hits = []
    m = min(16, len(ts))
    for a in range(m):
        for b in range(a, m):
            ab = ts[a] * ts[b]
            for c in range(a+1, m):
                if c == b: continue
                for d in range(c, m):
                    if d == a or d == b: continue
                    cd = ts[c] * ts[d]
                    err = abs(ab - cd)
                    if err * 100000 < ab:
                        hits.append((err / ab, a, b, c, d))
    hits.sort()
    print(f'  Cross-ratio T[a]*T[b] ~= T[c]*T[d] hits ({len(hits)}):')
    for rel, a, b, c, d in hits[:10]:
        print(f'    T[{a}]*T[{b}] ~= T[{c}]*T[{d}]  rel_err={rel:.2e}')
