import csv, json, math

def load_puzzles(path):
    with open(path, 'r', encoding='utf-8') as f:
        return {r['id']: (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']), r.get('family')) for r in csv.DictReader(f)}

prac = load_puzzles(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv')

def factor(n, bound=50000):
    res = []
    d = 2
    while d * d <= n and d <= bound:
        while n % d == 0:
            res.append(d)
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        res.append(n)
    return res

for pid in ['practice_0004', 'practice_0015', 'practice_0001', 'practice_0007', 'practice_0006', 'practice_0024']:
    ss, ts, lim, fam = prac[pid]
    print(f'\n=== {pid} ({fam}) starts={ss} limit={lim} ===')
    for i, t in enumerate(ts):
        facs = factor(t, 50000)
        best_sm = None
        for d in range(-64, 65):
            if d == 0 or t + d <= 0:
                continue
            f2 = factor(t + d, 20000)
            if f2[-1] < facs[-1] and (f2[-1] < 1000 or f2[-1] * 100 < facs[-1]):
                if best_sm is None or f2[-1] < best_sm[1][-1]:
                    best_sm = (d, f2)
        more = '...' if len(facs) > 8 else ''
        sm_str = f' near({best_sm[0]:+d}):{best_sm[1][:6]}' if best_sm else ''
        print(f'  T[{i:2d}] = {t:18d} facs={facs[:8]}{more}{sm_str}')
