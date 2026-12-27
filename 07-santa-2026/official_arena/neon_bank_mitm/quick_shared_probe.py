import csv, json, math

with open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv', 'r', encoding='utf-8') as f:
    prac = {r['id']: (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']), r.get('family')) for r in csv.DictReader(f)}

def factor_small(n, bound=500):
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

for pid in ['practice_0006', 'practice_0024', 'practice_0007', 'practice_0004']:
    ss, ts, lim, fam = prac[pid]
    print(f'\n=== {pid} ({fam}) starts={ss} limit={lim} ===')
    for i, t in enumerate(ts):
        print(f'  T[{i:2d}] = {t:14d}  facs={factor_small(t, 200)}')
    # Check all pairs (i, j) where t_j = a * t_i +/- b with small |b| or (t_j +/- b) / (t_i +/- c) = small integer!
    print('  --- Pairwise small affine/ratio links ---')
    for i in range(len(ts)):
        for j in range(i+1, len(ts)):
            a, b = ts[i], ts[j]
            if b - a <= 2000:
                print(f'    T[{j}] - T[{i}] = {b-a}')
            else:
                q = round(b / a)
                if 2 <= q <= 500:
                    rem = b - q * a
                    if abs(rem) <= 2000 * q:
                        print(f'    T[{j}] = {q} * T[{i}] {rem:+d}  (rem/q = {rem/q:+.2f})')
