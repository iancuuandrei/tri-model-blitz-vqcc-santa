import csv, json, math

off = {r['id']: (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit'])) for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}

def factor(n, lim=50000):
    res = []
    d = 2
    while d*d <= n and d <= lim:
        while n % d == 0:
            res.append(d)
            n //= d
        d += 1 if d == 2 else 2
    if n > 1: res.append(n)
    return res

for pid in ['scored_0006', 'scored_0007']:
    ss, ts, lim = off[pid]
    print(f'\n=== {pid} starts={ss} lim={lim} ===')
    for i, t in enumerate(ts):
        # Check t +/- d for d in -200..200 for smoothness!
        f0 = factor(t, 10000)
        best = (f0[-1], 0, f0)
        for d in range(-120, 121):
            if d == 0 or t + d <= 0: continue
            fd = factor(t + d, 10000)
            if fd[-1] < best[0]:
                best = (fd[-1], d, fd)
        # Also check ratio to ALL smaller targets!
        rels = []
        for j in range(i):
            a = ts[j]
            if t - a < 10000:
                rels.append(f'T[{j}]+{t-a}')
            else:
                q = round(t / a)
                if 2 <= q <= 2000:
                    r = t - q * a
                    if abs(r) < max(50000, a // 5000):
                        rels.append(f'{q}*T[{j}]{r:+d}')
                # Check rational p/q with q<=40
                for q2 in range(2, 40):
                    p2 = round(t * q2 / a)
                    if p2 >= 1 and p2 <= 200 and math.gcd(p2, q2) == 1:
                        err = t * q2 - a * p2
                        if abs(err) < max(5000 * q2, a // 10000):
                            rels.append(f'({p2}/{q2})*T[{j}]+({err}/{q2})')
                            break
        print(f'  T[{i:2d}]={t:18d} best_sm({best[1]:+4d}):maxf={best[0]:12d} facs={best[2][:6]}  rels={rels[:3]}')
