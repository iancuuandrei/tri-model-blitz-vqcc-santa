import csv, json, math, collections

with open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv', 'r', encoding='utf-8') as f:
    prac = {r['id']: (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']), r.get('family')) for r in csv.DictReader(f)}

def factor_small(n, bound=5000):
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

# Check multiplicative puzzles: are targets products of hidden factors, or near-products, or powers, or GCD clusters?
for pid in ['practice_0001', 'practice_0007', 'practice_0009', 'practice_0010', 'practice_0011']:
    ss, ts, lim, fam = prac[pid]
    print(f'\n=== {pid} ({fam}) starts={ss} n_t={len(ts)} ===')
    # Check all pairwise products/quotients/gcds/ratios
    # 1. Factor each t and count prime factor frequencies across targets
    pfreq = collections.Counter()
    big_rems = []
    for t in ts:
        fs = factor_small(t, 10000)
        for p in set(fs):
            if p > 10:
                pfreq[p] += 1
        if fs[-1] > 10000:
            big_rems.append((t, fs))
    print(f'  Shared prime factors (>10): {pfreq.most_common(12)}')
    # 2. Check if t_k is close to t_i * t_j / d or t_i * small
    # Check rational ratios p/q with p,q <= 64 where |q*t_j - p*t_i| / q is small
    links = []
    for i in range(len(ts)):
        for j in range(i+1, len(ts)):
            a, b = ts[i], ts[j]
            # Check a*b close to some t_k
            prod = a * b
            if prod <= lim * 2:
                for k in range(j+1, len(ts)):
                    if abs(ts[k] - prod) <= max(5000, ts[k] // 10000):
                        links.append(f'T[{k}] = T[{i}]*T[{j}] {ts[k]-prod:+d}')
            # Check small ratio
            best = None
            for q in range(1, 35):
                p = round(b * q / a)
                if 1 <= p <= 100 and math.gcd(p, q) == 1:
                    err = b * q - a * p
                    if abs(err) <= max(2000 * q, a // 10000):
                        if best is None or abs(err)/q < best[0]:
                            best = (abs(err)/q, p, q, err)
            if best:
                links.append(f'{best[2]}*T[{j}] = {best[1]}*T[{i}] {best[3]:+d}')
    print(f'  Links ({len(links)}): {links[:15]}')
    # 3. Check t +/- s for s in starts or small <= 50: is (t +/- s) MUCH smoother or sharing huge gcd?
    smooth_hits = 0
    for i, t in enumerate(ts):
        f0 = factor_small(t, 10000)
        best = (f0[-1], 0, f0)
        for d in range(-40, 41):
            if d == 0 or t + d <= 0: continue
            fd = factor_small(t + d, 10000)
            if fd[-1] < best[0]:
                best = (fd[-1], d, fd)
        if best[0] <= 100:
            smooth_hits += 1
        if i < 12 or best[0] <= 100:
            print(f'    T[{i:2d}]={t:16d} best_off={best[1]:+3d} max_fac={best[0]:12d} facs={best[2][:8]}')
    print(f'  Total targets within +-40 of 100-smooth: {smooth_hits}/{len(ts)}')
