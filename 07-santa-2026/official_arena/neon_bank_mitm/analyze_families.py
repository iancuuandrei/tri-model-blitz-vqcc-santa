import csv, json, math, collections

def load_puzzles(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            row['starts'] = json.loads(row['starting_values'])
            row['targets'] = json.loads(row['targets'])
            row['limit'] = int(row['value_limit'])
            rows.append(row)
    return rows

def small_factor_rem(n, primes=(2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97)):
    x = n
    facs = {}
    for p in primes:
        c = 0
        while x % p == 0:
            x //= p
            c += 1
        if c:
            facs[p] = c
    return facs, x

prac = load_puzzles(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv')

print('=== DEEP INSPECTION OF PRACTICE FAMILIES ===')
for fam in ['tiny', 'independent', 'multiplicative', 'shared', 'mixed']:
    ps = [p for p in prac if p['family'] == fam]
    print(f'\n================ FAMILY: {fam} (n={len(ps)}) ================')
    # Summary stats
    max_s = [max(p['starts']) for p in ps]
    min_s = [min(p['starts']) for p in ps]
    print(f'starts: min={min(min_s)}, max={max(max_s)}, lens={collections.Counter(len(p["starts"]) for p in ps)}')
    print(f'targets len: min={min(len(p["targets"]) for p in ps)}, max={max(len(p["targets"]) for p in ps)}')
    
    # Check relationships among targets in first 3 hard puzzles
    hard_ps = [p for p in ps if p.get('design_tier') == 'hard'][:3]
    if not hard_ps:
        hard_ps = ps[:2]
    for p in hard_ps:
        ts = p['targets']
        print(f'\n  [{p["id"]}] starts={p["starts"]} limit={p["limit"]} (n_t={len(ts)})')
        # Check pairwise close differences, ratios, GCDs, smoothness
        close_diffs = []
        exact_rats = []
        near_rats = []
        gcds = []
        for i in range(len(ts)):
            for j in range(i+1, len(ts)):
                a, b = ts[i], ts[j]
                if b - a < max(100000, a // 10000):
                    close_diffs.append((i, j, b - a, a, b))
                if b % a == 0:
                    exact_rats.append((i, j, b // a))
                else:
                    q = round(b / a)
                    if 2 <= q <= 500:
                        rem = b - q * a
                        if abs(rem) < max(50000, a // 10000):
                            near_rats.append((i, j, q, rem))
                g = math.gcd(a, b)
                if g > 10000:
                    gcds.append((i, j, g, a//g, b//g))
        # Check rational ratios a/b = p/q with small p,q <= 40
        small_pq = []
        for i in range(len(ts)):
            for j in range(i+1, len(ts)):
                a, b = ts[i], ts[j]
                # check if b/a close to p/q
                for q in range(1, 35):
                    p_est = round(b * q / a)
                    if 1 <= p_est <= 40 and math.gcd(p_est, q) == 1 and q > 1:
                        err = b * q - a * p_est
                        if abs(err) < max(50000 * q, a // 100000):
                            small_pq.append((i, j, p_est, q, err // q if err % q == 0 else f'{err}/{q}'))
                            break
        # Check smoothness
        smooth = 0
        rem_bits = []
        for t in ts:
            _, rem = small_factor_rem(t)
            rem_bits.append(rem.bit_length())
            if rem == 1:
                smooth += 1
        print(f'    bits: {[t.bit_length() for t in ts]}')
        print(f'    100-smooth: {smooth}/{len(ts)}, rem_bits: {rem_bits}')
        print(f'    close_diffs ({len(close_diffs)}): {[(i,j,d) for i,j,d,_,_ in close_diffs[:10]]}')
        print(f'    exact_rats ({len(exact_rats)}): {exact_rats[:10]}')
        print(f'    near_rats ({len(near_rats)}): {near_rats[:10]}')
        print(f'    small_pq ({len(small_pq)}): {small_pq[:10]}')
        print(f'    large_gcds>1e4 ({len(gcds)}): {[(i,j,g,ai,bi) for i,j,g,ai,bi in gcds[:8]]}')
        # Check if targets are near perfect powers or products of other targets!
        prod_hits = []
        for i in range(len(ts)):
            for j in range(i, len(ts)):
                pr = ts[i] * ts[j]
                if pr > p['limit'] * 2:
                    break
                for k in range(j+1, len(ts)):
                    if abs(ts[k] - pr) < max(100000, ts[k] // 100000):
                        prod_hits.append((i, j, k, ts[k] - pr))
        if prod_hits:
            print(f'    prod_hits ({len(prod_hits)}): {prod_hits[:10]}')
