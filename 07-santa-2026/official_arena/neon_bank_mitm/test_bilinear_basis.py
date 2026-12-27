import csv, json, math

off = {r['id']: (json.loads(r['starting_values']), json.loads(r['targets'])) for r in csv.DictReader(open(r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'))}

def recover_basis(ts):
    # Step 1: find any target T within +-5000 of s^2, OR T/k within +-5000 of s^2 for small k<=32
    seeds = set()
    for t in ts:
        if t < 10000: continue
        s = math.isqrt(t)
        for cand in (s, s+1):
            if cand >= 100 and abs(t - cand*cand) <= max(5000, cand // 10):
                seeds.add(cand)
        for k in range(2, 33):
            s2 = math.isqrt(t // k)
            for cand in (s2, s2+1):
                if cand >= 100 and abs(t - k*cand*cand) <= max(2000*k, cand // 10):
                    # Verify cand divides (approximately) at least 2 targets!
                    hits = sum(1 for t2 in ts if abs(t2 - round(t2/cand)*cand) <= max(2000, cand // 50))
                    if hits >= 2:
                        seeds.add(cand)
    # Step 2: refine & expand basis! If B_i is a seed, any T ~= B_i * Q + r (|r| tiny) with Q in similar scale gives new B_j = Q!
    basis = sorted(seeds)
    # Deduplicate seeds within 10 of each other
    def add_basis(x):
        if x < 100: return
        for b in basis:
            if abs(b - x) <= 5: return
        basis.append(x)

    for _ in range(2):
        cur = list(basis)
        for b in cur:
            for t in ts:
                q = round(t / b)
                if q < 100: continue
                r = t - q * b
                if abs(r) <= max(1000, b // 200):
                    # Check if q is within 10x of b (same tier!) and also explains >= 2 targets (or q^2 near a target!)
                    if q <= b * 50 and b <= q * 50:
                        hits = sum(1 for t2 in ts if abs(t2 - round(t2/q)*q) <= max(2000, q // 100))
                        if hits >= 2:
                            add_basis(q)
    # Check how many targets are covered by B_i * B_j +- small or k * (B_i * B_j) +- small!
    basis = sorted(basis)
    prods = []
    for i in range(len(basis)):
        for j in range(i, len(basis)):
            prods.append((basis[i]*basis[j], basis[i], basis[j]))
    cov = 0
    for t in ts:
        ok = False
        for pval, a, b in prods:
            if pval == 0: continue
            q = round(t / pval)
            if 1 <= q <= 100000 and abs(t - q*pval) <= max(50000, pval // 1000):
                ok = True
                break
        if ok:
            cov += 1
    return basis, cov

# Test across first 30 official puzzles (non-independent)!
for i in range(1, 41):
    pid = f'scored_{i:04d}'
    ss, ts = off[pid]
    if max(ss) > 35 or max(ts) <= 100: continue
    basis, cov = recover_basis(ts)
    print(f'{pid} (starts={ss}, n_t={len(ts):2d}): basis({len(basis)})={basis[:8]}  bilinear_cov={cov:2d}/{len(ts)}')
