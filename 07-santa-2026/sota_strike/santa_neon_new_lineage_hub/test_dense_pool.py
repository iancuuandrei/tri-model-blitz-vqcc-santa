import csv, json, math, time, random

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
REF = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"

puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']), int(r['registers']))

ref_len = {}
with open(REF, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        ref_len[r['id']] = len(json.loads(r['program']))

def build_s1(H, L):
    s1 = {}
    hset = set(H)
    if 1 not in hset: s1[1] = (H[0], H[0], '/')
    n = len(H)
    for i in range(n):
        a = H[i]
        for j in range(i, n):
            b = H[j]
            if a + b <= L and (a + b) not in hset and (a + b) not in s1:
                s1[a + b] = (a, b, '+')
            if b > a and (b - a) not in hset and (b - a) not in s1:
                s1[b - a] = (b, a, '-')
            if a > 1 and b > 1 and a * b <= L and (a * b) not in hset and (a * b) not in s1:
                s1[a * b] = (a, b, '*')
            if a > 1 and b > a and b % a == 0 and (b // a) not in hset and (b // a) not in s1:
                s1[b // a] = (b, a, '/')
    return s1

def test_indep(pid, pool_sz=32):
    starts, targets, L, regs = puzzles[pid]
    t0 = time.time()
    # Grow a dense multi-scale pool H of size `pool_sz` (leaving regs - pool_sz >= 12 scratch regs -> 0 REMAT!)
    H = sorted(set(starts))
    n_start = len(H)
    max_b = max(t.bit_length() for t in targets)
    # Target bit profile for H: rich smalls (1..12b) + medium bases (14..22b) + some large bases (24..30b)
    # Greedily add values from S1(H) maximizing new coverage in target bit bands!
    while len(H) < pool_sz:
        s1 = build_s1(H, L)
        hset = set(H)
        # Desired bit-length for next pool element
        idx = len(H) - n_start
        if idx == 0 and 1 not in hset:
            H.append(1); H.sort(); continue
        # Schedule bit-lengths smoothly across 3..26 bits (heavy weight on 14..22 bits for 60b!)
        if max_b >= 52:
            want_b = [4, 6, 8, 10, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
                      16, 18, 19, 20, 21, 22, 23, 24, 15, 17, 20, 22, 13, 19][idx % 32]
        elif max_b >= 42:
            want_b = [4, 6, 8, 10, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                      15, 16, 17, 18, 19, 20, 14, 16, 18, 20, 13, 17, 19, 21, 15, 18][idx % 30]
        else:
            want_b = [3, 5, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18,
                      12, 13, 14, 15, 16, 11, 14, 15, 16, 17, 10, 13, 15, 16][idx % 26]
        best_w = None; best_sc = -1e9
        cands = list(s1.keys())
        if len(cands) > 400:
            # Filter near want_b
            near = [w for w in cands if abs(w.bit_length() - want_b) <= 2]
            if len(near) >= 20: cands = near
            if len(cands) > 250: cands = random.Random(idx + 42).sample(cands, 250)
        for w in cands:
            bl = w.bit_length()
            # Count how many NEW S1 values w creates with existing H!
            new_s1 = 0
            for a in H:
                if a + w <= L and (a + w) not in s1 and (a + w) not in hset: new_s1 += 1
                d = abs(w - a)
                if d > 0 and d not in s1 and d not in hset: new_s1 += 1
                if a > 1 and w > 1 and a * w <= L and (a * w) not in s1 and (a * w) not in hset: new_s1 += 1
            sc = new_s1 - 4.0 * abs(bl - want_b)
            if sc > best_sc: best_sc = sc; best_w = w
        if best_w is None: break
        H.append(best_w); H.sort()

    s1 = build_s1(H, L)
    hset = set(H)
    s1set = set(s1.keys())
    D = sorted(hset | s1set)
    # Build cost-1/2 small lookup up to 65536
    SMAX = 65536
    scost = {}
    for x in hset:
        if x <= SMAX: scost[x] = 0
    for x in s1set:
        if x <= SMAX and x not in scost: scost[x] = 1
    s1_sm = [x for x in s1set if x <= SMAX]
    for w in s1_sm:
        for a in H:
            if w + a <= SMAX and (w + a) not in scost: scost[w + a] = 2
            d = abs(w - a)
            if 0 < d <= SMAX and d not in scost: scost[d] = 2
            if w * a <= SMAX and (w * a) not in scost: scost[w * a] = 2

    # Divisors in H U S1(H) in sweet-spot range [2^10 .. 2^28]
    divs_H = [d for d in H if d >= 1024]
    divs_S1 = [d for d in s1set if 1024 <= d <= (1 << 28)]
    # For each target T, find minimum-op decomposition using ONLY H (so ZERO register overflow!)
    # Simple beam search (depth 4, width 16) scanning ALL divs_H + ALL divs_S1!
    def min_ops_target(T):
        if T in hset: return 0
        if T in s1set: return 1
        best = 99
        beam = [(0, T)]
        for depth in range(4):
            nxt = []
            for cost_so_far, y in beam:
                if cost_so_far >= best - 1: continue
                if y in hset: best = min(best, cost_so_far); continue
                if y in s1set: best = min(best, cost_so_far + 1); continue
                if y in scost: best = min(best, cost_so_far + scost[y]); continue
                # Direct 2-op check: y op h in S1!
                for a in H:
                    if y > a and (y - a) in s1set: best = min(best, cost_so_far + 2)
                    if y + a <= L and (y + a) in s1set: best = min(best, cost_so_far + 2)
                    if a > 1 and y % a == 0 and (y // a) in s1set: best = min(best, cost_so_far + 2)
                if cost_so_far + 2 >= best: continue
                # Scan ALL divisors d in H and S1(H) where r = min(y%d, d-y%d) is in hset | s1set | scost!
                ybl = y.bit_length()
                # Ideal divisor bit-length: ~ybl/2 or ~ybl/3 (15..24b)
                for is_s1, dlist in ((0, divs_H), (1, divs_S1)):
                    for d in dlist:
                        if d >= y: continue
                        q, r = divmod(y, d)
                        for qq, rr in ((q, r), (q + 1, d - r)):
                            if qq < 2 or qq * d > L: continue
                            if rr == 0: cr = 0
                            elif rr in hset: cr = 0
                            elif rr in s1set: cr = 1
                            elif rr <= SMAX and rr in scost: cr = scost[rr]
                            else: continue
                            step_c = is_s1 + cr + (1 if rr == 0 else 2)
                            nc = cost_so_far + step_c
                            if nc >= best: continue
                            if qq in hset: best = min(best, nc)
                            elif qq in s1set: best = min(best, nc + 1)
                            elif qq <= SMAX and qq in scost: best = min(best, nc + scost[qq])
                            else:
                                nxt.append((nc + qq.bit_length() * 0.25, nc, qq))
            if not nxt: break
            nxt.sort()
            # Deduplicate by qq
            seen_q = set(); nb = []
            for _, nc, qq in nxt:
                if qq not in seen_q:
                    seen_q.add(qq); nb.append((nc, qq))
                    if len(nb) >= 16: break
            beam = nb
        return best

    pool_ops = len(H) - n_start
    t_ops = [min_ops_target(t) for t in targets]
    tot = pool_ops + sum(t_ops)
    print(f"{pid} (maxb={max_b}b, ref={ref_len[pid]:3d}) | pool={pool_ops} + targets={sum(t_ops)} (avg={sum(t_ops)/len(t_ops):.2f}/t, max={max(t_ops)}) = {tot:3d} ({100*(tot-ref_len[pid])/ref_len[pid]:+5.1f}%) | |S1|={len(s1set)} |sc2|={len(scost)}/{SMAX} ({time.time()-t0:.1f}s)")

for pid in ['scored_0321', 'scored_0279', 'scored_0107', 'scored_0974', 'scored_0813', 'scored_0766', 'scored_0232']:
    test_indep(pid, pool_sz=34)
