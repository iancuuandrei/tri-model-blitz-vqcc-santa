import csv, json, math, ast, time
from collections import Counter, defaultdict
from fractions import Fraction

DATA_DIR = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official"
SUB_V2 = r"D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\claude_opus55_compiler_sub118k\out\donor_min.csv"

official = {}
with open(DATA_DIR + r"\puzzles.csv", newline='') as f:
    for r in csv.DictReader(f):
        r['starting_values'] = ast.literal_eval(r['starting_values'])
        r['targets'] = ast.literal_eval(r['targets'])
        r['value_limit'] = int(r['value_limit'])
        r['registers'] = int(r['registers'])
        official[r['id']] = r

with open(SUB_V2, newline='') as f:
    csv.field_size_limit(1<<30); sub_v2 = {r['id']: json.loads(r['program']) for r in csv.DictReader(f)}

def factor_int(n):
    if n <= 1: return []
    res = []
    d = 2
    while d * d <= n and d <= 50000:
        while n % d == 0: res.append(d); n //= d
        d += 1 if d == 2 else 2
    if n > 1: res.append(n)
    return res

def recover_bilinear_canonical(T):
    """
    Upgraded Canonical Bilinear Basis Recovery:
    1. CF hub clustering + near-squares + pairwise GCD/CF + triangles
    2. Cascading quotient closure
    3. Canonical GCD scale normalization (fixes U_i off by factor 2, 13, etc.!)
    4. Exact +-5 integer polish minimizing pre/post residual complexity
    """
    n = len(T)
    adj = defaultdict(list)
    for i in range(n):
        ti = T[i]
        if ti < 500: continue
        for j in range(i + 1, n):
            tj = T[j]
            x, y = tj, ti
            p0, q0, p1, q1 = 0, 1, 1, 0
            best = None
            while y:
                a_cf = x // y; x, y = y, x % y
                p2, q2 = a_cf * p1 + p0, a_cf * q1 + q0
                if q2 > 300: break
                if p2 > 0 and q2 > 0:
                    err = abs(q2 * tj - p2 * ti)
                    pv = (err / ti) * q2
                    if pv < 5e-4:
                        H = round((ti/q2 + tj/p2)/2)
                        if H > 50 and max(abs(ti - q2*H), abs(tj - p2*H)) < max(50000, H*5e-4):
                            if best is None or pv < best[0]:
                                best = (pv, q2, p2, H)
                p0, q0, p1, q1 = p1, q1, p2, q2
            if best:
                adj[i].append((j, best[1], best[2], best[0]))
                adj[j].append((i, best[2], best[1], best[0]))

    vis = set()
    hubs = []
    for i in range(n):
        if i in vis: continue
        comp = {i: Fraction(1, 1)}
        q = [i]; vis.add(i)
        while q:
            u = q.pop(0)
            for v, qu, pv_m, _ in sorted(adj[u], key=lambda e: e[3]):
                if v not in vis:
                    vis.add(v); comp[v] = comp[u] * Fraction(pv_m, qu); q.append(v)
        dens = [fr.denominator for fr in comp.values()]
        lcm = 1
        for d in dens: lcm = math.lcm(lcm, d)
        scales = {idx: int(fr * lcm) for idx, fr in comp.items()}
        g = 0
        for s in scales.values(): g = math.gcd(g, s)
        scales = {idx: s // g for idx, s in scales.items()}
        ests = sorted((T[idx]/scales[idx], scales[idx], idx) for idx in scales)
        med = ests[len(ests)//2][0]
        good = [idx for idx in scales if abs(T[idx] - scales[idx]*med) < max(50000, scales[idx]*500)]
        if not good: good = list(scales.keys())
        best_idx = max(good, key=lambda idx: scales[idx])
        H = round(T[best_idx] / scales[best_idx])
        hubs.append((H, scales))

    H_pool = sorted(set([H for H, sc in hubs if len(sc) >= 2 and H >= 10000] + [t for t in T if t >= 10000][:20]))
    seed_votes = Counter()
    for H in H_pool:
        for k in (1, 2, 3, 4, 6):
            Hk = H // k
            if Hk < 10000: continue
            u = math.isqrt(Hk)
            for uu in (u, u+1):
                if uu >= 100:
                    err = abs(H - k*uu*uu)
                    if err <= min(5000, uu//5) and (k==1 or err <= min(1000, uu//10)):
                        seed_votes[uu] += (10 if k==1 else 2)
    for i in range(len(H_pool)):
        Hi = H_pool[i]
        for j in range(i+1, len(H_pool)):
            Hj = H_pool[j]
            g = math.gcd(Hi, Hj)
            if 100 <= g <= 10**8:
                u1, u2 = Hi//g, Hj//g
                if 100 <= u1 <= 10**8 and 100 <= u2 <= 10**8:
                    seed_votes[g] += 6; seed_votes[u1] += 4; seed_votes[u2] += 4
            if Hj <= Hi * 400:
                x, y = Hj, Hi
                p0, q0, p1, q1 = 0, 1, 1, 0
                while y:
                    a_cf = x // y; x, y = y, x % y
                    p2, q2 = a_cf*p1+p0, a_cf*q1+q0
                    if q2 > 5_000_000: break
                    if 100 <= q2 <= 5_000_000 and 100 <= p2 <= 5_000_000:
                        uc = round((Hi/q2 + Hj/p2)/2)
                        if uc >= 100:
                            ri = abs(Hi - q2*uc); rj = abs(Hj - p2*uc)
                            if ri <= 100 and rj <= 100 and (ri+rj) < uc//50:
                                seed_votes[uc] += 5; seed_votes[q2] += 3; seed_votes[p2] += 3
                    p0, q0, p1, q1 = p1, q1, p2, q2
    # Triangles
    H_tr = H_pool[:14]
    for a in range(len(H_tr)):
        for b in range(a+1, len(H_tr)):
            for c in range(len(H_tr)):
                if c == a or c == b: continue
                num = H_tr[a] * H_tr[b]; den = H_tr[c]
                if num < den * 10000: continue
                qv = num // den
                if qv > 10**16: continue
                u = math.isqrt(qv)
                if u < 200: continue
                for uu in (u, u+1):
                    va = round(H_tr[a]/uu); vb = round(H_tr[b]/uu)
                    if va >= 100 and vb >= 100:
                        if abs(H_tr[a]-uu*va) <= min(3000, uu//10, va//10) and \
                           abs(H_tr[b]-uu*vb) <= min(3000, uu//10, vb//10) and \
                           abs(H_tr[c]-va*vb) <= min(3000, va//10, vb//10):
                            seed_votes[uu] += 8; seed_votes[va] += 8; seed_votes[vb] += 8
    if not seed_votes:
        return [], {}

    cands = set(u for u, _ in seed_votes.most_common(45))
    for _ in range(2):
        new_c = set()
        for u in list(cands)[:30]:
            for H in H_pool:
                for k in (1, 2, 3, 4):
                    v = round(H / (k * u))
                    if 100 <= v <= 10**8 and abs(H - k*u*v) <= min(5000, u//10, v//10):
                        new_c.add(v)
        cands |= new_c

    def match_target(t, prod):
        if prod < 10000 or prod > t * 2: return None
        q = round(t / prod)
        if q < 1 or q > 50_000_000: return None
        r = t - q * prod
        ar = abs(r)
        if ar / prod < 5e-5 and ar / t < 5e-5 and (ar <= 50000 or (q >= 2 and ar <= 3000 * q)):
            return (q, r)
        return None

    cands_list = sorted(cands)
    chosen = []
    covered = {}
    for _ in range(6):
        best_u = None; best_new = {}
        for u in cands_list:
            if u in chosen: continue
            new_prods = [(u, u, u*u)] + [(min(u, c), max(u, c), u*c) for c in chosen]
            new_cov = {}
            for idx, t in enumerate(T):
                if idx in covered: continue
                best_m = None
                for ua, ub, pr in new_prods:
                    m = match_target(t, pr)
                    if m is not None:
                        if best_m is None or m[0] < best_m[2] or (m[0]==best_m[2] and abs(m[1]) < abs(best_m[3])):
                            best_m = (ua, ub, m[0], m[1])
                if best_m is not None: new_cov[idx] = best_m
            if len(new_cov) > len(best_new):
                best_new = new_cov; best_u = u
        if not best_new: break
        chosen.append(best_u); covered.update(best_new)

    # CANONICAL GCD NORMALIZATION + MERGE!
    def assign_all(U_list):
        cov = {}
        for idx, t in enumerate(T):
            best_m = None
            for a in range(len(U_list)):
                for b in range(a, len(U_list)):
                    m = match_target(t, U_list[a]*U_list[b])
                    if m is not None:
                        q, r = m
                        r_pre = round(r / q); r_post = r - q * r_pre
                        sc = (q.bit_length(), abs(r_pre) + abs(r_post))
                        if best_m is None or sc < best_m[0]:
                            best_m = (sc, a, b, q, r)
            if best_m is not None:
                _, a, b, q, r = best_m
                cov[idx] = (a, b, q, r)
        return cov

    for _norm_iter in range(3):
        cov = assign_all(chosen)
        changed = False
        for ui in range(len(chosen)):
            # Compute gcd of q across all targets using ui once, and sqrt-gcd for ui^2!
            g = 0
            for idx, (a, b, q, r) in cov.items():
                if a == ui and b == ui:
                    # Need g^2 | q -> compute max integer s with s^2 | q
                    fs = Counter(factor_int(q))
                    s = 1
                    for pr, e in fs.items(): s *= pr ** (e // 2)
                    g = math.gcd(g, s)
                elif a == ui or b == ui:
                    g = math.gcd(g, q)
            if g > 1:
                chosen[ui] *= g
                changed = True
        # Deduplicate / merge if one U_j is an integer multiple (or close) of another!
        dedup = []
        for u in chosen:
            if u not in dedup: dedup.append(u)
        chosen = dedup
        # Prune any U_i that is never used or only covers 0 targets when removed!
        cov = assign_all(chosen)
        keep = []
        for ui in range(len(chosen)):
            test_U = [chosen[j] for j in range(len(chosen)) if j != ui]
            if not test_U:
                keep.append(chosen[ui]); continue
            cov_wo = assign_all(test_U)
            if len(cov_wo) < len(cov):
                keep.append(chosen[ui])
            else:
                changed = True
        chosen = keep
        if not changed: break

    # Exact +-5 polish!
    for _pass in range(2):
        for ui in range(len(chosen)):
            cur = chosen[ui]; best_val = cur; best_key = None
            for d in range(-5, 6):
                cu = cur + d
                if cu < 100: continue
                tU = list(chosen); tU[ui] = cu
                c_map = assign_all(tU)
                tot_sc = sum(math.log1p(abs(round(r/q))) + math.log1p(abs(r - q*round(r/q))) for a, b, q, r in c_map.values())
                key = (-len(c_map), tot_sc)
                if best_key is None or key < best_key:
                    best_key = key; best_val = cu
            chosen[ui] = best_val

    return chosen, assign_all(chosen)

# ==============================================================================
# UPGRADED DAG BUILDER WITH SHARED FACTOR-TREE + 2-STAGE MIXED-RADIX RESIDUALS!
# ==============================================================================
class SmartDAG:
    def __init__(self, S, limit):
        self.S = list(S)
        self.limit = limit
        self.nodes = []
        self.val_to_id = {}
        for s in S:
            nid = len(self.nodes)
            self.nodes.append((None, -1, -1, s))
            self.val_to_id[s] = nid

    def add_op(self, op, a_val, b_val):
        if op == '+': v = a_val + b_val
        elif op == '-':
            assert a_val > b_val, f"bad sub {a_val}-{b_val}"
            v = a_val - b_val
        elif op == '*': v = a_val * b_val
        elif op == '/':
            assert b_val > 0 and a_val % b_val == 0
            v = a_val // b_val
        assert 1 <= v <= self.limit, f"limit exceeded: {v} > {self.limit}"
        if v in self.val_to_id: return v
        nid = len(self.nodes)
        self.nodes.append((op, self.val_to_id[a_val], self.val_to_id[b_val], v))
        self.val_to_id[v] = nid
        return v

    def small_pool(self, cap=2_000_000):
        return sorted(v for v in self.val_to_id if v <= cap)

    def build_value(self, target):
        """Build any small/medium value (e.g. U_i, q_i, r_i) using 1-op, 2-op, 3-op MITM, then factor/div reduction!"""
        if target in self.val_to_id: return target
        sp = self.small_pool(max(target * 2, 2_000_000))
        pset = set(sp)
        # 1-op
        for a in sp:
            if target > a and (target - a) in pset: return self.add_op('+', a, target - a)
            if (a + target) in pset: return self.add_op('-', a + target, a)
            if target % a == 0 and (target // a) in pset: return self.add_op('*', a, target // a)
            if a % target == 0 and (a // target) in pset: return self.add_op('/', a, a // target)

        # Build P1 from up to 55 best small values
        sub_sp = sp[:45] if len(sp) > 55 else sp
        if len(sp) > 55:
            sq = math.isqrt(target)
            sub_sp = sorted(set(sp[:40]) | set(sorted(sp, key=lambda x: abs(x - sq))[:10]) | set(sorted(sp, key=lambda x: abs(x - target))[:5]))
        p1 = {}
        for i in range(len(sub_sp)):
            a = sub_sp[i]
            for j in range(i, len(sub_sp)):
                b = sub_sp[j]
                v = a + b
                if v <= self.limit and v not in self.val_to_id and v not in p1: p1[v] = ('+', a, b)
                if b > a:
                    v = b - a
                    if v not in self.val_to_id and v not in p1: p1[v] = ('-', b, a)
                v = a * b
                if v <= self.limit and v not in self.val_to_id and v not in p1: p1[v] = ('*', a, b)
                if b % a == 0:
                    v = b // a
                    if v not in self.val_to_id and v not in p1: p1[v] = ('/', b, a)
        # 2-op: p1 op sub_sp
        for a in sub_sp:
            if target > a and (target - a) in p1:
                op, x, y = p1[target - a]; self.add_op(op, x, y); return self.add_op('+', a, target - a)
            if (target + a) in p1:
                op, x, y = p1[target + a]; self.add_op(op, x, y); return self.add_op('-', target + a, a)
            if a > target and (a - target) in p1:
                op, x, y = p1[a - target]; self.add_op(op, x, y); return self.add_op('-', a, a - target)
            if target % a == 0 and (target // a) in p1:
                op, x, y = p1[target // a]; self.add_op(op, x, y); return self.add_op('*', a, target // a)
            if a * target <= self.limit and (a * target) in p1:
                op, x, y = p1[a * target]; self.add_op(op, x, y); return self.add_op('/', a * target, a)
        # 3-op: p1 op p1
        for v1, (op1, x1, y1) in p1.items():
            if target > v1 and (target - v1) in p1:
                op2, x2, y2 = p1[target - v1]
                self.add_op(op1, x1, y1); self.add_op(op2, x2, y2)
                return self.add_op('+', v1, target - v1)
            if (target + v1) in p1:
                op2, x2, y2 = p1[target + v1]
                self.add_op(op1, x1, y1); self.add_op(op2, x2, y2)
                return self.add_op('-', target + v1, v1)
            if target % v1 == 0 and (target // v1) in p1:
                op2, x2, y2 = p1[target // v1]
                self.add_op(op1, x1, y1); self.add_op(op2, x2, y2)
                return self.add_op('*', v1, target // v1)

        # 4-op check: target = (p1_a * p1_b) +- a or (p1_a * a +- b) * c?
        # Check best divisor d in (sub_sp U p1) where |target - q*d| is in sub_sp U p1 and q is in p1!
        for d, (opd, xd, yd) in p1.items():
            if d < 10 or d > target: continue
            q = round(target / d)
            if q < 2: continue
            r = target - q * d
            if r == 0 and q in p1:
                self.add_op(opd, xd, yd); op2, x2, y2 = p1[q]; self.add_op(op2, x2, y2)
                return self.add_op('*', d, q)
            if abs(r) in self.val_to_id and (q in self.val_to_id or q in p1):
                self.add_op(opd, xd, yd)
                if q not in self.val_to_id:
                    op2, x2, y2 = p1[q]; self.add_op(op2, x2, y2)
                pr = self.add_op('*', d, q)
                return self.add_op('+' if r > 0 else '-', pr, abs(r))
            if abs(r) in p1 and q in self.val_to_id:
                self.add_op(opd, xd, yd)
                op2, x2, y2 = p1[abs(r)]; self.add_op(op2, x2, y2)
                pr = self.add_op('*', d, q)
                return self.add_op('+' if r > 0 else '-', pr, abs(r))

        # Recursive best-divisor reduction (prefer exact divisibility by prime/composite factor or tiny rem!)
        best = None
        # Try ALL d in sub_sp (and top p1)
        for d in sub_sp:
            if d < 2 or d >= target: continue
            q = round(target / d)
            if q < 1 or q >= target: continue
            r = target - q * d
            r_cost = 0 if r == 0 else (1 if abs(r) in self.val_to_id else (2 if abs(r) in p1 else 3 + abs(r).bit_length()/5))
            sc = r_cost + q.bit_length() * 0.22
            if best is None or sc < best[0]: best = (sc, d, None, q, r)
        if target > 500:
            for d, info in p1.items():
                if d < 20 or d >= target: continue
                q = round(target / d)
                if q < 2 or q >= target: continue
                r = target - q * d
                if r == 0: r_cost = 1.0
                elif abs(r) in self.val_to_id: r_cost = 2.0
                elif abs(r) in p1: r_cost = 3.0
                else: continue
                sc = r_cost + q.bit_length() * 0.22
                if best is None or sc < best[0]: best = (sc, d, info, q, r)
        # Also try exact factors of target if target is composite!
        fs = factor_int(target)
        if len(fs) >= 2:
            # Try splitting factors into two balanced halves
            d = 1
            for f in fs:
                if d * f <= math.isqrt(target) * 2: d *= f
            if 1 < d < target:
                q = target // d
                sc = 0.5 + d.bit_length()*0.22 + q.bit_length()*0.22
                if best is None or sc < best[0]: best = (sc, d, 'BUILD', q, 0)
        _, d, info, q, r = best
        if info == 'BUILD':
            self.build_value(d)
        elif info is not None:
            self.add_op(*info)
        self.build_value(q)
        pr = self.add_op('*', q, d)
        if r == 0: return pr
        self.build_value(abs(r))
        return self.add_op('+' if r > 0 else '-', pr, abs(r))

    def compile_to_48_regs(self, targets):
        needed = set()
        stack = [self.val_to_id[t] for t in targets if t in self.val_to_id]
        if len(stack) < len(targets): return None
        while stack:
            u = stack.pop()
            if u in needed: continue
            needed.add(u)
            op, ia, ib, _ = self.nodes[u]
            if op is not None: stack.append(ia); stack.append(ib)
        ops_order = [u for u in range(len(self.S), len(self.nodes)) if u in needed]
        last_use = {}
        for step, u in enumerate(ops_order):
            _, ia, ib, _ = self.nodes[u]
            last_use[ia] = step; last_use[ib] = step
        node_reg = {i: i for i in range(len(self.S))}
        free_regs = list(range(len(self.S), 48))
        for i in range(len(self.S)):
            if i not in last_use: free_regs.append(i)
        prog = []
        for step, u in enumerate(ops_order):
            op, ia, ib, val = self.nodes[u]
            ra, rb = node_reg[ia], node_reg[ib]
            freed = []
            if last_use.get(ia, -1) == step: freed.append(ra)
            if ib != ia and last_use.get(ib, -1) == step: freed.append(rb)
            if freed:
                rk = freed[0]
                for f in freed[1:]: free_regs.append(f)
            elif free_regs:
                rk = free_regs.pop(0)
            else:
                return None
            prog.append([op, ra, rb, rk])
            node_reg[u] = rk
            if u not in last_use: free_regs.append(rk)
        return prog

def solve_bilinear_v2(p):
    T = p['targets']; S = p['starting_values']; limit = p['value_limit']
    U, cov = recover_bilinear_canonical(T)
    if len(cov) < max(8, int(0.45 * len(T))):
        return None, U, cov

    dag = SmartDAG(S, limit)
    if 1 not in dag.val_to_id: dag.add_op('/', S[0], S[0])
    if 2 not in dag.val_to_id: dag.add_op('+', 1, 1)

    # 1. Pre-mine shared prime/composite factors of ALL q's!
    factor_freq = Counter()
    for a, b, q, r in cov.values():
        if q > 1:
            fs = factor_int(q)
            for f in set(fs):
                if f > 2: factor_freq[f] += 1
            # Also count q itself if used >= 2 times
            factor_freq[q] += 1
    # Build shared factors that appear >= 2 times (smallest first!)
    shared_mults = sorted(f for f, c in factor_freq.items() if c >= 2 and f <= 50000)
    for m in shared_mults[:18]:
        dag.build_value(m)

    # 2. Build canonical U_0..U_{r-1} (only used ones!)
    used_u = sorted(set(a for a, b, q, r in cov.values()) | set(b for a, b, q, r in cov.values()))
    for ui in used_u:
        dag.build_value(U[ui])

    # 3. Group covered targets by hub (a, b) and emit with MULTI-STAGE MIXED-RADIX PERTURBATION!
    by_hub = defaultdict(list)
    for idx, (a, b, q, r) in cov.items():
        by_hub[(a, b)].append((q, r, T[idx], idx))

    for (a, b), items in sorted(by_hub.items()):
        H = dag.add_op('*', U[a], U[b])
        items.sort()
        # Keep exact multiples q0 -> q0*H AND targets t_val -> (q_t, r_t)
        hub_exact = {1: H}

        def best_2stage_decomp(base_v, step_q, rem):
            """
            Find cheapest chain from base_v to base_v * step_q + rem:
            Option 1: 1-stage: (base_v + d0) * step_q + d1
            Option 2: 2-stage: ((base_v + d0) * f1 + d1) * f2 + d2 for ALL factor splits step_q = f1 * f2!
            """
            def val_est(x):
                ax = abs(x)
                if ax == 0: return 0.0
                if ax in dag.val_to_id: return 1.0
                return 1.8 + ax.bit_length() * 0.22

            best = None
            # Option 1a: post only (base_v * step_q + rem)
            if base_v * step_q <= limit:
                c = (0 if step_q == 1 else val_est(step_q) + 0.5) + val_est(rem)
                best = (c, [(step_q, rem)])
            # Option 1b: pre+post ((base_v + d0) * step_q + d1)
            if step_q > 1:
                d0 = round(rem / step_q)
                d1 = rem - step_q * d0
                if base_v + d0 > 0 and (base_v + d0) * step_q <= limit:
                    c = val_est(d0) + val_est(step_q) + 0.5 + val_est(d1)
                    if best is None or c < best[0]:
                        best = (c, [(1, d0), (step_q, d1)])

            # Option 2: factor splits step_q = f1 * f2 (especially when |rem| is big OR step_q has a big factor!)
            if step_q > 3:
                fs = factor_int(step_q)
                if len(fs) >= 2:
                    # Generate distinct proper divisors f2 of step_q (especially big factors or factors already in dag!)
                    divs = {1}
                    for pr in fs:
                        divs |= {d * pr for d in divs}
                    divs.discard(1); divs.discard(step_q)
                    # Try every split (f1, f2): ((base_v + d0) * f1 + d1) * f2 + d2!
                    # Notice rem = f2 * (f1 * d0 + d1) + d2!
                    # So rem_div_f2 = round(rem / f2), d2 = rem - f2 * rem_div_f2,
                    # and d0 = round(rem_div_f2 / f1), d1 = rem_div_f2 - f1 * d0!
                    for f2 in divs:
                        f1 = step_q // f2
                        q_mid = round(rem / f2)
                        d2 = rem - f2 * q_mid
                        # Also check d0 = 0 (no pre-perturbation on base_v, just d1 on f1*base_v!)
                        for d0, d1 in [(0, q_mid), (round(q_mid / f1), q_mid - f1 * round(q_mid / f1))]:
                            v0 = base_v + d0
                            if v0 <= 0: continue
                            v1 = v0 * f1 + d1
                            if v1 <= 0 or v0 * f1 > limit or v1 > limit or v1 * f2 > limit: continue
                            c = val_est(d0) + val_est(f1) + 0.5 + val_est(d1) + val_est(f2) + 0.5 + val_est(d2)
                            if best is None or c < best[0]:
                                best = (c, [(1, d0), (f1, d1), (f2, d2)])
            return best

        for q, r, t_val, idx in items:
            if t_val in dag.val_to_id: continue
            best_plan = None
            # A. From any existing exact hub multiple q0 | q
            for q0, h0 in list(hub_exact.items()):
                if q % q0 != 0: continue
                step_q = q // q0
                res = best_2stage_decomp(h0, step_q, r)
                if res is not None:
                    c, steps = res
                    if best_plan is None or c < best_plan[0]:
                        best_plan = (c, 'chain', h0, q0, steps)
            # B. From any already-built target in this hub via direct diff OR exact multiple!
            for qp, rp, tp, _ in items:
                if tp not in dag.val_to_id: continue
                if q == qp:
                    diff = t_val - tp
                    c = 1.0 if abs(diff) in dag.val_to_id else (1.8 + abs(diff).bit_length()*0.22)
                    if best_plan is None or c < best_plan[0]:
                        best_plan = (c, 'diff', tp, q, [(1, diff)])
                elif q % qp == 0:
                    step_q = q // qp
                    rem_from_tp = t_val - step_q * tp
                    res = best_2stage_decomp(tp, step_q, rem_from_tp)
                    if res is not None:
                        c, steps = res
                        if best_plan is None or c < best_plan[0]:
                            best_plan = (c, 'chain', tp, q, steps)

            _, mode, cur_v, cur_q, steps = best_plan
            # Execute steps!
            acc_q = cur_q
            is_exact_hub = (cur_v in hub_exact.values())
            for mult, add in steps:
                if mult > 1:
                    dag.build_value(mult)
                    cur_v = dag.add_op('*', cur_v, mult)
                    acc_q *= mult
                    if is_exact_hub: hub_exact[acc_q] = cur_v
                if add != 0:
                    dag.build_value(abs(add))
                    cur_v = dag.add_op('+' if add > 0 else '-', cur_v, abs(add))
                    is_exact_hub = False
            assert cur_v == t_val, f"mismatch {cur_v} != {t_val}"

    # 4. Remaining uncovered targets: check if close to ANY existing node first!
    for idx, t_val in enumerate(T):
        if t_val not in dag.val_to_id:
            # Check if t_val = q * existing + r for any big existing node!
            bigs = [v for v in dag.val_to_id if v >= 10**6]
            best_u = None
            for b in bigs:
                if b > t_val * 2: continue
                q = round(t_val / b)
                if 1 <= q <= 100000:
                    r = t_val - q * b
                    if abs(r) < 100000:
                        sc = q.bit_length() + abs(r).bit_length()
                        if best_u is None or sc < best_u[0]: best_u = (sc, b, q, r)
            if best_u is not None:
                _, b, q, r = best_u
                cur = b
                if q > 1:
                    dag.build_value(q); cur = dag.add_op('*', cur, q)
                if r != 0:
                    dag.build_value(abs(r)); cur = dag.add_op('+' if r > 0 else '-', cur, abs(r))
            else:
                dag.build_value(t_val)

    prog = dag.compile_to_48_regs(T)
    return prog, U, cov

test_ids = [
    'scored_0006', 'scored_0007', 'scored_0011', 'scored_0016', 'scored_0028',
    'scored_0182', 'scored_0214', 'scored_0416', 'scored_0477', 'scored_0626',
    'scored_0693', 'scored_0714', 'scored_0715', 'scored_0008', 'scored_0017'
]

print(f"{'Puzzle':12s} | {'Targs':>5s} | {'Cov':>5s} | {'|U|':>3s} | {'V2 Ops':>6s} | {'PoCv2':>6s} | {'SAVED':>6s} | {'O/T':>5s} | {'Valid'}")
print("-" * 80)
tv2 = tpoc = tt = 0
for pid in test_ids:
    p = official[pid]
    v2 = len(sub_v2[pid])
    prog, U, cov = solve_bilinear_v2(p)
    if prog is None:
        print(f"{pid:12s} | {len(p['targets']):5d} | {len(cov):5d} | {len(U):3d} | {v2:6d} |   FAIL |      - |     - | N/A")
        continue
    # Exact VM verify
    regs = list(p['starting_values']) + [0]*(48 - len(p['starting_values']))
    seen = set(p['starting_values']); ok = True
    for op, i, j, k in prog:
        a, b = regs[i], regs[j]
        if a == 0 or b == 0: ok = False; break
        if op == '+': v = a + b
        elif op == '-':
            if a <= b: ok = False; break
            v = a - b
        elif op == '*': v = a * b
        elif op == '/':
            if a % b != 0: ok = False; break
            v = a // b
        if v < 1 or v > p['value_limit']: ok = False; break
        regs[k] = v; seen.add(v)
    if not all(t in seen for t in p['targets']): ok = False
    po = len(prog)
    tv2 += v2; tpoc += po; tt += len(p['targets'])
    print(f"{pid:12s} | {len(p['targets']):5d} | {len(cov):5d} | {len(U):3d} | {v2:6d} | {po:6d} | {v2-po:+6d} | {po/len(p['targets']):5.2f} | {ok}")
print("-" * 80)
if tt > 0:
    print(f"{'TOTAL':12s} | {tt:5d} |       |     | {tv2:6d} | {tpoc:6d} | {tv2-tpoc:+6d} | {tpoc/tt:5.2f} |")
