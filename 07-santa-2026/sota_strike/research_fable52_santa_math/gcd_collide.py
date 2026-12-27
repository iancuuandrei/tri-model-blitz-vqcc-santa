"""Shared-divisor (GCD) collision census on a real puzzle: how many mid-size a divide T_i -+ c_i for several targets
   with cheap shifts c, and how often are the forced cofactors b_i = (T_i -+ c_i)/a cheap?"""
import sys, math, json, random, collections
from elflib import *
PZ = load_puzzles(); SUB = load_sub()
def is_prime(n):
    if n < 2: return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n % p == 0: return n == p
    d = n - 1; s = 0
    while d % 2 == 0: d //= 2; s += 1
    for a in (2,3,5,7,11,13,17,19,23,29,31,37):
        x = pow(a, d, n)
        if x in (1, n-1): continue
        for _ in range(s-1):
            x = x * x % n
            if x == n-1: break
        else: return False
    return True
def rho(n):
    if n % 2 == 0: return 2
    while True:
        c = random.randrange(1, n); y = x = random.randrange(0, n); d = 1; q = 1; k = 0
        while d == 1:
            for _ in range(64):
                y = (y * y + c) % n; x = (x * x + c) % n; x = (x * x + c) % n
                q = q * abs(x - y) % n
            d = math.gcd(q, n); k += 1
            if k > 2000: break
        if d != 1 and d != n: return d
        if d == n or k > 2000:
            # fallback slow gcd steps
            x = y = random.randrange(0, n); d = 1
            while d == 1:
                x = (x * x + c) % n; y = (y * y + c) % n; y = (y * y + c) % n; d = math.gcd(abs(x - y), n)
            if d != n: return d
def factor(n, out):
    if n == 1: return
    if is_prime(n): out[n] += 1; return
    for p in (2,3,5,7,11,13,17,19,23,29,31,37,41,43,47):
        if n % p == 0:
            while n % p == 0: out[p] += 1; n //= p
            factor(n, out); return
    d = rho(n); factor(d, out); factor(n // d, out)
def divisors_in(n, lo, hi):
    f = collections.Counter(); factor(n, f); ds = [1]
    for p, e in f.items():
        ds = [d * p ** k for d in ds for k in range(e + 1) if d * p ** k <= hi]
    return [d for d in ds if lo <= d <= hi]
def run(pid, lo_bits=15, hi_bits=22):
    random.seed(1)
    P = PZ[pid]; prog = SUB[pid]; der, order = ssa(P, prog); S = set(P["starts"]); T = [t for t in P["targets"]]
    V = set(der) | S
    C = sorted({v for v in V if v <= 4096} | set(range(1, 33)))
    Vl = sorted(V)
    V1 = set()
    for i, a in enumerate(Vl):
        for b in Vl[i:]:
            V1.add(a + b); V1.add(b - a) if b > a else None
            if a * b <= P["limit"]: V1.add(a * b)
    lo, hi = 1 << lo_bits, 1 << hi_bits
    serve = collections.defaultdict(dict)    # a -> {target index: (c, sign, cofactor)}
    nnum = 0
    for i, t in enumerate(T):
        for c in C:
            for sg in (1, -1):
                x = t - sg * c
                if x <= 0: continue
                nnum += 1
                for a in divisors_in(x, lo, hi):
                    if i not in serve[a]: serve[a][i] = (c, sg, x // a)
    mult = collections.Counter(len(v) for v in serve.values())
    # predicted pair-collisions: for each a, P(target served) ~ 2|C|/a  => E[#a serving >= r targets]
    m = len(T); pred = {}
    for r in (1, 2, 3, 4, 5):
        s = 0.0
        for a in range(lo, hi + 1, 97):      # subsample the divisor range
            p = min(1.0, 2 * len(C) / a)
            # P(Binomial(m, p) >= r)
            pb = 1 - sum(math.comb(m, k) * p ** k * (1 - p) ** (m - k) for k in range(r))
            s += pb
        pred[r] = round(s * 97, 1)
    obs = {r: sum(v for k, v in mult.items() if k >= r) for r in (1, 2, 3, 4, 5)}
    # cheapness of forced cofactors for multi-serving divisors
    stats = collections.Counter()
    best = []
    for a, d in serve.items():
        if len(d) < 2: continue
        cheap = sum(1 for (c, sg, b) in d.values() if b in V or b in V1)
        inV = sum(1 for (c, sg, b) in d.values() if b in V)
        stats["multi"] += 1; stats["cof_total"] += len(d); stats["cof_in_V"] += inV; stats["cof_in_V1"] += cheap - inV
        stats["a_in_V"] += a in V; stats["a_in_V1"] += (a in V1 and a not in V)
        best.append((cheap, len(d), a))
    best.sort(reverse=True)
    res = dict(id=pid, m=m, shifts=len(C), numbers_factored=nnum, divisor_range_bits=[lo_bits, hi_bits],
               divisors_serving_at_least_r_targets_observed=obs, predicted=pred,
               multi_serving_divisors=stats["multi"], forced_cofactors=stats["cof_total"], cofactors_in_ref_values=stats["cof_in_V"],
               cofactors_one_op_from_ref=stats["cof_in_V1"], divisor_itself_in_ref=stats["a_in_V"], divisor_one_op_from_ref=stats["a_in_V1"],
               best_by_cheap_cofactors=best[:5], refV=len(V), refV1=len(V1))
    print(json.dumps(res)); return res
if __name__ == "__main__":
    R = [run(p) for p in (sys.argv[1:] or ["scored_0098"])]
    json.dump(R, open("gcd_collide.json", "w"), indent=1)
