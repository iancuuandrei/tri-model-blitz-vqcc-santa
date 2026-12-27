import csv
import json
import math
import statistics
from collections import Counter, defaultdict

OFFICIAL_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
PRACTICE_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv"
FRONTIER_SUB = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
PROFILE_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_forensic_pt_lll\official_profile.json"

puzzles = {}
with open(OFFICIAL_PUZZLES, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r["id"]] = {
            "starts": json.loads(r["starting_values"]),
            "targets": json.loads(r["targets"]),
            "vlim": int(r["value_limit"]),
            "regs": int(r["registers"]),
        }

subs = {}
with open(FRONTIER_SUB, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        subs[r["id"]] = json.loads(r["program"])

with open(PROFILE_PATH) as f:
    prof = {r["id"]: r for r in json.load(f)}

def get_frontier_vals(pid):
    p = puzzles[pid]
    regs = [None] * p["regs"]
    for i, v in enumerate(p["starts"]):
        regs[i] = v
    vals = set(p["starts"])
    for op, i, j, d in subs[pid]:
        a, b = regs[i], regs[j]
        c = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = c
        vals.add(c)
    return vals

def lll_reduce(basis, delta=0.75):
    B = [list(row) for row in basis]
    n = len(B)
    m = len(B[0])
    def gs():
        Bo = [[0.0] * m for _ in range(n)]
        mu = [[0.0] * n for _ in range(n)]
        Bn = [0.0] * n
        for i in range(n):
            v = [float(x) for x in B[i]]
            for j in range(i):
                if Bn[j] > 0:
                    mu[i][j] = sum(v[k] * Bo[j][k] for k in range(m)) / Bn[j]
                    for k in range(m):
                        v[k] -= mu[i][j] * Bo[j][k]
            Bo[i] = v
            Bn[i] = sum(x * x for x in v)
        return Bo, mu, Bn
    Bo, mu, Bn = gs()
    k = 1
    it = 0
    while k < n and it < 1500:
        it += 1
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > 0.5:
                q = int(round(mu[k][j]))
                if q:
                    for col in range(m):
                        B[k][col] -= q * B[j][col]
                    Bo, mu, Bn = gs()
        if Bn[k] >= (delta - mu[k][k - 1] ** 2) * Bn[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            Bo, mu, Bn = gs()
            k = max(k - 1, 1)
    return B

def check_polynomial_and_recurrence(ts):
    """Test sorted targets (and contiguous subsets of size >= 5) for:
    1) Low-degree polynomial P(k) (2nd/3rd finite diff == 0 or tiny)
    2) Linear recurrence T_{k+1} = a*T_k + b*T_{k-1} + c
    3) Affine grid a*i + b*j + c (repeated pairwise differences!)
    """
    m = len(ts)
    # 1) Repeated pairwise differences (affine grid / shared step)
    diff_cnt = Counter()
    for i in range(m):
        for j in range(i + 1, m):
            diff_cnt[ts[j] - ts[i]] += 1
    top_diff, top_diff_cnt = diff_cnt.most_common(1)[0] if diff_cnt else (0, 0)
    
    # 2) Repeated pairwise exact ratios (geometric progression / multiplicative grid)
    ratio_cnt = Counter()
    for i in range(m):
        for j in range(i + 1, m):
            if ts[j] % ts[i] == 0:
                ratio_cnt[ts[j] // ts[i]] += 1
    top_ratio, top_ratio_cnt = ratio_cnt.most_common(1)[0] if ratio_cnt else (0, 0)

    # 3) Check exact 2nd finite difference == 0 anywhere (3-term AP) or 3rd finite diff == 0 (4-term quadratic)
    has_quad = False
    if m >= 4:
        d1 = [ts[i+1] - ts[i] for i in range(m - 1)]
        d2 = [d1[i+1] - d1[i] for i in range(len(d1) - 1)]
        d3 = [d2[i+1] - d2[i] for i in range(len(d2) - 1)]
        if any(x == 0 for x in d3):
            has_quad = True

    # 4) Check linear recurrence T_{k+1} = a*T_k + c or a*T_k + b*T_{k-1} on consecutive triples/quads
    has_linrec = False
    if m >= 4:
        for i in range(m - 3):
            # solve a*ts[i] + b*ts[i+1] = ts[i+2] and a*ts[i+1] + b*ts[i+2] = ts[i+3]
            det = ts[i] * ts[i+2] - ts[i+1] * ts[i+1]
            if det != 0:
                na = ts[i+2] * ts[i+2] - ts[i+1] * ts[i+3]
                nb = ts[i] * ts[i+3] - ts[i+1] * ts[i+2]
                if na % det == 0 and nb % det == 0:
                    a, b = na // det, nb // det
                    if abs(a) <= 100 and abs(b) <= 100:
                        has_linrec = True
                        break
    return top_diff, top_diff_cnt, top_ratio, top_ratio_cnt, has_quad, has_linrec

def check_div_hubs(ts, vlim, fvals):
    """Check if any product P <= vlim hits >= 2 targets via P / d_i with small d_i <= 1000,
    or if targets share a large smooth/common divisor NOT in fvals."""
    m = len(ts)
    # Exact LCM clusters with small quotients d_i = P // T_i
    best_hub = (0, 0, [])
    for i in range(m):
        for j in range(i + 1, m):
            g = math.gcd(ts[i], ts[j])
            P = (ts[i] // g) * ts[j]
            if P <= vlim and P != ts[j]:
                # Count ALL targets that divide P!
                divs = [t for t in ts if P % t == 0]
                if len(divs) > best_hub[0]:
                    best_hub = (len(divs), P, [P // t for t in divs])
    # Check if best_hub's P is in fvals
    in_f = best_hub[1] in fvals if best_hub[0] >= 2 else False
    return best_hub, in_f

def check_multidim_acd_lll(ts, fvals):
    """Multi-dimensional Lagarias / Howgrave-Graham ACD lattice:
    Given targets t_0, t_1, ..., t_{k-1} of similar magnitude (or any subset),
    if t_i = q_i * B + r_i with |r_i| << B and q_i <= Q:
    Consider lattice generated by rows:
      [R, t_1, t_2, ..., t_{k-1}]
      [0, -t_0, 0, ..., 0]
      [0, 0, -t_0, ..., 0] ...
    A vector (q_0 * R, q_0*t_1 - q_1*t_0, ..., q_0*t_{k-1} - q_{k-1}*t_0) has norm ~ q_0 * r ~ small!
    So dividing t_0 by q_0 gives the hidden approximate common divisor B!
    """
    # Take up to 6 largest targets (or clustered targets)
    m = len(ts)
    if m < 4: return []
    # Try two slices: top 6 targets, and middle 6 targets
    hits = []
    for sl in [ts[-6:], ts[max(0, m//2 - 3):min(m, m//2 + 3)], ts[:6]]:
        if len(sl) < 4: continue
        t0 = sl[0]
        k = len(sl)
        # Weight R ~ t0 / 10^5 so q_0 up to 10^5 is favored
        R = max(1, t0 // (10**4))
        basis = []
        row0 = [R] + [sl[i] for i in range(1, k)]
        basis.append(row0)
        for i in range(1, k):
            row = [0] * k
            row[i] = -t0
            basis.append(row)
        red = lll_reduce(basis)
        for row in red:
            if row[0] == 0: continue
            q0 = abs(row[0]) // R
            if q0 < 1 or q0 > 10**5: continue
            B = round(t0 / q0)
            if B < 500: continue
            # Score B against ALL targets
            explained = 0
            total_bits_saved = 0.0
            for t in ts:
                q = round(t / B)
                if 1 <= q <= 10**5:
                    r = abs(t - q * B)
                    if r <= max(1000, B // 64):
                        saved = math.log2(max(t, 2)) - math.log2(max(q, 1)) - math.log2(2 * r + 1)
                        if saved > 4.0:
                            explained += 1
                            total_bits_saved += saved
            net_bits = total_bits_saved - math.log2(B)
            if explained >= 3 and net_bits > 20.0:
                hits.append((net_bits, explained, B, B in fvals))
    hits.sort(reverse=True)
    # deduplicate close B
    out = []
    for h in hits:
        if all(abs(h[2] - o[2]) > max(10, o[2] // 1000) for o in out):
            out.append(h)
    return out[:3]

print("=== RUNNING DEEP ALGEBRAIC + LLL + DIVISION-HUB AUDIT ACROSS ALL 1,000 PUZZLES ===")
stats_by_fam = defaultdict(lambda: Counter())
top_missing_lll_acd = []
top_missing_div_hubs = []
top_affine_grids = []

for pid in sorted(puzzles.keys()):
    p = puzzles[pid]
    fam = prof[pid]["fam"]
    ts = sorted(p["targets"])
    vlim = p["vlim"]
    fvals = get_frontier_vals(pid)
    
    td, tdc, tr, trc, quad, linrec = check_polynomial_and_recurrence(ts)
    if tdc >= 3:
        stats_by_fam[fam]["affine_diff>=3"] += 1
        top_affine_grids.append((tdc, pid, fam, prof[pid]["len"], td, td in fvals))
    if trc >= 2:
        stats_by_fam[fam]["exact_ratio>=2"] += 1
    if quad:
        stats_by_fam[fam]["quad_d3==0"] += 1
    if linrec:
        stats_by_fam[fam]["linrec"] += 1
        
    hub, hub_in_f = check_div_hubs(ts, vlim, fvals)
    if hub[0] >= 3:
        stats_by_fam[fam]["div_hub>=3"] += 1
        if not hub_in_f:
            stats_by_fam[fam]["div_hub>=3_MISSING"] += 1
            top_missing_div_hubs.append((hub[0], pid, fam, prof[pid]["len"], hub[1], hub[2]))
            
    acds = check_multidim_acd_lll(ts, fvals)
    if acds:
        stats_by_fam[fam]["lll_acd_found"] += 1
        missing = [a for a in acds if not a[3]]
        if missing:
            stats_by_fam[fam]["lll_acd_MISSING"] += 1
            best_m = missing[0]
            top_missing_lll_acd.append((best_m[0], best_m[1], pid, fam, prof[pid]["len"], best_m[2]))

print("\n=== SUMMARY BY FAMILY ===")
for fam in ["independent", "mixed", "shared", "multiplicative", "tiny"]:
    print(f"  {fam:15s}: {dict(stats_by_fam[fam])}")

top_affine_grids.sort(reverse=True)
print(f"\n=== TOP 12 AFFINE GRIDS (REPEATED DIFFERENCES >= 3) ===")
for x in top_affine_grids[:12]:
    print(f"  cnt={x[0]:2d} {x[1]} ({x[2]:14s}) len={x[3]:3d} diff={x[4]} in_frontier={x[5]}")

top_missing_div_hubs.sort(reverse=True)
print(f"\n=== TOP 12 MISSING EXACT-DIVISION PRODUCT HUBS (P <= vlim, hits >=3 targets via P/d_i) ===")
for x in top_missing_div_hubs[:12]:
    print(f"  hits={x[0]:2d} {x[1]} ({x[2]:14s}) len={x[3]:3d} P={x[4]} quotients={x[5]}")

top_missing_lll_acd.sort(reverse=True)
print(f"\n=== TOP 15 HIGHEST-GAIN MISSING LLL-ACD BASES (B NOT IN FRONTIER VALUE SET) ===")
for x in top_missing_lll_acd[:15]:
    print(f"  net_bits={x[0]:6.1f} explained={x[1]:2d} {x[2]} ({x[3]:14s}) len={x[4]:3d} B={x[5]}")
