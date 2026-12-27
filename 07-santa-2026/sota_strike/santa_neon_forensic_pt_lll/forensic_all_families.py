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

def log2_comb(n, k):
    if k < 0 or k > n: return 0.0
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2)

def shannon_lb_48reg(k0, targets, include_div=False):
    """Exact conservative Shannon counting LB for m independent uniform targets on a 48-reg machine.
    Returns (L_strict_48, L_dag_est) where:
      L_strict_48: allows 2 bits/step death flags + full 48-reg pair space (absolute impossible-to-beat floor for random targets)
      L_dag_est: divides by approximate topological ordering factor (conservative ~2 bits/step cancellation with death flags -> net 11.76 bits/step at R=48)
    """
    m = len(targets)
    if m == 0: return 0, 0
    # Entropy of unordered m-set in [min_t, max_t]
    lo, hi = min(targets), max(targets)
    span = max(hi - lo + 1, m)
    H_target = log2_comb(span, m)
    
    # Compute capacity as a function of L
    def cap_strict(L):
        # sum_{t=1..L} log2(c_op * R_t^2) + log2(C(2L, L)) + log2(C(L, m))
        # Use c_op = 1.5 (+,-,*) or 2.0 (with sparse /)
        c_op = 2.0 if include_div else 1.5
        s = 0.0
        for t in range(1, L + 1):
            R = min(48, k0 + t - 1)
            s += math.log2(max(1.0, c_op * R * R + 0.5 * R))
        return s + log2_comb(2 * L, L) + log2_comb(L, m)

    def cap_dag_no_death(L):
        # Unlabeled DAG with <=48 live values: ~11.76 bits/step at saturation (no extra death bits, cancels with topo symmetry)
        c_op = 1.65
        s = 0.0
        for t in range(1, L + 1):
            R = min(48, k0 + t - 1)
            s += math.log2(max(1.0, c_op * R * R))
        return s + log2_comb(L, m)

    L1 = m
    while cap_strict(L1) < H_target:
        L1 += 1
    L2 = m
    while cap_dag_no_death(L2) < H_target:
        L2 += 1
    return L1, L2

print("=== 1. SHANNON LOWER BOUND vs FRONTIER ON ALL 241 INDEPENDENT PUZZLES ===")
tot_f = 0
tot_l1 = 0
tot_l2 = 0
by_bits = defaultdict(list)
for pid, r in sorted(prof.items()):
    if r["fam"] != "independent": continue
    p = puzzles[pid]
    l1, l2 = shannon_lb_48reg(len(p["starts"]), p["targets"], include_div=False)
    tot_f += r["len"]
    tot_l1 += l1
    tot_l2 += l2
    bb = round(r["log_max"] / 5) * 5
    by_bits[bb].append((r["len"], l1, l2, r["len"] - l2, pid))

print(f"Independent TOTAL (241 puzzles): Frontier={tot_f} | Strict48_LB={tot_l1} (gap={tot_f-tot_l1}) | DAG_Est_LB={tot_l2} (gap={tot_f-tot_l2})")
for bb in sorted(by_bits):
    rows = by_bits[bb]
    sf = sum(x[0] for x in rows)
    sl1 = sum(x[1] for x in rows)
    sl2 = sum(x[2] for x in rows)
    print(f"  {bb:2d}-bit (n={len(rows):2d}): Frontier={sf:5d} (avg {sf/len(rows):5.1f}) | StrictLB={sl1:5d} (avg {sl1/len(rows):5.1f}) | DAG_LB={sl2:5d} (avg {sl2/len(rows):5.1f}) | Gap(F-DAG)={sf-sl2:5d} (+{100*(sf-sl2)/sl2:.1f}%)")

print("\n=== 2. DISSECTING 'MIXED' PUZZLES (251 PUZZLES, 32,745 OPS) ===")
# Check if mixed puzzles are literally a split of low structured targets + high random targets!
mixed_high_fracs = []
mixed_high_ops_est = 0
mixed_low_ops_est = 0
mixed_front_tot = 0
mixed_high_bits_tot = 0
mixed_low_cnt = 0
mixed_high_cnt = 0
for pid, r in prof.items():
    if r["fam"] != "mixed": continue
    p = puzzles[pid]
    ts = sorted(p["targets"])
    tmax = ts[-1]
    high = [t for t in ts if t >= tmax / 10.0]
    low = [t for t in ts if t < tmax / 10.0]
    mixed_high_fracs.append(len(high) / len(ts))
    mixed_high_cnt += len(high)
    mixed_low_cnt += len(low)
    mixed_front_tot += r["len"]
    mixed_high_bits_tot += sum(math.log2(t) for t in high)
print(f"Mixed (251 puzzles): total_ops={mixed_front_tot}, total_targets={mixed_high_cnt+mixed_low_cnt}")
print(f"  High (top-decade) targets: {mixed_high_cnt} ({100*mixed_high_cnt/(mixed_high_cnt+mixed_low_cnt):.1f}%), avg bits={mixed_high_bits_tot/max(mixed_high_cnt,1):.1f}")
print(f"  Low (<tmax/10) targets   : {mixed_low_cnt} ({100*mixed_low_cnt/(mixed_high_cnt+mixed_low_cnt):.1f}%)")
print(f"  High fraction quantiles  : min={min(mixed_high_fracs):.2f} med={statistics.median(mixed_high_fracs):.2f} max={max(mixed_high_fracs):.2f}")

# Check how frontier programs spend instructions in MIXED: how many ops are in private cones of HIGH vs LOW targets!
high_priv_tot = 0
low_priv_tot = 0
shared_mixed_tot = 0
for pid, r in prof.items():
    if r["fam"] != "mixed": continue
    p = puzzles[pid]
    prog = subs[pid]
    ts = sorted(p["targets"])
    tmax = ts[-1]
    high_set = set(t for t in ts if t >= tmax / 10.0)
    low_set = set(ts) - high_set
    regs = [None] * p["regs"]
    for i, v in enumerate(p["starts"]): regs[i] = v
    consumers = defaultdict(set)
    vals = []
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        c = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = c
        vals.append(c)
        consumers[a].add(c)
        consumers[b].add(c)
    reach_h = {}
    reach_l = {}
    for v in reversed(vals):
        rh = v in high_set
        rl = v in low_set
        for u in consumers[v]:
            rh = rh or reach_h.get(u, False)
            rl = rl or reach_l.get(u, False)
        reach_h[v] = rh
        reach_l[v] = rl
    for v in set(vals):
        if reach_h[v] and not reach_l[v]: high_priv_tot += 1
        elif reach_l[v] and not reach_h[v]: low_priv_tot += 1
        elif reach_h[v] and reach_l[v]: shared_mixed_tot += 1

print(f"  Mixed frontier op split: HIGH-only={high_priv_tot} ({100*high_priv_tot/mixed_front_tot:.1f}%), LOW-only={low_priv_tot} ({100*low_priv_tot/mixed_front_tot:.1f}%), SHARED(both)={shared_mixed_tot} ({100*shared_mixed_tot/mixed_front_tot:.1f}%)")

print("\n=== 3. DISSECTING 'SHARED' & 'MULTIPLICATIVE' (EXACT GENERATOR STRUCTURE + POTENTIAL SAVINGS) ===")
# Check for each target in shared & multiplicative:
# How many targets are within +-1000 of another target or a small multiple (k<=16) of another target or a rational p/q (p,q<=16) of another target?
for fam in ["shared", "multiplicative", "mixed", "independent"]:
    t_total = 0
    t_near_diff = 0
    t_near_mult = 0
    t_exact_mult = 0
    t_near_rat = 0
    t_has_large_gcd = 0
    t_has_lcm_vlim = 0
    for pid, r in prof.items():
        if r["fam"] != fam: continue
        p = puzzles[pid]
        ts = sorted(p["targets"])
        vlim = p["vlim"]
        m = len(ts)
        t_total += m
        for i in range(m):
            ti = ts[i]
            nd = nm = em = nr = lg = lv = False
            for j in range(m):
                if i == j: continue
                tj = ts[j]
                if abs(ti - tj) <= 10000: nd = True
                if tj < ti:
                    if ti % tj == 0: em = True
                    q = round(ti / tj)
                    if 2 <= q <= 32 and abs(ti - q * tj) <= 10000: nm = True
                    # check small rational p/q (p,q <= 12)
                    for den in range(2, 13):
                        num = round(ti * den / tj)
                        if 1 <= num <= 24 and math.gcd(num, den) == 1:
                            if abs(ti * den - tj * num) <= 10000 * den:
                                nr = True
                                break
                g = math.gcd(ti, tj)
                if g >= 10000: lg = True
                if (ti // g) * tj <= vlim: lv = True
            t_near_diff += nd
            t_near_mult += nm
            t_exact_mult += em
            t_near_rat += nr
            t_has_large_gcd += lg
            t_has_lcm_vlim += lv
    print(f"  {fam:15s} (targets={t_total:4d}): near_diff={100*t_near_diff/t_total:5.1f}% | near_mult={100*t_near_mult/t_total:5.1f}% | exact_mult={100*t_exact_mult/t_total:5.1f}% | near_rat={100*t_near_rat/t_total:5.1f}% | gcd>=10k={100*t_has_large_gcd/t_total:5.1f}% | lcm<=vlim={100*t_has_lcm_vlim/t_total:5.1f}%")

print("\n=== 4. CHECKING EXACT-DIVISION PRODUCT HUBS (T_i = P / d_i, P <= vlim) ===")
# Can a single product P <= vlim be divided by small d_i to hit >= 3 targets?!
hub_hits = []
for pid, r in prof.items():
    p = puzzles[pid]
    ts = sorted(p["targets"])
    vlim = p["vlim"]
    # Build graph of pairs with lcm(ti, tj) <= vlim
    # Find cliques/stars whose joint lcm <= vlim!
    best_cluster = 1
    best_lcm = 0
    for i in range(len(ts)):
        cur_lcm = ts[i]
        cnt = 1
        for j in range(i + 1, len(ts)):
            g = math.gcd(cur_lcm, ts[j])
            nl = (cur_lcm // g) * ts[j]
            if nl <= vlim:
                cur_lcm = nl
                cnt += 1
        if cnt > best_cluster:
            best_cluster = cnt
            best_lcm = cur_lcm
    if best_cluster >= 3:
        hub_hits.append((best_cluster, pid, r["fam"], r["len"], best_lcm, vlim))
hub_hits.sort(reverse=True)
print(f"Puzzles with >=3 targets having joint LCM <= vlim: {len(hub_hits)}/1000")
for h in hub_hits[:15]:
    print(f"  cluster={h[0]:2d} {h[1]} ({h[2]:14s}) len={h[3]:3d} lcm={h[4]} (ratio={h[4]/h[5]:.3f})")

print("\n=== 5. CHECKING FRONTIER EFFICIENCY ANOMALIES (HIGHEST OPS/BIT & HIGHEST EXCESS PER FAMILY) ===")
for fam in ["independent", "mixed", "shared", "multiplicative"]:
    rows = [r for r in prof.values() if r["fam"] == fam]
    # Sort by WORST (lowest) bits_per_op among large puzzles (lb >= 20)
    big = [r for r in rows if r["lb"] >= 20]
    big.sort(key=lambda r: r["bits_per_op"])
    print(f"\n  Worst bits/op in {fam} (lb>=20):")
    for r in big[:6]:
        print(f"    {r['id']} len={r['len']:3d} lb={r['lb']:2d} ops/tgt={r['len']/r['lb']:.2f} logMax={r['log_max']:4.1f} bits/op={r['bits_per_op']:5.2f} peak={r['peak_live_vals']:2d}")
