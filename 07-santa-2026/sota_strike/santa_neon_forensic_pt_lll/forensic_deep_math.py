import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from fractions import Fraction

OFFICIAL_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
PRACTICE_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv"
FRONTIER_SUB = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
PROFILE_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_forensic_pt_lll\official_profile.json"

def load_puzzles(path, is_practice=False):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = {
                "id": row["id"],
                "starts": json.loads(row["starting_values"]),
                "targets": json.loads(row["targets"]),
                "value_limit": int(row["value_limit"]),
                "registers": int(row["registers"]),
            }
            if is_practice:
                d["family"] = row["family"]
                d["design_tier"] = row["design_tier"]
                d["lower_bound"] = int(row["lower_bound"])
            out[row["id"]] = d
    return out

def load_sub(path):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["id"]] = json.loads(row["program"])
    return out

# --- Pure-Python exact LLL (using float Gram-Schmidt with exact int basis updates, fast & accurate for dim <= 10) ---
def dot(u, v):
    return sum(a * b for a, b in zip(u, v))

def lll_reduce(basis, delta=0.75):
    B = [list(row) for row in basis]
    n = len(B)
    m = len(B[0])
    def compute_gs():
        Bo = [[0.0] * m for _ in range(n)]
        mu = [[0.0] * n for _ in range(n)]
        Bnorm = [0.0] * n
        for i in range(n):
            v = [float(x) for x in B[i]]
            for j in range(i):
                if Bnorm[j] > 0:
                    mu[i][j] = sum(v[k] * Bo[j][k] for k in range(m)) / Bnorm[j]
                    for k in range(m):
                        v[k] -= mu[i][j] * Bo[j][k]
            Bo[i] = v
            Bnorm[i] = sum(x * x for x in v)
        return Bo, mu, Bnorm
    Bo, mu, Bnorm = compute_gs()
    k = 1
    iters = 0
    while k < n and iters < 2000:
        iters += 1
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > 0.5:
                q = int(round(mu[k][j]))
                if q != 0:
                    for col in range(m):
                        B[k][col] -= q * B[j][col]
                    Bo, mu, Bnorm = compute_gs()
        if Bnorm[k] >= (delta - mu[k][k - 1] ** 2) * Bnorm[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            Bo, mu, Bnorm = compute_gs()
            k = max(k - 1, 1)
    return B

def test_lll_linear_relation(vals, scale=10**12):
    """Find small integer linear relation sum c_i * vals[i] ~ 0 using LLL."""
    k = len(vals)
    # Basis rows: [0,...,1,...,0, round(W * vals[i] / max_v)]
    mv = max(vals)
    # Better: exact integer knapsack lattice with weight W
    # Minimize sum c_i^2 + (sum c_i * vals[i] / eps)^2
    # Use scale S such that |sum c_i vals[i]| * S / mv ~ O(1)
    basis = []
    for i in range(k):
        row = [0] * (k + 1)
        row[i] = 1
        row[k] = (vals[i] * scale) // mv
        basis.append(row)
    red = lll_reduce(basis)
    best_rel = None
    best_score = 1e100
    for row in red:
        c = row[:k]
        cnorm = sum(abs(x) for x in c)
        if cnorm == 0 or cnorm > 200:
            continue
        rem = abs(sum(ci * vi for ci, vi in zip(c, vals)))
        # Relative error compared to mv
        rel_err = rem / mv
        # Score: log2(rem + 1) + 4 * log2(cnorm + 1)
        if rem < best_score:
            best_score = rem
            best_rel = (c, rem, rel_err)
    return best_rel

def test_acd_cf(targets):
    """Find approximate common divisor B such that T_i = q_i * B + r_i with small |r_i| / B."""
    # Check continued fractions of T_j / T_i for several pairs
    best_hits = []
    m = len(targets)
    # Pick up to 15 pairs across the target list
    pairs = []
    for i in range(0, m, max(1, m // 6)):
        for j in range(i + 1, m, max(1, m // 6)):
            pairs.append((targets[i], targets[j]))
    seen_B = set()
    for a, b in pairs[:20]:
        # CF of b / a -> convergents p/q -> B ~ a / q ~ b / p
        x, y = b, a
        p0, p1 = 0, 1
        q0, q1 = 1, 0
        while y > 0:
            a_cf = x // y
            x, y = y, x - a_cf * y
            p0, p1 = p1, a_cf * p1 + p0
            q0, q1 = q1, a_cf * q1 + q0
            if q1 > 10**6 or p1 > 10**6:
                break
            if q1 >= 2:
                B = round(a / q1)
                if B >= 1000 and B not in seen_B:
                    seen_B.add(B)
                    # Check how many targets are near multiples of B
                    near = 0
                    max_q = 0
                    rems = []
                    for t in targets:
                        qt = round(t / B)
                        if qt >= 1:
                            r = abs(t - qt * B)
                            if r <= max(10000, B * 1e-4):
                                near += 1
                                max_q = max(max_q, qt)
                                rems.append(r)
                    if near >= 3:
                        best_hits.append((near, B, max(rems), max_q))
    best_hits.sort(key=lambda x: (-x[0], x[2]))
    return best_hits[:3]

def test_mult_lattice(targets):
    """Check if targets share a multiplicative lattice: small integer exponents e_i with prod T_i^e_i ~ 1."""
    if len(targets) < 5:
        return None
    sub_t = [targets[0], targets[len(targets)//4], targets[len(targets)//2], targets[3*len(targets)//4], targets[-1]]
    W = 10**4
    logs = [int(round(math.log(t) * W)) for t in sub_t]
    basis = []
    for i in range(5):
        row = [0] * 6
        row[i] = 1
        row[5] = logs[i]
        basis.append(row)
    red = lll_reduce(basis)
    best = None
    for row in red:
        e = row[:5]
        if sum(abs(x) for x in e) == 0 or sum(abs(x) for x in e) > 100:
            continue
        log_err = abs(sum(ei * math.log(ti) for ei, ti in zip(e, sub_t)))
        if best is None or log_err < best[0]:
            best = (log_err, e)
    return best

def analyze_program_structure(puz, prog):
    """Inspect how a frontier program is structured: layers, value magnitudes, fanout, sharing."""
    regs = [None] * puz["registers"]
    for i, v in enumerate(puz["starts"]):
        regs[i] = v
    targets = set(puz["targets"])
    starts = set(puz["starts"])
    
    val_step = {v: -1 for v in starts}
    consumers = defaultdict(set)
    parents = {}
    ops = {}
    vals = []
    for t, (op, i, j, d) in enumerate(prog):
        a, b = regs[i], regs[j]
        c = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = c
        vals.append(c)
        if c not in val_step:
            val_step[c] = t
            parents[c] = (a, b)
            ops[c] = op
        consumers[a].add(c)
        consumers[b].add(c)
    
    # For each value, compute how many targets lie in its forward cone!
    target_reach = {}
    for v in reversed(vals):
        s = set()
        if v in targets:
            s.add(v)
        for u in consumers[v]:
            if u in target_reach:
                s |= target_reach[u]
        target_reach[v] = s
    
    # Compute private cone size of each target (values whose ONLY reachable target is that target)
    priv_counts = Counter()
    shared_vals = 0
    for v in set(vals):
        r = target_reach[v]
        if len(r) == 1:
            t = next(iter(r))
            priv_counts[t] += 1
        elif len(r) >= 2:
            shared_vals += 1
    
    # Bit-length distribution of shared vs private non-target values
    shared_bits = [v.bit_length() for v in set(vals) if len(target_reach[v]) >= 2]
    priv_non_t_bits = [v.bit_length() for v in set(vals) if len(target_reach[v]) == 1 and v not in targets]
    
    # Fanout distribution
    high_fanout = sorted([(len(consumers[v]), len(target_reach.get(v, set())), v, ops.get(v, "S")) for v in set(vals) | starts], reverse=True)[:12]
    
    return {
        "len": len(prog),
        "shared_vals": shared_vals,
        "priv_total": sum(priv_counts.values()),
        "avg_priv_per_target": sum(priv_counts.values()) / max(len(targets), 1),
        "shared_bits_med": statistics.median(shared_bits) if shared_bits else 0,
        "shared_bits_max": max(shared_bits) if shared_bits else 0,
        "priv_bits_med": statistics.median(priv_non_t_bits) if priv_non_t_bits else 0,
        "high_fanout": high_fanout,
    }

def main():
    practice = load_puzzles(PRACTICE_PUZZLES, is_practice=True)
    official = load_puzzles(OFFICIAL_PUZZLES, is_practice=False)
    sub = load_sub(FRONTIER_SUB)
    with open(PROFILE_PATH) as f:
        prof = {r["id"]: r for r in json.load(f)}
    
    print("=== 1. REVERSE-ENGINEERING PRACTICE PUZZLE GENERATORS ===")
    by_fam = defaultdict(list)
    for pid, p in practice.items():
        by_fam[p["family"]].append(p)
        
    for fam in ["independent", "mixed", "shared", "multiplicative", "tiny"]:
        print(f"\n--- FAMILY: {fam} (sample 2 puzzles) ---")
        for p in by_fam[fam][:2]:
            ts = sorted(p["targets"])
            diffs = [ts[i+1] - ts[i] for i in range(len(ts)-1)]
            print(f"  {p['id']} tier={p['design_tier']} starts={p['starts']} vlim={p['value_limit']} (bits={p['value_limit'].bit_length()}) m={len(ts)}")
            print(f"    target bits: {[t.bit_length() for t in ts]}")
            print(f"    first 8 targets: {ts[:8]}")
            print(f"    last  4 targets: {ts[-4:]}")
            # Check small prime factors of targets
            sm_gcds = [math.gcd(ts[i], ts[j]) for i in range(len(ts)) for j in range(i+1, len(ts))]
            top_gcds = sorted(set(g for g in sm_gcds if g > 100), reverse=True)[:8]
            print(f"    top pairwise GCDs (>100): {top_gcds}")
            acd = test_acd_cf(ts)
            print(f"    CF-ACD hits (near, B, max_rem, max_q): {acd}")
            if len(ts) >= 5:
                rel = test_lll_linear_relation(ts[:6])
                print(f"    LLL 6-target lin rel: c={rel[0] if rel else None}, rem={rel[1] if rel else None}, rel_err={rel[2] if rel else None:.2e}" if rel else "    LLL: none")
                ml = test_mult_lattice(ts)
                print(f"    LLL mult-lattice err: {ml}")

    print("\n=== 2. STATISTICAL NULL-TEST: DO 'INDEPENDENT' OFFICIAL PUZZLES HAVE ANY HIDDEN STRUCTURE? ===")
    # Compare 30 official 'independent' puzzles vs 30 truly random synthetic puzzles with identical (m, min_t, max_t)
    ind_ids = [pid for pid, r in sorted(prof.items()) if r["fam"] == "independent" and r["log_max"] > 45][:30]
    rng = random.Random(42)
    
    real_lll_err = []
    rand_lll_err = []
    real_mult_err = []
    rand_mult_err = []
    real_mod_p = Counter()
    real_acd_cnt = 0
    rand_acd_cnt = 0
    real_max_gcd = []
    rand_max_gcd = []
    real_smooth_cnt = 0
    rand_smooth_cnt = 0
    
    def max_smooth_part(x):
        orig = x
        for p in (2,3,5,7,11,13,17,19,23,29,31,37,41,43,47):
            while x % p == 0:
                x //= p
        return orig // x

    for pid in ind_ids:
        ts = sorted(official[pid]["targets"])
        lo, hi = ts[0], ts[-1]
        m = len(ts)
        # synthetic uniform random in [lo, hi]
        rts = sorted(rng.randint(lo, hi) for _ in range(m))
        
        r1 = test_lll_linear_relation(ts[:6])
        r2 = test_lll_linear_relation(rts[:6])
        if r1: real_lll_err.append(math.log10(max(r1[2], 1e-30)))
        if r2: rand_lll_err.append(math.log10(max(r2[2], 1e-30)))
        
        m1 = test_mult_lattice(ts)
        m2 = test_mult_lattice(rts)
        if m1: real_mult_err.append(math.log10(max(m1[0], 1e-30)))
        if m2: rand_mult_err.append(math.log10(max(m2[0], 1e-30)))
        
        if test_acd_cf(ts): real_acd_cnt += 1
        if test_acd_cf(rts): rand_acd_cnt += 1
        
        real_max_gcd.append(max(math.gcd(ts[i], ts[j]) for i in range(m) for j in range(i+1, m)))
        rand_max_gcd.append(max(math.gcd(rts[i], rts[j]) for i in range(m) for j in range(i+1, m)))
        
        real_smooth_cnt += sum(1 for t in ts if max_smooth_part(t) > 10000)
        rand_smooth_cnt += sum(1 for t in rts if max_smooth_part(t) > 10000)
        for t in ts:
            real_mod_p[t % 2] += 1
            
    print(f"Tested {len(ind_ids)} independent puzzles (>45-bit) vs uniform random null:")
    print(f"  LLL 6-tgt log10(rel_err) : REAL med={statistics.median(real_lll_err):.2f} min={min(real_lll_err):.2f} | RAND med={statistics.median(rand_lll_err):.2f} min={min(rand_lll_err):.2f}")
    print(f"  Mult-lat  log10(err)     : REAL med={statistics.median(real_mult_err):.2f} min={min(real_mult_err):.2f} | RAND med={statistics.median(rand_mult_err):.2f} min={min(rand_mult_err):.2f}")
    print(f"  CF-ACD >=3 hits puzzles  : REAL={real_acd_cnt}/{len(ind_ids)} | RAND={rand_acd_cnt}/{len(ind_ids)}")
    print(f"  Max pairwise GCD median  : REAL={statistics.median(real_max_gcd):.1f} max={max(real_max_gcd)} | RAND={statistics.median(rand_max_gcd):.1f} max={max(rand_max_gcd)}")
    print(f"  Smooth part >10k count   : REAL={real_smooth_cnt} | RAND={rand_smooth_cnt}")
    print(f"  Parity (even vs odd)     : {dict(real_mod_p)}")

    print("\n=== 3. FRONTIER PROGRAM ANATOMY (SHARED vs PRIVATE CONES) ACROSS ALL 1,000 PUZZLES ===")
    fam_anat = defaultdict(list)
    for pid, r in prof.items():
        an = analyze_program_structure(official[pid], sub[pid])
        an["id"] = pid
        an["lb"] = r["lb"]
        fam_anat[r["fam"]].append(an)
        
    print(f"{'Family':15s} {'Cnt':>4s} {'AvgLen':>7s} {'AvgShared':>10s} {'AvgPrivTot':>10s} {'Priv/Tgt':>9s} {'ShBitsMed':>10s} {'ShBitsMax':>10s} {'PrBitsMed':>10s}")
    for fam in ["independent", "mixed", "shared", "multiplicative", "tiny"]:
        rows = fam_anat[fam]
        if not rows: continue
        print(f"{fam:15s} {len(rows):4d} {statistics.mean(x['len'] for x in rows):7.2f} "
              f"{statistics.mean(x['shared_vals'] for x in rows):10.2f} "
              f"{statistics.mean(x['priv_total'] for x in rows):10.2f} "
              f"{statistics.mean(x['avg_priv_per_target'] for x in rows):9.2f} "
              f"{statistics.mean(x['shared_bits_med'] for x in rows):10.2f} "
              f"{statistics.mean(x['shared_bits_max'] for x in rows):10.2f} "
              f"{statistics.mean(x['priv_bits_med'] for x in rows):10.2f}")

    print("\n=== 4. INSPECTING ONE FRONTIER PROGRAM IN EACH MAJOR FAMILY ===")
    for fam in ["independent", "mixed", "shared", "multiplicative"]:
        rows = sorted(fam_anat[fam], key=lambda x: -x["len"])
        rep = rows[len(rows)//4] # upper quartile
        pid = rep["id"]
        print(f"\n--- {fam.upper()} representative: {pid} (len={rep['len']}, lb={rep['lb']}, shared={rep['shared_vals']}, priv={rep['priv_total']}, priv/tgt={rep['avg_priv_per_target']:.2f}) ---")
        print(f"  starts={official[pid]['starts']}, vlim={official[pid]['value_limit']} (bits={official[pid]['value_limit'].bit_length()})")
        print(f"  Top 12 fanout values (consumers, reach_targets, value, op):")
        for c, rt, v, op in rep["high_fanout"]:
            print(f"    cons={c:2d} reach={rt:2d} bits={v.bit_length():2d} op={op} val={v}")

    print("\n=== 5. CHECKING ALL 1,000 OFFICIAL PUZZLES FOR EXACT-DIV PRODUCT HUBS & HIDDEN ALGEBRAIC PATTERNS ===")
    # Check:
    # (a) How many puzzles have targets sharing a common divisor > 1000 NOT in frontier value set?
    # (b) How many puzzles have exact LCM(Ti, Tj) <= vlim where LCM is NOT in frontier?
    # (c) How many puzzles have 2nd-order finite diffs == 0 (AP or quadratic)?
    # (d) How many puzzles have missing CF-ACD bases (B not in frontier)?
    # (e) In 'mixed', split targets into top-decade vs lower targets and inspect!
    missing_gcd_puz = 0
    missing_lcm_puz = 0
    ap_puz = 0
    missing_acd_puz = 0
    missing_acd_by_fam = Counter()
    lcm_by_fam = Counter()
    for pid, p in official.items():
        fam = prof[pid]["fam"]
        ts = sorted(p["targets"])
        vlim = p["value_limit"]
        # Get frontier value set
        regs = [None] * p["registers"]
        for i, v in enumerate(p["starts"]): regs[i] = v
        fvals = set(p["starts"])
        for op, i, j, d in sub[pid]:
            a, b = regs[i], regs[j]
            c = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
            regs[d] = c
            fvals.add(c)
        # (a) missing large gcd
        has_mgcd = False
        has_mlcm = False
        for i in range(len(ts)):
            for j in range(i+1, len(ts)):
                g = math.gcd(ts[i], ts[j])
                if g > 1000 and g not in fvals:
                    has_mgcd = True
                l = (ts[i] // g) * ts[j]
                if l <= vlim and l != ts[j] and l not in fvals:
                    has_mlcm = True
        if has_mgcd: missing_gcd_puz += 1
        if has_mlcm:
            missing_lcm_puz += 1
            lcm_by_fam[fam] += 1
        # (c) AP of length >= 3
        tset = set(ts)
        has_ap = False
        for i in range(len(ts)):
            for j in range(i+1, len(ts)):
                if 2 * ts[j] - ts[i] in tset:
                    has_ap = True
                    break
            if has_ap: break
        if has_ap: ap_puz += 1
        # (d) missing ACD
        acds = test_acd_cf(ts)
        if acds and any(B not in fvals for _, B, _, _ in acds):
            missing_acd_puz += 1
            missing_acd_by_fam[fam] += 1
            
    print(f"Missing pairwise GCD>1000 not in frontier: {missing_gcd_puz}/1000")
    print(f"Missing exact LCM(Ti,Tj)<=vlim not in frontier: {missing_lcm_puz}/1000 | by fam: {dict(lcm_by_fam)}")
    print(f"Contains 3-term exact arithmetic progression: {ap_puz}/1000")
    print(f"Missing CF-ACD base (>=3 targets) not in frontier: {missing_acd_puz}/1000 | by fam: {dict(missing_acd_by_fam)}")

if __name__ == "__main__":
    main()
