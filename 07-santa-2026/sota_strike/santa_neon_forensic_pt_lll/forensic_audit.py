import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from fractions import Fraction

OFFICIAL_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
PRACTICE_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv"
FRONTIER_SUB = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"

def load_puzzles(path, is_practice=False):
    puzzles = {}
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            pid = row["id"]
            starts = json.loads(row["starting_values"])
            targets = json.loads(row["targets"])
            vlim = int(row["value_limit"])
            regs = int(row["registers"])
            d = {
                "id": pid,
                "starts": starts,
                "targets": targets,
                "value_limit": vlim,
                "registers": regs,
            }
            if is_practice:
                d["family"] = row["family"]
                d["design_tier"] = row["design_tier"]
                d["lower_bound"] = int(row["lower_bound"])
            else:
                s_set = set(starts)
                d["lower_bound"] = sum(1 for t in targets if t not in s_set)
            puzzles[pid] = d
    return puzzles

def load_submission(path):
    subs = {}
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            subs[row["id"]] = json.loads(row["program"])
    return subs

def replay_and_analyze(puz, prog):
    regs = [None] * puz["registers"]
    for i, v in enumerate(puz["starts"]):
        regs[i] = v
    target_set = set(puz["targets"])
    start_set = set(puz["starts"])
    
    # Track SSA values and liveness
    val_to_step = {v: -1 for v in puz["starts"]}
    step_vals = []
    step_ops = []
    step_parents = []
    op_counts = Counter()
    target_op_counts = Counter()
    dup_count = 0
    
    # Exact register liveness from actual program
    # For each instruction t, reads reg i, reg j, writes reg d
    # Also compute value-level backward liveness (minimal live values for this exact order)
    n = len(prog)
    reads = []
    writes = []
    for t, (op, i, j, d) in enumerate(prog):
        a = regs[i]
        b = regs[j]
        if op == "+":
            c = a + b
        elif op == "-":
            c = a - b
        elif op == "*":
            c = a * b
        elif op == "/":
            c = a // b
        else:
            raise ValueError(op)
        regs[d] = c
        op_counts[op] += 1
        if c in target_set:
            target_op_counts[op] += 1
        if c in val_to_step:
            dup_count += 1
        else:
            val_to_step[c] = t
        step_vals.append(c)
        step_ops.append(op)
        step_parents.append((a, b))
        reads.append((i, j))
        writes.append(d)

    # Backward liveness on registers as written
    live_regs = set()
    peak_live_regs = 0
    steps_at_48 = 0
    for t in range(n - 1, -1, -1):
        i, j = reads[t]
        d = writes[t]
        # After step t, live_regs are needed. Before step t:
        # d is overwritten, so remove d, then add i and j
        # Wait: at step t, we need live_regs_after \ {d} U {i, j} + output d simultaneously?
        # Standard rule: before executing step t, operands i, j and all values live after t (except d if d wasn't read) must be in registers.
        # At step t, d is written into a register (which can overwrite i or j if they die at t).
        # So the number of occupied registers at step t is max(|live_before|, |live_after|).
        if d in live_regs:
            live_regs.discard(d)
        live_regs.add(i)
        live_regs.add(j)
        if len(live_regs) > peak_live_regs:
            peak_live_regs = len(live_regs)
        if len(live_regs) >= 48:
            steps_at_48 += 1

    # Value-level last-use liveness in this order
    last_use = {}
    for t in range(n):
        a, b = step_parents[t]
        last_use[a] = t
        last_use[b] = t
    # Live values at each step
    live_vals = set(v for v in start_set if v in last_use)
    peak_live_vals = len(live_vals)
    val_steps_at_48 = 0
    for t in range(n):
        c = step_vals[t]
        # free values whose last_use == t (after reading them, before or at writing c)
        # Wait: in Elf Calc, dst can equal src1 or src2! So a value with last_use == t can be overwritten by c!
        a, b = step_parents[t]
        if last_use.get(a, -1) == t:
            live_vals.discard(a)
        if last_use.get(b, -1) == t:
            live_vals.discard(b)
        if c in last_use: # only needs to stay live if used later; if target-only, needs 1 temp slot during write
            live_vals.add(c)
            cur = len(live_vals)
        else:
            cur = len(live_vals) + 1
        if cur > peak_live_vals:
            peak_live_vals = cur
        if cur >= 48:
            val_steps_at_48 += 1

    # Also check how many steps until first target is hit
    first_target_step = next((t for t, v in enumerate(step_vals) if v in target_set), n)

    return {
        "len": n,
        "op_counts": op_counts,
        "target_op_counts": target_op_counts,
        "dup_count": dup_count,
        "peak_live_regs": peak_live_regs,
        "peak_live_vals": peak_live_vals,
        "steps_at_48": val_steps_at_48,
        "first_target_step": first_target_step,
        "values": set(step_vals) | start_set,
        "step_vals": step_vals,
        "step_ops": step_ops,
        "step_parents": step_parents,
    }

def puzzle_features(p):
    starts = p["starts"]
    targets = sorted(p["targets"])
    vlim = p["value_limit"]
    m = len(targets)
    t_min, t_max = targets[0], targets[-1]
    log_min = math.log2(max(t_min, 1))
    log_max = math.log2(max(t_max, 1))
    log_span = log_max - log_min
    log_vlim = math.log2(max(vlim, 1))
    
    # Consecutive diffs
    diffs = [targets[i+1] - targets[i] for i in range(m - 1)]
    min_diffs = []
    if m >= 2:
        for i in range(m):
            d = float("inf")
            if i > 0: d = min(d, targets[i] - targets[i-1])
            if i < m - 1: d = min(d, targets[i+1] - targets[i])
            min_diffs.append(d)
    med_min_diff = statistics.median(min_diffs) if min_diffs else t_max
    med_min_diff_bits = math.log2(max(med_min_diff, 1))
    small_diff_frac = sum(1 for d in min_diffs if d <= 10000) / max(m, 1)
    rel_diff_small = sum(1 for i in range(m - 1) if (targets[i+1] - targets[i]) / max(targets[i], 1) < 1e-4) / max(m - 1, 1)
    
    # Pairwise GCDs and LCM <= vlim
    gcd_gt_100 = 0
    gcd_gt_10000 = 0
    lcm_le_vlim = 0
    near_mult_pairs = 0
    exact_div_pairs = 0
    for i in range(m):
        ti = targets[i]
        for j in range(i + 1, m):
            tj = targets[j]
            g = math.gcd(ti, tj)
            if g > 100: gcd_gt_100 += 1
            if g > 10000: gcd_gt_10000 += 1
            if tj % ti == 0:
                exact_div_pairs += 1
            if (ti // g) * tj <= vlim:
                lcm_le_vlim += 1
            # Check if tj / ti is close to an integer <= 100
            q = round(tj / ti)
            if 1 <= q <= 100:
                err = abs(tj - q * ti)
                if err <= max(1000, tj * 1e-6):
                    near_mult_pairs += 1
                    
    # Also check how many targets are near-multiples of each other with rational p/q (p,q <= 20)
    sum_log2_t = sum(math.log2(max(t, 1)) for t in targets)
    
    # Check max start
    max_start = max(starts)
    
    # Check fraction of targets in top 10x of t_max
    in_top_decade = sum(1 for t in targets if t >= t_max / 10.0) / max(m, 1)
    
    return {
        "n_starts": len(starts),
        "max_start": max_start,
        "n_targets": m,
        "lb": p["lower_bound"],
        "log_min": log_min,
        "log_max": log_max,
        "log_span": log_span,
        "log_vlim": log_vlim,
        "vlim_ratio": vlim / max(t_max, 1),
        "med_min_diff_bits": med_min_diff_bits,
        "rel_diff_gap": log_max - med_min_diff_bits,
        "small_diff_frac": small_diff_frac,
        "rel_diff_small": rel_diff_small,
        "gcd_gt_100": gcd_gt_100,
        "gcd_gt_10000": gcd_gt_10000,
        "lcm_le_vlim": lcm_le_vlim,
        "near_mult_pairs": near_mult_pairs,
        "exact_div_pairs": exact_div_pairs,
        "in_top_decade": in_top_decade,
        "sum_log2_t": sum_log2_t,
    }

def main():
    practice = load_puzzles(PRACTICE_PUZZLES, is_practice=True)
    official = load_puzzles(OFFICIAL_PUZZLES, is_practice=False)
    sub = load_submission(FRONTIER_SUB)
    
    print("=== 1. PRACTICE PUZZLE FAMILIES FEATURE PROFILE ===")
    by_fam = defaultdict(list)
    for pid, p in practice.items():
        feat = puzzle_features(p)
        feat["family"] = p["family"]
        feat["tier"] = p["design_tier"]
        by_fam[p["family"]].append(feat)
        
    for fam, rows in sorted(by_fam.items()):
        print(f"\nFamily: {fam} (n={len(rows)}, tiers={Counter(r['tier'] for r in rows)})")
        for key in ["n_starts", "max_start", "n_targets", "log_max", "log_span", "in_top_decade",
                    "vlim_ratio", "rel_diff_gap", "small_diff_frac", "rel_diff_small",
                    "gcd_gt_10000", "near_mult_pairs", "exact_div_pairs", "lcm_le_vlim"]:
            vals = [r[key] for r in rows]
            print(f"  {key:18s}: min={min(vals):8.2f} med={statistics.median(vals):8.2f} max={max(vals):8.2f}")

    # Now build a clean rule-based / nearest-prototype classifier from practice features and check LOOCV accuracy on practice!
    # Notice exact distinguishing features:
    # Let's inspect exact separations first!
    print("\n=== CHECKING EXACT SEPARATORS ON PRACTICE ===")
    for fam, rows in sorted(by_fam.items()):
        vlims = [p["value_limit"] for pid, p in practice.items() if p["family"] == fam]
        max_starts = [r["max_start"] for r in rows]
        top_dec = [r["in_top_decade"] for r in rows]
        spans = [r["log_span"] for r in rows]
        print(f"{fam:15s}: n={len(rows):3d} | vlim=[{min(vlims):.2e}, {max(vlims):.2e}] | max_start=[{min(max_starts)}, {max(max_starts)}] | log_span=[{min(spans):.2f}, {max(spans):.2f}] | top_dec=[{min(top_dec):.2f}, {max(top_dec):.2f}]")

    # Classify official puzzles using standardized kNN (k=5) on practice features!
    feat_keys = ["n_starts", "max_start", "n_targets", "log_min", "log_max", "log_span", "log_vlim",
                 "in_top_decade", "rel_diff_gap", "small_diff_frac", "rel_diff_small",
                 "gcd_gt_100", "gcd_gt_10000", "near_mult_pairs", "exact_div_pairs", "lcm_le_vlim"]
    
    # Transform skewed features with log1p
    def feat_vec(f):
        return [
            f["n_starts"],
            math.log1p(f["max_start"]),
            f["n_targets"],
            f["log_min"],
            f["log_max"],
            f["log_span"],
            f["log_vlim"],
            f["in_top_decade"] * 10.0,
            f["rel_diff_gap"],
            f["small_diff_frac"] * 10.0,
            f["rel_diff_small"] * 10.0,
            math.log1p(f["gcd_gt_100"]),
            math.log1p(f["gcd_gt_10000"]),
            math.log1p(f["near_mult_pairs"]),
            math.log1p(f["exact_div_pairs"]),
            math.log1p(f["lcm_le_vlim"]),
        ]
    
    p_vecs = [(pid, p["family"], feat_vec(puzzle_features(p))) for pid, p in practice.items()]
    dim = len(p_vecs[0][2])
    means = [statistics.mean(v[2][d] for v in p_vecs) for d in range(dim)]
    stds = [statistics.stdev(v[2][d] for v in p_vecs) or 1.0 for d in range(dim)]
    
    def norm(vec):
        return [(vec[d] - means[d]) / stds[d] for d in range(dim)]
    
    p_norm = [(pid, fam, norm(v)) for pid, fam, v in p_vecs]
    
    # LOOCV on practice
    correct = 0
    conf = Counter()
    for idx, (pid, fam, nv) in enumerate(p_norm):
        dists = []
        for j, (_, fam2, nv2) in enumerate(p_norm):
            if j == idx: continue
            dist = sum((nv[d] - nv2[d])**2 for d in range(dim))
            dists.append((dist, fam2))
        dists.sort()
        pred = Counter(f for _, f in dists[:7]).most_common(1)[0][0]
        if pred == fam: correct += 1
        conf[(fam, pred)] += 1
    print(f"\nPractice LOOCV 7-NN accuracy: {correct}/{len(p_norm)} = {100*correct/len(p_norm):.1f}%")
    for (t, pr), cnt in sorted(conf.items()):
        if t != pr:
            print(f"  Misclassified {t} -> {pr}: {cnt}")

    # Analyze all 1000 official puzzles + frontier submission
    print("\n=== 2. OFFICIAL 1,000 PUZZLES + FRONTIER 123,788 BREAKDOWN ===")
    off_rows = []
    total_len = 0
    total_lb = 0
    total_ops_counter = Counter()
    total_target_ops = Counter()
    for pid in sorted(official.keys()):
        p = official[pid]
        f = puzzle_features(p)
        nv = norm(feat_vec(f))
        dists = sorted((sum((nv[d] - nv2[d])**2 for d in range(dim)), fam2) for _, fam2, nv2 in p_norm)
        pred_fam = Counter(fm for _, fm in dists[:7]).most_common(1)[0][0]
        # Override tiny if vlim <= 10000 or max_target <= 5000? Let's check practice tiny max!
        prog_info = replay_and_analyze(p, sub[pid])
        total_len += prog_info["len"]
        total_lb += p["lower_bound"]
        total_ops_counter += prog_info["op_counts"]
        total_target_ops += prog_info["target_op_counts"]
        off_rows.append({
            "id": pid,
            "fam": pred_fam,
            "feat": f,
            "prog": prog_info,
        })

    print(f"Total frontier instructions: {total_len} | Total LB: {total_lb} | Total excess: {total_len - total_lb}")
    print(f"Overall op counts: {dict(total_ops_counter)}")
    print(f"Target-producing op counts: {dict(total_target_ops)}")
    
    # Breakdown by inferred family
    off_by_fam = defaultdict(list)
    for r in off_rows:
        off_by_fam[r["fam"]].append(r)
        
    print(f"\n{'Family':15s} {'Cnt':>4s} {'TotalOps':>9s} {'TotalLB':>8s} {'Excess':>8s} {'AvgLen':>7s} {'Ops/Tgt':>8s} {'Bits/Op':>8s} {'Peak>=48':>9s} {'AvgPeak':>8s} {'Avg1stTgt':>9s} {'DivOps%':>8s}")
    for fam in ["independent", "mixed", "shared", "multiplicative", "tiny"]:
        rows = off_by_fam[fam]
        if not rows: continue
        cnt = len(rows)
        tot_ops = sum(r["prog"]["len"] for r in rows)
        tot_lb = sum(r["feat"]["lb"] for r in rows)
        tot_exc = tot_ops - tot_lb
        avg_len = tot_ops / cnt
        ops_per_tgt = tot_ops / max(tot_lb, 1)
        tot_bits = sum(r["feat"]["sum_log2_t"] for r in rows)
        bits_per_op = tot_bits / max(tot_ops, 1)
        at_48 = sum(1 for r in rows if r["prog"]["peak_live_vals"] >= 48)
        avg_peak = statistics.mean(r["prog"]["peak_live_vals"] for r in rows)
        avg_1st = statistics.mean(r["prog"]["first_target_step"] for r in rows)
        div_ops = sum(r["prog"]["op_counts"]["/"] for r in rows)
        print(f"{fam:15s} {cnt:4d} {tot_ops:9d} {tot_lb:8d} {tot_exc:8d} {avg_len:7.2f} {ops_per_tgt:8.2f} {bits_per_op:8.2f} {at_48:4d}/{cnt:<4d} {avg_peak:8.2f} {avg_1st:9.2f} {100*div_ops/tot_ops:7.2f}%")

    # Also check Shannon / DAG information-theoretic lower bound for EVERY puzzle!
    print("\n=== 3. INFORMATION-THEORETIC (COUNTING) LOWER BOUND vs FRONTIER BY FAMILY ===")
    # For a DAG of size L over k_0 starts, number of distinct ordered value sets <= prod_{t=1..L} (3.5 * (k_0+t-1)^2) / L! ?
    # Wait: let's compute exact log2(#programs of length L with <= 48 registers) vs log2(#distinct m-subsets of [1..t_max])
    # Actually, even simpler:
    # A program of length L chooses at step t: (op in 4, i in min(48, k0+t-1), j in min(48, k0+t-1)).
    # Because + and * are commutative, distinct results from R live registers <= R(R+1) + R(R-1)/2 + R(R-1) ~ 2.5 R^2 (actually div rarely exact, ~1.5 R^2 + small).
    # Plus choosing WHICH register to overwrite (only matters when R == 48, factor of 48? No, a value DAG is order-invariant up to L! if unlabelled, or if we specify which 2 of R registers combine and which 1 of R gets evicted, that's at most 2.5 R^2 * R = 2.5 R^3? No, eviction doesn't produce a target, it just maintains state — upper bound on distinct states after L steps is <= (2.5 * 48^2 * 48)^L is WAY too loose; tighter bound: a value DAG of size L has at most prod_{t=1}^L (2.5 * (k0+t-1)^2) / (L!) * (choose m target nodes from L)!!
    # Let's compute the EXACT value-DAG counting lower bound L_shannon where:
    # sum_{t=1..L} log2(2.5 * (k0 + t - 1)^2) - log2(L!) + log2(C(L, m)) >= sum_{i=1..m} log2(t_i) - log2(m!)
    # Wait: even better, without register limit, number of value-DAGs (up to isomorphism of topological sort) is <= prod_{t=1..L} (3*(k0+t-1)^2) / (L! / 2^L) ? Actually number of labeled DAGs with L non-start nodes where each node picks unordered pair + op (+,*: 2*C(n,2)+2n, -: C(n,2), /: n*(n-1) -> at most 2.5*n^2) is prod_{t=0}^{L-1} (2.5*(k0+t)^2). Because topological ordering of an L-node DAG has at least 1 ordering (and typically many, up to L!), dividing by 1 gives a STRICT upper bound on number of distinct sets of m targets, and dividing by L! is the dense-DAG approximation.
    # Let's report BOTH the conservative bound (no L! division, wait: no, unordered target set is already a subset of the L nodes, and any two nodes that don't depend on each other can be swapped, so a program with depth D has ~ (L/D)! orderings; actually for a 48-register machine, at step t there are AT MOST 48 values to choose from! So each step picks 2 of min(48, k0+t-1) values + op + 1 of 48 dst? No, dst only matters for which old value dies! Think of the L values as a sequence, at step t <= 48 values are available, and you evict one when >48. Better yet: every instruction is a tuple (op, i, j, d) in 4 * 48 * 48 * 48 = 442,368? No, d is fixed up to permutation of 48 registers! Up to register renaming, the state is a SET of <= 48 values; transitioning adds 1 of <= 2.5*48^2 values and drops 1 of 48 values (<= 2.5*48^3 = 276,480 -> 18.08 bits/step). Wait: if a value is computed and immediately NOT kept (a target!), no eviction needed -> 2.5*48^2 = 5760 -> 12.49 bits/step!
    for fam in ["independent", "mixed", "shared", "multiplicative", "tiny"]:
        rows = off_by_fam[fam]
        if not rows: continue
        # Check bits per op distribution
        bpos = [r["feat"]["sum_log2_t"] / r["prog"]["len"] for r in rows]
        # Check ops per target
        opts = [r["prog"]["len"] / r["feat"]["lb"] for r in rows]
        # Check ratio len / theoretical random-target bound (bits / 13.5 vs bits / 15.0)
        print(f"{fam:15s}: bits/op min={min(bpos):5.2f} med={statistics.median(bpos):5.2f} max={max(bpos):5.2f} | ops/tgt min={min(opts):5.2f} med={statistics.median(opts):5.2f} max={max(opts):5.2f}")

    # Top 30 highest excess / highest len puzzles
    print("\n=== 4. TOP 25 PUZZLES BY LENGTH (AND BY EXCESS OVER LB) ===")
    off_rows.sort(key=lambda r: -r["prog"]["len"])
    print(f"{'ID':12s} {'Fam':14s} {'Len':>4s} {'LB':>3s} {'Exc':>4s} {'LogMax':>6s} {'Span':>5s} {'Bits/Op':>7s} {'Peak':>4s} {'1stT':>4s} {'/ops':>4s}")
    for r in off_rows[:25]:
        f = r["feat"]
        pr = r["prog"]
        print(f"{r['id']:12s} {r['fam']:14s} {pr['len']:4d} {f['lb']:3d} {pr['len']-f['lb']:4d} {f['log_max']:6.1f} {f['log_span']:5.1f} {f['sum_log2_t']/pr['len']:7.2f} {pr['peak_live_vals']:4d} {pr['first_target_step']:4d} {pr['op_counts']['/']:4d}")

    # Save classification table for downstream scripts
    out_path = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_forensic_pt_lll\official_profile.json"
    summary = []
    for r in off_rows:
        summary.append({
            "id": r["id"],
            "fam": r["fam"],
            "len": r["prog"]["len"],
            "lb": r["feat"]["lb"],
            "excess": r["prog"]["len"] - r["feat"]["lb"],
            "peak_live_vals": r["prog"]["peak_live_vals"],
            "steps_at_48": r["prog"]["steps_at_48"],
            "first_target_step": r["prog"]["first_target_step"],
            "log_max": round(r["feat"]["log_max"], 2),
            "log_span": round(r["feat"]["log_span"], 2),
            "bits_per_op": round(r["feat"]["sum_log2_t"] / r["prog"]["len"], 3),
            "div_ops": r["prog"]["op_counts"]["/"],
            "in_top_decade": round(r["feat"]["in_top_decade"], 3),
            "lcm_le_vlim": r["feat"]["lcm_le_vlim"],
            "near_mult_pairs": r["feat"]["near_mult_pairs"],
            "gcd_gt_10000": r["feat"]["gcd_gt_10000"],
        })
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path}")

if __name__ == "__main__":
    main()
