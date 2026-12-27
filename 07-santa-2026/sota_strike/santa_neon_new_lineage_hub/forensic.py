import csv, json, math, os, sys, collections
from math import gcd

PUZ_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
PRAC_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv"
SUB_PATH = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
STARTS_PATH = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\vendor\slow_cooling\starts.csv"
OUT_DIR = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_new_lineage_hub"

def replay_stats(starts, targets, limit, prog):
    reg = list(starts) + [None] * (48 - len(starts))
    # track value -> (step_idx, op, val_a, val_b)
    val_step = {v: -1 for v in starts}
    steps = []
    # live register tracking via backward liveness on instructions
    n = len(prog)
    # replay to get value per step and operands as values
    written_vals = []
    op_counts = collections.Counter()
    target_set = set(targets)
    start_set = set(starts)
    target_first_step = {}
    for s in starts:
        if s in target_set:
            target_first_step[s] = -1
    reg_val_id = list(range(len(starts))) + [None] * (48 - len(starts))
    # each written instruction creates a unique node id = len(starts) + step
    reads = []
    writes = []
    for idx, (op, i, j, d) in enumerate(prog):
        a, b = reg[i], reg[j]
        ida, idb = reg_val_id[i], reg_val_id[j]
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        else: v = a // b
        op_counts[op] += 1
        reads.append((ida, idb))
        nid = len(starts) + idx
        writes.append(nid)
        reg[d] = v
        reg_val_id[d] = nid
        written_vals.append((v, op, a, b))
        if v in target_set and v not in target_first_step:
            target_first_step[v] = idx
    # backward liveness
    last_use = {}
    for idx, (ida, idb) in enumerate(reads):
        last_use[ida] = idx
        last_use[idb] = idx
    live = set(i for i in range(len(starts)) if i in last_use)
    peak_live = len(live)
    steps_at_48 = 0
    for idx in range(n):
        ida, idb = reads[idx]
        # before write: if last use of ida/idb, they can be overwritten by d
        if last_use.get(ida) == idx:
            live.discard(ida)
        if last_use.get(idb) == idx:
            live.discard(idb)
        nid = writes[idx]
        if nid in last_use:
            live.add(nid)
        # actual peak is live BEFORE killing + 1 if neither dies, wait:
        # at step idx, registers holding live values before step = live_before;
        # after reading ida, idb, if either dies its reg can be reused for nid.
        # So regs needed during step idx = max(live_before, len(live_after))
    # Let's compute exact live regs needed per step:
    live = set(i for i in range(len(starts)) if i in last_use)
    peak_live = len(live)
    steps_at_48 = 0
    for idx in range(n):
        ida, idb = reads[idx]
        need_during = len(live)
        die_a = (last_use.get(ida) == idx)
        die_b = (last_use.get(idb) == idx)
        if not die_a and not die_b:
            need_during = len(live) + 1
        if need_during > peak_live:
            peak_live = need_during
        if need_during >= 48:
            steps_at_48 += 1
        if die_a: live.discard(ida)
        if die_b: live.discard(idb)
        nid = writes[idx]
        if nid in last_use:
            live.add(nid)
    # Also compute fanout of each written value, bit distribution, private cone sizes
    vals = [w[0] for w in written_vals]
    # node fanout
    fanout = collections.Counter()
    for ida, idb in reads:
        fanout[ida] += 1
        if idb != ida:
            fanout[idb] += 1
    # count how many targets appear in first half vs second half
    t_steps = sorted(v for v in target_first_step.values() if v >= 0)
    first_t_frac = t_steps[0] / n if (n > 0 and t_steps) else 0.0
    med_t_frac = t_steps[len(t_steps)//2] / n if (n > 0 and t_steps) else 0.0
    # bit bands of non-target helpers
    helper_bits = []
    shared_mid_helpers = 0  # fanout >= 2 and bits >= 15
    for idx, (v, op, a, b) in enumerate(written_vals):
        nid = len(starts) + idx
        if v not in target_set:
            bl = v.bit_length()
            helper_bits.append((bl, fanout[nid]))
            if bl >= 15 and fanout[nid] >= 2:
                shared_mid_helpers += 1
    return {
        "n": n,
        "peak_live": peak_live,
        "steps_at_48": steps_at_48,
        "ops": dict(op_counts),
        "first_t_frac": first_t_frac,
        "med_t_frac": med_t_frac,
        "shared_mid_helpers": shared_mid_helpers,
        "n_helpers": len(helper_bits),
        "max_helper_fanout": max((f for _, f in helper_bits), default=0),
        "n_distinct": len(set(vals)),
    }

def structural_features(starts, targets, limit):
    ts = sorted(set(targets) - set(starts))
    n_t = len(ts)
    if n_t == 0:
        return {}
    bits = [t.bit_length() for t in ts]
    max_b = max(bits)
    min_b = min(bits)
    med_b = bits[n_t // 2]
    # pairwise min diff and count of diffs < 2^16
    min_diff = min(ts[i+1] - ts[i] for i in range(n_t - 1)) if n_t > 1 else 0
    small_diffs_16 = sum(1 for i in range(n_t - 1) if ts[i+1] - ts[i] < (1 << 16))
    small_diffs_20 = sum(1 for i in range(n_t - 1) if ts[i+1] - ts[i] < (1 << 20))
    # pairwise max gcd bits (sample if needed, n_t <= 35 so all pairs is <= 600)
    max_gcd_b = 0
    gcd_gt12 = 0
    for i in range(n_t):
        for j in range(i+1, n_t):
            g = gcd(ts[i], ts[j])
            gb = g.bit_length()
            if gb > max_gcd_b: max_gcd_b = gb
            if gb >= 12: gcd_gt12 += 1
    # check ratios near small integers
    near_mult_pairs = 0
    for i in range(n_t):
        ti = ts[i]
        for j in range(i+1, n_t):
            tj = ts[j]
            q = (tj + ti // 2) // ti
            if 1 <= q <= 64 and abs(tj - q * ti) < (1 << 16):
                near_mult_pairs += 1
    # overall gcd
    g_all = ts[0]
    for t in ts[1:]: g_all = gcd(g_all, t)
    # ratio span
    span_bits = (ts[-1] - ts[0]).bit_length() if n_t > 1 else 0
    # estimate family based on practice_puzzles heuristics
    if limit <= 1000 or max_b <= 10:
        fam = "tiny"
    elif near_mult_pairs >= 10 or gcd_gt12 >= 15 or g_all > 16:
        fam = "multiplicative_or_shared"
    elif small_diffs_20 >= 3 or min_diff.bit_length() <= 24:
        fam = "shared_or_mixed"
    elif min_diff.bit_length() >= 30:
        fam = "independent_like"
    else:
        fam = "mixed_like"
    return {
        "lb": n_t,
        "n_starts": len(starts),
        "limit_bits": limit.bit_length(),
        "max_b": max_b,
        "min_b": min_b,
        "med_b": med_b,
        "min_diff_bits": min_diff.bit_length() if min_diff > 0 else 0,
        "small_diffs_16": small_diffs_16,
        "small_diffs_20": small_diffs_20,
        "max_gcd_b": max_gcd_b,
        "gcd_gt12": gcd_gt12,
        "near_mult_pairs": near_mult_pairs,
        "g_all": g_all,
        "fam_est": fam,
    }

# Load practice puzzles to see exact family signatures!
print("=== PRACTICE PUZZLES FAMILY SIGNATURES ===")
prac_fams = collections.defaultdict(list)
with open(PRAC_PATH, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        s = json.loads(r["starting_values"])
        t = json.loads(r["targets"])
        L = int(r["value_limit"])
        feat = structural_features(s, t, L)
        prac_fams[r["family"]].append((r["design_tier"], feat))
for fam, items in sorted(prac_fams.items()):
    max_bs = [x[1]["max_b"] for x in items]
    mdbs = [x[1]["min_diff_bits"] for x in items]
    gbs = [x[1]["max_gcd_b"] for x in items]
    nmps = [x[1]["near_mult_pairs"] for x in items]
    sd16 = [x[1]["small_diffs_16"] for x in items]
    tiers = collections.Counter(x[0] for x in items)
    print(f"  {fam:15s} n={len(items):3d} tiers={dict(tiers)} max_b={min(max_bs)}..{max(max_bs)} "
          f"min_diff_b_med={sorted(mdbs)[len(mdbs)//2]} max_gcd_b_med={sorted(gbs)[len(gbs)//2]} "
          f"near_mult_med={sorted(nmps)[len(nmps)//2]} sd16_med={sorted(sd16)[len(sd16)//2]}")

# Load official puzzles and baseline submission
P = {}
with open(PUZ_PATH, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        P[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]))
S = {}
with open(SUB_PATH, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        S[r["id"]] = json.loads(r["program"])

starts_ids = collections.Counter()
with open(STARTS_PATH, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        starts_ids[r["id"]] += 1
print(f"\nstarts.csv covers {len(starts_ids)} puzzles, total {sum(starts_ids.values())} programs")

records = []
total_ops = 0
total_lb = 0
for pid in sorted(P):
    starts, targets, L = P[pid]
    prog = S[pid]
    rs = replay_stats(starts, targets, L, prog)
    sf = structural_features(starts, targets, L)
    rec = {"id": pid, **sf, **rs}
    rec["excess"] = rec["n"] - rec["lb"]
    rec["ops_per_target"] = rec["n"] / max(1, rec["lb"])
    rec["bits_per_op"] = (rec["med_b"] * rec["lb"]) / max(1, rec["n"])
    rec["in_starts"] = starts_ids.get(pid, 0)
    records.append(rec)
    total_ops += rec["n"]
    total_lb += rec["lb"]

print(f"\nOFFICIAL 1,000 PUZZLES: total_ops={total_ops}, total_lb={total_lb}, excess={total_ops - total_lb}")

# Breakdown by bit-width buckets
print("\n=== BY MAX TARGET BIT-WIDTH BUCKET ===")
buckets = [(0, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60)]
for lo, hi in buckets:
    sub = [r for r in records if lo <= r["max_b"] <= hi]
    if not sub: continue
    ops = sum(r["n"] for r in sub)
    lbs = sum(r["lb"] for r in sub)
    wall = sum(1 for r in sub if r["peak_live"] >= 48)
    print(f"  bits {lo:2d}..{hi:2d}: n={len(sub):3d} ops={ops:6d} avg_ops={ops/len(sub):6.1f} "
          f"avg_excess={(ops-lbs)/len(sub):6.1f} avg_ops/T={ops/max(1,lbs):.2f} wall48={wall:3d}")

# Breakdown by estimated family
print("\n=== BY ESTIMATED STRUCTURAL FAMILY ===")
by_f = collections.defaultdict(list)
for r in records:
    by_f[r["fam_est"]].append(r)
for fam, sub in sorted(by_f.items(), key=lambda kv: -sum(x["n"] for x in kv[1])):
    ops = sum(r["n"] for r in sub)
    lbs = sum(r["lb"] for r in sub)
    wall = sum(1 for r in sub if r["peak_live"] >= 48)
    smh = sum(r["shared_mid_helpers"] for r in sub) / len(sub)
    print(f"  {fam:25s}: n={len(sub):3d} ops={ops:6d} avg_ops={ops/len(sub):6.1f} "
          f"ops/T={ops/max(1,lbs):.2f} wall48={wall:3d} avg_shared_mid={smh:.1f}")

# Breakdown by length buckets
print("\n=== BY PROGRAM LENGTH BUCKET ===")
for lo, hi in [(0, 50), (51, 100), (101, 150), (151, 200), (201, 250), (251, 400)]:
    sub = [r for r in records if lo <= r["n"] <= hi]
    if not sub: continue
    ops = sum(r["n"] for r in sub)
    wall = sum(1 for r in sub if r["peak_live"] >= 48)
    print(f"  len {lo:3d}..{hi:3d}: n={len(sub):3d} ops={ops:6d} avg_bits={sum(r['max_b'] for r in sub)/len(sub):5.1f} "
          f"wall48={wall:3d} ({100*wall/len(sub):4.1f}%) avg_first_t={sum(r['first_t_frac'] for r in sub)/len(sub):.2f} "
          f"avg_shared_mid={sum(r['shared_mid_helpers'] for r in sub)/len(sub):.1f}")

# Top 30 longest / highest excess puzzles
print("\n=== TOP 30 HIGHEST-EXCESS PUZZLES ===")
records_by_ex = sorted(records, key=lambda r: -r["excess"])
for r in records_by_ex[:30]:
    print(f"  {r['id']} len={r['n']:3d} lb={r['lb']:2d} ex={r['excess']:3d} ops/T={r['ops_per_target']:.2f} "
          f"maxB={r['max_b']:2d} minB={r['min_b']:2d} Lbits={r['limit_bits']:2d} "
          f"minDiffB={r['min_diff_bits']:2d} maxGcdB={r['max_gcd_b']:2d} peak={r['peak_live']:2d}(@48:{r['steps_at_48']:2d}) "
          f"smh={r['shared_mid_helpers']:2d} st={r['in_starts']} {r['fam_est']}")

# Also check puzzles with HIGH ops/target relative to bit-width! (anomalous headroom!)
print("\n=== TOP 30 HIGHEST OPS / (LB * LOG2_TARGET) ANOMALIES (n >= 50) ===")
for r in sorted([x for x in records if x["n"] >= 50], key=lambda r: r["bits_per_op"])[:30]:
    print(f"  {r['id']} len={r['n']:3d} lb={r['lb']:2d} bits/op={r['bits_per_op']:5.2f} "
          f"maxB={r['max_b']:2d} medB={r['med_b']:2d} minDiffB={r['min_diff_bits']:2d} "
          f"maxGcdB={r['max_gcd_b']:2d} nmp={r['near_mult_pairs']:2d} peak={r['peak_live']:2d} smh={r['shared_mid_helpers']:2d} {r['fam_est']}")

# Save full forensic JSON
with open(os.path.join(OUT_DIR, "forensic_1000.json"), "w") as f:
    json.dump(records, f, indent=1)
print("\nSaved forensic_1000.json")
