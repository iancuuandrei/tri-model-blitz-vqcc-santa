import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict

ROOT = r"D:\tri-model-blitz\03-santa-2026-elf-calc"
PARENT = os.path.join(ROOT, "sota_strike", "santa_astra_ultra_research_118k")
NEON = os.path.join(PARENT, "neon")

PUZZLES_CSV = os.path.join(ROOT, "data", "official", "puzzles.csv")
FRONTIER_CSV = os.path.join(ROOT, "sota_strike", "santa_astra73_shared_dag_sub122k", "submission_best_frontier.csv")
SCRATCH_CSV = os.path.join(ROOT, "sota_strike", "santa_astra73_shared_dag_sub122k", "submission_from_scratch.csv")
COHORT_TXT = os.path.join(PARENT, "cohort.txt")
PRIORITY_CSV = os.path.join(ROOT, "sota_strike", "research_fable52_santa_math", "priority_independent.csv")


def load_puzzles():
    puzzles = {}
    with open(PUZZLES_CSV, "r", newline="") as f:
        for row in csv.DictReader(f):
            puzzles[row["id"]] = {
                "id": row["id"],
                "starts": json.loads(row["starting_values"]),
                "targets": json.loads(row["targets"]),
                "limit": int(row["value_limit"]),
                "registers": int(row["registers"]),
            }
    return puzzles


def load_submission(path):
    subs = {}
    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            subs[row["id"]] = json.loads(row["program"])
    return subs


def replay_and_analyze(puz, prog):
    K = puz["registers"]
    limit = puz["limit"]
    starts = puz["starts"]
    targets = set(puz["targets"])
    regs = [None] * K
    reg_node = [None] * K
    nodes = []  # list of dicts: val, op, p1, p2, step, is_start, is_target
    produced = set()
    for i, v in enumerate(starts):
        regs[i] = v
        reg_node[i] = i
        nodes.append({
            "idx": i,
            "val": v,
            "op": "START",
            "p1": -1,
            "p2": -1,
            "step": -1,
            "is_target": v in targets,
        })
        produced.add(v)

    op_counts = Counter()
    dup_vals = 0
    for step, instr in enumerate(prog):
        op, r1, r2, rd = instr
        a = regs[r1]
        b = regs[r2]
        assert a is not None and b is not None, f"uninit reg at step {step}"
        p1 = reg_node[r1]
        p2 = reg_node[r2]
        if op == "+":
            val = a + b
        elif op == "-":
            assert a > b, f"non-positive sub {a}-{b} at step {step}"
            val = a - b
        elif op == "*":
            val = a * b
        elif op == "/":
            assert b > 0 and a % b == 0, f"non-exact div {a}/{b} at step {step}"
            val = a // b
        else:
            raise ValueError(f"bad op {op}")
        assert 1 <= val <= limit, f"out of range {val} > {limit} at step {step}"
        op_counts[op] += 1
        if val in produced:
            dup_vals += 1
        produced.add(val)
        idx = len(nodes)
        nodes.append({
            "idx": idx,
            "val": val,
            "op": op,
            "p1": p1,
            "p2": p2,
            "step": step,
            "is_target": val in targets,
        })
        regs[rd] = val
        reg_node[rd] = idx

    missing = targets - produced
    assert not missing, f"missing {len(missing)} targets"

    # Compute out-degree (number of consumers) and liveness peak
    consumers = defaultdict(list)
    for nd in nodes:
        if nd["op"] != "START":
            consumers[nd["p1"]].append(nd["idx"])
            if nd["p2"] != nd["p1"]:
                consumers[nd["p2"]].append(nd["idx"])

    # Compute true last use of each node in this schedule
    last_use = {}
    for nd in nodes:
        if nd["op"] != "START":
            st = nd["step"]
            last_use[nd["p1"]] = max(last_use.get(nd["p1"], -1), st)
            last_use[nd["p2"]] = max(last_use.get(nd["p2"], -1), st)

    # Active slots needed at each step (number of nodes live right before/after write)
    live_vals = set(i for i in range(len(starts)) if last_use.get(i, -1) >= 0)
    peak_live = len(live_vals)
    peak_regs_used = len(set(r for r in range(K) if r < len(starts)))
    used_regs = set(range(len(starts)))
    for step, instr in enumerate(prog):
        used_regs.add(instr[3])
    # Live count after step
    for step in range(len(prog)):
        idx = len(starts) + step
        # read happens before write
        peak_live = max(peak_live, len(live_vals))
        # values whose last use is this step die now
        dead = [u for u in live_vals if last_use.get(u, -1) <= step]
        for u in dead:
            live_vals.remove(u)
        if last_use.get(idx, -1) > step:
            live_vals.add(idx)
        peak_live = max(peak_live, len(live_vals))

    # Tier analysis by bit length relative to Lbits
    Lbits = math.log2(limit)
    val_bits = [math.log2(nd["val"]) for nd in nodes[len(starts):]]
    tiers = Counter()
    for b in val_bits:
        if b < Lbits / 3:
            tiers["small"] += 1
        elif b < 2 * Lbits / 3:
            tiers["mid"] += 1
        else:
            tiers["high"] += 1

    # Analyze how targets are computed (their last op, and bit sizes of operands)
    target_first_node = {}
    for nd in nodes:
        if nd["is_target"] and nd["val"] not in target_first_node:
            target_first_node[nd["val"]] = nd

    target_ops = Counter()
    target_operand_patterns = Counter()
    target_used_as_operand = 0
    for tv, nd in target_first_node.items():
        if nd["op"] == "START":
            target_ops["START"] += 1
            continue
        target_ops[nd["op"]] += 1
        v1 = nodes[nd["p1"]]["val"]
        v2 = nodes[nd["p2"]]["val"]
        b1, b2 = math.log2(v1), math.log2(v2)
        def tcat(b):
            if b < Lbits / 3:
                return "S"
            elif b < 2 * Lbits / 3:
                return "M"
            else:
                return "H"
        pair = "".join(sorted([tcat(b1), tcat(b2)]))
        target_operand_patterns[f"{nd['op']}:{pair}"] += 1
        if len(consumers[nd["idx"]]) > 0:
            target_used_as_operand += 1

    # Private cone vs shared
    private_nodes = set()
    boundary_reads = Counter()
    for tv, tnd in target_first_node.items():
        if tnd["op"] == "START":
            continue
        stack = [tnd["idx"]]
        visited = set()
        seen_boundary = set()
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            nd = nodes[u]
            if u == tnd["idx"]:
                # root target
                private_nodes.add(u)
                for p in (nd["p1"], nd["p2"]):
                    if p >= 0:
                        pnd = nodes[p]
                        if pnd["op"] != "START" and not pnd["is_target"] and len(consumers[p]) == 1:
                            stack.append(p)
                        else:
                            if pnd["op"] != "START":
                                seen_boundary.add(p)
            else:
                private_nodes.add(u)
                for p in (nd["p1"], nd["p2"]):
                    if p >= 0:
                        pnd = nodes[p]
                        if pnd["op"] != "START" and not pnd["is_target"] and len(consumers[p]) == 1:
                            stack.append(p)
                        else:
                            if pnd["op"] != "START":
                                seen_boundary.add(p)
        for b in seen_boundary:
            boundary_reads[b] += 1

    # Also check how many non-target nodes have fanout >= 2, and their bit distribution
    fanout_dist = Counter()
    shared_non_target_bits = []
    for nd in nodes[len(starts):]:
        c = len(consumers[nd["idx"]])
        fanout_dist[min(c, 5)] += 1
        if not nd["is_target"] and c >= 2:
            shared_non_target_bits.append(math.log2(nd["val"]) / Lbits)

    return {
        "len": len(prog),
        "op_counts": dict(op_counts),
        "dup_vals": dup_vals,
        "peak_live": peak_live,
        "max_reg_idx": max(used_regs),
        "tiers": dict(tiers),
        "target_ops": dict(target_ops),
        "target_operand_patterns": dict(target_operand_patterns),
        "target_used_as_operand": target_used_as_operand,
        "private_nodes": len(private_nodes),
        "shared_nodes": len(prog) - len(private_nodes),
        "R_distinct_boundary": len(boundary_reads),
        "total_boundary_reads": sum(boundary_reads.values()),
        "readers_per_R": sum(boundary_reads.values()) / max(1, len(boundary_reads)),
        "fanout_dist": dict(fanout_dist),
        "nodes": nodes,
        "consumers": consumers,
    }


def main():
    puzzles = load_puzzles()
    frontier = load_submission(FRONTIER_CSV)
    scratch = load_submission(SCRATCH_CSV)
    with open(COHORT_TXT) as f:
        cohort = [line.strip() for line in f if line.strip()]

    prio = {}
    with open(PRIORITY_CSV, "r", newline="") as f:
        for row in csv.DictReader(f):
            prio[row["id"]] = row

    # Global sanity check on all 1000 puzzles
    reg_counts = Counter(p["registers"] for p in puzzles.values())
    m_counts = Counter(len(p["targets"]) for p in puzzles.values())
    s_counts = Counter(len(p["starts"]) for p in puzzles.values())
    tot_f = sum(len(frontier[pid]) for pid in puzzles)
    tot_s = sum(len(scratch[pid]) for pid in puzzles)
    print(f"All 1000 puzzles: frontier={tot_f}, scratch={tot_s}, regs={dict(reg_counts)}")

    # Verify all 1000 frontier programs replay cleanly
    for pid, puz in puzzles.items():
        replay_and_analyze(puz, frontier[pid])
    print("All 1000 frontier programs replayed cleanly with exact strict-positive rules.")

    print("\n=== COHORT (12 puzzles) ===")
    hdr = f"{'id':<12} {'m':>2} {'s':>2} {'Lbits':>5} {'Tmin_b':>6} {'Tmax_b':>6} {'span/L':>6} {'F_len':>5} {'S_len':>5} {'peak':>4} {'priv':>4} {'shrd':>4} {'R':>3} {'rd/R':>5} {'tUsed':>5} {'LB48':>4} {'rho':>5}"
    print(hdr)
    cohort_summary = {}
    for pid in cohort:
        puz = puzzles[pid]
        fa = replay_and_analyze(puz, frontier[pid])
        sa = replay_and_analyze(puz, scratch[pid])
        ts = sorted(puz["targets"])
        Lbits = math.log2(puz["limit"])
        tmin_b = math.log2(ts[0])
        tmax_b = math.log2(ts[-1])
        span_ratio = (ts[-1] - ts[0]) / puz["limit"]
        pr = prio.get(pid, {})
        lb48 = pr.get("LB48", "-")
        rho = pr.get("rho", "-")
        print(
            f"{pid:<12} {len(ts):>2} {len(puz['starts']):>2} {Lbits:>5.1f} "
            f"{tmin_b:>6.1f} {tmax_b:>6.1f} {span_ratio:>6.2f} "
            f"{fa['len']:>5} {sa['len']:>5} {fa['peak_live']:>4} "
            f"{fa['private_nodes']:>4} {fa['shared_nodes']:>4} {fa['R_distinct_boundary']:>3} "
            f"{fa['readers_per_R']:>5.2f} {fa['target_used_as_operand']:>5} {str(lb48):>4} {str(rho):>5}"
        )
        # Analyze target differences and ratios
        diffs = [ts[i+1] - ts[i] for i in range(len(ts)-1)]
        min_diff_bits = math.log2(min(diffs)) if diffs else 0
        med_diff_bits = math.log2(sorted(diffs)[len(diffs)//2]) if diffs else 0
        # Pairwise gcds among targets
        gcds = []
        for i in range(len(ts)):
            for j in range(i+1, len(ts)):
                g = math.gcd(ts[i], ts[j])
                if g > 100:
                    gcds.append((g, i, j))
        print(
            f"   starts={puz['starts']} ops={fa['op_counts']} tiers={fa['tiers']} "
            f"top_ops={fa['target_ops']} min_diff_b={min_diff_bits:.1f} med_diff_b={med_diff_bits:.1f} big_gcds={len(gcds)}"
        )
        print(f"   top_patterns={dict(sorted(fa['target_operand_patterns'].items(), key=lambda x: -x[1])[:6])}")

        cohort_summary[pid] = {
            "m": len(ts),
            "s": len(puz["starts"]),
            "starts": puz["starts"],
            "limit": puz["limit"],
            "Lbits": round(Lbits, 3),
            "tmin_bits": round(tmin_b, 3),
            "tmax_bits": round(tmax_b, 3),
            "frontier_len": fa["len"],
            "scratch_len": sa["len"],
            "frontier_peak_live": fa["peak_live"],
            "frontier_ops": fa["op_counts"],
            "frontier_tiers": fa["tiers"],
            "frontier_private": fa["private_nodes"],
            "frontier_shared": fa["shared_nodes"],
            "frontier_R": fa["R_distinct_boundary"],
            "frontier_readers_per_R": round(fa["readers_per_R"], 4),
            "frontier_target_used_as_operand": fa["target_used_as_operand"],
            "frontier_top_ops": fa["target_ops"],
            "frontier_top_patterns": fa["target_operand_patterns"],
            "min_adj_diff_bits": round(min_diff_bits, 2),
            "med_adj_diff_bits": round(med_diff_bits, 2),
            "big_gcd_pairs_gt100": len(gcds),
            "priority_row": pr,
        }

    out_path = os.path.join(NEON, "cohort_audit.json")
    with open(out_path, "w") as f:
        json.dump(cohort_summary, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
