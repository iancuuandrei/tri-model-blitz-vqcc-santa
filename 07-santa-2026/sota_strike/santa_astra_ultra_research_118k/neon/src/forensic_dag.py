import csv
import json
import math
import os
from collections import Counter, defaultdict

ROOT = r"D:\tri-model-blitz\03-santa-2026-elf-calc"
PARENT = os.path.join(ROOT, "sota_strike", "santa_astra_ultra_research_118k")
NEON = os.path.join(PARENT, "neon")

PUZZLES_CSV = os.path.join(ROOT, "data", "official", "puzzles.csv")
FRONTIER_CSV = os.path.join(ROOT, "sota_strike", "santa_astra73_shared_dag_sub122k", "submission_best_frontier.csv")
SCRATCH_CSV = os.path.join(ROOT, "sota_strike", "santa_astra73_shared_dag_sub122k", "submission_from_scratch.csv")
COHORT_TXT = os.path.join(PARENT, "cohort.txt")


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


def replay(puz, prog):
    K = puz["registers"]
    regs = [None] * K
    reg_node = [None] * K
    targets = set(puz["targets"])
    nodes = []
    for i, v in enumerate(puz["starts"]):
        regs[i] = v
        reg_node[i] = i
        nodes.append({"idx": i, "val": v, "op": "START", "p1": -1, "p2": -1, "step": -1, "is_target": v in targets})
    for step, (op, r1, r2, rd) in enumerate(prog):
        a, b = regs[r1], regs[r2]
        p1, p2 = reg_node[r1], reg_node[r2]
        if op == "+":
            val = a + b
        elif op == "-":
            val = a - b
        elif op == "*":
            val = a * b
        else:
            val = a // b
        idx = len(nodes)
        nodes.append({"idx": idx, "val": val, "op": op, "p1": p1, "p2": p2, "step": step, "is_target": val in targets})
        regs[rd] = val
        reg_node[rd] = idx
    consumers = defaultdict(list)
    for nd in nodes:
        if nd["op"] != "START":
            consumers[nd["p1"]].append(nd["idx"])
            if nd["p2"] != nd["p1"]:
                consumers[nd["p2"]].append(nd["idx"])
    return nodes, consumers


def analyze_structure(puz, prog, label):
    nodes, consumers = replay(puz, prog)
    Lbits = math.log2(puz["limit"])
    s = len(puz["starts"])

    def tier(v):
        b = math.log2(v)
        if b < Lbits / 3:
            return "S"
        elif b < 2 * Lbits / 3:
            return "M"
        return "H"

    op_by_tier = Counter()
    mul_input_tiers = Counter()
    addsub_high_inputs = Counter()
    high_shared_ops = Counter()
    high_shared_count = 0
    mul_high_targets_reaching = []

    # Which targets depend on each node?
    target_indices = set()
    seen_t = set()
    for nd in nodes:
        if nd["is_target"] and nd["val"] not in seen_t:
            seen_t.add(nd["val"])
            target_indices.add(nd["idx"])

    # Compute ancestor sets of targets (backward reachability)
    reach_targets = [set() for _ in range(len(nodes))]
    for tidx in target_indices:
        reach_targets[tidx].add(tidx)
    for idx in range(len(nodes) - 1, -1, -1):
        nd = nodes[idx]
        if nd["op"] != "START" and reach_targets[idx]:
            reach_targets[nd["p1"]] |= reach_targets[idx]
            reach_targets[nd["p2"]] |= reach_targets[idx]

    # Multiplicative anchors: '*' nodes that produce M or H
    mul_nodes = [nd for nd in nodes[s:] if nd["op"] == "*"]
    high_mul_nodes = [nd for nd in mul_nodes if tier(nd["val"]) == "H"]
    mid_mul_nodes = [nd for nd in mul_nodes if tier(nd["val"]) == "M"]
    small_mul_nodes = [nd for nd in mul_nodes if tier(nd["val"]) == "S"]

    # Check shared factors of '*' nodes!
    factor_uses = Counter()
    for nd in mul_nodes:
        factor_uses[nd["p1"]] += 1
        if nd["p2"] != nd["p1"]:
            factor_uses[nd["p2"]] += 1

    # Check how many high-tier '*' nodes share factors
    high_factor_uses = Counter()
    for nd in high_mul_nodes:
        high_factor_uses[nd["p1"]] += 1
        if nd["p2"] != nd["p1"]:
            high_factor_uses[nd["p2"]] += 1

    # Check exact bilinear structure: how many distinct factors feed high_mul_nodes?
    # Also check additive chains in H: connected components of H nodes linked by +,-
    for nd in nodes[s:]:
        t = tier(nd["val"])
        op_by_tier[f"{t}:{nd['op']}"] += 1
        if nd["op"] == "*":
            t1, t2 = sorted([tier(nodes[nd["p1"]]["val"]), tier(nodes[nd["p2"]]["val"])])
            mul_input_tiers[f"{t}<-{t1}*{t2}"] += 1
        if t == "H" and nd["op"] in ("+", "-"):
            t1, t2 = sorted([tier(nodes[nd["p1"]]["val"]), tier(nodes[nd["p2"]]["val"])])
            addsub_high_inputs[f"{t1}{nd['op']}{t2}"] += 1
        if t == "H" and not nd["is_target"] and len(consumers[nd["idx"]]) >= 2:
            high_shared_count += 1
            high_shared_ops[nd["op"]] += 1

    # Analyze the "high additive graph": nodes in H connected by +,-
    # Express every H node as linear combination of non-(H +/- *) sources (i.e., H-mul nodes and M/S nodes)
    # Wait: if an H node is H +/- H, expand recursively to its H-mul (and M/S) leaves!
    def expand_additive(idx, memo):
        if idx in memo:
            return memo[idx]
        nd = nodes[idx]
        if nd["op"] in ("+", "-") and tier(nd["val"]) == "H":
            # expand any H child
            d = defaultdict(int)
            p1, p2 = nd["p1"], nd["p2"]
            if tier(nodes[p1]["val"]) == "H":
                for k, v in expand_additive(p1, memo).items():
                    d[k] += v
            else:
                d[p1] += 1
            sgn = 1 if nd["op"] == "+" else -1
            if tier(nodes[p2]["val"]) == "H":
                for k, v in expand_additive(p2, memo).items():
                    d[k] += sgn * v
            else:
                d[p2] += sgn
            res = {k: v for k, v in d.items() if v != 0}
        else:
            res = {idx: 1}
        memo[idx] = res
        return res

    memo = {}
    t_expansions = {}
    h_source_usage = Counter()
    t_h_sources_count = []
    t_non_h_sources_count = []
    for tidx in sorted(target_indices):
        if tier(nodes[tidx]["val"]) == "H":
            exp = expand_additive(tidx, memo)
            t_expansions[tidx] = exp
            hs = [k for k in exp if tier(nodes[k]["val"]) == "H"]
            nhs = [k for k in exp if tier(nodes[k]["val"]) != "H"]
            t_h_sources_count.append(len(hs))
            t_non_h_sources_count.append(len(nhs))
            for k in hs:
                h_source_usage[k] += 1

    # Count how many targets share the SAME H-mul source!
    shared_h_sources = sum(1 for k, c in h_source_usage.items() if c >= 2)
    max_h_source_share = max(h_source_usage.values()) if h_source_usage else 0

    # Check smooth residual / quotient-remainder structure of targets in frontier:
    # For each target, how many of its immediate operands are smooth (largest prime factor <= 1000)?
    def is_smooth(x, B=1000):
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
            while x % p == 0:
                x //= p
        d = 53
        while d <= B and d * d <= x:
            while x % d == 0:
                x //= d
            d += 2
        return x <= B

    smooth_nodes_H = sum(1 for nd in nodes[s:] if tier(nd["val"]) == "H" and is_smooth(nd["val"], 1000))
    smooth_nodes_M = sum(1 for nd in nodes[s:] if tier(nd["val"]) == "M" and is_smooth(nd["val"], 1000))
    total_H = sum(1 for nd in nodes[s:] if tier(nd["val"]) == "H")
    total_M = sum(1 for nd in nodes[s:] if tier(nd["val"]) == "M")

    # Check how many steps after birth each value lives (lifespan distribution)
    last_use = {}
    for nd in nodes[s:]:
        st = nd["step"]
        last_use[nd["p1"]] = max(last_use.get(nd["p1"], -1), st)
        last_use[nd["p2"]] = max(last_use.get(nd["p2"], -1), st)
    lifespans = {"S": [], "M": [], "H": []}
    for nd in nodes[s:]:
        lu = last_use.get(nd["idx"], nd["step"])
        lifespans[tier(nd["val"])].append(lu - nd["step"])

    # Check pairwise bit-length of target - H_mul or target +/- target
    return {
        "len": len(prog),
        "op_by_tier": dict(op_by_tier),
        "mul_counts": {"S": len(small_mul_nodes), "M": len(mid_mul_nodes), "H": len(high_mul_nodes)},
        "mul_input_tiers": dict(mul_input_tiers),
        "addsub_high_inputs": dict(addsub_high_inputs),
        "high_shared_non_target": high_shared_count,
        "high_shared_ops": dict(high_shared_ops),
        "distinct_factors_for_H_mul": len(high_factor_uses),
        "shared_factors_for_H_mul_ge2": sum(1 for c in high_factor_uses.values() if c >= 2),
        "max_H_mul_factor_reuse": max(high_factor_uses.values()) if high_factor_uses else 0,
        "distinct_H_sources_used_by_H_targets": len(h_source_usage),
        "shared_H_sources_ge2_targets": shared_h_sources,
        "max_targets_per_H_source": max_h_source_share,
        "avg_H_sources_per_H_target": round(sum(t_h_sources_count) / max(1, len(t_h_sources_count)), 2),
        "avg_nonH_terms_per_H_target": round(sum(t_non_h_sources_count) / max(1, len(t_non_h_sources_count)), 2),
        "smooth1000_H": f"{smooth_nodes_H}/{total_H}",
        "smooth1000_M": f"{smooth_nodes_M}/{total_M}",
        "median_lifespan": {k: sorted(v)[len(v)//2] if v else 0 for k, v in lifespans.items()},
        "mean_lifespan": {k: round(sum(v)/max(1,len(v)), 1) for k, v in lifespans.items()},
    }


def main():
    puzzles = load_puzzles()
    frontier = load_submission(FRONTIER_CSV)
    scratch = load_submission(SCRATCH_CSV)
    with open(COHORT_TXT) as f:
        cohort = [line.strip() for line in f if line.strip()]

    out = {}
    for pid in cohort:
        puz = puzzles[pid]
        fa = analyze_structure(puz, frontier[pid], "F")
        sa = analyze_structure(puz, scratch[pid], "S")
        out[pid] = {"frontier": fa, "scratch": sa}
        print(f"\n=== {pid} (m={len(puz['targets'])}, Lbits={math.log2(puz['limit']):.1f}) ===")
        for name, a in [("FRONTIER", fa), ("SCRATCH ", sa)]:
            print(
                f"  {name} len={a['len']:3d} | mul={a['mul_counts']} | H_mul_factors={a['distinct_factors_for_H_mul']} "
                f"(shared>=2: {a['shared_factors_for_H_mul_ge2']}, max={a['max_H_mul_factor_reuse']})"
            )
            print(
                f"           H_shared_nontarget={a['high_shared_non_target']} ({a['high_shared_ops']}) | "
                f"H_src_used={a['distinct_H_sources_used_by_H_targets']} (shared>=2: {a['shared_H_sources_ge2_targets']}, max={a['max_targets_per_H_source']}) | "
                f"avg_H_src/T={a['avg_H_sources_per_H_target']} avg_nonH/T={a['avg_nonH_terms_per_H_target']}"
            )
            print(
                f"           mul_tiers={a['mul_input_tiers']} | smooth1000 H={a['smooth1000_H']} M={a['smooth1000_M']} | "
                f"mean_life={a['mean_lifespan']}"
            )

    # Also inspect scored_0098 frontier DAG in full detail (print all H-mul nodes and how targets expand over them!)
    pid = "scored_0098"
    nodes, consumers = replay(puzzles[pid], frontier[pid])
    Lbits = math.log2(puzzles[pid]["limit"])
    print(f"\n=== DETAILED DAG TRACE OF {pid} (FRONTIER, len={len(frontier[pid])}) ===")
    for nd in nodes:
        if nd["op"] == "START":
            print(f"  N{nd['idx']:3d} START  val={nd['val']:15d} ({math.log2(nd['val']):4.1f}b) uses={len(consumers[nd['idx']])}")
        else:
            p1, p2 = nd["p1"], nd["p2"]
            tflag = " [TARGET]" if nd["is_target"] else ""
            print(
                f"  N{nd['idx']:3d} s{nd['step']:3d}: N{p1:3d} {nd['op']} N{p2:3d} = {nd['val']:15d} "
                f"({math.log2(nd['val']):4.1f}b) uses={len(consumers[nd['idx']])}{tflag}"
            )

    with open(os.path.join(NEON, "forensic_dag.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
