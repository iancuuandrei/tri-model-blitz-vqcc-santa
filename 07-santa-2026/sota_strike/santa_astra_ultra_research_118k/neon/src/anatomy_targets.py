import csv, json, math, os
from collections import Counter, defaultdict

ROOT = r"D:\tri-model-blitz\03-santa-2026-elf-calc"
PARENT = os.path.join(ROOT, "sota_strike", "santa_astra_ultra_research_118k")
NEON = os.path.join(PARENT, "neon")

puzzles = {
    r["id"]: {
        "starts": json.loads(r["starting_values"]),
        "targets": json.loads(r["targets"]),
        "limit": int(r["value_limit"]),
        "K": int(r["registers"]),
    }
    for r in csv.DictReader(open(os.path.join(ROOT, "data", "official", "puzzles.csv")))
}
frontier = {
    r["id"]: json.loads(r["program"])
    for r in csv.DictReader(open(os.path.join(ROOT, "sota_strike", "santa_astra73_shared_dag_sub122k", "submission_best_frontier.csv")))
}
with open(os.path.join(PARENT, "cohort.txt")) as f:
    cohort = [l.strip() for l in f if l.strip()]


def replay(puz, prog):
    regs = [None] * puz["K"]
    rn = [None] * puz["K"]
    ts = set(puz["targets"])
    nodes = []
    for i, v in enumerate(puz["starts"]):
        regs[i] = v
        rn[i] = i
        nodes.append({"idx": i, "val": v, "op": "START", "p1": -1, "p2": -1, "step": -1, "is_target": v in ts})
    for st, (op, r1, r2, rd) in enumerate(prog):
        a, b = regs[r1], regs[r2]
        p1, p2 = rn[r1], rn[r2]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        idx = len(nodes)
        nodes.append({"idx": idx, "val": v, "op": op, "p1": p1, "p2": p2, "step": st, "is_target": v in ts})
        regs[rd] = v
        rn[rd] = idx
    consumers = defaultdict(list)
    for nd in nodes:
        if nd["op"] != "START":
            consumers[nd["p1"]].append(nd["idx"])
            if nd["p2"] != nd["p1"]:
                consumers[nd["p2"]].append(nd["idx"])
    return nodes, consumers


def analyze_bilinear_coupling(pid):
    puz = puzzles[pid]
    prog = frontier[pid]
    nodes, consumers = replay(puz, prog)
    Lbits = math.log2(puz["limit"])
    s = len(puz["starts"])

    # Partition nodes into:
    # - targets (first occurrence)
    # - private (non-target, fanout == 1)
    # - shared (fanout >= 2 or target with fanout >= 1)
    first_t = {}
    for nd in nodes:
        if nd["is_target"] and nd["val"] not in first_t:
            first_t[nd["val"]] = nd["idx"]
    target_idxs = set(first_t.values())

    # For each target, recursively expand private-only nodes to express target as an expression of shared/start nodes!
    def expr_of(idx, root=False):
        nd = nodes[idx]
        if not root and (nd["op"] == "START" or nd["is_target"] or len(consumers[idx]) >= 2):
            return f"N{idx}({math.log2(nd['val']):.0f}b)", 0, [idx]
        if nd["op"] == "START":
            return f"N{idx}", 0, [idx]
        e1, c1, l1 = expr_of(nd["p1"], False)
        e2, c2, l2 = expr_of(nd["p2"], False)
        return f"({e1} {nd['op']} {e2})", 1 + c1 + c2, l1 + l2

    print(f"\n================ {pid} (m={len(puz['targets'])}, Lbits={Lbits:.1f}, len={len(prog)}) ================")
    priv_costs = Counter()
    all_leaves = Counter()
    for tidx in sorted(target_idxs):
        ex, cost, leaves = expr_of(tidx, root=True)
        priv_costs[cost] += 1
        for lv in set(leaves):
            all_leaves[lv] += 1
        if pid in ("scored_0098", "scored_0844"):
            print(f"  T N{tidx:3d} ({math.log2(nodes[tidx]['val']):4.1f}b) priv={cost}: {ex}")
    print(f"  Private cone size histogram: {dict(sorted(priv_costs.items()))}")

    # Analyze the shared core: how many shared nodes are *, +, -, / and what is their fanout?
    shared_non_start = [nd for nd in nodes[s:] if len(consumers[nd["idx"]]) >= 2 or (nd["idx"] in target_idxs and len(consumers[nd["idx"]]) >= 1)]
    shared_ops = Counter(nd["op"] for nd in shared_non_start)
    # How many shared nodes ONLY feed other shared nodes vs feed target cones?
    direct_leaf = sum(1 for nd in shared_non_start if all_leaves[nd["idx"]] > 0)
    direct_multi_leaf = sum(1 for nd in shared_non_start if all_leaves[nd["idx"]] >= 2)
    # Check "coupled bilinear pairs": H-tier '*' nodes whose factors are within 1 additive step of each other or shared!
    h_muls = [nd for nd in nodes[s:] if nd["op"] == "*" and math.log2(nd["val"]) >= 2 * Lbits / 3]
    # Check how many H-mul factors have parent in common (i.e. a_1 = u + x, a_2 = u + y)
    fac_set = set()
    for nd in h_muls:
        fac_set.add(nd["p1"])
        fac_set.add(nd["p2"])
    # For every pair of distinct factors in fac_set, check if |val(f1) - val(f2)| is in nodes or 1-op from nodes!
    node_vals = {nd["val"] for nd in nodes}
    fac_list = sorted(fac_set)
    direct_diff_edges = 0
    direct_sum_edges = 0
    for i in range(len(fac_list)):
        for j in range(i + 1, len(fac_list)):
            v1, v2 = nodes[fac_list[i]]["val"], nodes[fac_list[j]]["val"]
            if abs(v1 - v2) in node_vals:
                direct_diff_edges += 1
            if (v1 + v2) in node_vals:
                direct_sum_edges += 1
    print(
        f"  Shared non-start={len(shared_non_start)} ops={dict(shared_ops)} | "
        f"direct_target_leaves={direct_leaf} (ge2_targets={direct_multi_leaf}) | "
        f"H_mul_factors={len(fac_list)} direct_diff_links={direct_diff_edges} direct_sum_links={direct_sum_edges}"
    )


def main():
    for pid in cohort:
        analyze_bilinear_coupling(pid)


if __name__ == "__main__":
    main()
