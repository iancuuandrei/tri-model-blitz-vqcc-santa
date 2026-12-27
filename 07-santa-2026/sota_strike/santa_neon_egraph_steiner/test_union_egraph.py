import csv, json, collections, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

PUZZLES_CSV = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
ZIKUAN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
YESHEN_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\yeshenyue-santa\data\best_verified.csv"
MERGED_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\yeshenyue-santa\data\merged_best_v1.csv"
STARTS_CSV  = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\vendor\slow_cooling\starts.csv"

def load_puzzles():
    puzzles = {}
    with open(PUZZLES_CSV, newline="") as f:
        for row in csv.DictReader(f):
            puzzles[row["id"]] = {
                "id": row["id"],
                "starts": json.loads(row["starting_values"]),
                "targets": json.loads(row["targets"]),
                "limit": int(row["value_limit"]),
            }
    return puzzles

def load_sub(path):
    subs = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            subs[row["id"]] = json.loads(row["program"])
    return subs

def load_starts(path):
    out = collections.defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out[row["id"]].append(json.loads(row["program"]))
    return out

def eval_vals(p, prog):
    reg = [0] * 48
    for i, v in enumerate(p["starts"]):
        reg[i] = v
    vals = set(p["starts"])
    for op, i, j, k in prog:
        a, b = reg[i], reg[j]
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        elif op == "/": v = a // b
        reg[k] = v
        vals.add(v)
    return vals

def build_triples(V_list, L):
    v2i = {v: i for i, v in enumerate(V_list)}
    n = len(V_list)
    # Directed derivations: enodes[c] = list of (op, a, b)
    enodes = [[] for _ in range(n)]
    seen = [set() for _ in range(n)]
    def add_e(c, op, a, b):
        if a == c or b == c:
            return
        if op in ("+", "*") and a > b:
            a, b = b, a
        key = (op, a, b)
        if key not in seen[c]:
            seen[c].add(key)
            enodes[c].append(key)
    for i in range(n):
        a = V_list[i]
        # a / a = 1
        if 1 in v2i:
            add_e(v2i[1], "/", i, i)
        for j in range(i, n):
            b = V_list[j]
            s = a + b
            if s <= L and s in v2i:
                add_e(v2i[s], "+", i, j)
                add_e(i, "-", v2i[s], j)
                add_e(j, "-", v2i[s], i)
            p = a * b
            if p <= L and p in v2i:
                add_e(v2i[p], "*", i, j)
                add_e(i, "/", v2i[p], j)
                add_e(j, "/", v2i[p], i)
    return v2i, enodes

def solve_union_egraph_milp(p, U_set, best_known, time_limit=3.0):
    starts_set = set(p["starts"])
    targets_set = set(p["targets"])
    V_list = sorted(U_set | starts_set)
    n = len(V_list)
    v2i, enodes = build_triples(V_list, p["limit"])
    # Prune unreachable from starts
    reach = set(v2i[s] for s in starts_set)
    changed = True
    while changed:
        changed = False
        for c in range(n):
            if c in reach: continue
            for op, a, b in enodes[c]:
                if a in reach and b in reach:
                    reach.add(c)
                    changed = True
                    break
    if not all(v2i[t] in reach for t in targets_set):
        return None

    # Build MILP with lazy cycle cuts (or check reachability closure of chosen nodes!)
    # Variables: x_0..x_{n-1} (binary: node i selected), plus e_0..e_{M-1} (binary: enode selected)
    # Wait: even simpler! Every non-start selected node i must have >= 1 selected enode;
    # and if enode (op, a, b) -> c is selected, then x_a >= e and x_b >= e.
    # For acyclicity, we add topological level variables OR lazy cycle elimination cuts!
    # Lazy cycle elimination on binary x + e is SUPER fast with HiGHS!
    nonstarts = [i for i in range(n) if V_list[i] not in starts_set and i in reach]
    ns_pos = {i: idx for idx, i in enumerate(nonstarts)}
    n_ns = len(nonstarts)

    # Filter enodes to reachable
    edges = [] # (c, op, a, b)
    node_edges = [[] for _ in range(n)]
    for c in nonstarts:
        for op, a, b in enodes[c]:
            if a in reach and b in reach:
                eid = len(edges)
                edges.append((c, op, a, b))
                node_edges[c].append(eid)

    n_e = len(edges)
    # Vars: [x_0..x_{n_ns-1}, e_0..e_{n_e-1}]
    Nvar = n_ns + n_e
    c_obj = np.zeros(Nvar)
    c_obj[:n_ns] = 1.0
    integrality = np.ones(Nvar)
    lb = np.zeros(Nvar)
    ub = np.ones(Nvar)
    # Fix targets to 1
    for t in targets_set:
        if t not in starts_set:
            lb[ns_pos[v2i[t]]] = 1.0

    # Build sparse constraint matrix
    from scipy.sparse import lil_matrix, csc_matrix
    rows = []
    lbs = []
    ubs = []

    # 1. For each non-start c: sum_{eid in node_edges[c]} e_eid - x_c >= 0  (actually == x_c so at most 1 edge chosen!)
    for idx, c in enumerate(nonstarts):
        r = [(idx, -1.0)]
        for eid in node_edges[c]:
            r.append((n_ns + eid, 1.0))
        rows.append(r)
        lbs.append(0.0)
        ubs.append(0.0)

    # 2. For each edge eid=(c, op, a, b): if a is nonstart, x_a - e_eid >= 0; if b is nonstart and b!=a, x_b - e_eid >= 0
    for eid, (c, op, a, b) in enumerate(edges):
        if a in ns_pos:
            rows.append([(ns_pos[a], 1.0), (n_ns + eid, -1.0)])
            lbs.append(0.0)
            ubs.append(1.0)
        if b != a and b in ns_pos:
            rows.append([(ns_pos[b], 1.0), (n_ns + eid, -1.0)])
            lbs.append(0.0)
            ubs.append(1.0)

    # 3. Upper bound on objective: sum x_i <= best_known - 1!
    rows.append([(idx, 1.0) for idx in range(n_ns)])
    lbs.append(0.0)
    ubs.append(float(best_known - 1))

    # Iterative cycle elimination (SCC cuts on unreached subset!)
    t0 = time.time()
    for rnd in range(40):
        if time.time() - t0 > time_limit:
            return None
        M = lil_matrix((len(rows), Nvar), dtype=np.float64)
        for ri, r in enumerate(rows):
            for ci, val in r:
                M[ri, ci] = val
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(M.tocsc(), lbs, ubs),
            options={"time_limit": max(0.5, time_limit - (time.time() - t0)), "mip_rel_gap": 0.0},
        )
        if not res.success or res.x is None:
            return None
        sol = res.x
        chosen_nodes = set(i for i in range(n) if V_list[i] in starts_set)
        chosen_ns = [nonstarts[idx] for idx in range(n_ns) if sol[idx] > 0.5]
        chosen_nodes.update(chosen_ns)
        # Check closure (not just chosen edges — any valid triple among chosen_nodes!)
        have = set(v2i[s] for s in starts_set)
        changed = True
        while changed:
            changed = False
            for c in chosen_ns:
                if c in have: continue
                for op, a, b in enodes[c]:
                    if a in have and b in have:
                        have.add(c)
                        changed = True
                        break
        if all(v2i[t] in have for t in targets_set):
            # Found a valid DAG strictly smaller than best_known!!
            actual = [V_list[c] for c in have if V_list[c] not in starts_set]
            return actual
        # Otherwise, the unreached subset U_bad = chosen_ns - have is a cyclic trap!
        # Every node in U_bad must have at least one edge whose BOTH inputs are OUTSIDE U_bad,
        # OR at least one node in U_bad is not selected!
        # Stronger cut: sum_{c in U_bad} sum_{eid=(c,a,b): a not in U_bad and b not in U_bad} e_eid >= (sum_{c in U_bad} x_c) - (|U_bad| - 1)
        # Wait: even simpler valid cut for ANY cyclic component S = U_bad:
        # At least one node in S must have its chosen edge NOT using any node in S, OR not all nodes in S are chosen:
        # Wait: if all nodes in S are chosen (sum_{c in S} x_c == |S|), then at least one c in S must have an edge with BOTH a, b NOT in S!
        # So: sum_{c in S} sum_{eid in external(c, S)} e_eid >= sum_{c in S} x_c - (|S| - 1)
        # Wait: that requires >= 1 external edge if ALL of S is chosen. Even stronger: for EVERY minimal cycle C of chosen edges!
        # Find actual directed cycles in chosen edges
        chosen_edge_of = {}
        for eid in range(n_e):
            if sol[n_ns + eid] > 0.5:
                chosen_edge_of[edges[eid][0]] = eid
        U_bad = set(chosen_ns) - have
        # Add cut for U_bad (if all nodes of U_bad are chosen, >= 1 edge must enter from outside U_bad)
        r = []
        for c in U_bad:
            r.append((ns_pos[c], -1.0))
            for eid in node_edges[c]:
                _, _, a, b = edges[eid]
                if a not in U_bad and b not in U_bad:
                    r.append((n_ns + eid, 1.0))
        rows.append(r)
        lbs.append(float(-(len(U_bad) - 1)))
        ubs.append(float(len(U_bad) + n_e))
        # Also find small cycles in chosen_edge_of restricted to U_bad and cut them!
        vis = {}
        for start_c in list(U_bad):
            if start_c in vis: continue
            path = []
            pos_in_path = {}
            cur = start_c
            while cur in U_bad and cur not in vis:
                pos_in_path[cur] = len(path)
                path.append(cur)
                vis[cur] = 1
                eid = chosen_edge_of.get(cur)
                if eid is None: break
                _, _, a, b = edges[eid]
                nxt = a if a in U_bad else (b if b in U_bad else -1)
                if nxt in pos_in_path:
                    cyc = path[pos_in_path[nxt]:]
                    rc = []
                    for c2 in cyc:
                        rc.append((ns_pos[c2], -1.0))
                        for eid2 in node_edges[c2]:
                            _, _, a2, b2 = edges[eid2]
                            if a2 not in cyc and b2 not in cyc:
                                rc.append((n_ns + eid2, 1.0))
                    rows.append(rc)
                    lbs.append(float(-(len(cyc) - 1)))
                    ubs.append(float(len(cyc) + n_e))
                    break
                cur = nxt
    return None

puzzles = load_puzzles()
z = load_sub(ZIKUAN_CSV)
y = load_sub(YESHEN_CSV)
m = load_sub(MERGED_CSV)
s = load_starts(STARTS_CSV)

total_saved = 0
hits = []
tested = 0
for pid, p in puzzles.items():
    progs = [z[pid], y[pid], m[pid]] + s.get(pid, [])
    vsets = [eval_vals(p, pr) for pr in progs]
    uniq = set(frozenset(vs) for vs in vsets)
    if len(uniq) <= 1:
        continue
    best_known = min(len(pr) for pr in progs)
    U = set().union(*vsets)
    tested += 1
    res = solve_union_egraph_milp(p, U, best_known, time_limit=2.0)
    if res is not None:
        gain = best_known - len(res)
        total_saved += gain
        hits.append((pid, len(z[pid]), best_known, len(res), gain))
        print(f"HIT {pid}: zikuan={len(z[pid])}, min_lineage={best_known}, union_egraph={len(res)} (save {gain} over min_lineage, {len(z[pid])-len(res)} over zikuan)!", flush=True)

print(f"\nDone! Tested {tested} multi-lineage puzzles. Hits: {len(hits)}, total saved over min_lineage: {total_saved}")
