import csv, json, collections

P = {r["id"]: (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]))
     for r in csv.DictReader(open(r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"))}
S = {r["id"]: json.loads(r["program"])
     for r in csv.DictReader(open(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"))}

def analyze_cones(pid):
    starts, targets, L = P[pid]
    prog = S[pid]
    tset = set(targets)
    reg = list(starts) + [None]*48
    reg_id = list(range(len(starts))) + [None]*48
    nodes = list(starts)
    parents = {i: None for i in range(len(starts))}
    ops = {}
    users = collections.defaultdict(set)
    for idx, (op, i, j, d) in enumerate(prog):
        a, b = reg[i], reg[j]
        ida, idb = reg_id[i], reg_id[j]
        v = a+b if op=="+" else a-b if op=="-" else a*b if op=="*" else a//b
        nid = len(starts) + idx
        reg[d] = v; reg_id[d] = nid
        nodes.append(v)
        parents[nid] = (ida, idb)
        ops[nid] = op
        users[ida].add(nid)
        users[idb].add(nid)
    # Which targets does each node reach?
    target_nids = {}
    for nid, v in enumerate(nodes):
        if v in tset and v not in target_nids:
            target_nids[v] = nid
    reach_t = {nid: set() for nid in range(len(nodes))}
    for v, nid in target_nids.items():
        reach_t[nid].add(v)
    for nid in range(len(nodes)-1, -1, -1):
        for u in users[nid]:
            reach_t[nid] |= reach_t[u]
    # Count how many nodes serve 1 target (private), 2 targets, 3..5 targets, 6+ targets
    hist = collections.Counter()
    bits_by_cov = collections.defaultdict(list)
    for nid in range(len(starts), len(nodes)):
        c = len(reach_t[nid])
        b = nodes[nid].bit_length()
        if c == 1: k = "1(priv)"
        elif c == 2: k = "2"
        elif c <= 5: k = "3..5"
        elif c <= 15: k = "6..15"
        else: k = "16+"
        hist[k] += 1
        bits_by_cov[k].append(b)
    # Private cone size per target
    priv_sizes = collections.Counter()
    for nid in range(len(starts), len(nodes)):
        if len(reach_t[nid]) == 1:
            t = next(iter(reach_t[nid]))
            priv_sizes[t] += 1
    ps = sorted(priv_sizes.values())
    print(f"=== {pid} len={len(prog)} nT={len(targets)} ===")
    for k in ["1(priv)", "2", "3..5", "6..15", "16+"]:
        bs = bits_by_cov[k]
        if bs:
            print(f"  t_cov={k:8s}: cnt={len(bs):3d} bits min/med/max={min(bs):2d}/{sorted(bs)[len(bs)//2]:2d}/{max(bs):2d}")
    print(f"  private cone sizes per target (incl target): min={ps[0]} med={ps[len(ps)//2]} max={ps[-1]} sum={sum(ps)} dist={ps}")
    # Print the full private cone of the TWO largest private-cone targets!
    worst_ts = sorted(priv_sizes.items(), key=lambda x: -x[1])[:2]
    for tv, psz in worst_ts:
        tnid = target_nids[tv]
        cone = [nid for nid in range(len(starts), len(nodes)) if reach_t[nid] == {tv}]
        print(f"  WORST TARGET {tv} ({tv.bit_length()}b), priv_cone_size={psz}:")
        for nid in cone:
            a, b = parents[nid]
            ca, cb = len(reach_t[a]), len(reach_t[b])
            print(f"    n{nid:3d} ({nodes[nid].bit_length():2d}b) = n{a:3d}({nodes[a].bit_length():2d}b,cov={ca:2d}) {ops[nid]} n{b:3d}({nodes[b].bit_length():2d}b,cov={cb:2d}) -> {nodes[nid]}")

for pid in ["scored_0183", "scored_0069", "scored_0403", "scored_0939", "scored_0428"]:
    analyze_cones(pid)
