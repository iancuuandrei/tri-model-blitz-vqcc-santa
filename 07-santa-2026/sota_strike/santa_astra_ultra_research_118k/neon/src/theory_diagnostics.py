import csv, json, math, os, bisect, time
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
scratch = {
    r["id"]: json.loads(r["program"])
    for r in csv.DictReader(open(os.path.join(ROOT, "sota_strike", "santa_astra73_shared_dag_sub122k", "submission_from_scratch.csv")))
}
with open(os.path.join(PARENT, "cohort.txt")) as f:
    cohort = [l.strip() for l in f if l.strip()]


def primes_up_to(y):
    sieve = [True] * (y + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, int(y ** 0.5) + 1):
        if sieve[i]:
            for j in range(i * i, y + 1, i):
                sieve[j] = False
    return [i for i, ok in enumerate(sieve) if ok]


def generate_smooth_in_band(primes, lo, hi, cap=400000):
    """Generate all y-smooth numbers in [lo, hi] if count <= cap, else return None."""
    # Iterative multiplication with pruning
    # First generate all smooth <= hi up to cap
    # Better: recursive DFS
    res = []
    overflow = [False]

    def dfs(idx, val):
        if overflow[0]:
            return
        if val >= lo:
            res.append(val)
            if len(res) > cap:
                overflow[0] = True
                return
        for j in range(idx, len(primes)):
            p = primes[j]
            nv = val * p
            if nv > hi:
                break
            dfs(j, nv)

    dfs(0, 1)
    if overflow[0]:
        return None
    res.sort()
    return res


def is_y_smooth(n, primes):
    for p in primes:
        while n % p == 0:
            n //= p
        if n == 1:
            return True
    return n == 1


def nearest_smooth_search(target, primes, max_radius=50000):
    """Find exact nearest y-smooth integer to target by outward scan up to max_radius."""
    if is_y_smooth(target, primes):
        return 0, target
    for d in range(1, max_radius + 1):
        if is_y_smooth(target - d, primes):
            return d, target - d
        if is_y_smooth(target + d, primes):
            return d, target + d
    return None, None


def exact_private_dag_bound(K, d):
    """
    Rigorous upper bound on the number of distinct integers reachable by a minimal
    private d-instruction DAG over a fixed window W of size K (using +, -, *, /).
    Each step t in 1..d picks op in {+, -, *, /} (unordered for +,* -> 1/2 factor,
    ordered for -,/ -> 1 factor, total <= 3 ordered-equivalent choices per pair:
    wait: for a != b, {a+b, |a-b|, a*b, max(a,b)/min(a,b)} has at most 4 outcomes per unordered pair!
    Including a==b: {2a, a^2, 1} has 3 outcomes.
    So total outcomes per step over c_t available values is <= 2 * c_t * (c_t + 1).
    HOWEVER, in a minimal private DAG for ONE output, every internal node 1..d-1 MUST be
    used at least once!
    Let f(d, u) be an upper bound on rooted labeled private DAGs of d instructions
    where we count by working backwards from the output, or equivalently counting
    labeled DAGs where each of 1..d-1 has out-degree >= 1, divided by symmetries?
    Even simpler and 100% rigorous:
    In a minimal private DAG with d gates (numbered 1..d, gate d is output),
    every gate i in {1..d-1} has a FIRST consumer c(i) in {i+1..d}.
    Assigning to each gate i in {1..d-1} ONE slot (left or right of gate c(i)) that consumes i
    fixes d-1 of the 2d input slots!
    The remaining d+1 input slots are free to read from W (K choices) or from earlier gates (< d choices),
    so at most (K + d - 1) choices each!
    Wait: for fixed ordered sequence of gates, choosing the spanning tree of first-consumers
    is choosing for each i in 1..d-1 a parent c(i) in {i+1..d} and a slot (L/R), subject to
    no slot being chosen twice!
    Number of valid first-consumer slot assignments onto 2d slots of gates 1..d (respecting i < c(i)):
    Let dp[i][used] = ways to assign gates i..d-1 into available slots of gates i+1..d:
    At gate t going backwards from d down to 1: gate t offers 2 slots;
    Wait: let's compute the EXACT count of spanning-tree-embedded minimal private DAGs!
    """
    # Exact DP over topological order 1..d:
    # A valid minimal private DAG has d internal gates (1..d).
    # Every gate 1..d-1 must have >= 1 outgoing edge to some later gate.
    # For a fixed gate t (1..d), it has 2 input slots. Let k_t in {0,1,2} be the number
    # of its slots that are the *first* (or *last*) use of some earlier gate.
    # Better: count by LAST use! Every gate i in 1..d-1 has a UNIQUE last consumer l(i) > i,
    # and if l(i) uses i in both slots, only 1 of them needs to be marked as the unique last-use edge.
    # Wait: even simpler! Count by the number of DISTINCT gates in {1..d-1} that haven't been
    # consumed yet, going backwards from gate d down to 1:
    # Let's compute BOTH:
    # (1) Exact Catalan tree bound (where every internal node has fanout == 1):
    #     For trees: C_d * 4^d * K^(d+1) / 2^d = C_d * 2^d * K^(d+1) (for 4 ops; with +,-,* only: C_d * 1.5^d * K^(d+1))
    # (2) Rigorous ALL-DAG bound (allowing internal fanout >= 2, dividing by canonicalization or using exact inclusion-exclusion over dead nodes):
    #     Total labeled d-step sequences over K starts with <= 4 ops (2*c*(c+1) per step):
    #     No, inclusion-exclusion over subsets of {1..d-1} that are UNUSED!
    #     Let A_S = sequences where every node in S (subset of {1..d-1}) is NEVER read by any later step!
    #     By symmetry of unordered pairs, if step t cannot read nodes in S \cap {1..t-1},
    #     the number of available operands at step t is c_t(S) = K + (t - 1) - |S \cap {1..t-1}|!
    #     WAIT A SECOND! That inclusion-exclusion is EXACT AND 100% RIGOROUS for ALL DAGs!!
    #     And because isomorphic DAGs with the same set of instructions in different topological orders
    #     produce the same value, dividing by 1 (even WITHOUT dividing by topological reorderings!)
    #     Wait: if we don't divide by (d-1)!, sequences overcount by (d-1)! for trees!
    #     Let's compute the EXACT inclusion-exclusion count of ordered sequences AND divide by
    #     an exact lower bound on linear extensions? No — better: for a rooted DAG of d nodes,
    #     count ordered sequences where each step's operands are chosen from available,
    #     wait: let's compute the exact inclusion-exclusion sum over S subset {1..d-1}, AND compare
    #     with the exact Catalan tree bound AND the exact DAG-with-canonical-order bound!
    from math import comb, log2

    # 1) Catalan tree bound (all 4 ops: 4 ordered ops, commutative +,* save factor 2 => 3 ordered ops for {+,-,*}, 4 for {+,-,*,/}?
    # Wait: ordered pairs (x, y) with op in {+, -, *, /}:
    # x+y == y+x (1/2), x*y == y*x (1/2), x-y > 0 (1/2 of pairs!), x/y integer (at most 1/2 of pairs, since x >= y!).
    # SO EVERY SINGLE ONE OF THE 4 OPS ONLY NEEDS ONE DIRECTION OF AN UNORDERED PAIR {x, y}!!
    # Let's double-check that!!
    # For x != y, assume wlog x > y:
    #   +: x + y (1 outcome)
    #   -: x - y > 0 (y - x < 0 is ILLEGAL! Only 1 outcome!)
    #   *: x * y (1 outcome)
    #   /: x / y (y / x is not an integer since y < x! Only 1 outcome!)
    # For x == y:
    #   +: 2x, -: 0 (ILLEGAL!), *: x^2, /: 1 (3 outcomes <= 4!)
    # THEREFORE, EVERY UNORDERED PAIR {x, y} HAS AT MOST 4 LEGAL OUTCOMES (3 WITHOUT DIVISION)!
    # THAT'S 100% EXACT AND RIGOROUS!!
    cat = comb(2 * d, d) // (d + 1)
    # Number of unordered binary expression trees with d internal nodes and leaves in W (size K):
    # At each internal node with 2 subtrees: unordered pair of subtrees, <= 4 ops (or 3 without div).
    # Wait: Catalan C_d counts ORDERED binary trees; each internal node has 2 ordered children,
    # so dividing by 2^d gives unordered binary trees (strictly upper-bounded when subtrees are equal,
    # wait: for ordered trees, assigning unordered-pair op to an ordered pair of subtrees divides by 2
    # ONLY if we allow swapping left/right subtrees — which is exact when children are distinct,
    # and for equal children x==x there are only 3 ops <= 4, wait: in an ordered tree with equal subtrees
    # we don't divide by 2, so actually ordered trees with <= 4 ops for x>y and 0 for x<y gives
    # at most (4/2) = 2 per ordered pair of distinct values, and 3 for equal values!
    # Wait: for x != y, ordered pair (x, y) has 4 legal ops if x>y and 0 if x<y => average 2 per ordered pair!
    # For x == y, ordered pair (x, x) has 3 ops (2x, x^2, 1).
    # So total ordered-pair outputs over c values is: 4 * c*(c-1)/2 + 3*c = 2*c^2 + c!
    # For trees with d nodes over K leaves:
    # Let T_0 = K. T_d = sum_{i=0}^{d-1} (unordered pairs of trees of sizes i and d-1-i) * 4!
    T4 = [0] * (d + 1)
    T3 = [0] * (d + 1)
    T4[0] = K
    T3[0] = K
    for n in range(1, d + 1):
        s4 = 0
        s3 = 0
        for i in range(n):
            j = n - 1 - i
            if i < j:
                s4 += 4 * T4[i] * T4[j]
                s3 += 3 * T3[i] * T3[j]
            elif i == j:
                s4 += 2 * T4[i] * (T4[i] - 1) + 3 * T4[i]
                s3 += (3 * T3[i] * (T3[i] - 1)) // 2 + 2 * T3[i]
        T4[n] = s4
        T3[n] = s3

    # Now compute EXACT rigorous DAG bound (allowing internal node reuse, i.e., fanout >= 2!):
    # Every minimal rooted private DAG of d gates over K leaves has a canonical spanning tree
    # (take DFS / BFS tree from root of d nodes, which uses d-1 edges, leaving d+1 remaining inputs).
    # Each remaining input can either be a leaf in W (K choices) OR an internal node in {1..d-1} (at most d-1 choices)!
    #Wait: is that true for ALL rooted binary DAGs?!
    # YES! Proof: In ANY rooted directed acyclic graph G with d internal binary gates (each in-degree 2)
    # and 1 root (out-degree 0) where every internal gate reaches the root, there exists a spanning
    # arborescence rooted at the output covering all d internal gates (using d-1 edges).
    # Deleting the non-arborescence internal edges turns those input ports into "dag-leaf" ports,
    # giving an unordered binary tree of d internal nodes with d+1 leaf ports!
    # Each of the d+1 leaf ports either points to one of the K base values in W, OR points to one
    # of the d-1 other internal gates (in fact only strictly earlier ones, < d-1)!
    # Therefore replacing K by (K + d - 1) in the EXACT tree recurrence T4[d] is a
    # 100% RIGOROUS UPPER BOUND on ALL minimal private d-instruction DAGs (not just trees)!!
    D4 = [0] * (d + 1)
    D3 = [0] * (d + 1)
    D4[0] = K + d - 1
    D3[0] = K + d - 1
    for n in range(1, d + 1):
        s4 = 0
        s3 = 0
        for i in range(n):
            j = n - 1 - i
            if i < j:
                s4 += 4 * D4[i] * D4[j]
                s3 += 3 * D3[i] * D3[j]
            elif i == j:
                s4 += 2 * D4[i] * (D4[i] - 1) + 3 * D4[i]
                s3 += (3 * D3[i] * (D3[i] - 1)) // 2 + 2 * D3[i]
        D4[n] = s4
        D3[n] = s3

    return {
        "tree_4op_bits": round(log2(T4[d]), 3),
        "tree_3op_bits": round(log2(T3[d]), 3),
        "dag_4op_bits": round(log2(D4[d]), 3),
        "dag_3op_bits": round(log2(D3[d]), 3),
    }


def main():
    print("=== 1. EXACT PRIVATE-DAG VS TREE CAPACITY BOUND (K=48, 36, 24) ===")
    for K in [48, 36, 24]:
        print(f"\n  Persistent core K = {K}:")
        for d in [3, 4, 5, 6, 7, 8, 9, 10]:
            b = exact_private_dag_bound(K, d)
            print(
                f"    d={d:2d}: tree3={b['tree_3op_bits']:5.2f}b ({b['tree_3op_bits']/d:.2f}/op) | "
                f"tree4={b['tree_4op_bits']:5.2f}b | "
                f"ALL-DAG3={b['dag_3op_bits']:5.2f}b ({b['dag_3op_bits']/d:.2f}/op) | "
                f"ALL-DAG4={b['dag_4op_bits']:5.2f}b ({b['dag_4op_bits']/d:.2f}/op)"
            )

    print("\n=== 2. SMOOTH-RESIDUAL CHALLENGE ON ALL 12 COHORT PUZZLES ===")
    # Check nearest y-smooth numbers for y = 31 (11 primes), 61 (18 primes), 127 (31 primes), 251 (54 primes)
    # Wait: outward scan up to 50000 is fast for 40b/50b/60b! For larger gaps, also compute theoretical Dickman rho(u)
    # and sample exact nearest smooth by direct smooth-number generation for y=31, 61, 127!
    smooth_results = {}
    for pid in cohort:
        puz = puzzles[pid]
        ts = sorted(puz["targets"])
        L = puz["limit"]
        Lbits = math.log2(L)
        row = {"Lbits": round(Lbits, 2), "m": len(ts), "frontier_len": len(frontier[pid]), "by_y": {}}
        for y in [31, 61, 127, 251]:
            ps = primes_up_to(y)
            # For y=31 or 61, check if we can generate all y-smooth numbers in [T_min/2, L]
            # Wait: for y=31 at 60b, how many 31-smooth numbers <= 2^60? Let's test with cap=300000
            lo = max(1, ts[0] // 2)
            hi = min(L, int(ts[-1] * 1.1) + 1000)
            sm = None
            if y <= 61 or (y == 127 and Lbits < 45):
                sm = generate_smooth_in_band(ps, lo, hi, cap=300000)
            if sm is not None and len(sm) > 0:
                dists = []
                for t in ts:
                    idx = bisect.bisect_left(sm, t)
                    best = 10 ** 30
                    if idx < len(sm):
                        best = min(best, abs(sm[idx] - t))
                    if idx > 0:
                        best = min(best, abs(sm[idx - 1] - t))
                    dists.append(best)
                med_b = math.log2(max(1, sorted(dists)[len(dists) // 2]))
                mean_b = sum(math.log2(max(1, d)) for d in dists) / len(dists)
                min_b = math.log2(max(1, min(dists)))
                row["by_y"][y] = {
                    "pi_y": len(ps),
                    "method": "exact_all_smooth",
                    "count_in_band": len(sm),
                    "mean_res_bits": round(mean_b, 2),
                    "med_res_bits": round(med_b, 2),
                    "min_res_bits": round(min_b, 2),
                }
            else:
                # Outward exact scan up to radius 30000 to measure hit fraction & lower-bound mean residual bits
                found = []
                rad = 25000
                for t in ts:
                    d, _ = nearest_smooth_search(t, ps, max_radius=rad)
                    found.append(d)
                hits = [d for d in found if d is not None]
                # Lower bound on mean residual bits: unfound targets have d > rad
                lb_bits = [math.log2(max(1, d)) if d is not None else math.log2(rad) for d in found]
                # Also estimate true density by checking 10000 random integers near median target
                tmed = ts[len(ts) // 2]
                sm_hits = sum(1 for k in range(-5000, 5000) if tmed + k > 0 and is_y_smooth(tmed + k, ps))
                est_gap_bits = math.log2(10000 / max(0.5, sm_hits) / 2.0) if sm_hits > 0 else math.log2(10000)
                row["by_y"][y] = {
                    "pi_y": len(ps),
                    "method": f"scan_rad_{rad}",
                    "hits_within_rad": f"{len(hits)}/{len(ts)}",
                    "lb_mean_res_bits": round(sum(lb_bits) / len(lb_bits), 2),
                    "local_density_hits_10k": sm_hits,
                    "est_med_res_bits_ge": round(est_gap_bits, 2),
                }
        smooth_results[pid] = row
        summary_str = " | ".join(
            f"y={y}({d['pi_y']}p): " + (
                f"mean={d['mean_res_bits']}b (n={d['count_in_band']})"
                if d["method"] == "exact_all_smooth"
                else f"hits={d['hits_within_rad']} lb={d['lb_mean_res_bits']}b"
            )
            for y, d in row["by_y"].items()
        )
        print(f"  {pid} ({Lbits:4.1f}b, F={row['frontier_len']:3d}): {summary_str}")

    print("\n=== 3. TARGET-DIFFERENCE & SMALL-COEFFICIENT AFFINE RELATIONS ===")
    diff_results = {}
    for pid in cohort:
        puz = puzzles[pid]
        ts = sorted(puz["targets"])
        m = len(ts)
        L = puz["limit"]
        Lbits = math.log2(L)
        # Adjacent differences
        adj = [ts[i + 1] - ts[i] for i in range(m - 1)]
        # Best affine relation |p*T_i - q*T_j| with 1 <= p, q <= 6, gcd(p,q)=1, p*T_i <= L
        best_rel = []
        for i in range(m):
            best_d = ts[i]
            best_desc = "self"
            for j in range(m):
                if i == j:
                    continue
                for p in range(1, 5):
                    if p * ts[i] > L:
                        break
                    for q in range(1, 5):
                        if math.gcd(p, q) != 1 or q * ts[j] > L:
                            continue
                        d = abs(p * ts[i] - q * ts[j])
                        if d < best_d:
                            best_d = d
                            best_desc = f"|{p}*T{i}-{q}*T{j}|"
            best_rel.append((math.log2(max(1, best_d)), best_desc))
        adj_bits = [math.log2(max(1, d)) for d in adj]
        rel_bits = [x[0] for x in best_rel]
        diff_results[pid] = {
            "Lbits": round(Lbits, 2),
            "mean_T_bits": round(sum(math.log2(t) for t in ts) / m, 2),
            "mean_adj_diff_bits": round(sum(adj_bits) / len(adj_bits), 2),
            "min_adj_diff_bits": round(min(adj_bits), 2),
            "mean_best_pq4_diff_bits": round(sum(rel_bits) / len(rel_bits), 2),
            "min_best_pq4_diff_bits": round(min(rel_bits), 2),
            "pairs_saving_ge_8bits": sum(1 for i, t in enumerate(ts) if math.log2(t) - best_rel[i][0] >= 8.0),
        }
        dr = diff_results[pid]
        print(
            f"  {pid}: mean_T={dr['mean_T_bits']:5.2f}b | adj_diff={dr['mean_adj_diff_bits']:5.2f}b (min {dr['min_adj_diff_bits']:4.1f}b) | "
            f"pq<=4_diff={dr['mean_best_pq4_diff_bits']:5.2f}b (min {dr['min_best_pq4_diff_bits']:4.1f}b) | save>=8b: {dr['pairs_saving_ge_8bits']}/{m}"
        )

    out = {"smooth_challenge": smooth_results, "diff_relations": diff_results}
    with open(os.path.join(NEON, "theory_diagnostics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved theory_diagnostics.json")


if __name__ == "__main__":
    main()
