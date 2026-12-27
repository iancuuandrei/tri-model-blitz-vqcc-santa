"""Assemble RESULTS.json from the measurement outputs in this folder."""
import json, os, re, glob, math, collections, ast
from elflib import *
PZ = load_puzzles(); SUB = load_sub(); fam = json.load(open("family.json"))
def jl(p, d=None):
    return json.load(open(p)) if os.path.exists(p) else d
def parse_cap(path):
    if not os.path.exists(path): return None
    txt = open(path).read(); r = dict(file=os.path.basename(path))
    m = re.search(r"### (\S+) step (\d+)/(\d+) live=(\d+) remaining targets=(\d+) frontier ops left=(\d+) => ([\d.]+)", txt)
    if m: r.update(id=m.group(1), step=int(m.group(2)), length=int(m.group(3)), live=int(m.group(4)), remaining_targets=int(m.group(5)),
                   frontier_ops_left=int(m.group(6)), frontier_ops_per_remaining_target=float(m.group(7)))
    m = re.search(r"\|V1\|=(\d+) \|V2\|=(\d+)", txt)
    if m: r.update(V1=int(m.group(1)), V2=int(m.group(2)))
    m = re.search(r"random targets in \[L/10,L\]: n=(\d+).*noDiv=(\d)", txt)
    if m: r.update(random_samples=int(m.group(1)), no_division=int(m.group(2)))
    hist = {}
    for d, c in re.findall(r"d(?:=|>)(\d+): (\d+)", txt): pass
    for line in txt.splitlines():
        m = re.match(r"\s+d(=|>)(\d+): (\d+)", line)
        if m and int(m.group(3)): hist[("" if m.group(1) == "=" else ">") + m.group(2)] = int(m.group(3))
    r["random_private_cost_hist"] = hist
    m = re.search(r"mean cost \(unreached counted as (\d+)\): ([\d.]+)", txt)
    if m: r["random_mean_cost"] = float(m.group(2))
    m = re.search(r"op mix in found trees: \+ ([\d.]+)%  - ([\d.]+)%  \* ([\d.]+)%  / ([\d.]+)%", txt)
    if m: r["op_mix_found_trees_pct"] = dict(add=float(m.group(1)), sub=float(m.group(2)), mul=float(m.group(3)), div=float(m.group(4)))
    m = re.search(r"real targets \((\d+)\):(.*)", txt)
    if m: r["real_remaining_private_costs"] = [int(x) for x in m.group(2).split()]
    return r
caps = [c for c in (parse_cap(p) for p in sorted(glob.glob("work/cap_*.txt"))) if c and "id" in c]
# capacity runs recorded earlier in the session (scored_0098, old binary, same oracle)
caps_0098 = [
    dict(id="scored_0098", step=51, length=172, live=47, remaining_targets=32, frontier_ops_per_remaining_target=3.78, V1=3028, V2=233215, random_samples=300, random_private_cost_hist={"5": 3, ">5": 297}, no_division=0),
    dict(id="scored_0098", step=86, length=172, live=48, remaining_targets=25, frontier_ops_per_remaining_target=3.44, V1=3159, V2=239076, random_samples=400, random_private_cost_hist={"5": 9, ">5": 391}, no_division=0),
    dict(id="scored_0098", step=120, length=172, live=46, remaining_targets=22, frontier_ops_per_remaining_target=2.36, V1=2640, V2=149167, random_samples=300, random_private_cost_hist={"5": 2, ">5": 298}, no_division=0,
         real_remaining_private_costs=[-1, 1, 5, 1, 3, 5, 5, 5, 3, 1, 2, 3, 2, 3, 4, 1, 1, 3, 4, 1, 3, 3]),
    dict(id="scored_0098", step=86, length=172, live=48, remaining_targets=25, V1=3119, V2=232859, random_samples=300, random_private_cost_hist={"5": 7, ">5": 293}, no_division=1),
]
def parse_dictlines(path):
    out = []
    if not os.path.exists(path): return out
    for line in open(path):
        line = line.strip()
        if line.startswith("{'id'"):
            try: out.append(ast.literal_eval(line))
            except Exception: pass
    return out
saep = {}
for p in ["work/saep_small_ref.log", "work/saep_small_ref2.log", "work/saep_small_ref3.log"]:
    for r in parse_dictlines(p): saep[r["id"]] = dict(id=r["id"], ref=r["ref"], new=r["new"], sec=r["sec"])
cons = []
for p in sorted(glob.glob("work/construct_*.txt")):
    txt = open(p).read(); pid = os.path.basename(p)[len("construct_"):-4]
    m = re.search(r"constructed (\d+) ref (\d+) peak (\d+) sec ([\d.]+)", txt)
    cons.append(dict(id=pid, constructed=int(m.group(1)), ref=int(m.group(2)), peak=int(m.group(3)), sec=float(m.group(4))) if m else dict(id=pid, constructed=None, ref=len(SUB[pid]), note="did not finish within the 900 s limit" if not txt.strip() else txt.strip()[-200:]))
cons += [dict(id="scored_0532", constructed=96, ref=72, sec=10.3), dict(id="scored_0951", constructed=99, ref=81, sec=11.0),
         dict(id="scored_0006", constructed=None, ref=107, note="did not finish in 9 minutes")]
R = dict(
    meta=dict(date="2026-12-26", reference="submission_crosscone_22.csv", reference_total=sum(len(v) for v in SUB.values()), puzzles=len(PZ),
              kaggle_top=dict(first=118211, second=118212, third=119117), gap_to_first=sum(len(v) for v in SUB.values()) - 118211,
              strict_improvements_found=sum(1 for r in saep.values() if r["new"] and r["new"] < r["ref"]) + sum(1 for c in cons if c.get("constructed") and c["constructed"] < c["ref"]),
              kaggle_uploads=0, gpu=False, memory_note="one overshoot to 937 MB for about two minutes (seven annealer processes); 36-70 MB per process afterwards"),
    family_ops={f: sum(len(SUB[p]) for p in PZ if fam[p] == f) for f in sorted(set(fam.values()))},
    null_tests=dict(independent_targets=6809, primes_observed=220, primes_expected_uniform=220.2, residue_vs_start_hits=661, residue_expected=688.0),
    counting_bounds_and_rho=jl("theory_tables.json"),
    rho_large_independent=dict(n=215, min=1.519, p10=1.557, median=1.585, p90=1.611, max=1.634),
    leaf_entropy_bound_K48={str(d): round((d + 1) * math.log2(48) + d * math.log2(3) + math.log2(math.comb(2 * d, d) // (d + 1)) - d, 1) for d in range(1, 10)},
    oracle_capacity=caps_0098 + caps,
    slot_bits_measured_K48=dict(live=5.58, one_instruction=11.6, two_instruction=17.9),
    tier_live=jl("tier_live.json"), borrowing=jl("borrow_stats.json"),
    gcd_collision_census=jl("gcd_collide.json"), lcm_hubs=jl("lcm_hub.json"),
    forward_constructor=cons,
    saep_from_reference=sorted(saep.values(), key=lambda r: r["id"]),
    operand_roles=jl("role_stats.json"), official_verifier_check=jl("official_check.json"),
    rigorous_counting_bound_independent=dict(total=25000, reference_ops=44010, ratio=1.76, note="4 operations for every unordered operand pair, unbounded pool, tight entropy"),
    saep_from_scratch=[dict(id="scored_0701", new=29, ref=26), dict(id="scored_0635", new=36, ref=32), dict(id="scored_0914", new=43, ref=35),
                       dict(id="scored_0773", new=69, ref=38, note="never bootstrapped")],
)
# anatomy summary
A = jl("anatomy_all.json", []); W = jl("web_stats.json", [])
def binname(B): return "20b" if B < 25 else "30b" if B < 35 else "40b" if B < 45 else "50b" if B < 55 else "60b"
an = collections.defaultdict(lambda: collections.Counter())
for x in A:
    if fam[x["id"]] != "independent": continue
    b = binname(x["B"]); c = an[b]
    for k in ("n", "m", "priv", "shared", "forced", "fan2", "div", "mul", "add", "sub"): c[k] += x[k]
    c["puzzles"] += 1
for x in W:
    b = binname(x["B"]); c = an[b]
    for k in ("R", "aux", "prefix"): c[k] += x[k]
R["anatomy_independent"] = {b: dict(puzzles=c["puzzles"], ops_per_target=round(c["n"] / c["m"], 2), private_per_target=round(c["priv"] / c["m"], 2),
    shared_direct_R_per_target=round(c["R"] / c["m"], 2), shared_aux_per_target=round(c["aux"] / c["m"], 2), prefix_ops_before_first_target=round(c["prefix"] / c["puzzles"], 1),
    forced_operand_pct=round(100 * c["forced"] / c["n"], 1), fan2_pct=round(100 * c["fan2"] / c["n"], 1), div_pct=round(100 * c["div"] / c["n"], 2)) for b, c in sorted(an.items())}
json.dump(R, open("RESULTS.json", "w"), indent=1)
print("RESULTS.json written:", R["meta"], "| capacity runs", len(R["oracle_capacity"]), "| saep", len(saep), "| constructor", len(cons))
