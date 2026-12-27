import csv
import json
import math
import statistics
from collections import Counter, defaultdict

OFFICIAL_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
FRONTIER_SUB = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
PROFILE_PATH = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_forensic_pt_lll\official_profile.json"

puzzles = {}
with open(OFFICIAL_PUZZLES, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r["id"]] = {
            "starts": json.loads(r["starting_values"]),
            "targets": json.loads(r["targets"]),
            "vlim": int(r["value_limit"]),
            "regs": int(r["registers"]),
        }

subs = {}
with open(FRONTIER_SUB, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        subs[r["id"]] = json.loads(r["program"])

with open(PROFILE_PATH) as f:
    prof = {r["id"]: r for r in json.load(f)}

def dump_prog(pid, max_lines=80):
    p = puzzles[pid]
    prog = subs[pid]
    regs = [None] * p["regs"]
    for i, v in enumerate(p["starts"]):
        regs[i] = v
    tset = set(p["targets"])
    print(f"\n================ {pid} ({prof[pid]['fam']}, len={len(prog)}, lb={prof[pid]['lb']}, vlim_bits={p['vlim'].bit_length()}) ================")
    print(f"starts={p['starts']}")
    # Compute consumers first
    vals = []
    parents = []
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        c = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = c
        vals.append((c, op, a, b, d))
    cons = Counter()
    for c, op, a, b, d in vals:
        cons[a] += 1
        if b != a: cons[b] += 1
    
    # Print bit-length histogram of all computed values (non-target vs target)
    nt_bits = Counter(c.bit_length() for c, *_ in vals if c not in tset)
    print("Non-target value bit-length buckets (by 5-bit bins):")
    bins = Counter((b // 5) * 5 for b in nt_bits.elements())
    print("  ", sorted(bins.items()))
    
    # Print first max_lines instructions and last 20
    for idx, (c, op, a, b, d) in enumerate(vals):
        if idx < max_lines or idx >= len(vals) - 15:
            tag = " [TARGET]" if c in tset else ""
            print(f"  {idx:3d}: r{d:02d} = {a} {op} {b} = {c} ({c.bit_length()}b, fan={cons[c]}){tag}")
        elif idx == max_lines:
            print(f"  ... ({len(vals) - max_lines - 15} lines skipped) ...")

# Dump 1 independent (60-bit), 1 independent (40-bit), 1 shared, 1 multiplicative
dump_prog("scored_0183", max_lines=95)
dump_prog("scored_0010", max_lines=80)
dump_prog("scored_0577", max_lines=70)
dump_prog("scored_0144", max_lines=70)

print("\n=== ALL 241 INDEPENDENT PUZZLES: BIT-LENGTH vs OPS/TARGET & STATISTICAL RANDOMNESS ===")
ind_by_bits = defaultdict(list)
parity = Counter()
mod3 = Counter()
mod5 = Counter()
pow2_fossils = 0
for pid, r in prof.items():
    if r["fam"] != "independent":
        continue
    p = puzzles[pid]
    prog = subs[pid]
    b_bucket = round(r["log_max"] / 5) * 5
    ind_by_bits[b_bucket].append((r["len"], r["lb"], r["len"] / r["lb"], r["bits_per_op"], r["peak_live_vals"], pid))
    for t in p["targets"]:
        parity[t % 2] += 1
        mod3[t % 3] += 1
        mod5[t % 5] += 1
    # Check if 65536 or 1024 or 4096 or 256 is in value set
    regs = [None] * p["regs"]
    for i, v in enumerate(p["starts"]): regs[i] = v
    fvals = set(p["starts"])
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        c = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = c
        fvals.add(c)
    if (fvals & {256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536}):
        pow2_fossils += 1

print(f"Independent parity: {dict(parity)} | mod3: {dict(mod3)} | mod5: {dict(mod5)}")
print(f"Independent programs containing a power of 2 in [256..65536]: {pow2_fossils}/241")
print(f"\n{'BitBin':>6s} {'Cnt':>4s} {'AvgLen':>7s} {'AvgLB':>6s} {'Ops/Tgt':>8s} {'Bits/Op':>8s} {'Peak>=48':>9s} {'TotalOps':>9s}")
for bb in sorted(ind_by_bits.keys()):
    rows = ind_by_bits[bb]
    cnt = len(rows)
    al = statistics.mean(x[0] for x in rows)
    alb = statistics.mean(x[1] for x in rows)
    opt = statistics.mean(x[2] for x in rows)
    bpo = statistics.mean(x[3] for x in rows)
    p48 = sum(1 for x in rows if x[4] >= 48)
    tot = sum(x[0] for x in rows)
    print(f"{bb:6d} {cnt:4d} {al:7.2f} {alb:6.2f} {opt:8.2f} {bpo:8.2f} {p48:4d}/{cnt:<4d} {tot:9d}")

# Also check how many ops in the entire 1000 puzzles sit in each length bracket and bit-bin!
print("\n=== SCORE DISTRIBUTION BY PROGRAM LENGTH BRACKET (ALL 1000 PUZZLES) ===")
brackets = [(0, 50), (50, 100), (100, 150), (150, 200), (200, 300)]
for lo, hi in brackets:
    rows = [r for r in prof.values() if lo <= r["len"] < hi]
    tot = sum(r["len"] for r in rows)
    p48 = sum(1 for r in rows if r["peak_live_vals"] >= 48)
    fams = Counter(r["fam"] for r in rows)
    print(f"  Len [{lo:3d}, {hi:3d}): cnt={len(rows):3d} tot_ops={tot:6d} ({100*tot/123788:5.1f}%) peak>=48={p48:3d} fams={dict(fams)}")
