import sys, os, json, csv
sys.path.insert(0, os.path.dirname(__file__))
from elf import load_puzzles, load_submission
puz, order = load_puzzles(r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv")
sub = load_submission(sys.argv[1])
for pid in sys.argv[2:]:
    p = puz[pid]; prog = sub[pid]
    regs = list(p["start"]) + [None]*(48-len(p["start"]))
    T = set(p["targets"])
    print(pid, "start", p["start"], "limit", p["limit"], "ntargets", len(T), "len", len(prog))
    for k,(op,i,j,d) in enumerate(prog):
        a,b = regs[i], regs[j]
        r = a+b if op=='+' else a-b if op=='-' else a*b if op=='*' else a//b
        regs[d] = r
        print(f"{k:3d} {r:>20d} = {a} {op} {b} {'T' if r in T else ''}")
