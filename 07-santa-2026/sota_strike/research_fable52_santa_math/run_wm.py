"""Driver: dump a puzzle (or a reference-program window) for wm.exe, run it, verify the result."""
import sys, os, json, subprocess, csv, math, time
from elflib import *
HERE = os.path.dirname(os.path.abspath(__file__))
WM = os.path.join(HERE, "wm3.exe")
VERIFIER = os.path.join(ROOT, "target", "release", "elf-calc.exe")
def dump_puzzle(P, path, pool=None, targets=None):
    with open(path, "w") as f:
        S = list(pool if pool is not None else P["starts"]); T = list(targets if targets is not None else P["targets"])
        f.write(f"{P['limit']}\n{len(S)} {' '.join(map(str, S))}\n{len(T)} {' '.join(map(str, T))}\n")
def read_prog(path):
    prog = []
    for line in open(path):
        p = line.split()
        if len(p) == 4: prog.append([p[0], int(p[1]), int(p[2]), int(p[3])])
    return prog
def window_at(P, prog, step):
    """live values (as a set) after executing `step` instructions, and the targets still missing."""
    K = P["registers"]; R = list(P["starts"]) + [None] * (K - len(P["starts"]))
    need = set(P["targets"]) - set(P["starts"])
    # liveness: a register is live at `step` if read later before being overwritten
    for op, i, j, d in prog[:step]:
        a, b = R[i], R[j]
        c = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        R[d] = c; need.discard(c)
    live = set()
    written = set()
    for op, i, j, d in prog[step:]:
        for r in (i, j):
            if r not in written: live.add(r)
        written.add(d)
    vals = sorted({R[r] for r in live if R[r] is not None})
    allv = sorted({v for v in R if v is not None})
    return vals, allv, sorted(need)
def construct(pid, PZ, tag="", **kw):
    P = PZ[pid]
    os.makedirs(os.path.join(HERE, "work"), exist_ok=True)
    inp = os.path.join(HERE, "work", f"{pid}{tag}.in"); outp = os.path.join(HERE, "work", f"{pid}{tag}.out")
    dump_puzzle(P, inp)
    args = [WM, "construct", inp, outp] + [f"{k}={v}" for k, v in kw.items()]
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr[-2000:]
    prog = read_prog(outp)
    n = replay(P, prog)
    return prog, dict(len=n, sec=round(time.time() - t0, 1), peak=peak_live(prog), log=r.stderr[-600:])
if __name__ == "__main__":
    PZ = load_puzzles(); SUB = load_sub()
    pid = sys.argv[1]; kw = dict(a.split("=") for a in sys.argv[2:])
    prog, info = construct(pid, PZ, **kw)
    if prog is None: print("FAIL", info); sys.exit(1)
    print(pid, "constructed", info["len"], "ref", len(SUB[pid]), "peak", info["peak"], "sec", info["sec"])
    json.dump(prog, open(os.path.join(HERE, "work", f"{pid}.json"), "w"))
