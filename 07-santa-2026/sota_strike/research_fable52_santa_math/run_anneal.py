"""SAEP driver: shared-set annealing with exact private completion (wm.exe anneal)."""
import sys, os, json, subprocess, time, collections
from elflib import *
from run_wm import dump_puzzle, WM, HERE
def init_from_ref(P, prog, path):
    der, order = ssa(P, prog); T = set(P["targets"])
    fan = collections.Counter()
    for v, (op, a, b) in der.items():
        fan[a] += 1; fan[b] += 1
    with open(path, "w") as f:
        n = 0
        for v in order:
            if v in T and fan[v] == 0: continue
            op, a, b = der[v]; f.write(f"{v} {op} {a} {b}\n"); n += 1
    return n
def schedule(P, steps):
    """value-level steps [(v, op, a, b)] in a valid order -> register program (free at last use)."""
    S = list(P["starts"]); K = P["registers"]
    last = {}
    for idx, (v, op, a, b) in enumerate(steps):
        last[a] = idx; last[b] = idx
    regs = {s: i for i, s in enumerate(S)}; free = list(range(K - 1, len(S) - 1, -1))
    for s in S:
        if s not in last: free.append(regs.pop(s))
    prog = []
    for idx, (v, op, a, b) in enumerate(steps):
        ra, rb = regs[a], regs[b]
        for x in {a, b}:
            if last.get(x) == idx and x in regs: free.append(regs.pop(x))
        if not free: return None
        d = free.pop(); prog.append([op, ra, rb, d])
        if v in last: regs[v] = d
        else: free.append(d)
    return prog
def read_steps(path):
    st = []
    for line in open(path):
        p = line.split()
        if len(p) == 4: st.append((int(p[0]), p[1], int(p[2]), int(p[3])))
    return st
def anneal(pid, PZ, SUB, from_ref=True, tag="", **kw):
    P = PZ[pid]; os.makedirs(os.path.join(HERE, "work"), exist_ok=True)
    inp = os.path.join(HERE, "work", f"{pid}{tag}.ain"); init = os.path.join(HERE, "work", f"{pid}{tag}.init"); outp = os.path.join(HERE, "work", f"{pid}{tag}.aout")
    dump_puzzle(P, inp)
    if from_ref: init_from_ref(P, SUB[pid], init)
    args = [WM, "anneal", inp, init if from_ref else "-", outp] + [f"{k}={v}" for k, v in kw.items()]
    t0 = time.time(); r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0: return None, dict(err=r.stderr[-1500:])
    steps = read_steps(outp)
    prog = schedule(P, steps)
    info = dict(stdout=r.stdout.strip(), sec=round(time.time() - t0, 1), nsteps=len(steps), log=r.stderr[-800:])
    if prog is None: info["err"] = "unschedulable"; return None, info
    try:
        info["len"] = replay(P, prog); info["peak"] = peak_live(prog)
    except ValueError as e:
        info["err"] = str(e); return None, info
    return prog, info
if __name__ == "__main__":
    PZ = load_puzzles(); SUB = load_sub()
    pid = sys.argv[1]; kw = dict(a.split("=") for a in sys.argv[2:])
    from_ref = kw.pop("ref", "1") == "1"
    prog, info = anneal(pid, PZ, SUB, from_ref=from_ref, **kw)
    print(pid, "ref", len(SUB[pid]), "->", info.get("len"), info.get("stdout"), "sec", info.get("sec"), info.get("err", ""))
    print(info.get("log", "")[-600:])
    if prog: json.dump(prog, open(os.path.join(HERE, "work", f"{pid}.anneal.json"), "w"))
