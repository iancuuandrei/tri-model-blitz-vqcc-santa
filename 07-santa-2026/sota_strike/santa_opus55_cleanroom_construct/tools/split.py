"""Two-phase decomposition for puzzles at the 48-register wall (experimental, clean-room).

Phase A: the targets produced first by our current program (T1) form sub-puzzle (S, T1); its seed program is the
backward dataflow slice of our program. Phase B: sub-puzzle (S2, T2) whose starting values S2 are the register file at
the end of phase A (everything still in a register is free to reuse); its first program comes from our constructor.
Both phases are cooled with binw/cool.exe, then stitched: B's register r (S2[r] sits in register phi(r) at the end of A)
is renamed through phi. The stitched program is replayed with the exact referee and offered to the pool.

usage: python -I tools/split.py --ids a,b,c --secs 40 --tag sp1 [--frac 0.5]
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from elf import simulate  # noqa: E402
from pool import Pool, PoolLock, ROOT, read_rblocks  # noqa: E402

WBIN = os.path.join(ROOT, "binw")


def run_prog(start, prog):
    regs = [None] * 48
    for k, v in enumerate(start):
        regs[k] = v
    vals = []
    for op, a, b, d in prog:
        x, y = regs[a], regs[b]
        r = x + y if op == "+" else x - y if op == "-" else x * y if op == "*" else x // y
        regs[d] = r
        vals.append(r)
    return regs, vals


def slice_for(start, prog, targets):
    """Backward dataflow slice producing every value of targets (first production)."""
    regs = [None] * 48
    for k, v in enumerate(start):
        regs[k] = v
    writer = {}          # register -> index of the instruction that wrote its current value
    deps = []            # per instruction: indices of instructions producing its operands (or -1 for starts)
    first = {}
    for i, (op, a, b, d) in enumerate(prog):
        deps.append((writer.get(a, -1), writer.get(b, -1)))
        x, y = regs[a], regs[b]
        r = x + y if op == "+" else x - y if op == "-" else x * y if op == "*" else x // y
        regs[d] = r
        writer[d] = i
        first.setdefault(r, i)
    need = set()
    stack = [first[t] for t in targets if t in first]
    while stack:
        i = stack.pop()
        if i < 0 or i in need:
            continue
        need.add(i)
        stack.extend(deps[i])
    return [prog[i] for i in sorted(need)]


def write_puzzles(path, rows):
    with open(path, "w", newline="\n") as f:
        f.write("id,starting_values,targets,value_limit,registers\n")
        for pid, s, t, lim in rows:
            f.write(f'{pid},"{json.dumps(s)}","{json.dumps(sorted(t))}",{lim},48\n')


def cool(puzfile, jobs, out, log, secs, tries, seed):
    cmd = f'"{os.path.join(WBIN, "cool.exe")}" "{puzfile}" {secs} 4.0 0.05 0.4 {seed} {tries} 1 0.03 0 < "{jobs}" > "{out}" 2> "{log}"'
    subprocess.run(cmd, shell=True)


def write_job(path, pid, prog, seed):
    with open(path, "w", newline="\n") as f:
        f.write(f"J {pid} 1 {seed} {len(prog)}\n")
        for op, a, b, d in prog:
            f.write(f"{op} {a} {b} {d}\n")


def best_of(out, pid, prog):
    best = prog
    for q, pr in read_rblocks(out):
        if q == pid and len(pr) < len(best):
            best = pr
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--secs", type=float, default=40)
    ap.add_argument("--tries", type=int, default=8)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reuse", type=int, default=0)
    a = ap.parse_args()
    rd = os.path.join(ROOT, "runs", a.tag)
    os.makedirs(rd, exist_ok=True)
    pool = Pool()
    results = []
    for n, pid in enumerate(a.ids.split(",")):
        z = pool.puz[pid]
        S, T, L = z["start"], z["targets"], z["limit"]
        prog = pool.progs[pid]
        _, vals = run_prog(S, prog)
        order = []
        for v in vals:
            if v in T and v not in order and v not in S:
                order.append(v)
        k = max(1, int(len(order) * a.frac))
        T1 = order[:k]
        # phase A
        pA = slice_for(S, prog, T1)
        puzA = os.path.join(rd, f"{pid}_A.csv")
        write_puzzles(puzA, [(pid + "_A", S, T1, L)])
        write_job(os.path.join(rd, f"{pid}_A.in"), pid + "_A", pA, a.seed * 100 + n)
        t0 = time.time()
        outA = os.path.join(rd, f"{pid}_A.out")
        if not (a.reuse and os.path.exists(outA) and os.path.getsize(outA) > 0):
            cool(puzA, os.path.join(rd, f"{pid}_A.in"), outA, os.path.join(rd, f"{pid}_A.log"), a.secs, a.tries, a.seed * 100 + n)
        P1 = best_of(os.path.join(rd, f"{pid}_A.out"), pid + "_A", pA)
        regs, valsA = run_prog(S, P1)
        written = set(valsA) | set(S)
        T2 = [t for t in T if t not in written]
        # phase B: starting values = register file at the end of A (registers holding a value), phi = their registers
        phi = [r for r in range(48) if regs[r] is not None]
        S2 = [regs[r] for r in phi]
        # duplicates in the register file: keep the first register only (the constructor needs distinct starts)
        seen = set()
        keep = []
        for r, v in zip(phi, S2):
            if v not in seen:
                seen.add(v)
                keep.append((r, v))
        phi = [r for r, _ in keep]
        S2 = [v for _, v in keep]
        free = [r for r in range(48) if r not in phi]
        phi_full = phi + free     # B register index -> real register
        rec = {"id": pid, "orig": len(prog), "A_seed": len(pA), "A": len(P1), "T1": len(T1), "T2": len(T2), "S2": len(S2)}
        if T2:
            puzB = os.path.join(rd, f"{pid}_B.csv")
            write_puzzles(puzB, [(pid + "_B", S2, T2, L)])
            pf = os.path.join(rd, f"{pid}_B.pfmt")
            with open(pf, "w", newline="\n") as f:
                f.write(f"P {pid}_B {len(S2)} {' '.join(map(str, S2))} {len(T2)} {' '.join(map(str, sorted(T2)))} {L} 48 0\n")
            cmd = f'"{os.path.join(WBIN, "construct.exe")}" 6 {a.seed * 100 + n} J < "{pf}" > "{pf}.J" 2> "{pf}.log"'
            subprocess.run(cmd, shell=True)
            if os.path.getsize(pf + ".J") == 0:
                rec["B"] = None
                results.append(rec)
                print(json.dumps(rec))
                continue
            cool(puzB, pf + ".J", os.path.join(rd, f"{pid}_B.out"), os.path.join(rd, f"{pid}_B.log"), a.secs, a.tries, a.seed * 100 + n + 7)
            jb = read_rblocks(pf + ".J") if False else None
            # first program of B (from the J file) as fallback
            with open(pf + ".J") as f:
                lines = f.read().split("\n")
            hdr = lines[0].split()
            nB = int(hdr[4])
            P2 = [[x.split()[0], int(x.split()[1]), int(x.split()[2]), int(x.split()[3])] for x in lines[1:1 + nB]]
            P2 = best_of(os.path.join(rd, f"{pid}_B.out"), pid + "_B", P2)
            P2m = [[op, phi_full[x], phi_full[y], phi_full[d]] for op, x, y, d in P2]
            full = P1 + P2m
            rec["B"] = len(P2)
        else:
            full = P1
            rec["B"] = 0
        ok, msg, nn = simulate(z, full)
        rec.update({"stitched": len(full), "valid": ok, "msg": msg, "secs": round(time.time() - t0, 1)})
        gain = 0
        if ok and len(full) < len(prog):
            with PoolLock():
                p2 = Pool()
                rows = []
                gain = p2.offer(pid, full, a.tag, rows)
                if rows:
                    p2.save(rows)
        rec["gain"] = gain
        results.append(rec)
        print(json.dumps(rec), flush=True)
    with open(os.path.join(rd, "results.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
