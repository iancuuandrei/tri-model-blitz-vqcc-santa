"""P-block text format for the C++ engines, and R-block reader.

P <id> <k> s1..sk <m> t1..tm <limit> <registers> <n>
<op> <a> <b> <d>      (n lines)

R <id> <n>
<op> <a> <b> <d>      (n lines)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from elf import load_puzzles, load_submission, simulate  # noqa: E402


def write_pfmt(path, puz, progs, ids):
    with open(path, "w", newline="\n") as f:
        for pid in ids:
            p = puz[pid]
            prog = progs[pid]
            f.write(f"P {pid} {len(p['start'])} {' '.join(map(str, p['start']))} {len(p['targets'])} "
                    f"{' '.join(map(str, p['targets']))} {p['limit']} {p['regs']} {len(prog)}\n")
            for op, a, b, d in prog:
                f.write(f"{op} {a} {b} {d}\n")


def read_rblocks(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        lines = f.read().split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if not ln.startswith("R "):
            i += 1
            continue
        _, pid, n = ln.split()
        n = int(n)
        prog = []
        ok = True
        for k in range(n):
            if i + 1 + k >= len(lines):
                ok = False
                break
            parts = lines[i + 1 + k].split()
            if len(parts) != 4:
                ok = False
                break
            prog.append([parts[0], int(parts[1]), int(parts[2]), int(parts[3])])
        i += n + 1
        if ok:
            if pid not in out or len(prog) < len(out[pid]):
                out[pid] = prog
    return out


if __name__ == "__main__":
    puz, order = load_puzzles(r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv")
    sub = load_submission(sys.argv[1])
    ids = sys.argv[3].split(",") if len(sys.argv) > 3 else order
    write_pfmt(sys.argv[2], puz, sub, ids)
