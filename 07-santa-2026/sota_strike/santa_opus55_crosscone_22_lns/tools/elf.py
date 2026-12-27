"""Exact referee + helpers for Santa 2026 (Elf Calculator).

Rules (mirrors the official verifier):
  * 48 registers; starting values in registers 0..k-1.
  * instruction ["op", i, j, d]: R[d] = R[i] op R[j], op in + - * /
  * result must be an integer in [1, value_limit]; '-' needs a > b; '/' needs exact division.
  * a target is covered if it appears in any register at any time (initial values included).
  * score = total number of instructions.
"""
import csv
import json
import sys

csv.field_size_limit(1 << 30)


def load_puzzles(path):
    rows = {}
    order = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pid = r["id"]
            rows[pid] = {
                "id": pid,
                "start": json.loads(r["starting_values"]),
                "targets": json.loads(r["targets"]),
                "limit": int(r["value_limit"]),
                "regs": int(r.get("registers") or 48),
            }
            order.append(pid)
    return rows, order


def load_submission(path):
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = json.loads(r["program"])
    return out


def simulate(p, prog):
    """Return (ok, msg, n_instructions)."""
    R = p["regs"]
    regs = [None] * R
    seen = set()
    for k, v in enumerate(p["start"]):
        regs[k] = v
        seen.add(v)
    lim = p["limit"]
    for s, ins in enumerate(prog):
        if not (isinstance(ins, list) and len(ins) == 4):
            return False, f"step {s}: malformed", s
        op, i, j, d = ins
        if op not in ("+", "-", "*", "/"):
            return False, f"step {s}: bad op", s
        if not all(isinstance(x, int) and 0 <= x < R for x in (i, j, d)):
            return False, f"step {s}: bad register", s
        a, b = regs[i], regs[j]
        if a is None or b is None:
            return False, f"step {s}: undefined operand", s
        if op == "+":
            r = a + b
        elif op == "-":
            if a <= b:
                return False, f"step {s}: non-positive sub", s
            r = a - b
        elif op == "*":
            r = a * b
        else:
            if a % b:
                return False, f"step {s}: inexact div", s
            r = a // b
        if r < 1 or r > lim:
            return False, f"step {s}: value out of range", s
        regs[d] = r
        seen.add(r)
    miss = [t for t in p["targets"] if t not in seen]
    if miss:
        return False, f"missing {len(miss)} targets", len(prog)
    return True, "", len(prog)


def write_submission(path, progs, order):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in order:
            w.writerow([pid, json.dumps(progs[pid], separators=(",", ":"))])


if __name__ == "__main__":
    puz, order = load_puzzles(sys.argv[1])
    sub = load_submission(sys.argv[2])
    tot = 0
    bad = 0
    for pid in order:
        ok, msg, n = simulate(puz[pid], sub[pid])
        if not ok:
            bad += 1
            print(pid, msg)
        tot += n
    print("total", tot, "bad", bad)
