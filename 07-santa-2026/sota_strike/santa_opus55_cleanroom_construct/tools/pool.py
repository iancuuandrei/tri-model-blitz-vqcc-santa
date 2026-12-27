"""Clean-room program pool for Santa 2026 (opus55 clean-room construct run).

The pool starts from OUR clean-room seed (seed/seed_138930.csv) and only ever admits programs that
  * replay exactly under tools/elf.py (official rules, 48 registers),
  * are strictly shorter than the current pool program for that puzzle,
  * have a canonical SHA-256 that matches NO program (any id) of the public reference files.
Public files are opened only to (a) hash their programs for the exclusion set and (b) count lengths.
"""
import csv
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from elf import load_puzzles, simulate  # noqa: E402

csv.field_size_limit(1 << 30)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
SEED = os.path.join(ROOT, "seed", "seed_138930.csv")
BEST = os.path.join(ROOT, "pool", "best.csv")
LEDGER = os.path.join(ROOT, "pool", "admissions.csv")
PUBLIC_REFS = {
    "zikuanqi": r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv",
    "yeshenyue": r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\yeshenyue-santa\data\best_verified.csv",
}
EXCL = os.path.join(ROOT, "data", "public_hashes.txt")


def canon(prog):
    return json.dumps(prog, separators=(",", ":"))


def canon_sha(prog):
    return hashlib.sha256(canon(prog).encode("utf-8")).hexdigest()


def read_csv_progs(path):
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = json.loads(r["program"])
    return out


def public_hashes():
    """Set of canonical SHA-256 of every public program (all ids). Cached in data/public_hashes.txt."""
    if os.path.exists(EXCL):
        with open(EXCL) as f:
            return set(x.strip() for x in f if x.strip())
    hs = set()
    for name, path in PUBLIC_REFS.items():
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                hs.add(hashlib.sha256(canon(json.loads(r["program"])).encode("utf-8")).hexdigest())
    with open(EXCL, "w") as f:
        for h in sorted(hs):
            f.write(h + "\n")
    return hs


def public_lengths():
    """Numeric lengths only: {id: (zikuanqi_len, best_public_len)} from the read-only headroom table."""
    path = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_opus55_crosscone_22_lns\data\headroom.csv"
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = (int(r["zik"]), int(r["best"]))
    return out


class PoolLock:
    """Exclusive lock for read-modify-write of pool/best.csv (several drivers may admit)."""
    def __init__(self, timeout=600):
        self.path = os.path.join(ROOT, "pool", "lock")
        self.timeout = timeout

    def __enter__(self):
        t0 = time.time()
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return self
            except FileExistsError:
                if time.time() - t0 > self.timeout:
                    raise RuntimeError("pool lock timeout")
                time.sleep(0.5)

    def __exit__(self, *a):
        try:
            os.remove(self.path)
        except OSError:
            pass


class Pool:
    def __init__(self, path=BEST):
        self.puz, self.order = load_puzzles(PUZZLES)
        self.path = path
        src = path if os.path.exists(path) else SEED
        self.progs = read_csv_progs(src)
        assert set(self.progs) == set(self.order), "pool must hold all 1000 ids"
        self.excl = public_hashes()

    def length(self, pid):
        return len(self.progs[pid])

    def total(self):
        return sum(len(self.progs[p]) for p in self.order)

    def check(self, pid, prog):
        ok, msg, n = simulate(self.puz[pid], prog)
        return ok

    def offer(self, pid, prog, source, ledger_rows=None):
        """Admit prog if valid, strictly shorter, and not a public program. Returns gain (0 if rejected)."""
        if pid not in self.progs:
            return 0
        old = len(self.progs[pid])
        if len(prog) >= old:
            return 0
        if not self.check(pid, prog):
            return 0
        h = canon_sha(prog)
        if h in self.excl:
            print(f"REJECT public-hash match {pid} {source}", file=sys.stderr)
            return 0
        self.progs[pid] = prog
        if ledger_rows is not None:
            ledger_rows.append([time.strftime("%Y-%m-%dT%H:%M:%S"), pid, old, len(prog), source, h])
        return old - len(prog)

    def save(self, ledger_rows=None):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "program"])
            for pid in self.order:
                w.writerow([pid, canon(self.progs[pid])])
        os.replace(tmp, self.path)
        if ledger_rows:
            new = not os.path.exists(LEDGER)
            with open(LEDGER, "a", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                if new:
                    w.writerow(["time", "id", "old_len", "new_len", "source", "program_sha256"])
                w.writerows(ledger_rows)


def read_rblocks(path):
    """Parse 'R <id> [<old>] <n>' blocks followed by n lines '<op> <a> <b> <d>'. Returns list of (id, prog)."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, errors="replace") as f:
        lines = f.read().split("\n")
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) < 3 or parts[0] != "R":
            i += 1
            continue
        pid = parts[1]
        try:
            n = int(parts[-1])
        except ValueError:
            i += 1
            continue
        prog = []
        ok = True
        for k in range(n):
            if i + 1 + k >= len(lines):
                ok = False
                break
            q = lines[i + 1 + k].split()
            if len(q) != 4 or q[0] not in ("+", "-", "*", "/"):
                ok = False
                break
            try:
                prog.append([q[0], int(q[1]), int(q[2]), int(q[3])])
            except ValueError:
                ok = False
                break
        i += (n + 1) if ok else 1
        if ok and prog:
            out.append((pid, prog))
    return out


def write_jobs(path, pool, ids, seed0=1, secs=1.0):
    """gcg/clean_anneal job format: 'J id secs seed n' + n instruction lines."""
    with open(path, "w", newline="\n") as f:
        for k, pid in enumerate(ids):
            prog = pool.progs[pid]
            f.write(f"J {pid} {secs} {seed0 + k} {len(prog)}\n")
            for op, a, b, d in prog:
                f.write(f"{op} {a} {b} {d}\n")


def write_pfmt(path, pool, ids):
    """P-block format used by xcone and triwalk-style engines."""
    with open(path, "w", newline="\n") as f:
        for pid in ids:
            p = pool.puz[pid]
            prog = pool.progs[pid]
            f.write(f"P {pid} {len(p['start'])} {' '.join(map(str, p['start']))} {len(p['targets'])} "
                    f"{' '.join(map(str, p['targets']))} {p['limit']} {p['regs']} {len(prog)}\n")
            for op, a, b, d in prog:
                f.write(f"{op} {a} {b} {d}\n")


def admit_files(paths, source):
    with PoolLock():
        pool = Pool()
        rows = []
        gain = 0
        for path in paths:
            for pid, prog in read_rblocks(path):
                gain += pool.offer(pid, prog, source, rows)
        if rows:
            pool.save(rows)
        return gain, len(rows), pool.total()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "init":
        p = Pool()
        if not os.path.exists(BEST):
            p.save()
        print("pool total", p.total(), "public hashes", len(p.excl))
    elif cmd == "admit":
        src = sys.argv[2]
        g, n, t = admit_files(sys.argv[3:], src)
        print(f"admit {src}: +{g} ops saved over {n} admissions; pool total {t}")
    elif cmd == "total":
        print(Pool().total())
