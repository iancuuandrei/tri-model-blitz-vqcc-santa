"""Campaign driver: run engines on puzzles (<= 3 parallel WSL processes), admit only verified strict improvements.

State:  work/best.csv          current best program per puzzle (starts from data/merged_min.csv)
        logs/gains.csv         every admitted improvement (time, id, old, new, engine, job)
        work/variants.txt      equal-length variants reported by engines (diverse starts)
Each job is (engine, ids, secs, seed, args). Every returned program is replayed by tools/elf.py before admission;
the full CSV is verified by elf-calc.exe at checkpoints and at the end.
"""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
from elf import load_puzzles, load_submission, simulate, write_submission  # noqa: E402
from pfmt import write_pfmt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_WSL = "/mnt/d" + ROOT[2:].replace("\\", "/")
PUZ = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
PUZ_WSL = "/mnt/d/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv"
EXE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\target\release\elf-calc.exe"
BEST = os.path.join(ROOT, "work", "best.csv")
GAINS = os.path.join(ROOT, "logs", "gains.csv")
VARS = os.path.join(ROOT, "work", "variants.txt")
SUBM = os.path.join(ROOT, "submission_crosscone_22.csv")
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")

lock = threading.Lock()
puz, order = load_puzzles(PUZ)
if not os.path.exists(BEST):
    write_submission(BEST, load_submission(os.path.join(ROOT, "data", "merged_min.csv")), order)
best = load_submission(BEST)
for pid in order:
    ok, msg, n = simulate(puz[pid], best[pid])
    assert ok, (pid, msg)


def total():
    return sum(len(best[p]) for p in order)


def parse_blocks(text):
    """R/V blocks: 'R id n' or 'R id old n' followed by n instructions."""
    res, var = {}, {}
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) >= 3 and parts[0] in ("R", "V") and parts[1].startswith("scored_"):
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
                if len(q) != 4 or q[0] not in "+-*/":
                    ok = False
                    break
                prog.append([q[0], int(q[1]), int(q[2]), int(q[3])])
            if ok:
                (res if parts[0] == "R" else var).setdefault(parts[1], []).append(prog)
                i += n + 1
                continue
        i += 1
    return res, var


def admit(results, variants, engine, tag):
    gained = 0
    with lock:
        for pid, progs in results.items():
            for prog in progs:
                ok, msg, n = simulate(puz[pid], prog)
                if not ok:
                    print(f"  ! {engine} {pid}: invalid program ({msg})", flush=True)
                    continue
                if n < len(best[pid]):
                    old = len(best[pid])
                    best[pid] = prog
                    gained += old - n
                    with open(GAINS, "a", newline="") as f:
                        csv.writer(f).writerow([time.strftime("%H:%M:%S"), pid, old, n, engine, tag])
                    print(f"  + GAIN {pid} {old} -> {n} by {engine} ({tag}); total {total()}", flush=True)
        if gained:
            tmp = BEST + ".tmp"
            write_submission(tmp, best, order)
            os.replace(tmp, BEST)
        if variants:
            with open(VARS, "a") as f:
                for pid, progs in variants.items():
                    for prog in progs:
                        ok, msg, n = simulate(puz[pid], prog)
                        if ok and n <= len(best[pid]):
                            f.write(json.dumps([pid, n, engine, prog], separators=(",", ":")) + "\n")
    return gained


_ALTS = None


def load_alternatives():
    """Distinct valid programs per puzzle from data/alt_pool.csv and work/variants.txt (length <= best + 2)."""
    global _ALTS
    if _ALTS is not None:
        return _ALTS
    alts = {}
    pool = os.path.join(ROOT, "data", "alt_pool.csv")
    if os.path.exists(pool):
        with open(pool, newline="") as f:
            for r in csv.DictReader(f):
                alts.setdefault(r["id"], []).append(json.loads(r["program"]))
    if os.path.exists(VARS):
        for ln in open(VARS):
            try:
                pid, n, eng, prog = json.loads(ln)
                alts.setdefault(pid, []).append(prog)
            except Exception:
                pass
    _ALTS = alts
    return alts


def run_job(job):
    """Run one job; retry when WSL dies under us (job ends almost at once without output)."""
    for attempt in range(4):
        t0 = time.time()
        g = run_job_once(job)
        if g is not None:
            return g
        print(f"  ~ retry {job[0]} {job[1][:3]} after WSL failure", flush=True)
        time.sleep(20 + 20 * attempt)
    return 0


def run_job_once(job):
    engine, ids, secs, seed, args, start = job
    tag = f"{engine}:{seed}:{secs}:{' '.join(args)}"
    jid = f"{engine}_{seed}_{random.randrange(1 << 30):08x}"
    inp = os.path.join(ROOT, "work", "jobs", jid + ".in")
    out = os.path.join(ROOT, "work", "jobs", jid + ".out")
    os.makedirs(os.path.dirname(inp), exist_ok=True)
    with lock:
        progs = {pid: (start.get(pid) if start and pid in start else best[pid]) for pid in ids}
    win, wout = ROOT_WSL + "/work/jobs/" + jid + ".in", ROOT_WSL + "/work/jobs/" + jid + ".out"
    timeout = int(len(ids) * secs * 1.6 + 120)
    if engine == "anneal":
        with open(inp, "w", newline="\n") as f:
            for pid in ids:
                prog = progs[pid]
                f.write(f"J {pid} {int(secs)} {seed} {len(prog)}\n")
                for op, a, b, d in prog:
                    f.write(f"{op} {a} {b} {d}\n")
        cmd = ["wsl", "-d", "Ubuntu", "--", ROOT_WSL + "/bin/anneal", "--puzzles", PUZ_WSL, "--best", ROOT_WSL + "/work/best.csv",
               "--jobs", win, "--threads", "1", "--secs", str(secs), "--cyc", str(secs), "--rb", "0",
               "--cfg", "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/vendor/slow_cooling/anneal.cfg",
               "--out", wout] + args
        stdin_data = None
    elif engine == "xconeu":   # union start: incumbent first, then every alternative lineage of the same puzzle
        alts = load_alternatives()
        with open(inp, "w", newline="\n") as f:
            for pid in ids:
                for k, prog in enumerate([progs[pid]] + [q for q in alts.get(pid, []) if q != progs[pid]][:6]):
                    p = puz[pid]
                    f.write(f"P {pid} {len(p['start'])} {' '.join(map(str, p['start']))} {len(p['targets'])} "
                            f"{' '.join(map(str, p['targets']))} {p['limit']} {p['regs']} {len(prog)}\n")
                    for op, a, b, d in prog:
                        f.write(f"{op} {a} {b} {d}\n")
        cmd = ["wsl", "-d", "Ubuntu", "--", ROOT_WSL + "/bin/xcone", win, wout, str(secs), str(seed)] + args
        stdin_data = None
    else:
        write_pfmt(inp, puz, progs, ids)
        if engine == "xcone":
            cmd = ["wsl", "-d", "Ubuntu", "--", ROOT_WSL + "/bin/xcone", win, wout, str(secs), str(seed)] + args
            stdin_data = None
        else:  # triwalk / hyperwalk read stdin, write stdout
            cmd = ["wsl", "-d", "Ubuntu", "--", "bash", "-c",
                   f"{ROOT_WSL}/bin/{engine} --time {secs} --seed {seed} {' '.join(args)} < {win} > {wout}"]
            stdin_data = None
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=ENV, input=stdin_data)
        err = p.stderr
    except subprocess.TimeoutExpired:
        err = "TIMEOUT"
        subprocess.run(["wsl", "-d", "Ubuntu", "--", "pkill", "-f", jid], capture_output=True, env=ENV)
    text = open(out).read() if os.path.exists(out) else ""
    if time.time() - t0 < min(5.0, 0.5 * secs) and not text:
        return None
    res, var = parse_blocks(text)
    g = admit(res, var, engine, tag)
    dt = time.time() - t0
    with open(os.path.join(ROOT, "logs", "jobs.log"), "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {tag} n={len(ids)} dt={dt:.0f}s gain={g} R={sum(len(v) for v in res.values())} "
                f"V={sum(len(v) for v in var.values())} ids={','.join(ids[:6])}{'...' if len(ids) > 6 else ''}\n")
        if err and ("BUG" in err or "TIMEOUT" in err or "invalid" in err):
            f.write("   stderr: " + err[-800:].replace("\n", " | ") + "\n")
        if err:
            import re as _re
            for ln in err.split("\n"):
                if "improved" in ln or "union of" in ln or _re.search(r"schedfail=[1-9]", ln) or ln.startswith("U "):
                    f.write("   note: " + ln.strip()[:300] + "\n")
    for pth in (inp,):
        try:
            os.remove(pth)
        except OSError:
            pass
    return g


def verify_and_publish():
    with lock:
        tmp = SUBM + ".tmp"
        write_submission(tmp, best, order)
    p = subprocess.run([EXE, "verify", "--input", PUZ, "--submission", tmp], capture_output=True, text=True)
    s = p.stdout + p.stderr
    tot = total()
    ok = p.returncode == 0 and f"VERIFIED puzzles=1000 score={tot} " in s
    if ok:
        os.replace(tmp, SUBM)
        with open(os.path.join(ROOT, "logs", "verify_submission.txt"), "a") as f:
            f.write(time.strftime("%H:%M:%S ") + s.strip().replace("\n", " | ") + "\n")
    print(("VERIFIED " if ok else "VERIFY FAILED ") + str(tot) + " :: " + s.strip()[:200], flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="json file with a list of jobs [engine, ids, secs, seed, args]")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    jobs = json.load(open(a.plan))
    jobs = [(j[0], j[1], j[2], j[3], j[4], None) for j in jobs]
    print(f"start total {total()} jobs {len(jobs)}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=min(3, a.workers)) as ex:
        for g in ex.map(run_job, jobs):
            done += 1
            if done % 10 == 0:
                print(f"  .. {done}/{len(jobs)} jobs, total {total()}", flush=True)
    verify_and_publish()


if __name__ == "__main__":
    main()
