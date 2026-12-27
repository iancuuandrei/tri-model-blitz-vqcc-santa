"""Epoch driver: run one engine over a selection of pool puzzles on <= 3 single-thread WSL workers, then admit.

Inputs are ONLY our clean-room pool programs (pool/best.csv, seeded from seed/seed_138930.csv) and puzzles.csv.
Public files are never passed to any engine (gcg's --best only reads lengths; we pass our own pool file).

usage: python -I tools/epoch.py --tag e01 --engine gcg --rows 300 --secs 2 --workers 3 --seed 11 [--order gap|rel|size|rand]
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from pool import Pool, PoolLock, public_lengths, read_rblocks, write_jobs, write_pfmt, ROOT  # noqa: E402

WROOT = "/mnt/d/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_opus55_cleanroom_construct"
PZ = "/mnt/d/tri-model-blitz/03-santa-2026-elf-calc/data/official/puzzles.csv"
INFRA = "/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin"
MYBIN = WROOT + "/bin"


def wpath(p):
    p = os.path.abspath(p).replace("\\", "/")
    assert p.lower().startswith("d:/"), p
    return "/mnt/d/" + p[3:]


def peak_of(prog):
    need = [False] * 48
    mx = 0
    for i in range(len(prog) - 1, -1, -1):
        op, a, b, d = prog[i]
        need[d] = False
        need[a] = True
        need[b] = True
        mx = max(mx, sum(need) + 1)
    return min(mx, 48)


def select(pool, args):
    pub = public_lengths()
    ids = [p for p in pool.order if pool.length(p) > 0]
    if args.ids:
        ids = [x for x in args.ids.split(",") if x]
    gap = {p: pool.length(p) - pub[p][1] for p in ids}
    if args.min_len:
        ids = [p for p in ids if pool.length(p) >= args.min_len]
    if args.max_len:
        ids = [p for p in ids if pool.length(p) <= args.max_len]
    if args.min_gap is not None:
        ids = [p for p in ids if gap[p] >= args.min_gap]
    if args.exclude_engine:   # skip puzzles already processed in this session by epochs of that engine
        done = set()
        logp = os.path.join(ROOT, "logs", "epochs.jsonl")
        if os.path.exists(logp):
            for line in open(logp):
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("engine") != args.exclude_engine:
                    continue
                d = os.path.join(ROOT, "runs", e["tag"])
                for fn in os.listdir(d) if os.path.isdir(d) else []:
                    if fn.endswith(".in"):
                        for ln in open(os.path.join(d, fn)):
                            if ln.startswith(("J ", "P ")):
                                done.add(ln.split()[1])
        ids = [p for p in ids if p not in done]
    if args.peak_min or args.peak_max < 48:
        ids = [p for p in ids if args.peak_min <= peak_of(pool.progs[p]) <= args.peak_max]
    rng = random.Random(args.seed)
    if args.order == "gap":
        ids.sort(key=lambda p: (-gap[p], p))
    elif args.order == "rel":
        ids.sort(key=lambda p: (-gap[p] / max(1, pool.length(p)), p))
    elif args.order == "size":
        ids.sort(key=lambda p: (-pool.length(p), p))
    else:
        rng.shuffle(ids)
    ids = ids[args.skip:args.skip + args.rows]
    return ids


def shard(pool, ids, w):
    """Greedy balance by program length (time per job is fixed, but big puzzles have slower moves)."""
    sh = [[] for _ in range(w)]
    for k, p in enumerate(ids):
        sh[k % w].append(p)
    return sh


def cmd_for(args, k, jobs, out, log):
    s = args.seed * 1000 + k
    if args.engine == "gcg":
        extra = f" --cfg {wpath(args.cfg)}" if args.cfg else ""
        return (f"{INFRA}/gcg --jobs {wpath(jobs)} --best {wpath(os.path.join(ROOT, 'pool', 'best.csv'))} --puzzles {PZ} "
                f"--secs {args.secs} --threads 1 --shi {args.shi} --slo {args.slo} --cyc {args.cyc} --rb {args.rb} "
                f"--repair {args.repair} --out {wpath(out)}{extra} > {wpath(log)} 2>&1")
    if args.engine == "cool":
        return (f"{MYBIN}/{args.coolbin} {PZ} {args.secs} {args.shi} {args.slo} {args.rb} {s} {args.tries} {args.remat} "
                f"{args.shr} {args.rep} < {wpath(jobs)} > {wpath(out)} 2> {wpath(log)}")
    if args.engine == "tri":
        return (f"{INFRA}/triwalk --cpu --time {args.secs} --seed {s} --rb {args.rb} --cap {args.cap} --pu0 {args.pu0} "
                f"--pu1 {args.pu1} --verbose < {wpath(jobs)} > {wpath(out)} 2> {wpath(log)}")
    if args.engine == "hyper":
        return (f"{INFRA}/hyperwalk --time {args.secs} --seed {s} --rb {args.rb} --cap {args.cap} "
                f"< {wpath(jobs)} > {wpath(out)} 2> {wpath(log)}")
    if args.engine == "xcone":
        return (f"{MYBIN}/xcone {wpath(jobs)} {wpath(out)} {args.secs} {s} 0.0 3 0.15 0.3 0.25 0 {args.remat} 2> {wpath(log)}")
    if args.engine in ("fresh", "fresh60", "fresh120"):   # from-scratch construction, then cooling (fresh lineage)
        # sequential inside one worker (construct all, then cool) so each worker uses exactly one thread
        return (f"{MYBIN}/construct {args.csecs} {s} J < {wpath(jobs)} > {wpath(jobs)}.fresh 2> {wpath(log)}.c; "
                f"{MYBIN}/{args.coolbin} {PZ} {args.secs} {args.shi} {args.slo} {args.rb} {s} {args.tries} {args.remat} "
                f"{args.shr} {args.rep} < {wpath(jobs)}.fresh > {wpath(out)} 2> {wpath(log)}")
    if args.engine == "construct":
        return (f"{MYBIN}/construct {args.secs} {s} {args.xmode} < {wpath(jobs)} > {wpath(out)} 2> {wpath(log)}")
    raise SystemExit("unknown engine")


WBIN = os.path.join(ROOT, "binw")
WPZ = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"


def native_cmd(args, k, jobs, out, log):
    """cmd.exe command for the native Windows builds (no WSL: immune to WSL restarts by other agents)."""
    s = args.seed * 1000 + k
    q = lambda x: '"' + os.path.abspath(x) + '"'
    cool = (f'{q(os.path.join(WBIN, args.coolbin + ".exe"))} "{WPZ}" {args.secs} {args.shi} {args.slo} {args.rb} {s} '
            f'{args.tries} {args.remat} {args.shr} {args.rep}')
    if args.engine == "cool":
        return f'{cool} < {q(jobs)} > {q(out)} 2> {q(log)}'
    if args.engine in ("fresh", "fresh60", "fresh120"):
        con = f'{q(os.path.join(WBIN, "construct.exe"))} {args.csecs} {s} J < {q(jobs)} > {q(jobs + ".fresh")} 2> {q(log + ".c")}'
        return f'{con} & {cool} < {q(jobs + ".fresh")} > {q(out)} 2> {q(log)}'
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--engine", default="gcg")
    ap.add_argument("--rows", type=int, default=300)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--secs", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--order", default="gap")
    ap.add_argument("--min-len", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=0)
    ap.add_argument("--min-gap", type=int, default=None)
    ap.add_argument("--shi", type=float, default=2.0)
    ap.add_argument("--slo", type=float, default=0.02)
    ap.add_argument("--cyc", type=float, default=30)
    ap.add_argument("--rb", type=float, default=0.4)
    ap.add_argument("--repair", type=float, default=1.0)
    ap.add_argument("--cfg", default="")
    ap.add_argument("--cap", type=int, default=2)
    ap.add_argument("--pu0", type=float, default=0.0007)
    ap.add_argument("--pu1", type=float, default=0.00001)
    ap.add_argument("--tries", type=int, default=1)
    ap.add_argument("--remat", type=int, default=1)
    ap.add_argument("--xmode", default="walk")
    ap.add_argument("--csecs", type=float, default=4.0)
    ap.add_argument("--rep", type=float, default=0.0)
    ap.add_argument("--peak-min", type=int, default=0)
    ap.add_argument("--exclude-engine", default="")
    ap.add_argument("--native", type=int, default=1)
    ap.add_argument("--peak-max", type=int, default=48)
    ap.add_argument("--shr", type=float, default=0.03)
    ap.add_argument("--coolbin", default="cool")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    assert 1 <= args.workers <= 3

    pool = Pool()
    t_before = pool.total()
    ids = select(pool, args)
    rd = os.path.join(ROOT, "runs", args.tag)
    os.makedirs(rd, exist_ok=True)
    shards = shard(pool, ids, args.workers)
    procs = []
    t0 = time.time()
    outs = []
    for k, sids in enumerate(shards):
        if not sids:
            continue
        jobs = os.path.join(rd, f"w{k}.in")
        out = os.path.join(rd, f"w{k}.out")
        log = os.path.join(rd, f"w{k}.log")
        if args.engine in ("gcg", "cool"):  # fresh* engines read P blocks (puzzle only) for the constructor
            write_jobs(jobs, pool, sids, seed0=args.seed * 100000 + k * 1000, secs=1.0)
        else:
            write_pfmt(jobs, pool, sids)
        c = cmd_for(args, k, jobs, out, log)
        outs.append(out)
        with open(os.path.join(rd, f"w{k}.cmd"), "w") as f:
            f.write(c + "\n")
        nc = native_cmd(args, k, jobs, out, log) if args.native else None
        if nc:
            with open(os.path.join(rd, f"w{k}.cmd"), "w") as f:
                f.write(nc + "\n")
        if args.dry:
            print(nc or c)
            continue
        if nc:
            procs.append(subprocess.Popen(nc, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            continue
        env = dict(os.environ, MSYS_NO_PATHCONV="1")
        procs.append(subprocess.Popen(["wsl.exe", "-d", "Ubuntu", "--", "bash", "-c", c], env=env,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    rcs = [p.wait() for p in procs]
    el = time.time() - t0
    if args.dry:
        return
    with PoolLock():
        pool = Pool()  # re-read: other drivers may have admitted meanwhile
        rows = []
        gain = 0
        seen = 0
        for out in outs:
            for pid, prog in read_rblocks(out):
                seen += 1
                gain += pool.offer(pid, prog, args.tag, rows)
        if rows:
            pool.save(rows)
    rec = {"tag": args.tag, "engine": args.engine, "rows": len(ids), "secs": args.secs, "workers": args.workers,
           "seed": args.seed, "order": args.order, "skip": args.skip, "cfg": args.cfg, "shi": args.shi, "slo": args.slo,
           "rb": args.rb, "elapsed": round(el, 1), "rblocks": seen, "admitted": len(rows), "saved": gain,
           "before": t_before, "after": pool.total(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "rc": rcs}
    with open(os.path.join(ROOT, "logs", "epochs.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
