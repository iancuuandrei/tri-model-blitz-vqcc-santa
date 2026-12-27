import ast, csv, json, os, subprocess, sys, hashlib, concurrent.futures

ROOT = r'D:\tri-model-blitz\03-santa-2026-elf-calc'
PUZ_CSV = os.path.join(ROOT, r'data\official\puzzles.csv')
VERIFIER = os.path.join(ROOT, r'target\release\elf-calc.exe')
PUB_CSV = r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'
BASE_DIR = os.path.join(ROOT, r'sota_strike\santa_neon_forensic_pt_lll')
W4_DIR = os.path.join(BASE_DIR, 'wave4')
BIN_DIR = os.path.join(W4_DIR, 'bin')
PROF_JSON = os.path.join(BASE_DIR, 'official_profile.json')
VENDOR_SLOW = r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\vendor\slow_cooling'

def load_puzzles():
    puz = {}
    order = []
    with open(PUZ_CSV) as f:
        for r in csv.DictReader(f):
            pid = r['id']
            order.append(pid)
            puz[pid] = (ast.literal_eval(r['starting_values']), ast.literal_eval(r['targets']),
                        int(r['value_limit']), int(r['registers']))
    return order, puz

def load_sub(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            d[r['id']] = ast.literal_eval(r['program'])
    return d

def verify_prog_py(pinfo, prog):
    st, tg, L, regs = pinfo
    if len(prog) > 4096: return False
    R = [0] * regs
    dfn = [False] * regs
    for i, v in enumerate(st):
        R[i] = v; dfn[i] = True
    need = set(tg) - set(st)
    for op, a, b, d in prog:
        if not (0 <= a < regs and 0 <= b < regs and 0 <= d < regs and dfn[a] and dfn[b]): return False
        x, y = R[a], R[b]
        if op == '+': v = x + y
        elif op == '-':
            if x <= y: return False
            v = x - y
        elif op == '*': v = x * y
        elif op == '/':
            if y == 0 or x % y != 0: return False
            v = x // y
        else: return False
        if v < 1 or v > L: return False
        R[d] = v; dfn[d] = True; need.discard(v)
    return len(need) == 0

def write_sub(path, order, progs):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'program'])
        for pid in order:
            pr = progs[pid]
            s = '[' + ','.join(f'["{op}",{a},{b},{d}]' for op, a, b, d in pr) + ']'
            w.writerow([pid, s])

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def write_gcg_jobs(path, ids_secs_seeds, progs):
    with open(path, 'w') as f:
        for pid, secs, seed in ids_secs_seeds:
            pr = progs[pid]
            f.write(f"J {pid} {secs:.1f} {seed} {len(pr)}")
            for op, a, b, d in pr:
                f.write(f" {op} {a} {b} {d}")
            f.write("\n")

def write_pfmt(path, ids, puz, progs):
    with open(path, 'w') as f:
        for pid in ids:
            st, tg, L, regs = puz[pid]
            pr = progs[pid]
            f.write(f"P {pid} {len(st)} " + ' '.join(map(str, st)) +
                    f" {len(tg)} " + ' '.join(map(str, tg)) +
                    f" {L} {regs} {len(pr)}\n")
            for op, a, b, d in pr:
                f.write(f"{op} {a} {b} {d}\n")

def parse_r_output(path):
    # Parses R <pid> <oldLen> <newLen> followed by <newLen> op lines; also collects V/U raw value sets!
    res = {}
    unfit = {}
    if not os.path.exists(path): return res, unfit
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    i = 0
    while i < len(lines):
        toks = lines[i].split()
        if toks[0] == 'R' and len(toks) >= 4:
            pid = toks[1]; n = int(toks[3])
            prog = []
            for k in range(1, n + 1):
                if i + k < len(lines):
                    t = lines[i + k].split()
                    if len(t) == 4:
                        prog.append([t[0], int(t[1]), int(t[2]), int(t[3])])
            if len(prog) == n:
                if pid not in res or len(prog) < len(res[pid]):
                    res[pid] = prog
            i += n + 1
        elif toks[0] in ('V', 'U') and len(toks) >= 4:
            pid = toks[1]
            vals = [int(x) for x in toks[3:]] if toks[0] == 'V' else [int(x) for x in toks[4:]]
            unfit.setdefault(pid, []).append(vals)
            i += 1
        else:
            i += 1
    return res, unfit

def run_verify(csv_path, pub):
    out = subprocess.check_output([VERIFIER, 'verify', '--input', PUZ_CSV, '--submission', csv_path], text=True)
    progs = load_sub(csv_path)
    exact_pub = sum(1 for k in progs if progs[k] == pub[k])
    beats_pub = [(len(progs[k]) - len(pub[k]), k, len(progs[k]), len(pub[k])) for k in progs if len(progs[k]) < len(pub[k])]
    ties_pub = sum(1 for k in progs if len(progs[k]) == len(pub[k]))
    score = sum(len(v) for v in progs.values())
    print(out.strip())
    print(f"CLEAN-ROOM AUDIT: score={score:,} | exact_pub={exact_pub} | beats_pub={len(beats_pub)} | ties_pub={ties_pub} | sha256={sha256_file(csv_path)}")
    if beats_pub:
        beats_pub.sort()
        print("STRICT CLEAN-ROOM BEATS BELOW 123,788:")
        for d, k, lo, lp in beats_pub[:30]:
            print(f"  {k}: cleanroom={lo} vs pub={lp} (delta={d:+d})")
    assert exact_pub == 0, f"COMPLIANCE VIOLATION: exact_pub={exact_pub}"
    return score, beats_pub, ties_pub

def run_gcg_batch(tag, in_csv, out_csv, jobs_spec, cfg_path, secs, cyc, rb, repair, threads=3):
    order, puz = load_puzzles()
    progs = load_sub(in_csv)
    pub = load_sub(PUB_CSV)
    job_file = os.path.join(W4_DIR, f"{tag}.jobs")
    raw_out = os.path.join(W4_DIR, f"{tag}.out")
    if os.path.exists(raw_out): os.remove(raw_out)
    write_gcg_jobs(job_file, jobs_spec, progs)
    cmd = [
        os.path.join(BIN_DIR, 'gcg.exe'),
        '--puzzles', PUZ_CSV,
        '--best', in_csv,
        '--jobs', job_file,
        '--out', raw_out,
        '--cfg', cfg_path,
        '--secs', str(secs),
        '--cyc', str(cyc),
        '--rb', str(rb),
        '--repair', str(repair),
        '--threads', str(min(3, threads)),
    ]
    print("RUN:", ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    found, unfit = parse_r_output(raw_out)
    saved = 0; imp_cnt = 0
    for pid, pr in found.items():
        if len(pr) < len(progs[pid]) and verify_prog_py(puz[pid], pr) and pr != pub[pid]:
            saved += len(progs[pid]) - len(pr)
            progs[pid] = pr
            imp_cnt += 1
    write_sub(out_csv, order, progs)
    print(f"[{tag}] Improved {imp_cnt}/{len(jobs_spec)} puzzles, saved -{saved} ops! Unfit raw dumps: {len(unfit)} puzzles")
    run_verify(out_csv, pub)
    return saved, unfit

def run_hyperwalk_batch(tag, in_csv, out_csv, ids, secs, seed, spare=4, var_csv=None, threads=3):
    order, puz = load_puzzles()
    progs = load_sub(in_csv)
    pub = load_sub(PUB_CSV)
    var_progs = load_sub(var_csv) if var_csv and os.path.exists(var_csv) else None
    hw_exe = os.path.join(BIN_DIR, 'hyperwalk.exe')

    def run_one(idx_pid):
        idx, pid = idx_pid
        pf = os.path.join(W4_DIR, f"{tag}_{pid}.pfmt")
        vf = os.path.join(W4_DIR, f"{tag}_{pid}.var")
        write_pfmt(pf, [pid], puz, progs)
        cmd = [hw_exe, '--time', str(secs), '--seed', str(seed + idx * 97),
               '--spare', str(spare), '--rb', '0.55', '--pair', '0.25', '--deep', '0.65',
               '--cycles', '2', '--sched-tries', '24', '--sched-iters', '150000', '--verbose']
        if var_progs and pid in var_progs:
            write_pfmt(vf, [pid], puz, var_progs)
            cmd += ['--variants', vf]
        with open(pf, 'r') as fin:
            p = subprocess.run(cmd, stdin=fin, capture_output=True, text=True)
        try: os.remove(pf)
        except OSError: pass
        if os.path.exists(vf):
            try: os.remove(vf)
            except OSError: pass
        return pid, p.stdout, p.stderr

    out_path = os.path.join(W4_DIR, f"{tag}.hw.out")
    saved = 0; imp_cnt = 0
    with open(out_path, 'w') as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, threads)) as ex:
            for pid, so, se in ex.map(run_one, list(enumerate(ids))):
                fout.write(so)
                if se.strip():
                    for ln in se.strip().splitlines()[-1:]:
                        print("  HW:", ln, flush=True)
    found, unfit = parse_r_output(out_path)
    for pid, pr in found.items():
        if len(pr) < len(progs[pid]) and verify_prog_py(puz[pid], pr) and pr != pub[pid]:
            saved += len(progs[pid]) - len(pr)
            progs[pid] = pr
            imp_cnt += 1
    write_sub(out_csv, order, progs)
    print(f"[{tag}] HyperWalk improved {imp_cnt}/{len(ids)} puzzles, saved -{saved} ops!")
    run_verify(out_csv, pub)
    return saved, unfit

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'smoke':
        in_csv = os.path.join(BASE_DIR, 'submission_forensic_pt.csv')
        pids = ['scored_0369', 'scored_0744', 'scored_0941', 'scored_0698', 'scored_0532', 'scored_0951']
        jobs = [(pid, 15.0, 4201 + i) for i, pid in enumerate(pids)]
        run_gcg_batch('smoke_gcg', in_csv, os.path.join(W4_DIR, 'smoke_gcg.csv'),
                      jobs, os.path.join(VENDOR_SLOW, 'anneal.cfg'), secs=15, cyc=15, rb=0.45, repair=12, threads=3)
        run_hyperwalk_batch('smoke_hw', os.path.join(W4_DIR, 'smoke_gcg.csv'),
                            os.path.join(W4_DIR, 'smoke_hw.csv'), pids, secs=10, seed=7771, spare=4,
                            var_csv=os.path.join(BASE_DIR, 'cleanroom_stage1.csv'), threads=3)
