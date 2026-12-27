import ast, csv, json, math, os, subprocess, sys, hashlib
from collections import defaultdict

ROOT = r'D:\tri-model-blitz\03-santa-2026-elf-calc'
PUZ_CSV = os.path.join(ROOT, r'data\official\puzzles.csv')
VERIFIER = os.path.join(ROOT, r'target\release\elf-calc.exe')
PUB_CSV = r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'
CORROB_CSV = r'D:\tri-model-blitz\00-alphaevolve-arena\corroborated_final\santa_cleanroom_corroborated.csv'
BASE_DIR = os.path.join(ROOT, r'sota_strike\santa_neon_forensic_pt_lll')
W4_DIR = os.path.join(BASE_DIR, 'wave4')
BIN_DIR = os.path.join(W4_DIR, 'bin')
PROF_JSON = os.path.join(BASE_DIR, 'official_profile.json')

def load_puzzles():
    puz, order = {}, []
    with open(PUZ_CSV) as f:
        for r in csv.DictReader(f):
            pid = r['id']; order.append(pid)
            puz[pid] = (ast.literal_eval(r['starting_values']), ast.literal_eval(r['targets']),
                        int(r['value_limit']), int(r['registers']))
    return order, puz

def load_sub(path):
    with open(path) as f:
        return {r['id']: ast.literal_eval(r['program']) for r in csv.DictReader(f)}

def verify_prog_py(pinfo, prog):
    st, tg, L, regs = pinfo
    if len(prog) > 4096: return False
    R = [0] * regs; dfn = [False] * regs
    for i, v in enumerate(st): R[i] = v; dfn[i] = True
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
        w = csv.writer(f); w.writerow(['id', 'program'])
        for pid in order:
            s = '[' + ','.join(f'["{op}",{a},{b},{d}]' for op, a, b, d in progs[pid]) + ']'
            w.writerow([pid, s])

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''): h.update(chunk)
    return h.hexdigest()

def audit_and_verify(csv_path, pub, prof):
    out = subprocess.check_output([VERIFIER, 'verify', '--input', PUZ_CSV, '--submission', csv_path], text=True)
    progs = load_sub(csv_path)
    exact_pub = sum(1 for k in progs if progs[k] == pub[k])
    assert exact_pub == 0, f"COMPLIANCE VIOLATION: exact_pub={exact_pub}!"
    fam_t = defaultdict(lambda: [0,0,0,0,0,0])
    beats = []
    for pid, pr in progs.items():
        f = prof[pid]; lo, lp = len(pr), len(pub[pid])
        fam_t[f][0]+=1; fam_t[f][1]+=lo; fam_t[f][2]+=lp
        if lo < lp: fam_t[f][3]+=1; beats.append((lo - lp, pid, f, lo, lp))
        elif lo == lp: fam_t[f][4]+=1
        elif lo - lp <= 5: fam_t[f][5]+=1
    tot = sum(len(v) for v in progs.values())
    print(out.strip(), flush=True)
    print(f"=== AUDIT {os.path.basename(csv_path)}: score={tot:,} | exact_pub={exact_pub} | beats_pub={len(beats)} | ties_pub={sum(x[4] for x in fam_t.values())} | sha256={sha256_file(csv_path)} ===", flush=True)
    for f in ['tiny','multiplicative','shared','mixed','independent']:
        n,lo,lp,bt,ti,n5 = fam_t[f]
        print(f"  {f:15s}: n={n:3d} ours={lo:6d} pub={lp:6d} gap={lo-lp:+6d} beats={bt:2d} ties={ti:2d} <=+5={n5:3d}", flush=True)
    if beats:
        beats.sort()
        print("  STRICT CLEAN-ROOM BEATS BELOW 123,788:", flush=True)
        for d, pid, f, lo, lp in beats[:30]:
            print(f"    {pid} ({f}): cleanroom={lo} vs pub={lp} ({d:+d})", flush=True)
    return tot, beats

def parse_r_file(path):
    res = {}
    if not os.path.exists(path): return res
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
                    if len(t) == 4: prog.append([t[0], int(t[1]), int(t[2]), int(t[3])])
            if len(prog) == n and (pid not in res or len(prog) < len(res[pid])):
                res[pid] = prog
            i += n + 1
        else:
            i += 1
    return res

def merge_r_into(progs, puz, pub, r_path):
    found = parse_r_file(r_path)
    saved = 0; cnt = 0
    for pid, pr in found.items():
        if len(pr) < len(progs[pid]) and verify_prog_py(puz[pid], pr) and pr != pub[pid]:
            saved += len(progs[pid]) - len(pr)
            progs[pid] = pr; cnt += 1
    return cnt, saved

def write_gcg_jobs(path, specs, progs_map):
    with open(path, 'w') as f:
        for pid, secs, seed in specs:
            pr = progs_map[pid]
            f.write(f"J {pid} {secs:.1f} {seed} {len(pr)}")
            for op, a, b, d in pr: f.write(f" {op} {a} {b} {d}")
            f.write("\n")

def run_gcg_and_rescue(tag, in_csv, out_csv, specs, cfg_path, secs, cyc, rb, repair, resc_secs=8.0, custom_progs=None):
    order, puz = load_puzzles()
    progs = load_sub(in_csv)
    pub = load_sub(PUB_CSV)
    prof = {r['id']: r['fam'] for r in json.load(open(PROF_JSON))}
    job_p = os.path.join(W4_DIR, f"{tag}.jobs")
    raw_p = os.path.join(W4_DIR, f"{tag}.out")
    resc_p = os.path.join(W4_DIR, f"{tag}_resc.out")
    for p in (raw_p, resc_p):
        if os.path.exists(p): os.remove(p)
    write_gcg_jobs(job_p, specs, custom_progs if custom_progs is not None else progs)
    cmd = [os.path.join(BIN_DIR, 'gcg_dump.exe'), '--puzzles', PUZ_CSV, '--best', in_csv,
           '--jobs', job_p, '--out', raw_p, '--cfg', cfg_path,
           '--secs', str(secs), '--cyc', str(cyc), '--rb', str(rb), '--repair', str(repair), '--threads', '3']
    print(f"\n=== [{tag}] Launching gcg_dump on {len(specs)} jobs (secs={secs}, cyc={cyc}, repair={repair}) ===", flush=True)
    subprocess.run(cmd, check=True)
    cnt1, sav1 = merge_r_into(progs, puz, pub, raw_p)
    write_sub(out_csv, order, progs)
    print(f"[{tag}] gcg_dump direct wins: {cnt1} puzzles, -{sav1} ops!", flush=True)

    # Immediately run wave4_rescuer on any dumped V raw sets!
    if resc_secs > 0.5 and os.path.exists(raw_p):
        cmd_r = [os.path.join(BIN_DIR, 'wave4_rescuer.exe'), '--puzzles', PUZ_CSV, '--best', out_csv,
                 '--in', raw_p, '--out', resc_p, '--secs', str(resc_secs), '--threads', '3']
        subprocess.run(cmd_r, check=True)
        cnt2, sav2 = merge_r_into(progs, puz, pub, resc_p)
        if cnt2 > 0:
            write_sub(out_csv, order, progs)
            print(f"[{tag}] wave4_rescuer EXTRA rescues: {cnt2} puzzles, -{sav2} ops!", flush=True)

    audit_and_verify(out_csv, pub, prof)

# Build valid clean-room seed injecting an exact-division 3..5 target LCM hub P = lcm(T_1..T_k) <= L!
def inject_lcm_hub_prog(pinfo, base_prog):
    st, tg, L, regs = pinfo
    ts = sorted(set(tg))
    # Find largest exact-division LCM cluster P <= L with P not in ts and size >= 3
    best_cluster = []; best_P = 0
    for i in range(len(ts)):
        a = ts[i]
        if a < 10: continue
        for j in range(i + 1, len(ts)):
            b = ts[j]
            g = math.gcd(a, b)
            lcm_ab = (a // g) * b
            if lcm_ab > L or lcm_ab == b: continue
            cl = [t for t in ts if lcm_ab % t == 0]
            if len(cl) > len(best_cluster) or (len(cl) == len(best_cluster) and lcm_ab < best_P):
                best_cluster = cl; best_P = lcm_ab
    if len(best_cluster) < 3 or best_P == 0:
        return None, 0, 0
    # Check if best_P is already computed in base_prog
    R = [0] * regs; dfn = [False] * regs
    for i, v in enumerate(st): R[i] = v; dfn[i] = True
    seen = set(st)
    for op, a, b, d in base_prog:
        x, y = R[a], R[b]
        v = x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        R[d] = v; dfn[d] = True; seen.add(v)
    if best_P in seen:
        return None, len(best_cluster), best_P

    # Append a tiny 2-register clean-room block at end of base_prog that computes best_P = T_max * q and all quotients q_j = best_P // T_j!
    # Pick the largest target T_0 in best_cluster (so multiplier q0 = best_P // T_0 is minimal!)
    t0 = max(best_cluster)
    # Find the LAST step where t0 is held in a register in base_prog; if overwritten later, emit right after t0 is produced!
    t0_reg = -1; insert_pos = -1
    R = [0] * regs
    for i, v in enumerate(st): R[i] = v
    for step, (op, a, b, d) in enumerate(base_prog):
        x, y = R[a], R[b]
        v = x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        R[d] = v
        if v == t0: t0_reg = d; insert_pos = step + 1
    if t0_reg < 0: return None, len(best_cluster), best_P

    # Collect registers still needed AFTER insert_pos so we only touch dead/free scratch regs!
    live_after = set()
    for step in range(insert_pos, len(base_prog)):
        op, a, b, d = base_prog[step]
        live_after.add(a); live_after.add(b)
    # Free regs = regs not in live_after and != t0_reg
    free_regs = [r for r in range(regs) if r != t0_reg and r not in live_after]
    if len(free_regs) < 3:
        # Use end of program (all regs are dead at end except we need t0 -> recompute or just check end!)
        R = [0] * regs
        for i, v in enumerate(st): R[i] = v
        for op, a, b, d in base_prog:
            x, y = R[a], R[b]
            R[d] = x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        for r in range(regs):
            if R[r] == t0: t0_reg = r; insert_pos = len(base_prog); free_regs = [rr for rr in range(regs) if rr != t0_reg]; break
        if len(free_regs) < 3: return None, len(best_cluster), best_P

    r1, acc, rP = free_regs[0], free_regs[1], free_regs[2]
    inj = []
    # Make 1 = t0 / t0 in r1
    inj.append(['/', t0_reg, t0_reg, r1])
    def emit_const(val, dst):
        if val == 1: return r1
        bits = val.bit_length()
        cur = r1
        for bi in range(bits - 2, -1, -1):
            inj.append(['+', cur, cur, dst]); cur = dst
            if (val >> bi) & 1: inj.append(['+', cur, r1, dst])
        return dst
    q0 = best_P // t0
    rq0 = emit_const(q0, acc)
    inj.append(['*', t0_reg, rq0, rP])
    # Also emit all small divisors q_j = best_P // t_j so gcg's triangle table immediately sees P / q_j == t_j!
    for tj in best_cluster:
        qj = best_P // tj
        if qj >= 2 and qj <= 10000 and qj != q0:
            emit_const(qj, acc)
    new_prog = base_prog[:insert_pos] + inj + base_prog[insert_pos:]
    if verify_prog_py(pinfo, new_prog):
        return new_prog, len(best_cluster), best_P
    return None, len(best_cluster), best_P

def cmd_build_base():
    order, puz = load_puzzles()
    pub = load_sub(PUB_CSV)
    prof = {r['id']: r['fam'] for r in json.load(open(PROF_JSON))}
    cor = load_sub(CORROB_CSV)
    ws = load_sub(os.path.join(W4_DIR, 'wave4_seed.csv'))
    assert sum(1 for k in cor if cor[k] == pub[k]) == 0
    best = {}
    ws_w = 0
    for pid in order:
        if len(ws[pid]) < len(cor[pid]): best[pid] = ws[pid]; ws_w += 1
        else: best[pid] = cor[pid]
    out_csv = os.path.join(W4_DIR, 'wave4_base.csv')
    write_sub(out_csv, order, best)
    print(f"Built wave4_base.csv (ws_wins={ws_w})")
    audit_and_verify(out_csv, pub, prof)

def cmd_strike4a1():
    # Strike 4A-1: Fast high-throughput gcg_dump (w4_anneal.cfg) across top 360 non-tied < 200-op puzzles!
    order, puz = load_puzzles()
    in_csv = os.path.join(W4_DIR, 'wave4b_lcm.csv')
    if not os.path.exists(in_csv): in_csv = os.path.join(W4_DIR, 'wave4_base.csv')
    progs = load_sub(in_csv)
    pub = load_sub(PUB_CSV)

    # Also refresh from corroborated file if newer/better on any puzzle
    if os.path.exists(CORROB_CSV):
        cor = load_sub(CORROB_CSV)
        if sum(1 for k in cor if cor[k] == pub[k]) == 0:
            cw = 0
            for pid in order:
                if len(cor[pid]) < len(progs[pid]): progs[pid] = cor[pid]; cw += 1
            if cw:
                print(f"Refreshed {cw} clean-room puzzles from corroborated file!", flush=True)
                write_sub(in_csv, order, progs)

    sub200 = []
    for pid in order:
        lo, lp = len(progs[pid]), len(pub[pid])
        gap = lo - lp
        if gap > 0 and lo < 200:
            sub200.append((gap, lo, pid))
    sub200.sort(reverse=True)
    # Include top 330 highest-gap <200-op + top 30 gap==1 largest beat hunters!
    picked = [pid for _, _, pid in sub200[:330]]
    pset = set(picked)
    hunters = sorted([(len(progs[p])-len(pub[p]), -len(pub[p]), p) for p in order if 0 <= len(progs[p])-len(pub[p]) <= 1 and len(pub[p]) >= 75 and p not in pset])
    for _, _, pid in hunters[:30]: picked.append(pid)

    s1_specs = [(pid, 10.0, 41001 + i) for i, pid in enumerate(picked)]
    out_4a1 = os.path.join(W4_DIR, 'wave4a_sub200.csv')
    run_gcg_and_rescue('w4a_sub200', in_csv, out_4a1, s1_specs,
                       os.path.join(W4_DIR, 'w4_anneal.cfg'), secs=10, cyc=10, rb=0.45, repair=5, resc_secs=4.0)

def cmd_strike4a2():
    # Strike 4A-2: 48-reg-manifold gcg_dump (w4_reheat_wall.cfg) across ALL >= 200-op puzzles!
    order, puz = load_puzzles()
    in_csv = os.path.join(W4_DIR, 'wave4a_sub200.csv')
    if not os.path.exists(in_csv): in_csv = os.path.join(W4_DIR, 'wave4b_lcm.csv')
    progs = load_sub(in_csv)
    pub = load_sub(PUB_CSV)

    if os.path.exists(CORROB_CSV):
        cor = load_sub(CORROB_CSV)
        if sum(1 for k in cor if cor[k] == pub[k]) == 0:
            cw = 0
            for pid in order:
                if len(cor[pid]) < len(progs[pid]): progs[pid] = cor[pid]; cw += 1
            if cw:
                print(f"Refreshed {cw} clean-room puzzles from corroborated file!", flush=True)
    # Also absorb any smoke-test relaxed-repair wins (e.g. test4_rel.out)!
    t4r = os.path.join(W4_DIR, 'test4_rel.out')
    if os.path.exists(t4r):
        c_t4, s_t4 = merge_r_into(progs, puz, pub, t4r)
        if c_t4: print(f"Absorbed {c_t4} relaxed-repair wins (-{s_t4} ops) from test4_rel.out!", flush=True)
    write_sub(in_csv, order, progs)

    ge200 = []
    for pid in order:
        lo, lp = len(progs[pid]), len(pub[pid])
        if lo >= 200 and lo > lp:
            ge200.append((lo - lp, lo, pid))
    ge200.sort(reverse=True)
    s2_specs = [(pid, 12.0, 51001 + i) for i, (_, _, pid) in enumerate(ge200)]
    out_4a2 = os.path.join(W4_DIR, 'wave4a_all.csv')
    run_gcg_and_rescue('w4a_ge200', in_csv, out_4a2, s2_specs,
                       os.path.join(W4_DIR, 'w4_reheat_wall.cfg'), secs=12, cyc=12, rb=0.45, repair=14, resc_secs=5.0)

def cmd_strike4b_lcm():
    # Dedicated 38+ puzzle Exact-Division LCM-Hub Synthesizer -> gcg_dump!
    in_csv = os.path.join(W4_DIR, 'wave4a_all.csv')
    if not os.path.exists(in_csv): in_csv = os.path.join(W4_DIR, 'wave4_base.csv')
    order, puz = load_puzzles()
    progs = load_sub(in_csv)
    pub = load_sub(PUB_CSV)
    custom = {}
    specs = []
    for idx, pid in enumerate(order):
        np, clsz, ph = inject_lcm_hub_prog(puz[pid], progs[pid])
        if np is not None:
            custom[pid] = np
            specs.append((pid, 18.0, 61001 + idx))
    print(f"Synthesized {len(specs)} clean-room Exact-Division LCM-hub seed programs (3..5 target clusters)!", flush=True)
    out_4b = os.path.join(W4_DIR, 'wave4b_lcm.csv')
    if specs:
        run_gcg_and_rescue('w4b_lcm', in_csv, out_4b, specs,
                           os.path.join(W4_DIR, 'w4_anneal.cfg'), secs=18, cyc=18, rb=0.50, repair=8, resc_secs=6.0,
                           custom_progs=custom)
    else:
        write_sub(out_4b, order, progs)

def cmd_strike4c_deep():
    # Deep 25s gcg_dump strike on top 180 highest-gap remaining puzzles + top 60 +1/+2 beat hunters!
    in_csv = os.path.join(W4_DIR, 'wave4b_lcm.csv')
    if not os.path.exists(in_csv): in_csv = os.path.join(W4_DIR, 'wave4a_all.csv')
    order, puz = load_puzzles()
    progs = load_sub(in_csv)
    pub = load_sub(PUB_CSV)
    prof = {r['id']: r['fam'] for r in json.load(open(PROF_JSON))}

    # Refresh with latest corroborated clean-room file if it got even better in the meantime!
    if os.path.exists(CORROB_CSV):
        cor = load_sub(CORROB_CSV)
        if sum(1 for k in cor if cor[k] == pub[k]) == 0:
            cw = 0
            for pid in order:
                if len(cor[pid]) < len(progs[pid]): progs[pid] = cor[pid]; cw += 1
            if cw:
                print(f"Refreshed {cw} improved clean-room puzzles from corroborated file!", flush=True)
                write_sub(in_csv, order, progs)

    sub_specs, ge_specs = [], []
    # Top 120 highest-gap >= 200 ops + Top 120 highest-gap < 200 ops + Top 50 beat hunters (gap 0..2, len >= 60)!
    gaps_sub = sorted([(len(progs[p])-len(pub[p]), p) for p in order if len(progs[p]) < 200 and len(progs[p]) > len(pub[p])], reverse=True)
    gaps_ge  = sorted([(len(progs[p])-len(pub[p]), p) for p in order if len(progs[p]) >= 200 and len(progs[p]) > len(pub[p])], reverse=True)
    hunters  = sorted([(len(progs[p])-len(pub[p]), -len(pub[p]), p) for p in order if 0 <= len(progs[p])-len(pub[p]) <= 2 and len(pub[p]) >= 60])

    picked_sub = set()
    for _, pid in gaps_sub[:110]: picked_sub.add(pid)
    for _, _, pid in hunters[:50]: picked_sub.add(pid)
    sub_specs = [(pid, 20.0, 71001 + i) for i, pid in enumerate(sorted(picked_sub))]
    ge_specs  = [(pid, 22.0, 81001 + i) for i, (_, pid) in enumerate(gaps_ge[:110])]

    mid_csv = os.path.join(W4_DIR, 'wave4c_mid.csv')
    fin_csv = os.path.join(W4_DIR, 'submission_wave4_cleanroom.csv')
    run_gcg_and_rescue('w4c_sub', in_csv, mid_csv, sub_specs,
                       os.path.join(W4_DIR, 'w4_anneal.cfg'), secs=20, cyc=20, rb=0.50, repair=8, resc_secs=0.0)
    run_gcg_and_rescue('w4c_ge', mid_csv, fin_csv, ge_specs,
                       os.path.join(W4_DIR, 'w4_reheat_wall.cfg'), secs=22, cyc=22, rb=0.45, repair=18, resc_secs=8.0)

def prog_values(pinfo, prog):
    st, tg, L, regs = pinfo
    R = [0] * regs
    for i, v in enumerate(st): R[i] = v
    vals = []
    seen = set(st)
    for op, a, b, d in prog:
        x, y = R[a], R[b]
        v = x+y if op=='+' else x-y if op=='-' else x*y if op=='*' else x//y
        R[d] = v
        if v not in seen:
            vals.append(v); seen.add(v)
    return vals

def cmd_merge_corrob():
    # Fuse wave4a_all.csv with latest corroborated clean-room file (asserting exact_pub == 0)!
    order, puz = load_puzzles()
    pub = load_sub(PUB_CSV)
    prof = {r['id']: r['fam'] for r in json.load(open(PROF_JSON))}
    in_csv = os.path.join(W4_DIR, 'wave4a_all.csv')
    progs = load_sub(in_csv)
    cor = load_sub(CORROB_CSV)
    assert sum(1 for k in cor if cor[k] == pub[k]) == 0
    cw, csav = 0, 0
    for pid in order:
        if len(cor[pid]) < len(progs[pid]) and verify_prog_py(puz[pid], cor[pid]):
            csav += len(progs[pid]) - len(cor[pid])
            progs[pid] = cor[pid]; cw += 1
    out_csv = os.path.join(W4_DIR, 'wave4_fused.csv')
    write_sub(out_csv, order, progs)
    print(f"Fused wave4a_all + corroborated ({cw} puzzles from corrob, -{csav} ops) -> wave4_fused.csv", flush=True)
    audit_and_verify(out_csv, pub, prof)

def cmd_strike4c_sub():
    # Sweep ALL remaining <200-op non-tied puzzles (including the 1 remaining tiny!) + 50 beat hunters (gap==0, len>=75)!
    order, puz = load_puzzles()
    pub = load_sub(PUB_CSV)
    in_csv = os.path.join(W4_DIR, 'wave4_fused.csv')
    if not os.path.exists(in_csv): in_csv = os.path.join(W4_DIR, 'wave4a_all.csv')
    progs = load_sub(in_csv)
    if os.path.exists(CORROB_CSV):
        cor = load_sub(CORROB_CSV)
        if sum(1 for k in cor if cor[k] == pub[k]) == 0:
            cw = 0
            for pid in order:
                if len(cor[pid]) < len(progs[pid]) and verify_prog_py(puz[pid], cor[pid]):
                    progs[pid] = cor[pid]; cw += 1
            if cw:
                print(f"Refreshed {cw} clean-room puzzles from corroborated file!", flush=True)
                write_sub(in_csv, order, progs)

    # Identify puzzles NOT yet run in 4a1 OR still having gap >= 2 (prioritize untouched + small gap + tiny!)
    ran_4a1 = set()
    j4a1 = os.path.join(W4_DIR, 'w4a_sub200.jobs')
    if os.path.exists(j4a1):
        with open(j4a1) as f:
            for l in f:
                t = l.split()
                if len(t) >= 2 and t[0] == 'J': ran_4a1.add(t[1])

    untouched = []
    re_polish = []
    hunters = []
    for pid in order:
        lo, lp = len(progs[pid]), len(pub[pid])
        gap = lo - lp
        if lo < 200 and gap > 0:
            if pid not in ran_4a1: untouched.append((gap, lo, pid))
            elif gap >= 3: re_polish.append((gap, lo, pid))
        elif lo < 200 and gap == 0 and lp >= 70:
            hunters.append((-lp, pid))

    untouched.sort(reverse=True)
    re_polish.sort(reverse=True)
    hunters.sort()

    picked = [p for _, _, p in untouched] + [p for _, _, p in re_polish[:120]] + [p for _, p in hunters[:50]]
    print(f"Strike 4C-Sub: untouched={len(untouched)} + repolish={min(120,len(re_polish))} + hunters={min(50,len(hunters))} -> total={len(picked)}", flush=True)
    specs = [(pid, 10.0, 72001 + i) for i, pid in enumerate(picked)]
    out_csv = os.path.join(W4_DIR, 'wave4c_sub.csv')
    run_gcg_and_rescue('w4c_sub', in_csv, out_csv, specs,
                       os.path.join(W4_DIR, 'w4_anneal.cfg'), secs=10, cyc=10, rb=0.50, repair=5, resc_secs=0.0)

def cmd_strike4d_union_pt():
    # Multi-Lineage Clean-Room Union-Crossover (`U` jobs in gcg_dump) + 8-Replica Parallel Tempering (`w4_pt_wall.cfg`) + Relaxed Repair!
    order, puz = load_puzzles()
    pub = load_sub(PUB_CSV)
    prof = {r['id']: r['fam'] for r in json.load(open(PROF_JSON))}
    in_csv = os.path.join(W4_DIR, 'wave4r_rescued.csv')
    if not os.path.exists(in_csv): in_csv = os.path.join(W4_DIR, 'wave4c_sub.csv')
    if not os.path.exists(in_csv): in_csv = os.path.join(W4_DIR, 'wave4_fused.csv')
    progs = load_sub(in_csv)
    if os.path.exists(CORROB_CSV):
        cor = load_sub(CORROB_CSV)
        if sum(1 for k in cor if cor[k] == pub[k]) == 0:
            cw = 0
            for pid in order:
                if len(cor[pid]) < len(progs[pid]) and verify_prog_py(puz[pid], cor[pid]):
                    progs[pid] = cor[pid]; cw += 1
            if cw:
                print(f"Refreshed {cw} clean-room puzzles from corroborated file!", flush=True)
    t3p = os.path.join(W4_DIR, 'test3_pt.out')
    if os.path.exists(t3p):
        c3, s3 = merge_r_into(progs, puz, pub, t3p)
        if c3: print(f"Absorbed {c3} PT smoke-test wins (-{s3} ops, incl. tiny 27/27!) from test3_pt.out!", flush=True)
    write_sub(in_csv, order, progs)

    # Load ALL independent 100% clean-room donor lineages (verify exact_pub == 0 on every donor!)
    donor_paths = [
        os.path.join(W4_DIR, 'wave4a_all.csv'),
        os.path.join(W4_DIR, 'wave4c_sub.csv'),
        os.path.join(BASE_DIR, 'submission_forensic_pt.csv'),
        os.path.join(BASE_DIR, 'cleanroom_stage1.csv'),
        r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_astra_latent_bilinear_118k\submission_latent_bilinear_cleanroom.csv',
        r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_astra_cleanroom_grandmaster\submission_cleanroom_astra.csv',
        r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_egraph_steiner\submission_egraph_steiner.csv',
        CORROB_CSV,
    ]
    donors = []
    for dp in donor_paths:
        if os.path.exists(dp):
            d = load_sub(dp)
            if sum(1 for k in d if d[k] == pub[k]) == 0:
                donors.append((os.path.basename(dp), d))
    print(f"Loaded {len(donors)} verified 0-public-copy clean-room donor lineages for Union-Crossover!", flush=True)

    # Target top 160 highest-gap puzzles overall (both >=200 and <200)!
    ranked = sorted([(len(progs[p]) - len(pub[p]), len(progs[p]), p) for p in order if len(progs[p]) > len(pub[p])], reverse=True)
    target_pids = [p for _, _, p in ranked[:160]]

    job_p = os.path.join(W4_DIR, 'w4d_union_pt.jobs')
    raw_p = os.path.join(W4_DIR, 'w4d_union_pt.out')
    resc_p = os.path.join(W4_DIR, 'w4d_union_pt_resc.out')
    for fp in (raw_p, resc_p):
        if os.path.exists(fp): os.remove(fp)

    u_cnt, j_cnt = 0, 0
    with open(job_p, 'w') as f:
        for i, pid in enumerate(target_pids):
            pinfo = puz[pid]
            v_main = prog_values(pinfo, progs[pid])
            s_main = set(v_main)
            best_union = None; best_score = -1
            for dname, dmap in donors:
                if pid not in dmap: continue
                if len(dmap[pid]) > len(progs[pid]) + 35: continue
                v_don = prog_values(pinfo, dmap[pid])
                s_don = set(v_don)
                novel = [v for v in v_don if v not in s_main]
                shared = len(s_main & s_don)
                if len(novel) < 8: continue
                cap_n = 490 - len(v_main) - len(pinfo[0])
                if cap_n < 15: continue
                u_vals = list(v_main) + novel[:cap_n]
                sc = shared * 2 + min(len(novel), cap_n) - abs(len(dmap[pid]) - len(progs[pid])) * 3
                if sc > best_score:
                    best_score = sc; best_union = u_vals
            if best_union is not None:
                f.write(f"U {pid} 14.0 {82001 + i} {len(progs[pid])} {len(best_union)}")
                for v in best_union: f.write(f" {v}")
                f.write("\n"); u_cnt += 1
            else:
                pr = progs[pid]
                f.write(f"J {pid} 14.0 {82001 + i} {len(pr)}")
                for op, a, b, d in pr: f.write(f" {op} {a} {b} {d}")
                f.write("\n"); j_cnt += 1

    print(f"Launching Strike 4D Union-Crossover + 8-Replica PT + Straddler Repair v3: {u_cnt} U-jobs + {j_cnt} J-jobs (secs=14, repair=14, threads=3)!", flush=True)
    cmd = [os.path.join(BIN_DIR, 'gcg_dump.exe'), '--puzzles', PUZ_CSV, '--best', in_csv,
           '--jobs', job_p, '--out', raw_p, '--cfg', os.path.join(W4_DIR, 'w4_pt_wall.cfg'),
           '--secs', '14', '--cyc', '14', '--rb', '0.45', '--repair', '14', '--threads', '3']
    subprocess.run(cmd, check=True)
    cnt1, sav1 = merge_r_into(progs, puz, pub, raw_p)
    out_csv = os.path.join(W4_DIR, 'submission_wave4_cleanroom.csv')
    write_sub(out_csv, order, progs)
    print(f"[w4d_union_pt] direct wins: {cnt1} puzzles, -{sav1} ops!", flush=True)
    audit_and_verify(out_csv, pub, prof)

def cmd_strike4r_rescue():
    # Pure Straddler-Targeted Relaxed Repair (`secs=0, repair=18, slack<=8`) on ALL trapped V raw sets from w4a_ge200.out!
    order, puz = load_puzzles()
    pub = load_sub(PUB_CSV)
    prof = {r['id']: r['fam'] for r in json.load(open(PROF_JSON))}
    in_csv = os.path.join(W4_DIR, 'wave4c_sub.csv')
    if not os.path.exists(in_csv): in_csv = os.path.join(W4_DIR, 'wave4_fused.csv')
    progs = load_sub(in_csv)
    if os.path.exists(CORROB_CSV):
        cor = load_sub(CORROB_CSV)
        if sum(1 for k in cor if cor[k] == pub[k]) == 0:
            cw = 0
            for pid in order:
                if len(cor[pid]) < len(progs[pid]) and verify_prog_py(puz[pid], cor[pid]):
                    progs[pid] = cor[pid]; cw += 1
            if cw:
                print(f"Refreshed {cw} clean-room puzzles from corroborated file!", flush=True)
                write_sub(in_csv, order, progs)

    # Collect shortest raw set per puzzle across ALL .out files in W4_DIR where len < current best!
    best_raw = {}
    for fn in ['w4a_ge200.out', 'test4_rel.out', 'w4d_union_pt.out']:
        fp = os.path.join(W4_DIR, fn)
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                if not line.startswith('V '): continue
                toks = line.split()
                pid = toks[1]; vals = [int(x) for x in toks[3:]]
                st = set(puz[pid][0])
                cnt = len(set(vals) - st)
                if cnt < len(progs[pid]):
                    if pid not in best_raw or cnt < best_raw[pid][0]:
                        best_raw[pid] = (cnt, vals)

    # Sort by biggest raw savings (orig - cnt) first!
    cands = sorted([(len(progs[pid]) - cnt, pid, cnt, vals) for pid, (cnt, vals) in best_raw.items()], reverse=True)
    job_p = os.path.join(W4_DIR, 'w4r_straddler.jobs')
    out_p = os.path.join(W4_DIR, 'w4r_straddler.out')
    if os.path.exists(out_p): os.remove(out_p)
    with open(job_p, 'w') as f:
        for i, (sav, pid, cnt, vals) in enumerate(cands):
            f.write(f"U {pid} 0.0 {91001 + i} {len(progs[pid])} {len(vals)}")
            for v in vals: f.write(f" {v}")
            f.write("\n")

    print(f"Strike 4R Straddler-Targeted Relaxed Repair on {len(cands)} trapped raw sets (total raw headroom = -{sum(x[0] for x in cands)} ops)!", flush=True)
    if cands:
        cmd = [os.path.join(BIN_DIR, 'gcg_dump.exe'), '--puzzles', PUZ_CSV, '--best', in_csv,
               '--jobs', job_p, '--out', out_p, '--cfg', os.path.join(W4_DIR, 'w4_reheat_wall.cfg'),
               '--secs', '0', '--cyc', '1', '--rb', '0.45', '--repair', '18', '--threads', '3']
        subprocess.run(cmd, check=True)
        cnt1, sav1 = merge_r_into(progs, puz, pub, out_p)
        out_csv = os.path.join(W4_DIR, 'wave4r_rescued.csv')
        write_sub(out_csv, order, progs)
        print(f"[w4r_straddler] RESCUED {cnt1}/{len(cands)} trapped 48-reg-wall puzzles, -{sav1} ops!!", flush=True)
        audit_and_verify(out_csv, pub, prof)

def cmd_strike4e_pt_deep():
    # Pure zero-bloat J-job 8-Replica Parallel Tempering (`plan=3, n=8`) + Straddler-Targeted Relaxed Repair v3!
    # Part 1: Top 200 highest-gap puzzles overall (pulling latest corroborated clean-room first!) -> w4_pt_wall.cfg (14s PT + 14s repair)
    # Part 2: Top 60 beat-hunters (gap 0..1, len >= 75, <200 ops) -> w4_pt_sub.cfg (12s PT + 4s repair) hunting STRICT BEATS BELOW 123,788!
    order, puz = load_puzzles()
    pub = load_sub(PUB_CSV)
    prof = {r['id']: r['fam'] for r in json.load(open(PROF_JSON))}
    in_csv = os.path.join(W4_DIR, 'submission_wave4_cleanroom.csv')
    if not os.path.exists(in_csv): in_csv = os.path.join(W4_DIR, 'wave4r_rescued.csv')
    progs = load_sub(in_csv)
    if os.path.exists(CORROB_CSV):
        cor = load_sub(CORROB_CSV)
        if sum(1 for k in cor if cor[k] == pub[k]) == 0:
            cw, csav = 0, 0
            for pid in order:
                if len(cor[pid]) < len(progs[pid]) and verify_prog_py(puz[pid], cor[pid]):
                    csav += len(progs[pid]) - len(cor[pid])
                    progs[pid] = cor[pid]; cw += 1
            if cw:
                print(f"Refreshed {cw} clean-room puzzles (-{csav} ops) from corroborated file!", flush=True)
                write_sub(in_csv, order, progs)

    ranked = sorted([(len(progs[p]) - len(pub[p]), len(progs[p]), p) for p in order if len(progs[p]) > len(pub[p])], reverse=True)
    top200 = [(p, 14.0, 95001 + i) for i, (_, _, p) in enumerate(ranked[:200])]
    mid_csv = os.path.join(W4_DIR, 'wave4e_pt200.csv')
    run_gcg_and_rescue('w4e_pt200', in_csv, mid_csv, top200,
                       os.path.join(W4_DIR, 'w4_pt_wall.cfg'), secs=14, cyc=14, rb=0.45, repair=14, resc_secs=0.0)

    # Refresh mid_csv with latest corroborated again before beat-hunter + sub-200 PT sweep!
    progs2 = load_sub(mid_csv)
    if os.path.exists(CORROB_CSV):
        cor = load_sub(CORROB_CSV)
        if sum(1 for k in cor if cor[k] == pub[k]) == 0:
            cw = 0
            for pid in order:
                if len(cor[pid]) < len(progs2[pid]) and verify_prog_py(puz[pid], cor[pid]):
                    progs2[pid] = cor[pid]; cw += 1
            if cw:
                print(f"Refreshed {cw} puzzles from corroborated before beat-hunter PT!", flush=True)
                write_sub(mid_csv, order, progs2)

    hunters = sorted([(len(progs2[p]) - len(pub[p]), -len(pub[p]), p)
                      for p in order if 0 <= len(progs2[p]) - len(pub[p]) <= 1 and len(pub[p]) >= 65 and len(progs2[p]) < 200])
    # Also include next 80 highest-gap <200-op puzzles (ranks 200+)
    sub_hi = sorted([(len(progs2[p]) - len(pub[p]), len(progs2[p]), p)
                     for p in order if len(progs2[p]) < 200 and len(progs2[p]) > len(pub[p]) + 1], reverse=True)
    h_pids = []
    seen_h = set()
    for _, _, p in hunters[:60]:
        if p not in seen_h: h_pids.append(p); seen_h.add(p)
    for _, _, p in sub_hi[:80]:
        if p not in seen_h: h_pids.append(p); seen_h.add(p)
    h_specs = [(p, 10.0, 98001 + i) for i, p in enumerate(h_pids)]
    fin_csv = os.path.join(W4_DIR, 'submission_wave4_cleanroom.csv')
    run_gcg_and_rescue('w4e_pthunt', mid_csv, fin_csv, h_specs,
                       os.path.join(W4_DIR, 'w4_pt_sub.cfg'), secs=10, cyc=10, rb=0.50, repair=4, resc_secs=0.0)

def cmd_strike4f_sub134k():
    # Final Wave 4 < 134,000 smash: 2-cycle deep smooth cooling (`w4_deep2c.cfg`: shi=0.85 -> slo=0.008, shr=0.08) + Straddler Repair v3!
    # Part 1: Top 120 highest-gap <200-op puzzles (secs=16, cyc=8, repair=5) -> high-hit-rate multiplicative/shared/mixed smash!
    # Part 2: Top 100 highest-gap >=200-op puzzles (secs=18, cyc=9, repair=14) -> Straddler Repair v3 48-reg-wall smash!
    order, puz = load_puzzles()
    pub = load_sub(PUB_CSV)
    in_csv = os.path.join(W4_DIR, 'submission_wave4_cleanroom.csv')
    progs = load_sub(in_csv)
    if os.path.exists(CORROB_CSV):
        cor = load_sub(CORROB_CSV)
        if sum(1 for k in cor if cor[k] == pub[k]) == 0:
            cw, csav = 0, 0
            for pid in order:
                if len(cor[pid]) < len(progs[pid]) and verify_prog_py(puz[pid], cor[pid]):
                    csav += len(progs[pid]) - len(cor[pid])
                    progs[pid] = cor[pid]; cw += 1
            if cw:
                print(f"Refreshed {cw} clean-room puzzles (-{csav} ops) from corroborated file!", flush=True)
                write_sub(in_csv, order, progs)

    sub_hi = sorted([(len(progs[p]) - len(pub[p]), len(progs[p]), p)
                     for p in order if len(progs[p]) < 200 and len(progs[p]) > len(pub[p])], reverse=True)
    s1_specs = [(p, 16.0, 104001 + i) for i, (_, _, p) in enumerate(sub_hi[:120])]
    mid_csv = os.path.join(W4_DIR, 'wave4f_mid.csv')
    run_gcg_and_rescue('w4f_sub120', in_csv, mid_csv, s1_specs,
                       os.path.join(W4_DIR, 'w4_deep2c.cfg'), secs=16, cyc=8, rb=0.50, repair=5, resc_secs=0.0)

    # Refresh mid_csv with latest corroborated again before Part 2!
    progs2 = load_sub(mid_csv)
    if os.path.exists(CORROB_CSV):
        cor = load_sub(CORROB_CSV)
        if sum(1 for k in cor if cor[k] == pub[k]) == 0:
            cw = 0
            for pid in order:
                if len(cor[pid]) < len(progs2[pid]) and verify_prog_py(puz[pid], cor[pid]):
                    progs2[pid] = cor[pid]; cw += 1
            if cw:
                print(f"Refreshed {cw} puzzles from corroborated before Part 2!", flush=True)
                write_sub(mid_csv, order, progs2)

    ge_hi = sorted([(len(progs2[p]) - len(pub[p]), len(progs2[p]), p)
                    for p in order if len(progs2[p]) >= 200 and len(progs2[p]) > len(pub[p])], reverse=True)
    s2_specs = [(p, 18.0, 108001 + i) for i, (_, _, p) in enumerate(ge_hi[:100])]
    fin_csv = os.path.join(W4_DIR, 'submission_wave4_cleanroom.csv')
    run_gcg_and_rescue('w4f_ge100', mid_csv, fin_csv, s2_specs,
                       os.path.join(W4_DIR, 'w4_reheat_wall.cfg'), secs=18, cyc=9, rb=0.45, repair=14, resc_secs=0.0)

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'base': cmd_build_base()
    elif cmd == '4a1': cmd_strike4a1()
    elif cmd == '4a2': cmd_strike4a2()
    elif cmd == '4b': cmd_strike4b_lcm()
    elif cmd == '4c': cmd_strike4c_deep()
    elif cmd == '4merge': cmd_merge_corrob()
    elif cmd == '4c_sub': cmd_strike4c_sub()
    elif cmd == '4d_union_pt': cmd_strike4d_union_pt()
    elif cmd == '4r_rescue': cmd_strike4r_rescue()
    elif cmd == '4e_pt_deep': cmd_strike4e_pt_deep()
    elif cmd == '4f_sub134k': cmd_strike4f_sub134k()
