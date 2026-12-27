import csv, ast, json, sys, os
from collections import defaultdict

PUZ_PATH = r'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv'
PUB_PATH = r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv'
PROF_PATH = r'D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_forensic_pt_lll\official_profile.json'

def load_sub(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            d[r['id']] = ast.literal_eval(r['program'])
    return d

def prog_vals(st, pr):
    R = [0] * 48
    for i, v in enumerate(st): R[i] = v
    vs = set(st)
    for op, a, b, d in pr:
        x, y = R[a], R[b]
        v = x + y if op == '+' else x - y if op == '-' else x * y if op == '*' else x // y
        R[d] = v; vs.add(v)
    return vs

def main():
    sub_path = sys.argv[1]
    out_jobs = sys.argv[2] if len(sys.argv) > 2 else None
    mode = sys.argv[3] if len(sys.argv) > 3 else 'wave1'

    with open(PROF_PATH) as f:
        prof = {r['id']: r for r in json.load(f)}
    puz = {}
    with open(PUZ_PATH) as f:
        for r in csv.DictReader(f):
            puz[r['id']] = (ast.literal_eval(r['starting_values']), ast.literal_eval(r['targets']), int(r['value_limit']), int(r['registers']))

    pub = load_sub(PUB_PATH)
    ours = load_sub(sub_path)

    fam_tot = defaultdict(lambda: {'n':0, 'ours':0, 'pub':0, 'lb':0, 'beat':0, 'tie':0, 'near5':0, 'ovl_sum':0.0, 'exact_prog':0})
    beats, ties, rows = [], [], []

    for pid, (st, tg, L, regs) in puz.items():
        fam = prof[pid]['fam']
        po = ours[pid]; pp = pub[pid]
        lo, lp = len(po), len(pp)
        gap = lo - lp
        # Clean-room audit: value overlap & exact program equality
        vo = prog_vals(st, po); vp = prog_vals(st, pp)
        ovl = len(vo & vp) / max(1, len(vo | vp))
        ex = 1 if po == pp else 0

        d = fam_tot[fam]
        d['n'] += 1; d['ours'] += lo; d['pub'] += lp; d['lb'] += len(tg)
        d['ovl_sum'] += ovl; d['exact_prog'] += ex
        if gap < 0: d['beat'] += 1; beats.append((gap, pid, fam, lo, lp, ovl))
        elif gap == 0: d['tie'] += 1; ties.append((pid, fam, lo, lp, ovl))
        elif gap <= 5: d['near5'] += 1
        rows.append((gap, pid, fam, lo, lp, ovl, prof[pid]['log_max']))

    tot_ours = sum(d['ours'] for d in fam_tot.values())
    tot_pub = sum(d['pub'] for d in fam_tot.values())
    tot_beat = sum(d['beat'] for d in fam_tot.values())
    tot_tie = sum(d['tie'] for d in fam_tot.values())
    tot_ex = sum(d['exact_prog'] for d in fam_tot.values())
    avg_ovl = sum(d['ovl_sum'] for d in fam_tot.values()) / 1000.0

    print(f"=== CLEAN-ROOM ANALYSIS: {os.path.basename(sub_path)} ===")
    print(f"TOTAL CLEAN-ROOM SCORE: {tot_ours:,}  (vs prior clean-room 142,558: {tot_ours - 142558:+,} | vs read-only pub 123,788: {tot_ours - tot_pub:+,})")
    print(f"STRICTLY BEATING 123,788: {tot_beat} puzzles | TYING 123,788: {tot_tie} puzzles | Exact prog match: {tot_ex} (tiny only?) | Avg Val Jaccard: {avg_ovl:.3f}")
    print("\nFamily Breakdown:")
    print(f"{'Family':15s} {'N':>4s} {'Ours':>7s} {'Pub':>7s} {'Gap':>7s} {'Ratio':>6s} {'Beat':>5s} {'Tie':>4s} {'<=+5':>5s} {'AvgOvl':>7s}")
    for fam in ['tiny', 'multiplicative', 'shared', 'mixed', 'independent']:
        d = fam_tot[fam]
        print(f"{fam:15s} {d['n']:4d} {d['ours']:7d} {d['pub']:7d} {d['ours']-d['pub']:+7d} {d['ours']/d['pub']:6.3f} {d['beat']:5d} {d['tie']:4d} {d['near5']:5d} {d['ovl_sum']/d['n']:7.3f}")

    beats.sort()
    print(f"\nCLEAN-ROOM PUZZLES STRICTLY BEATING 123,788 ({len(beats)}):")
    for gap, pid, fam, lo, lp, ovl in beats[:50]:
        print(f"  {pid} ({fam:14s}): ours={lo:3d} vs pub={lp:3d} (delta={gap:+d}, valOvl={ovl:.2f})")

    rows.sort(reverse=True)
    print("\nTop 20 Highest-Gap Puzzles:")
    for gap, pid, fam, lo, lp, ovl, lm in rows[:20]:
        print(f"  {pid} ({fam:14s}): ours={lo:3d} vs pub={lp:3d} (gap={gap:+4d}, maxB={lm:.0f}b)")

    if out_jobs:
        # Generate priority job list with adaptive budgets
        jobs = []
        if mode == 'ripup_all':
            # Fast rip-up sweep on all non-tiny puzzles
            for gap, pid, fam, lo, lp, ovl, lm in rows:
                if fam == 'tiny': continue
                jobs.append((pid, 0.0))
        elif mode == 'wave1':
            # All puzzles with gap >= 8 get 2.5-6s proportional to gap; puzzles in [1..7] get 3s to push beats!
            for gap, pid, fam, lo, lp, ovl, lm in rows:
                if fam == 'tiny' or gap <= -3: continue
                if gap >= 45: secs = 6.0
                elif gap >= 25: secs = 4.5
                elif gap >= 12: secs = 3.5
                elif gap >= 1: secs = 2.5
                else: secs = 1.5
                jobs.append((pid, secs))
        elif mode == 'wave2':
            # Deep strike on top 220 highest-gap + top 120 near-frontier (gap in [-1..+12])
            picked = set()
            # Top highest gap
            for gap, pid, fam, lo, lp, ovl, lm in rows[:220]:
                if fam == 'tiny': continue
                secs = 14.0 if gap >= 40 else (10.0 if gap >= 20 else 7.0)
                jobs.append((pid, secs)); picked.add(pid)
            # Near-frontier beat hunters!
            near = [r for r in rows if r[1] not in picked and r[2] != 'tiny' and -1 <= r[0] <= 12]
            near.sort(key=lambda x: abs(x[0]))
            for gap, pid, fam, lo, lp, ovl, lm in near[:140]:
                jobs.append((pid, 8.0)); picked.add(pid)
        with open(out_jobs, 'w') as f:
            for pid, secs in jobs:
                f.write(f"{pid} {secs:.1f}\n")
        tot_cpu = sum(s for _, s in jobs)
        print(f"\nWrote {len(jobs)} jobs to {out_jobs} (est wall @ 3 threads = {tot_cpu/3.0/60.0:.1f} min)")

if __name__ == '__main__':
    main()
