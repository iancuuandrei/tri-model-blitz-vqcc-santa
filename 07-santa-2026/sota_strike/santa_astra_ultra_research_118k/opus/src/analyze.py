"""Replays every program of round 1 with the independent referee, builds the paired tables, writes the admissible CSVs and round1.json."""
import csv, json, math, random, re, statistics as st, sys, hashlib, time
from collections import defaultdict
from itertools import product
from referee import PUZ, A12, B12, IDS, ROOT, OPUS, replay, shared, role
from launch import run, spent, LEDGER
VERIFIER = json.loads((ROOT / 'inputs.json').read_text(encoding='utf-8-sig'))[1]['path']
BASE = {i: replay(PUZ[i], A12[i]) for i in IDS}
S0 = {i: shared(PUZ[i], BASE[i]) for i in IDS}
LEN = {i: len(A12[i]) for i in IDS}

def paired(d):
    """Exact two-sided sign-flip test on puzzle-level differences, plus a seeded bootstrap interval of the mean."""
    d = [float(x) for x in d]; n = len(d)
    if not n: return None
    m = abs(sum(d)); nz = [x for x in d if x]
    hit = sum(abs(sum(s * x for s, x in zip(sg, nz))) >= m - 1e-9 for sg in product((1, -1), repeat=len(nz))) if len(nz) <= 16 else None
    r = random.Random(1); bs = sorted(st.fmean(r.choices(d, k=n)) for _ in range(4000))
    return dict(n=n, mean=round(st.fmean(d), 3), sd=round(st.stdev(d), 3) if n > 1 else None, below_zero=sum(x < 0 for x in d), zero=sum(x == 0 for x in d), above_zero=sum(x > 0 for x in d), p_signflip=round(hit / 2 ** len(nz), 4) if hit is not None else None, ci95=[round(bs[100], 3), round(bs[3899], 3)])
def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2
        i = j + 1
    return r
def corr(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2: return None
    return round(st.correlation(x, y), 3)
def spearman(x, y): return corr(ranks(x), ranks(y))

def write_csv(path, progs):
    with path.open('w', encoding='utf8', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['id', 'program'])
        for i, p in progs.items(): w.writerow([i, json.dumps(p, separators=(',', ':'))])
def official(name, progs):
    """Only complete, legal programs may come here. The input table is cut to the same puzzles when some are missing."""
    for i, p in progs.items():
        g = replay(PUZ[i], p); assert g['complete'] and g['peak'] <= 48, i
    sub = OPUS / 'out' / f'{name}.csv'; write_csv(sub, progs); inp = ROOT / 'data' / 'cohort.csv'
    if set(progs) != set(IDS):
        inp = OPUS / 'data' / f'input_{name}.csv'
        with open(ROOT / 'data' / 'cohort.csv', encoding='utf-8-sig', newline='') as f: rows = [r for r in csv.DictReader(f) if r['id'] in progs]
        with inp.open('w', encoding='utf8', newline='') as f:
            w = csv.DictWriter(f, rows[0].keys(), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    rec, out = run('verify_' + name, [VERIFIER, 'verify', '--input', inp, '--submission', sub], kind='verify', quiet=True)
    m = re.search(r'VERIFIED puzzles=(\d+) score=(\d+)', out)
    if rec['exit'] or not m or int(m[1]) != len(progs) or int(m[2]) != sum(map(len, progs.values())): raise SystemExit(f'official verifier rejects {name}: {out} {rec["stderr"]}')
    return dict(csv=str(sub), puzzles=int(m[1]), score=int(m[2]), sha256=hashlib.sha256(sub.read_bytes()).hexdigest(), stdout=out.strip().splitlines()[0])

def main():
    runs = [json.loads(l) for l in (OPUS / 'out' / 'runs.jsonl').read_text(encoding='utf8').splitlines()]
    out = dict(cohort=IDS, frontier_total=sum(LEN.values()), runs=len(runs), failed=[r['tag'] for r in runs if not r['result']]); best = {i: A12[i] for i in IDS}; rowsB = []; rowsA = []; arms = defaultdict(dict); illegal = []
    for r in runs:
        q = r['result']
        if not q: continue
        i = q['id']; p = PUZ[i]; seed = int(q['arg_seed'])
        fin = q['final_program']; g = replay(p, fin) if fin else None
        if g:
            assert g['complete'] and g['peak'] <= 48 and g['length'] == q['final_n'], r['tag']
            if g['length'] < len(best[i]): best[i] = fin
        if r['regime'] != 'a':
            bp = q['best_program']; h = replay(p, bp); assert h['complete'] and h['length'] == q['best_legal_n'] and h['peak'] <= 48
            if h['length'] < len(best[i]): best[i] = bp
            arm = q['arg_arm']; sh = shared(p, g) if g else None
            if g: arms[(r['regime'], arm, seed)][i] = fin
            else: illegal.append(dict(tag=r['tag'], length=q['final_n'], peak=q['final_peak']))
            rowsB.append(dict(tag=r['tag'], regime=r['regime'], id=i, arm=arm, seed=seed, frontier=LEN[i], start=q['start_n'], relaxed_min=q['relaxed_min_n'], relaxed_peak=q['relaxed_min_peak'], relaxed_excess=q['relaxed_min_X'], end_relaxed_phase=q['phase1_n'], end_relaxed_peak=q['phase1_peak'],
                anneal_end=q['anneal_end_n'], anneal_end_peak=q['anneal_end_peak'], recomputed=q['forced_splits'], final=g['length'] if g else None, final_peak=g['peak'] if g else q['final_peak'], outputs=g['covered'] if g else None, outputs_total=len(p.targets), best_legal=h['length'],
                shared_kept=len(sh[0] & S0[i][0]) if sh else None, shared_frontier=len(S0[i][0]), shared_final=len(sh[0]) if sh else None, muladd_shared=role(p, g) if g else None, peak_seen=max(t[5] for t in q['trace']), cpu_s=r['proc']['cpu_s'], rss_mb=round(r['proc']['peak_rss'] / 1e6, 1), accepted=q['stats']['accepted'], one_reader=q['stats']['new_value_one_reader'], multi_reader=q['stats']['new_value_multi_reader'], probes=q['stats']['probes']))
        else:
            part = replay(p, q['partial_program']); assert part['length'] == q['state_n'] <= q['N'] and len(part['missing']) == q['state_missing'] and part['peak'] <= 48, r['tag']
            s1, in1 = shared(p, part); s0, in0 = S0[i]; new = s1 - s0; lost = s0 - s1; arm = 'smooth' if float(q['arg_alpha']) < 1 else 'step'; s2 = shared(p, g)[0] if g else None
            if g: arms[('a_T' + q['arg_T0'], arm, seed)][i] = fin
            else: illegal.append(dict(tag=r['tag'], length=q['final_n'], peak=None))
            tr = q['trace']
            rowsA.append(dict(tag=r['tag'], id=i, arm=arm, T0=float(q['arg_T0']), seed=seed, frontier=LEN[i], budget=q['N'], used=part['length'], peak=part['peak'], outputs_total=len(p.targets), outputs_start=len(p.targets) - q['start_missing'], outputs_end=part['covered'], residual_norm_start=tr[0][3], residual_norm_end=q['state_residual_norm'], missing_within_2p20=q['state_missing_within_2p20'], energy_start=q['start_F'], energy_best=q['best_F'], energy_end=q['end_F'],
                control_restore=tr[0][5], restored=q['restored_n'], restored_excess=q['restored_X'], new_trees=q['restore_new_trees'], old_cones=q['restore_old_cones'], final=g['length'] if g else None, final_peak=g['peak'] if g else None, shared_frontier=len(s0), shared_new=len(new), shared_lost=len(lost), new_persist=len(new & s2) if g else None, lost_back=len(lost & s2) if g else None,
                shared_kept_final=len(s0 & s2) if g else None, trace=tr, cpu_s=r['proc']['cpu_s'], rss_mb=round(r['proc']['peak_rss'] / 1e6, 1), accepted=q['stats']['accepted']))
    # ---- experiment b ----
    eb = {}
    for reg in ('b_frontier', 'b_scratch'):
        R = [r for r in rowsB if r['regime'] == reg]
        if not R: continue
        cell = lambda i, arm, key: [r[key] for r in R if r['id'] == i and r['arm'] == arm and r[key] is not None]
        tab = []
        for i in IDS:
            row = dict(id=i, frontier=LEN[i], start=next((r['start'] for r in R if r['id'] == i), None))
            for arm in ('hard', 'soft'):
                f = cell(i, arm, 'final'); row[arm] = dict(final=f, relaxed_min=cell(i, arm, 'relaxed_min'), relaxed_peak=cell(i, arm, 'relaxed_peak'), end_relaxed_phase=cell(i, arm, 'end_relaxed_phase'), end_relaxed_peak=cell(i, arm, 'end_relaxed_peak'), final_peak=cell(i, arm, 'final_peak'), best_legal=cell(i, arm, 'best_legal'), shared_kept=cell(i, arm, 'shared_kept'), cpu=cell(i, arm, 'cpu_s'))
            tab.append(row)
        ok = [t for t in tab if t['hard']['final'] and t['soft']['final'] and len(t['hard']['final']) == len(t['soft']['final'])]
        eb[reg] = dict(table=tab, pairs=len(ok), soft_minus_hard_final=paired([st.fmean(t['soft']['final']) - st.fmean(t['hard']['final']) for t in ok]),
            hard_minus_frontier=paired([st.fmean(t['hard']['final']) - t['frontier'] for t in ok]), soft_minus_frontier=paired([st.fmean(t['soft']['final']) - t['frontier'] for t in ok]),
            relaxed_minimum_minus_hard_final=paired([st.fmean(t['soft']['relaxed_min']) - st.fmean(t['hard']['final']) for t in ok]),
            return_cost_soft=paired([st.fmean(t['soft']['final']) - st.fmean(t['soft']['relaxed_min']) for t in ok]),
            highest_peak_seen={a: max(r['peak_seen'] for r in R if r['arm'] == a) for a in ('hard', 'soft')}, soft_runs_that_used_more_than_48=sum(r['peak_seen'] > 48 for r in R if r['arm'] == 'soft'), runs_relaxed_below_frontier=[(r['tag'], r['relaxed_min'], r['relaxed_peak'], r['relaxed_excess']) for r in R if r['arm'] == 'soft' and r['relaxed_min'] < r['frontier']],
            cpu={a: round(sum(r['cpu_s'] for r in R if r['arm'] == a), 1) for a in ('hard', 'soft')}, shared_kept_share={a: round(st.fmean(r['shared_kept'] / r['shared_frontier'] for r in R if r['arm'] == a and r['shared_kept'] is not None), 3) for a in ('hard', 'soft')},
            accepted_new_helpers={a: dict(one_reader=[sum(r['one_reader'][k] for r in R if r['arm'] == a) for k in range(3)], multi_reader=[sum(r['multi_reader'][k] for r in R if r['arm'] == a) for k in range(3)]) for a in ('hard', 'soft')})
    # ---- experiment a ----
    ea = {}
    for T in sorted({r['T0'] for r in rowsA}):
        R = [r for r in rowsA if r['T0'] == T]; by = {(r['id'], r['arm']): r for r in R}; both = [i for i in IDS if (i, 'step') in by and (i, 'smooth') in by]; c = {}
        for arm in ('step', 'smooth'):
            Q = [by[i, arm] for i in both]; F = [r for r in Q if r['final'] is not None]
            c[arm] = dict(runs=len(Q), outputs_start=round(st.fmean(r['outputs_start'] for r in Q), 2), outputs_end=round(st.fmean(r['outputs_end'] for r in Q), 2), outputs_total=round(st.fmean(r['outputs_total'] for r in Q), 2), residual_norm_start=round(st.fmean(r['residual_norm_start'] for r in Q), 3), residual_norm_end=round(st.fmean(r['residual_norm_end'] for r in Q), 3),
                restored_minus_frontier=round(st.fmean(r['restored'] - r['frontier'] for r in Q), 2), restored_minus_control=round(st.fmean(r['restored'] - r['control_restore'] for r in Q), 2), legal_after_restore=len(F), runs_energy_best_below_start=sum(r['energy_best'] < r['energy_start'] - 1e-9 for r in Q), runs_energy_end_below_start=sum(r['energy_end'] < r['energy_start'] - 1e-9 for r in Q), missing_end=sum(r['outputs_total'] - r['outputs_end'] for r in Q), missing_end_within_2p20=sum(r['missing_within_2p20'] for r in Q), final_minus_frontier=round(st.fmean(r['final'] - r['frontier'] for r in F), 2) if F else None, runs_below_frontier=sum(r['final'] < r['frontier'] for r in F), runs_equal_frontier=sum(r['final'] == r['frontier'] for r in F),
                shared_new=sum(r['shared_new'] for r in F), shared_new_persist=sum(r['new_persist'] for r in F), shared_lost=sum(r['shared_lost'] for r in F), shared_lost_back=sum(r['lost_back'] for r in F), new_trees=[sum(r['new_trees'][k] for r in Q) for k in range(3)], old_cones=sum(r['old_cones'] for r in Q), cpu_s=round(sum(r['cpu_s'] for r in Q), 1))
        c['smooth_minus_step_outputs'] = paired([by[i, 'smooth']['outputs_end'] - by[i, 'step']['outputs_end'] for i in both]); c['smooth_minus_step_residual'] = paired([by[i, 'smooth']['residual_norm_end'] - by[i, 'step']['residual_norm_end'] for i in both])
        fb = [i for i in both if by[i, 'smooth']['final'] is not None and by[i, 'step']['final'] is not None]; c['smooth_minus_step_final'] = paired([by[i, 'smooth']['final'] - by[i, 'step']['final'] for i in fb]); c['smooth_minus_step_restored'] = paired([by[i, 'smooth']['restored'] - by[i, 'step']['restored'] for i in both]); ea[str(T)] = c
    control = dict(meaning='length after restoring the truncated start that was never annealed, minus the frontier length', by_puzzle={i: sorted({r['control_restore'] - r['frontier'] for r in rowsA if r['id'] == i}) for i in IDS})
    # surrogate quality: does the smooth error or the count of missing outputs rank programs by what restoring coverage costs?
    pts = [(r['id'], r['arm'], t[3], t[2], t[5] - r['frontier']) for r in rowsA for t in r['trace'][1:]]; sur = {}
    for arm in ('step', 'smooth', 'all'):
        q = [p for p in pts if arm in (p[1], 'all')]; wi = []; wm = []
        for i in IDS:
            z = [p for p in q if p[0] == i]; a, b = spearman([p[2] for p in z], [p[4] for p in z]), spearman([p[3] for p in z], [p[4] for p in z])
            if a is not None: wi.append(a)
            if b is not None: wm.append(b)
        few = [p for p in q if p[3] <= 6]
        sur[arm] = dict(points=len(q), spearman_smooth_error_within_puzzle=round(st.fmean(wi), 3) if wi else None, spearman_missing_within_puzzle=round(st.fmean(wm), 3) if wm else None, partial_points=len(few), pearson_error_at_equal_missing=None)
        # smooth error per missing output against cost, at equal numbers of missing outputs
        g = defaultdict(list)
        for p in q: g[p[0], p[3]].append((p[2], p[4]))
        num = [(x - st.fmean(a for a, _ in v), y - st.fmean(b for _, b in v)) for v in g.values() if len(v) >= 3 for x, y in v]
        sur[arm]['pearson_error_at_equal_missing'] = corr([a for a, _ in num], [b for _, b in num]) if num else None; sur[arm]['points_at_equal_missing'] = len(num)
    F = [r for r in rowsA if r['final'] is not None]; chg = [r['new_persist'] + r['shared_lost'] - r['lost_back'] for r in F]; pen = [r['final'] - r['frontier'] for r in F]
    persist = dict(runs=len(F), new_shared=sum(r['shared_new'] for r in F), new_shared_persist=sum(r['new_persist'] for r in F), lost_shared=sum(r['shared_lost'] for r in F), lost_shared_back=sum(r['lost_back'] for r in F), spearman_changes_vs_penalty=spearman(chg, pen), slope_instructions_per_persistent_change=round(st.linear_regression(chg, pen, proportional=True).slope, 3) if any(chg) else None,
                   runs_with_changes_and_no_penalty=sum(c > 0 and x <= 0 for c, x in zip(chg, pen)), runs_with_changes=sum(c > 0 for c in chg), max_changes_at_zero_penalty=max([c for c, x in zip(chg, pen) if x <= 0], default=0), points=sorted(zip(chg, pen)))
    ver = dict(best12=official('best12', best))
    for (reg, arm, seed), pr in sorted(arms.items()):
        pr = {i: pr[i] for i in IDS if i in pr}; ver[f'{reg}_{arm}_s{seed}'] = dict(official(f'{reg}_{arm}_s{seed}', pr), frontier_same_puzzles=sum(LEN[i] for i in pr))
    led = [json.loads(l) for l in LEDGER.read_text(encoding='utf8').splitlines()]
    done = {r['tag'] for r in runs}; purpose = defaultdict(float)
    for r in led:
        if r['kind'] != 'search': continue
        g = r['tag']; purpose['endless loop' if 'RUNAWAY' in g else 'repeats of finished runs' if g.startswith('repeat_') else 'census' if g.startswith('census') or g == 'holdout' else 'failed attempts' if g == 'a_0964_smooth_T0.16_s1' else 'experiments' if g in done else 'tests, calibration, start programs'] += r['cpu_s']
    purpose = {k: round(v, 1) for k, v in purpose.items()}
    def scan(name):
        R = json.loads((OPUS / 'out' / f'{name}.json').read_text()); n = len(R); C = R[0]['octave_columns']; col = lambda r, k: sum(o[C.index(k)] for o in r['octaves'] if o[0] >= 24)
        one, ma = defaultdict(int), defaultdict(int)
        for r in R:
            for k, v in r['net_saving_one_op'].items(): one[k] += v
            for k, v in r['net_saving_fresh_multiply_add'].items(): ma[k] += v
        two = [col(r, 'two_output_accidental') for r in R]
        return dict(programs=n, instructions=sum(r['length'] for r in R), helpers_tested=sum(r['helpers_with_two_or_more_pairs'] for r in R), best_net_saving=max(r['best_net_saving'] for r in R), programs_with_saving=sum(r['best_net_saving'] >= 1 for r in R), net_one_op=dict(one), fresh_multiply_add_tested=sum(ma.values()), net_fresh_multiply_add=dict(ma),
                    programs_with_break_even_multiply_add=sum(any(int(k) >= 0 for k in r['net_saving_fresh_multiply_add']) for r in R), two_output_accidental_ge_2p24_mean=round(st.fmean(two), 3), two_output_accidental_programs=sum(x > 0 for x in two), two_output_implied_ge_2p24_mean=round(st.fmean(col(r, 'two_output_implied') for r in R), 2), two_output_uniform_expectation=st.fmean(col(r, 'expected_two_output') for r in R),
                    pairs_accidental_ge_2p24_mean=round(st.fmean(r['accidental_ge_2p24'] for r in R), 1), pairs_implied_ge_2p24_mean=round(st.fmean(r['implied_ge_2p24'] for r in R), 1), pairs_uniform_expectation=round(st.fmean(r['expected_ge_2p24'] for r in R), 3))
    cen = {k: scan(k) for k in ('census12', 'holdout') if (OPUS / 'out' / f'{k}.json').exists()}; h = cen.get('holdout')
    if h: cen['predictions'] = dict(written_before='logs/prediction_before_holdout.txt', P1_no_saving_helper=dict(predicted='0 programs', measured=h['programs_with_saving'], held=h['programs_with_saving'] == 0),
        P2_break_even_multiply_add=dict(predicted='at most 5% of programs', measured=round(h['programs_with_break_even_multiply_add'] / h['programs'], 4), held=h['programs_with_break_even_multiply_add'] <= .05 * h['programs']), P3_two_output_accidents=dict(predicted='mean below 0.1', measured=h['two_output_accidental_ge_2p24_mean'], held=h['two_output_accidental_ge_2p24_mean'] < .1))
    defects = dict(excluded_run='a_0964_smooth_T0.16_s1', history=['v1: endless loop in restoreAll, stopped by its owner after about 616 CPU s', 'v2: same tag ends with the exception "cycle in forced edit" (twice)', 'v3: same exception; the suspected cause (eviction of a pinned output) is therefore refuted, the real cause is open'], failed_attempts=[json.loads(l)['tag'] for l in (OPUS / 'out' / 'runs_failed.jsonl').read_text(encoding='utf8').splitlines() if l],
        repeats_identical_to_v1=json.loads((OPUS / 'out' / 'repeat_v2.json').read_text()) + json.loads((OPUS / 'out' / 'repeat_v3.json').read_text()), planned_but_not_run=['experiment a at T0=0.04 (24 runs)', 'experiment b_frontier seed 2 (24 runs)'])
    out.update(best_lengths={i: len(best[i]) for i in IDS}, improved=[i for i in IDS if len(best[i]) < LEN[i]], experiment_a=dict(restore_control=control, by_temperature=ea, surrogate=sur, persistence=persist, rows=rowsA), experiment_b=dict(summary=eb, rows=rowsB), not_admitted=illegal, official=ver,
        census=cen, defects=defects,
        resources=dict(search_cpu_s=round(sum(r['cpu_s'] for r in led if r['kind'] == 'search'), 1), of_which_endless_loop=616.0, search_by_purpose=purpose, verifier_cpu_s=round(sum(r['cpu_s'] for r in led if r['kind'] == 'verify'), 1), build_cpu_s=round(sum(r['cpu_s'] for r in led if r['kind'] == 'build'), 1), experiment_cpu_s=round(sum(r['proc']['cpu_s'] for r in runs), 1), peak_rss_mb=round(max(r['peak_rss'] for r in led) / 1e6, 1), peak_commit_mb=round(max(r['peak_commit'] for r in led) / 1e6, 1), processes=len(led)))
    (OPUS / 'round1.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf8', newline='\n')
    short = {k: v for k, v in out.items() if k not in ('experiment_a', 'experiment_b')}
    print(json.dumps(short, indent=1)); print(json.dumps(dict(a=ea, surrogate=sur, persistence={k: v for k, v in persist.items() if k != 'points'}), indent=1)); print(json.dumps({k: {a: b for a, b in v.items() if a != 'table'} for k, v in eb.items()}, indent=1))
if __name__ == '__main__': main()
