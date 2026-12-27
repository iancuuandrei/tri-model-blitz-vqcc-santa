"""Round 1 plan: every run is a separate single-threaded process, run strictly one after another.
Arms of a pair share start file, seed, number of proposal batches, move mix and temperatures.
Resumable: finished tags in out/runs.jsonl are skipped. Stops before the CPU ledger passes BUDGET.
"""
import json, sys, time
from launch import run, spent, OPUS
IDS = (OPUS.parent / 'cohort.txt').read_text().split()
OUT = OPUS / 'out' / 'runs.jsonl'
BUDGET = 1730.0
B_A = dict(batches=1500000, T0=0.25, T1=0.10)
B_S = dict(batches=1200000, T0=0.40, T1=0.10)
SOFT = dict(arm='soft', cap=64, lam0=0.001, lam1=1.5, f0=0.35, f1=0.85)
A_ = dict(batches=600000, polish=400000, P0=0.20, P1=0.08, cut=10, eps=0.05, checkpoints=5)

def plan():
    def b_a(seed):
        for i in IDS:
            for arm in ('hard', 'soft'):
                yield f'bA_{i[7:]}_{arm}_s{seed}', 'b_frontier', ['bin/strike.exe', 'b', f'../data/{i}.txt'], dict(B_A, seed=seed, **(SOFT if arm == 'soft' else dict(arm='hard')))
    def b_s(seed):
        for i in IDS:
            for arm in ('hard', 'soft'):
                yield f'bS_{i[7:]}_{arm}_s{seed}', 'b_scratch', ['bin/strike800.exe', 'b', f'data/scratch_{i}.txt'], dict(B_S, seed=seed, **(SOFT if arm == 'soft' else dict(arm='hard')))
    def a(T, seed):
        for i in IDS:
            for name, al in (('step', 1.0), ('smooth', 0.0)):
                yield f'a_{i[7:]}_{name}_T{T}_s{seed}', 'a', ['bin/strike.exe', 'a', f'../data/{i}.txt'], dict(A_, alpha=al, T0=T, T1=T / 4, seed=seed)
    yield from b_a(1); yield from a(0.08, 1); yield from b_s(1); yield from a(0.16, 1)
    # Planned but cut: a(0.04, 1) and b_a(2). An endless loop in v1 (a_0964_smooth_T0.16) used 616 s of the CPU budget. Nothing of the cut parts was run.

def main():
    done = set()
    if OUT.exists(): done = {json.loads(l)['tag'] for l in OUT.read_text(encoding='utf8').splitlines()}
    last = 15.0
    for tag, regime, cmd, kv in plan():
        if tag in done: continue
        s = spent()
        if s + 1.5 * last > BUDGET: print('CPU budget reached at', s, 'before', tag, flush=True); break
        rec, out = run(tag, cmd + [f'{k}={v}' for k, v in kv.items()], quiet=True)
        last = max(rec['cpu_s'], 10.0)
        lines = [l for l in out.splitlines() if l.startswith('{')]
        res = json.loads(lines[-1]) if rec['exit'] == 0 and lines else None
        with OUT.open('a', encoding='utf8', newline='\n') as f:
            f.write(json.dumps(dict(tag=tag, regime=regime, frontier=None, proc={k: rec[k] for k in ('cpu_s', 'wall_s', 'peak_rss', 'exit', 'pid')}, result=res)) + '\n')
        r = res or {}
        print(time.strftime('%H:%M:%S'), tag, 'exit', rec['exit'], 'cpu', rec['cpu_s'], '| start', r.get('start_n'), 'final', r.get('final_n'), 'best48', r.get('best_legal_n'), 'relaxed', r.get('relaxed_min_n'), 'missing', r.get('state_missing'), '| ledger', round(spent(), 1), rec['stderr'].strip()[-160:] if rec['exit'] else '', flush=True)
    print('driver finished', spent(), flush=True)
if __name__ == '__main__': main()
