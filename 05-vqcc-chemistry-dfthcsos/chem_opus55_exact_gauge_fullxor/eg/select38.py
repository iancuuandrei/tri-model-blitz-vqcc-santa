# SPDX-License-Identifier: Apache-2.0
"""Pick the cheapest verified-able plan per 3|8 loader from all runs (counts CCX lines)."""
import json, glob, os, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
base = {0: 260, 1: 256, 5: 258, 7: 257, 11: 257}
cands = {k: [(c, f'plans_baseline/angle_k_{k}.plan', 'baseline')] for k, c in base.items()}
for p in glob.glob(str(root / 'runs' / '**' / 'angle_k_*.plan'), recursive=True):
    p = Path(p)
    if 'e38_' in p.parent.name or p.name.endswith('.tmp'):
        continue  # raw engine38 output (not window-rescheduled)
    k = int(p.stem.split('_')[-1])
    if k not in base: continue
    if not any(part in ('r38', 'probe38', 'climb') for part in p.parts):
        continue  # only plans built against the original (certified) table
    c = sum(1 for l in p.read_text().splitlines() if l.startswith('s '))
    cands[k].append((c, os.path.relpath(p, root / 'base').replace('\\', '/'), p.parent.name))
best = {k: min(v, key=lambda t: (t[0], t[2] != 'baseline')) for k, v in cands.items()}
for k in sorted(best):
    print(k, best[k], 'baseline', base[k], 'saved', base[k] - best[k][0])
print('3|8 total', sum(b[0] for b in best.values()), 'baseline', sum(base.values()))
print('family CCX/pass', 3551 - sum(base[k] - best[k][0] for k in base))
json.dump({str(k): best[k][1] for k in best if best[k][2] != 'baseline'}, open(root / 'runs' / 'choices.json', 'w'))
print(open(root / 'runs' / 'choices.json').read())
