# SPDX-License-Identifier: Apache-2.0
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import post as p

path = Path('stack/local/first.kmb')
res = json.loads(path.with_suffix('.resources.json').read_text())
stages = res['stages']
scan, rows = p.measure_runs(path, stages)
print('MEASURE_FIRST across ALL stages:', scan['toffoli_saving_static'], 'rows:', len(rows), flush=True)
for st in scan['stages']:
    if st['toffoli_saving_static'] or st['ccx_sites']:
        print(' ', st['region'], 'saving=', st['toffoli_saving_static'], 'ccx=', st['ccx_sites'], 'cx_to_z=', st['cx_to_z'], flush=True)
k = p.K.read(str(path))
tot_mo = 0
for r in stages:
    if not r['unconditional_T']: continue
    lo, hi = r['start'], r['stop']
    hits = p.RT.analyse(k, lo, hi)['sites']
    selected, skip = p.MO.select(k, hits)
    if selected or hits:
        print(f"  MEASURE_OUT {r['stage']:18s}: hits={len(hits):3d} selected={len(selected):3d} skip={dict(skip)}", flush=True)
        tot_mo += len(selected)
print('TOTAL MEASURE_OUT selected across ALL stages:', tot_mo, flush=True)
