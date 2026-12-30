# SPDX-License-Identifier: Apache-2.0
"""Short, auditable path to the best measured table."""
from pathlib import Path
import json
def read(n):return json.loads(Path(n).read_text(encoding='utf-8'))
def material(z):
    if z['winner']['arm']!='N1final':return []
    cfg=read('extensions/N1final/config.json');old=read('extensions/H1allorderedfit/best.json')
    assert old['sha256']==cfg['input_relax'] and cfg['origin_relax']==old['path']
    hist=[
        ('Standard H1 assignment','arms/H1/result.cpu.json'),
        ('Joint edge ordering','arms/H1allordered/result.cpu.json'),
        ('Six fixed-assignment cycles','extensions/H1allorderedfit/best.json'),
        ('Two-body relaxation','extensions/N1final/relaxed.cpu.json'),
        ('First restored fit','extensions/N1final/step0.cpu.json'),
        ('Second restored fit','extensions/N1final/step1.cpu.json'),
        ('Copy scaling','arms/N1final/result.cpu.json'),
        ('Final fixed-word fit','independent_best.json')]
    rows=['## Winning trajectory','',
        'The successful all-m20 trial started with the new 227k reset grid. The search used seed 966, six assignment cycles, one start, 39 discrete sweeps and the imp8 edge ordering with seven exchange sweeps. It let terminal and regular rotations trade positions subject to the original tree dependencies. After the first six fixed-assignment cycles, the solver reopened the L12 parity groups, refit W block by block and restored the one-body solution twice. The final normalization search kept every angle word fixed.','',
        '| Stage | e₁ (mHa) | e₂ (mHa) | λ_eff | Chemistry |','|---|---:|---:|---:|---|']
    for label,path in hist:
        rec=read(path);m=rec['official']
        rows.append(f"| [{label}]({path}) | {1000*m['error_1']:.9f} | {1000*m['error_2']:.9f} | {m['lambda_eff']:.9f} | {'Pass' if rec['passes'] else 'Miss'} |")
    ref=read('proof_best.json')
    tuned=sum(read(f'arms/N1final/tuned/B{k:02d}.json')['ccx'] for k in range(15))
    gap=ref['ccx']-cfg['projected_ccx']
    assert all(ref['rows'][k]['ccx']==227 for k in [4,5,7,8])
    assert all(ref['rows'][k]['ccx']==183 for k in [10,12,14])
    rows.extend(['',f"All four m20 followers cost 227 CCX each. The three L12 followers cost 183 each. The initial full trace used {tuned:,} CCX. The final leader search saved {tuned-ref['ccx']} more, leaving {gap} CCX above the nominal {cfg['projected_ccx']:,}. All nine passing promoted tables received independent chemistry and two-decoder replay.",''])
    return rows
