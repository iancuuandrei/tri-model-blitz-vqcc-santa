# SPDX-License-Identifier: Apache-2.0
"""Combine final evidence without treating any numerical screen as a circuit score."""
from pathlib import Path
import json,re,hashlib
def load(s):return json.loads(Path(s).read_text())
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
raw=load('scratch.checked.json')
ctl=load('strict/rebuilt-strict.checked.json')
lb=load('bound.json')
details=load('rawbase.generator.json')
assert sum(t['ccx'] for t in details)==raw['ccx_per_pass']
evidence=dict(official_files=load('official-inputs.json'),inherited_control=ctl,from_scratch=raw,
    source_ancestors=dict(strict_source_zip_sha256=sha('../chem_astra_break_251m_fullxor/strict-source.zip'),
        neon_source_zip_sha256=sha('../chem_neon_qromplan_sub243m/source.zip'),
        guarded_npz_sha256=sha('strict/inherited/guarded.npz'),raw_checkpoint_sha256=sha('clean.npz')),
    lower_bound=lb,grid=load('grid.json'),grid_budget_summary=load('grid-report.json'),
    low_rank_trials=[load(name+'.npz.json') for name in ('fix9_code-b7','fix10_code-b7')],
    guarded_screen=load('guarded.json'),guarded_refit_screen=load('refit.json'),raw_screen=load('clean.json'),
    raw_fit_evolution={n:load(n+'.json') for n in ('r3-b13.npz','r3-b13-gauge','fix3_11-b11.npz','l3b_11-b11.npz','l3c_11-b11.npz','disc10c-b10.npz','disc10c-b10-s','disc10c-b10-s-gauge')},
    fast_meet_calls=sum(t['meet_calls'] for t in details),fast_meet_reduced_ranks=sum(t['meet_improved'] for t in details),
    inherited_replay=load('strict/rebuilt-strict.rebuild.json'),
    raw_minimum_at_zero_loader_cost=lb['lambda_eff_lower']*raw['official']['resources']['heuristic_toffoli']*raw['official']['num_qubits'],
    target_243996000_met=False,target_215000000_met=False,kaggle_upload=False,prize_eligibility='Unconfirmed')
for a in (raw,ctl):assert a['official']['score']>243996000
if Path('training-replay.json').exists():evidence['second_training']=load('training-replay.json')
if Path('norms.json').exists():evidence['norm_comparisons']=load('norms.json')
if Path('archive-test/match.txt').exists():
    hashes=load('scratch.receipt.json')['hashes']
    for name,value in hashes.items():assert sha(Path('archive-test/reproduced')/name)==value
    evidence['source_recompiled_identical_members']=len(hashes)
aux=[]
for file in ('additional.log','additional-resume.log'):
    if Path(file).is_file():
        for line in Path(file).read_text(encoding='utf-8-sig',errors='replace').splitlines():
            if 'FP64' in line:aux.append(line)
evidence['cholesky_screens']=aux
Path('RESULTS.json').write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')
print('verified scores',ctl['official']['score'],raw['official']['score'])
print('meet',evidence['fast_meet_calls'],evidence['fast_meet_reduced_ranks'])
print('floor on raw without loader',evidence['raw_minimum_at_zero_loader_cost'])
print(aux)
