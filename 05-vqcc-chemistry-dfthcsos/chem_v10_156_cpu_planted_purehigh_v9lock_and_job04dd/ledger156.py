# SPDX-License-Identifier: Apache-2.0
from common150 import *
from emit import CASES,A_LIST
import job_04dd_v10_a100_planted_purehigh_sub235m as job
from dfthcsos.verify import passes_accuracy
from dfthcsos.scoreinfra import reference as ref
sha=g.sha256_file
def read(p):return json.loads(Path(p).read_text())
def receipt(path):
    k=path.stem
    z=read(path);v=z['verify'];m=z['meta']
    file='kmb/'+k+'.kmb';fixture='fixtures/'+k+'.npz'
    assert sha(file)==v['sha256']
    with np.load(fixture) as p:
        x=p['prev'];y=p['nxt']
        assert x.shape==y.shape==(v['A'],5)
        assert g.sha256_bytes((x^y).tobytes())==v['delta_sha256']
    assert v['shots_per_addr_per_dir']==64 and v['qubits']<=128 and v['mutations_rejected']>=11
    assert v['verified'] and not any(v[j] for j in ('word_errors','selection_errors','phase_errors','scratch_errors','z_pow'))
    assert v['ccx']+.5*v['ccz_if']==v['expected_one_way']==m['expected_one_way']
    if not v['ccz_if']:assert v['expected_one_way']==v['observed_mean_one_way']
    if k.startswith(('A','N4')):
        assert m['L']==z['extra']['L'] and m['rank']==z['extra']['m'] and m['n_planted_high']==35-m['rank']
        assert v['ccz_if']==0
    return dict(status='VERIFIED',proof=str(path.as_posix()),kmb=file,fixture=fixture,fixture_sha256=sha(fixture),
                pure_high_rank=m['n_planted_high'],mixed=m['rank'],L=m['L'],components=m['components'],**v)
rows={p.stem:receipt(p) for p in sorted(Path('proofs').glob('*.json'))}
def price(A,L,m):return rows[f'A{A}_L{L}_m{m}']['expected_one_way']
table={str(A):{f'L{L}_m{m}':price(A,L,m) for L,m in CASES} for A in A_LIST+[1406]}
assert rows['N4_1473_15_14']['sha256']==sha(next(w.parent.glob("chem_rescue_neon4_*/kmb_verified/car5_planted_L15_m14*.kmb")))
primary=[f'A{A}_L{L}_m{m}' for A in A_LIST for L,m in CASES]
def summary(keys):
    return dict(loaders=len(keys),address_shots_each_direction=64*sum(rows[k]['A'] for k in keys),
                peak_width=max(rows[k]['qubits'] for k in keys),mutations=sum(rows[k]['mutations_rejected'] for k in keys),
                min_mutations=min(rows[k]['mutations_rejected'] for k in keys),z_pow=0,errors=0)
fam=read('family_c6f2a53cbd2eced2.json')
assert fam['verified'] and fam['n_loaders']==15 and fam['shots_per_addr_per_dir']==64
assert fam['words_sha256']==g.sha256_bytes(np.load('smoke/local/smoke_grid.npz')['angle_words'].tobytes())
for rec in fam['records']:
    assert rec['sha256']==rows['c6f2a53cbd2eced2_B%02d'%rec['k']]['sha256']
prices=dict(status='VERIFIED',contract='endpoint-specific bidirectional trajectories, no chemistry claim',
            primary20=summary(primary),all_single_loaders=summary(rows),deterministic_fixtures=table,
            neon4_reference_m14=rows['N4_1473_15_14']['expected_one_way'],receipts=rows,smoke_family=fam)
g.safe_dump_json('price_table_planted_v156.json',prices)
chem={}
for path in sorted(Path('chem').glob('*.raw.json')):
    z=read(path)
    assert sha(z['path'])==z['sha256']
    assert bool(passes_accuracy(z['metrics']))==z['chemistry_pass']
    chem[path.name[:-9]]=z
assert len(chem)==13
assert all(z['chemistry_pass']==k.startswith('base_') for k,z in chem.items())
assert sha(ref.PACKAGED_FCIDUMP)==job.HASH
stats={p.stem[6:]:read(p) for p in Path('chem').glob('stats_*.json')}
assert len(stats)==6
projections={}
for name in ['11_127_37','11_127_35','12_111_35']:
    source=chem['base_'+name]
    lam=source['metrics']['lambda_eff'];res=source['resources']
    A=76+np.prod(list(map(int,name.split('_')[:2])))
    b0,lead=(278,270) if A==1473 else (273,262)
    def score(p):return (res['T_nl']+2*p)*res['Q']*lam/1e6
    points={}
    for title,ms in job.LAYOUTS.items():
        followers=[price(A,12 if title=='P7_L12' and m==16 else 15,m) for m in ms[1:]]
        total=b0+lead*(15-len(ms))+sum(followers)
        points[title]=dict(projected_shared_ccx=total,projected_shared_M=score(total),
                           transition_costs=[b0]+[lead]*(15-len(ms))+followers)
        if title!='P7_L12':
            indep=b0+lead*(15-len(ms))+sum(rows['real_'+str(A)+'_m'+str(m)]['expected_one_way'] for m in ms[1:])
            points[title].update(projected_independent_ccx=indep,projected_independent_M=score(indep))
    projections[name]=dict(status='PROJECTED',Q=res['Q'],T_nl=res['T_nl'],lambda_eff=lam,points=points,
                           pass_bound_243_73=((243.73e6/lam/res['Q'])-res['T_nl'])/2)
smoke=read('smoke/result.json')
assert sha(job.__file__)==smoke['script_sha']==sha(c.parent/Path(job.__file__).name)
assert smoke['atomic_sync'] and smoke['max_diff_mHa']<1e-12 and len(smoke['cases'])==8
pins=[g.DIR_136/'engine47_v10.py',g.DIR_136/'t_hyperplane.py',g.DIR_136/'verify136.py',g.DIR_124/'stream47.dll',
      g.VERIFIER_DIR/'dfthcsos/verify.py',g.VERIFIER_DIR/'dfthcsos/scoreinfra/circuits.py',
      ref.PACKAGED_FCIDUMP,ref.PACKAGED_FIXED_SHIFTS, next(c.parent.glob('job_04db*.py'))]
for pat in ['chem_rescue_neon4_*/strike_b_rescue_audit.py','chem_rescue_neon2_*/phase3c_locking_comparison.py',
            'chem_rescue_neon1_*/REPORT.md','chem_rescue_neon2_*/REPORT.md','chem_v10_143_*/REPORT.md','chem_v10_150_*/trees.py','chem_v10_150_*/stiff.py',
            'chem_v10_150_*/refit.py','chem_v10_150_*/chem/topo_car5_*.npz','chem_v10_150_*/chem/diag_3*.npz',
            'chem_v10_147_*/raw_check.py','chem_v10_147_*/raw_replay.json','chem_v10_147_*/M.npy','chem_v10_147_*/v9_lock.py',
            'chem_v10_149_*/forge/cpu_cold.py','chem_v10_a100_overnight/job04c_winners/*/candidate.npz']:
    pins.extend(w.parent.glob(pat))
peaks=[json.loads(line) for line in Path('logs/peak.jsonl').read_text().splitlines()]
result=dict(verdict='REVISE',CERTIFIED=[],VERIFIED=dict(raw_checks=chem,diagonal_model=stats,order_comparison=read('compare_order.json'),
            price_table='price_table_planted_v156.json',primary20=summary(primary),all_single_loaders=summary(rows),
            family=fam,smoke=smoke,method_checks=read('tests156.json')),
            PROJECTED=projections,source_sha256={str(p):sha(p) for p in pins},peak_rss_bytes=max(t['peak_rss_bytes'] for t in peaks),
            limitations=['No GPU, Colab or Drive execution','Continuous inputs are local 160-step CPU relaxations of the real seven-bit winners',
                         'Bennett model is local and does not predict final chemistry','Prices belong to concrete endpoints',
                         'Failed smoke family has no eligible competition score'])
g.safe_dump_json('results.json',result)
print('PRIMARY',summary(primary),'ALL',summary(rows),'family',fam['expected_one_way_pass'],fam['observed_mean_one_way_pass'])
for name,row in projections.items():
    print(name,[(k,v['projected_shared_ccx'],round(v['projected_shared_M'],3),round(v.get('projected_independent_M',0),3)) for k,v in row['points'].items()])
for name,v in stats.items():print(name,v.get('e2_mHa'),round(v['B7'],3))
for k,v in chem.items():print(k,*[round(v['metrics'][j]*1000,6) for j in ['error_1','error_2']])


