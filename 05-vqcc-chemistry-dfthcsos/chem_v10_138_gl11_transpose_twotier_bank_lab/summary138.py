# SPDX-License-Identifier: Apache-2.0
"""Materialize the full numerical and circuit audit plus a concise report."""
from projection import *
import csv,statistics,math
from bounds import compute
def read(p):return json.loads(Path(p).read_text())
def csv_out(file,data,keys):
    with open(file,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
        w.writeheader();w.writerows(data)
def objective(x):return max(x['error_1'],x['error_2'])
def measured(x,c):
    return x['lambda_eff']*x['resource']['Q']*(x['resource']['T_nl']+2*c)
def fmt(x):return f'{float(x):,.6f}'
def limits(x):return f'{min(x)}–{max(x)}'
def summarize():
    for r in inputs:compute(r)
    results=dict(license='Apache-2.0',raw_pins=read('raw_pins.json'),analysis={r:read(f'bounds{r}.json') for r in inputs})
    chem={}
    for ids in cases():
        key=label(*ids)
        f=Path(f'raw/{key}.json')
        if not f.exists():continue
        row=read(f);r=row['r'];info=results['analysis'][r]
        assert list(row['js'])==info['soft_batch_order'][row['fi']][:row['nj']]
        assert row['pass_chemistry']==bool(row['gap_in_domain'] and objective(row)<=.02 and row['Lambda']>49 and row['E_gap']>3.914898)
        if 'reused' in row:
            src=read(f"raw/{row['reused']}.json")
            assert src.get('projected',src['qhash'])==row['projected'] and row['qhash']==src['qhash']
            assert all(row[k]==src[k] for k in ['error_1','error_2','E_gap','Lambda','lambda_eff'])
        row.update(key=key,e1_mHa=1000*row['error_1'],e2_mHa=1000*row['error_2'],K=info['stiff_count'][row['fi']])
        chem[key]=row
    csv_out('chemistry.csv',chem.values(),'key r mode pct K nj m L js changed e1_mHa e2_mHa E_gap Lambda lambda_eff pass_chemistry projected qhash reused peak_bytes seconds'.split())
    results['chemistry']=chem
    deep={p.stem:read(p) for p in Path('deep').glob('*.json')}
    for key,v in deep.items():
        assert v['qhash']==chem[key]['projected']
        if v.get('matches_verified_family'):
            assert read(Path('circuits')/v['matches_verified_family']/'pass.json')['words_sha256']==v['qhash']
    results['frozen_rechecks']=deep
    results['fixed_word_relaxation']=read('dual.json')
    results['packed_target_check']=read('confirm.json')
    if Path('audit.json').exists():results['independent_audit']=read('audit.json')
    assert all(v['relaxed_floor_mHa']>20 and v['relaxed_floor_mHa']<=v['relaxed_candidate_mHa']<=v['raw_refit_mHa'] for v in results['fixed_word_relaxation'].values())
    baseline=read('baseline134/family.json')
    assert baseline['verified'] and baseline['shots_per_addr_per_dir']==64
    source=results['analysis'][11]['raw']['original']
    assert baseline['words_sha256']==source['qhash']
    baseline['score']=measured(source,baseline['observed_mean_one_way_pass'])
    results['baseline']=baseline
    families={};all_records=[]
    for f in sorted(Path('circuits').glob('*/pass.json')):
        family=read(f);name=f.parent.name;a=family['A']
        with np.load(f.parent/'words.npz') as z:
            q=z['q'];masks=z['stiff']
            assert hashlib.sha256(q.tobytes()).hexdigest()==family['words_sha256']
        records=[]
        for i in range(15):
            g=f.parent/f'angle_k_{i}.json'
            data=read(g)
            assert sha(g.with_suffix('.kmb'))==data['sha256']
            assert np.array_equal(np.flatnonzero(masks[i]),data['stiff'])
            assert data['shots_per_addr_per_dir']==64 and len(data['mutations'])>=11 and data['qubits']<=128
            assert not sum(data[x] for x in ['word_errors','phase_errors','scratch_errors','selection_errors','z_pow'])
            assert data['observed_mean_one_way']==sum(data['totals'])/(128*a)
            assert np.array_equal(np.sum([x['executed'] for x in data['chunks']],axis=0),data['totals'])
            assert [data['K'],data['m_soft'],data['L_soft']]==family['settings'][i]
            keep={k:data[k] for k in 'j K m_soft L_soft stiff ccx ccz_if expected_one_way observed_mean_one_way qubits stiff_writes other_writes components totals seed sha256'.split()}
            keep.update(A=a,family=name,rejected=len(data['mutations']),receipt=str(g.as_posix()))
            records.append(keep)
        assert np.array_equal(np.sum([p['totals'] for p in records],axis=0),family['totals'])
        assert family['observed']==sum(family['totals'])/(128*a)
        family['records']=records;families[name]=family
        if a in (1473,1501):
            r=11 if a==1473 else 15
            src=results['analysis'][r]['raw']['q']
            family['fixed_lambda_arithmetic']=measured(src,family['observed'])
            if family['name']=='real':
                assert family['words_sha256']==src['qhash']
                family['matched_raw']=src
            elif family['name']=='sparse':
                key=label(r,0,15,3,10,1)
                if key in chem:
                    assert family['words_sha256']==chem[key]['projected']
                    family['projected_chemistry_case']=key
                    family['matches_after_refit']=family['words_sha256']==chem[key]['qhash']
        all_records+=records
    csv_out('compiler.csv',all_records,'A family j K m_soft L_soft ccx ccz_if expected_one_way observed_mean_one_way qubits stiff_writes other_writes components totals rejected seed sha256 receipt'.split())
    results['families']=families
    combos={(K,m,L) for K in (20,26,32,45,64) for _,m,L in MODES}
    results['coverage']={a:len({(p['K'],p['m_soft'],p['L_soft']) for p in all_records if p['A']==a}&combos) for a in (1473,1501,1406,1311)}
    records=list(chem.values())
    changed=[x for x in records if x['changed']]
    passing=[x for x in changed if x['pass_chemistry']]
    B=min(changed,key=objective)
    E=min(changed,key=lambda x:x['error_2'])
    pk=max(x['peak_bytes'] for x in records+[baseline,*families.values(),*deep.values()]+[v for a in results['analysis'].values() for v in a['raw'].values()])
    results.update(raw_cases=len(records),distinct_refits=sum('reused' not in x for x in records),
        strict_changed_passes=[x['key'] for x in passing],all_passes=[x['key'] for x in records if x['pass_chemistry']],
        best_changed_joint=B['key'],best_changed_e2=E['key'],peak_bytes=pk,two_worker_cap_sum=223000000,
        compiler_families=len(families),compiler_loaders=len(all_records),mutations=sum(x['rejected'] for x in all_records))
    results['complete']=len(chem)==len(list(cases())) and all(c==len(combos) for c in results['coverage'].values()) and len(families)==38 and len(deep)==26 and results.get('independent_audit',{}).get('families')==38
    results['verdict']='REVISE' if passing or any(v['pass_chemistry'] for v in deep.values()) else ('KILL' if results['complete'] else 'PENDING')
    results['methods']=dict(address='h=a%128, low=a//128',bit_order=ORDER.tolist() if 'ORDER' in globals() else [0,1,2,4,8,3,5,6,9,10,7,11,12,13,14,15],
        L='includes the constant for the soft projection',m='independent bits across five lanes',strict_errors_mHa=20.,
        K='ceil(128*f), independent top K per batch',masks='analysis[R].stiff_ids[fi][j], batch subset in chemistry[key].js',
        before_refit='projected is the SHA256 of the uint8 words',after_refit='qhash is the SHA256 of the uint8 words',
        fixtures='A=1406 and 1311 use prefixes of A=1501 only for compiler characterization',
        pass_cost='one way, executed forward+reverse divided by 128*A, 64 shots in each direction',
        grid='mixed schedule, one measured transition or more for every parameter tuple, not constant-cost extrapolation')
    results['sources']={str(path):sha(path) for path in [G/'mixed.py',G/'moves137.cpp',C/'stream47_cczif.py',C/'verify131.py',C/'gl11_shears.py',V/'schur_fast.py',V/'lambda_floor_polish.py',V/'joint_tree_1body.py',V/'orientation.py',V/'onebody_residue.py',V/'chemistry.py',V/'common.py',V/'raw_check.py']}
    results['sparse_diagnostics']={a:families[f'{a}_sparse']['observed'] for a in results['coverage']}
    results['exact_source_budget']={r:{'pass_ccx_below_200M':(200.e6/x['raw']['q']['lambda_eff']/x['raw']['q']['resource']['Q']-x['raw']['q']['resource']['T_nl'])/2} for r,x in results['analysis'].items()}
    save('results.json',results)
    print(results['verdict'],len(chem),len(families),results['coverage'],B['key'],E['key'],pk,flush=True)
    return results
if __name__=='__main__':summarize()


