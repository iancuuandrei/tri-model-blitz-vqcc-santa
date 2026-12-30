# SPDX-License-Identifier: Apache-2.0
from summary import *
from dfthcsos.verify import heuristic_costs,passes_accuracy
from dfthcsos.scoreinfra import reference as ref
from raw156 import F
from collections import Counter
import hashlib
def price_table():
    prices={};receipts=[];stats=[];nshots=0;fresh=[]
    for path in sorted(Path('proofs').glob('*.json')):
        z=read(path);fam=z['official'];A=fam['A']
        assert fam['verified'] and fam['shots_per_addr_per_dir']==64 and fam['max_qubits']<=128
        assert fam['expected_one_way_pass']==fam['observed_mean_one_way_pass']
        assert not any(fam[k] for k in ('phase_errors','selection_errors','word_errors','scratch_errors','z_pow','total_ccz_if'))
        ts=[];dig=hashlib.sha256()
        for row,v in zip(z['details'],fam['records'],strict=True):
            k=row['key'];x=row['extra'];file=Path('kmb/'+k+'.kmb')
            assert g.sha256_file(file)==row['sha256']==v['sha256']
            dig.update(file.read_bytes())
            input_file=Path('fixtures/'+k+'.npz')
            assert g.sha256_file(input_file)==row['fixture']
            with np.load(input_file) as zz:
                assert np.array_equal(zz['prev'],ts[-1] if ts else np.zeros_like(zz['prev']))
                ts.append(zz['nxt'])
            count=len(row['mutations']);assert count>=11
            assert row['meta']['expected_one_way']==v['ccx'] and v['qubits']<=128
            stats.append((v['qubits'],count));nshots+=A*64
            if x:
                m=x['m'];L=x['L'];contract='S' if x['shared'] else 'I'
                assert row['meta']['rank']==m and row['meta']['L']==L
                assert row['meta']['n_planted_high']==(35-m if x['shared'] else 5)
                prices.setdefault(A,{}).setdefault(contract,{}).setdefault(m,{})[L]=v['ccx']
            receipts.append(dict(kmb=file.as_posix(),input=input_file.as_posix(),proof=path.as_posix(),mutations=count,
                                 endpoint=x,rank=row['meta']['rank'],high=row['meta']['n_planted_high'],**v))
        assert dig.hexdigest()==fam['submission_or_family_sha256']
        assert g.sha256_bytes(np.hstack(ts).tobytes())==fam['words_sha256']
        new=Path('rechecks')/path.name
        if new.exists():
            rec=read(new);assert rec['shots']==64 and rec['observed']==fam['expected_one_way_pass'] and rec['cap']<=220000000
            assert rec['circuits']==[row['sha256'] for row in z['details']]
            fresh.append(new.as_posix())
    assert len(fresh)==25
    assert len(receipts)==218 and sum(bool(r['endpoint']) for r in receipts)==192
    for A in [1219,1311,1406,1408,1473,1501]:
        assert sum(len(v) for d in prices[A].values() for v in d.values())==32
    summary=dict(verified=218,followers=192,initializers=24,dense_controls=2,shots_per_address_direction=64,
        address_shots_per_direction=nshots,errors=0,z_pow=0,peak_qubits=max(q for q,r in stats),
        min_mutations=min(r for q,r in stats),rejections=sum(r for q,r in stats),extra_full_batch_rechecks=fresh)
    ctrl=read(old/'price_table_planted_v156.json')['deterministic_fixtures']
    comparisons={}
    for A in prices:
        comparisons[A]={}
        for L,m in [(15,20),(15,16),(15,14),(12,16)]:
            k='L%d_m%d'%(L,m);new=prices[A]['S'][m][L]
            comparisons[A][k]=dict(uniform=ctrl[str(A)][k],nonuniform=new,delta=new-ctrl[str(A)][k])
    g.safe_dump_json('price_table_waterfill_v158.json',dict(status='VERIFIED CIRCUITS ONLY',summary=summary,prices=prices,
                     key='A, S shared / I independent, m, L. CCX one way. Profiles and actual bytes in receipts.',comparison=comparisons,receipts=receipts))
    return prices,summary
def scores(prices):
    results={}
    entry=read(a/'price_table_v143.json')['entries']
    dense={1406:[entry['1406'][k]['exp'] for k in ('B0_car5','B1_dense_car5')],1408:[273,262],1473:[278,270],
           1501:[entry['1501'][k]['exp'] for k in ('B0_car5','B1_dense_car5')],1219:[r['ccx'] for r in read('proofs/dense1219.json')['official']['records']]}
    for name in NAMES+['12_111_33','14_95_31','15_95_29','9_127_48']:
        R,B,C=map(int,name.split('_'));A=R*B+76
        h=heuristic_costs(76,R,B,C,7);T=h['toffoli'];Q=h['persistent_qubits']+35+max(h['temporary_qubits'],128-35-(A-1).bit_length())
        if name in NAMES:
            row=read('chem/base_'+name+'.raw.json');lam=row['metrics']['lambda_eff'];source='raw '+name
            assert row['resources']['Q']==Q and row['resources']['T_nl']==T
        elif A==1501:
            lam=min(r['official']['lambda_eff'] for r in read(F/'raw_replay.json')['checks'] if r['shape']==[R,B,C] and r['chemistry_pass'])
            source='#147 raw replay control'
        else:lam=46.94;source='scenario only (#153 convention)'
        b0,lead=dense[A];projections={}
        def add(key,ms,contract,L):
            steps=[b0]+[lead]*(15-len(ms))+[prices[A][contract][m][L if isinstance(L,int) else L[i]] for i,m in enumerate(ms[1:])]
            assert len(steps)==15
            p=sum(steps);factor=(2*p+T)*Q
            projections[key]=dict(steps=steps,P=p,factor=factor,score=factor*lam,M=factor*lam/1e6,M_46_94=factor*46.94/1e6,
                                  max_lambda_230=230e6/factor,max_lambda_225=225e6/factor)
        for title in ('P7','P9','P11','P11x'):
            ms=LAY[title]
            for contract in ('S','I'):
                for L in range(12,16):add(f'{title}_{contract}_L{L}',ms,contract,L)
                add(f'{title}_{contract}_tail12',ms,contract,[15]*(len(ms)-4)+[12]*3)
        results[name]=dict(A=A,Q=Q,T=T,heuristic=h,lambda_eff=lam,source=source,dense=dense[A],projections=projections)
        print(name,A,Q,T,lam,*[(k,round(projections[k]['M'],4)) for k in ('P11_S_L15','P11_I_L15','P11_S_L14','P11_S_L13','P11_S_L12','P11x_S_L12')])
    g.safe_dump_json('projected_walk.json',dict(status='PROJECTED',rows=results))
    return results
def checks():
    cases={};leaf={};base={}
    for path in sorted(list(Path('chem').glob('*.raw.json'))+list(Path('leaf').glob('*.raw.json'))+list(Path('extreme').glob('*.raw.json'))):
        info=read(path);file=Path(info['path']);key=file.stem
        assert g.sha256_file(file)==info['sha256']
        m=info['metrics'];assert info['chemistry_pass']==bool(passes_accuracy(m))
        if key.startswith('base'):base[key]=info;continue
        if path.parent.name=='leaf':
            n=key.rsplit('_',1)[0];meta=read('leaf/'+n+'.json')
            stats=meta['second'] if key.endswith('matched') else meta['rounds'][int(key[-1])-1]
            leaf[key]=dict(raw=info,meta='leaf/'+n+'.json')
        else:
            stats=read(file.with_suffix('.json'))
            cases[key]=dict(raw=info,**stats)
        for j in ('error_1','error_2','E_gap','Lambda','lambda_eff'):
            assert abs(m[j]-stats['post'][j])<2e-8,(path,j)
    assert len(cases)==108 and len(leaf)==12 and len(base)==3
    assert all(r['chemistry_pass'] for r in base.values())
    assert not any(r['raw']['chemistry_pass'] for r in list(cases.values())+list(leaf.values()))
    ranks=[(k,d) for k,v in cases.items() for d in v['ranks']]
    off=[(k,d) for k,d in ranks if d['mixed']!=d['target'] or d['invariant']!=(35-d['target'] if cases[k]['shared'] else 5)]
    def best(data):
        k=min(data,key=lambda k:max(data[k]['raw']['metrics']['error_1'],data[k]['raw']['metrics']['error_2']))
        return dict(case=k,metrics=data[k]['raw']['metrics'])
    summary=dict(bases_pass=3,new_pass=0,raw_cases=len(cases)+len(leaf),rank_checks=len(ranks),rank_exceptions=off,
        accepted_swaps=sum(r['repair']['accepted'] for r in cases.values()),
        b0_b3_swaps=sum(r['repair']['prefix'] for r in cases.values()),
        best=best(cases|leaf),best_multi=best({k:r for k,r in cases.items() if not r['title'].startswith('B14')}))
    g.safe_dump_json('chem_strike_v158.json',dict(summary=summary,base=base,cases=cases,leaf=leaf))
    print(summary)
    return summary
def final():
    prices,receipt=price_table()
    projections=scores(prices)
    chem=checks();water=read('waterfill_analysis.json')
    gate=max((r['gain'],key,t,k) for key,d in water.items() if key.endswith(('7bit','continuous')) for t in ('P7','P9','P11') for k,r in d['layouts'][t].items())
    assert gate[0]<1.8
    print('max gain',gate)
    pins=[g.DIR_136/'engine47_v10.py',g.DIR_136/'verify136.py',g.DIR_136/'t_hyperplane.py',g.DIR_124/'stream47.dll',g.DIR_131/'tensor_rank_gf2.dll',
          F/'raw_check.py',F/'raw_replay.json',F/'coupled.py',F/'onebody_residue.py',F/'moves.dll',F/'M.npy',F/'shared_residue.py',
          next(w.parent.glob('chem_v10_146_*'))/'joint_tree_1body.py',g.VERIFIER_DIR/'dfthcsos/verify.py',ref.PACKAGED_FCIDUMP,
          ref.PACKAGED_FIXED_SHIFTS,g.VERIFIER_DIR/'dfthcsos/scoreinfra/circuits.py',a/'price_table_v143.json',old/'price_table_planted_v156.json',
          old/'REPORT.md',old/'grid156.py',old/'measure.py',old/'emit.py',old/'refit.py',old/'schur_fast.py',old/'chem/raw.npz',old/'chem/eri.npy']
    pins+=list((old/'chem').glob('diag_*.npz'))+list((old/'chem').glob('relax_*.npz'))+[c/n/'candidate.npz' for n in NAMES]
    logs=[json.loads(line) for line in Path('logs/peak.jsonl').read_text().splitlines()]
    result=dict(verdict='KILL',eligible_submission=None,upgrade_triggered=False,largest_gain_vs_measured_156=gate,
          VERIFIED=dict(circuits=receipt,raw=chem),PROJECTED={k:{'lambda':r['lambda_eff'],'source':r['source'],
             'points':{i:v['M'] for i,v in r['projections'].items()}} for k,r in projections.items()},
          evidence=['price_table_waterfill_v158.json','chem_strike_v158.json','waterfill_analysis.json','projected_walk.json'],
          source_sha256={str(p):g.sha256_file(p) for p in pins},
          peak_rss_bytes=max(t['peak_rss_bytes'] for t in logs),retained_peak_rss_bytes=max(t['peak_rss_bytes'] for t in logs if not t.get('failed_guard')),
          discarded_overshoots=[t for t in logs if t.get('failed_guard')],resource_compliance_all_attempts=False,
          note='Dependent guard131 changed the initial cap. Three failed chemistry processes discarded. Reruns used import isolation and active cap readback. No GPU or remote execution.')
    g.safe_dump_json('results.json',result)
if __name__=='__main__':final()


