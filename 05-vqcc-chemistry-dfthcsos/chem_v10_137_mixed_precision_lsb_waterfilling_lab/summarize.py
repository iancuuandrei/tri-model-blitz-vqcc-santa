# SPDX-License-Identifier: Apache-2.0
from lab import *
cap(144000000)
lib()
from shared_residue import validate,parity
from raw_check import resource
from dfthcsos.scoreinfra import reference as ref,dfthc_math as dm
from spectrum import variance,T,BUD
import math
def readj(p):return Path(p).read_text(encoding='utf-8-sig')
def data(p):return json.loads(readj(p))
def checkfiles(tree):
    for k,variants in tree.items():
        for name,s in variants.items():
            rawedges=validate(np.array(s['original']))
            edges=validate(np.array(s['edges']))
            assert np.array_equal(rawedges[s['order']],edges)
            assert np.array_equal(np.load(T/f'{k}_{name}.npy'),edges)
            z=np.load(T/f'{k}_{name}_spectrum.npz')
            assert np.allclose(z['S1'].sum(0)+z['S2'].sum(0),s['joint']['E'],atol=1.e-12,rtol=0.)
            assert np.array_equal(z['order'],s['order'])
            for col in ('S1','S2'):
                flat=np.sort(z[col].ravel())
                s[col]['address_angle_bottom68']=float(flat[:int(.68*len(flat))].sum()/flat.sum())
                s[col]['edge_bottom51']=float(np.sort(z[col].sum(0))[:51].sum()/flat.sum())
            for mode in ('batch','lane','any'):
                for m,r in s[mode].items():
                    b=np.array(r['b'])
                    assert len(b)==75 and max(b)<=7 and min(b)>=2
                    assert cost(b).sum()==int(m)==r['xor_total']
                    assert abs(variance(np.array(s['joint']['E'])[s['order']],b)-r['var'])<1.e-10
                    if mode!='any':assert np.all(np.diff(b.reshape(15,5),axis=0)<=0)
                    if mode=='batch':assert np.all(np.diff(b.reshape(15,5),axis=1)==0)
            for m in s['batch']:
                assert s['any'][m]['var']<=s['lane'][m]['var']+1e-10
                assert s['lane'][m]['var']<=s['batch'][m]['var']+1e-10
            cert=prefix[k][name]
            assert cert['nested'] and all(row['certified'] for row in cert['optimal'].values())
            validate(np.array(cert['edges']))
            assert np.array_equal(rawedges[cert['order']],cert['edges'])
            for m,a in cert['optimal'].items():
                b=np.repeat(list(map(int,a['widths'])),5)
                e=np.array(s['joint']['E'])[cert['order']]
                assert cost(b).sum()==int(m)
                assert abs(variance(e,b)-a['lower_bound'])<1e-10
                assert a['variance']<=s['batch'][m]['var']+1e-10
                a['S1_var']=variance(np.array(s['S1']['E'])[cert['order']],b)
                a['S2_var']=variance(np.array(s['S2']['E'])[cert['order']],b)
                assert abs(a['S1_var']+a['S2_var']-a['variance'])<1e-10
            s['optimal_batch']=cert['optimal']
def checkchem(raw):
    dct={}
    for key,m in raw.items():
        p=Path(m['source'])
        assert sha(p)==m['sha256']
        m['e1_mHa']=1000*m['error_1'];m['e2_mHa']=1000*m['error_2']
        if key.endswith('_source'):continue
        z=np.load(p)
        w=z['angle_words']
        meta=data(p.with_suffix('.json'))
        assert meta['sha256']==m['sha256']
        b=np.array(meta['widths'])
        assert not np.any(w%(1<<(7-b))) and not parity(w).any()
        assert (np.array(meta['rank']['M16'])<=cost(b)).all()
        assert int(z['brot'])==7
        validate(z['tree_edges'])
        assert np.max(abs(dm.reconstruct_u_vectors(w[76:].astype(float)/64,z['tree_edges']).reshape(z['U'].shape)-z['U']))<1e-12
        m['candidate']=meta
        k,name,tag=key.split('_',2)
        assert meta['source']==raw[k+'_source']['sha256']
        if k not in ('24','22'):continue
        base=raw[k+'_source']['error_2']*1000
        uniform=raw[k+'_'+name+'_uniform']['error_2']*1000
        x=m['e2_mHa']
        m['relative_to_seed']=dict(jump_mHa=x-base,unrelaxed_jump_ratio=(x-base)/(uniform-base),
             incremental_square_ratio=(x*x-base*base)/(uniform*uniform-base*base),
             required_jump_reduction_factor=(x-base)/(20-base),max_jump_fraction_retained=(20-base)/(x-base),
             max_quadrature_ratio=math.sqrt((400-base**2)/(x*x-base**2)))
        dct[key]=m['relative_to_seed']
    assert len(raw)==len(list((W/'fits').glob('*.npz')))+6
    return dct
def circuits(raw):
    out={}
    for a in (1588,1473):
        for name in ('cons','aggr','water200'):
            folder=W/'compiler'/f'{a}_{name}'
            v=data(folder/'verified.json')
            w=np.load(folder/'words.npz')['angle_words']
            assert hashlib.sha256(w.tobytes()).hexdigest()==v['words_sha256']
            assert v['verified'] and v['shots_per_addr_per_dir']==sum(i['repeats'] for i in v['batches'])==64
            assert v['max_qubits']==128 and not any(v[k] for k in ('selection_errors','phase_errors','scratch_errors','word_errors','z_pow'))
            assert v['A']==a and v['n_loaders']==15
            assert not parity(w).any() and not (w%(1<<(7-np.array(v['widths'])))).any()
            assert np.array_equal(cost(v['widths']),[x['rank'] for x in v['loaders']])
            assert v['expected_one_way_pass']==sum(x['expected'] for x in v['loaders'])
            assert abs(sum(b['total_executed'] for b in v['batches'])/(128*a)-v['observed_mean_one_way_pass'])<1.e-8
            for j,row in enumerate(v['records']):assert sha(folder/f'angle_k_{j}.kmb')==row['sha256']
            if a==1588:
                for k in ('22','24'):
                    real=raw[k+'_hybrid_'+('batch200' if name=='water200' else name)]['candidate']
                    assert np.array_equal(v['widths'],real['widths'])
            else:
                real=raw['11_hybrid_'+('batch200' if name=='water200' else name)]['candidate']
                assert np.array_equal(v['widths'],real['widths'])
            v['projections']={}
            for k in (['22','24','20'] if a==1588 else ['11']):
                m=raw[k+'_source']
                factor=m['lambda_eff']
                g=resource(m['shape'],factor)
                q,t=g['Q'],g['T_nl']
                cc=v['observed_mean_one_way_pass']
                assert a==76+m['shape'][0]*m['shape'][1]
                v['projections'][k]=dict(shape=m['shape'],Q=q,T_nl=t,lambda_anchor=factor,
                    observed=(t+2*cc)*q*factor,expected=(t+2*v['expected_one_way_pass'])*q*factor,
                    break_even_ccx=(200e6/(q*factor)-t)/2,break_even_lambda=200e6/(q*(t+2*cc)))
            out[folder.name]=v
    return out
if __name__=='__main__':
    raw=data('raw.json')
    prefix=data(T/'prefix.json')
    tree={k:data(T/f'{k}.json') for k in inputs}
    checkfiles(tree)
    ratios=checkchem(raw)
    c=circuits(raw)
    sources={str(p):sha(p) for p in [*inputs.values(),spec,inputs['22'].parent/'tree.npy',inputs['26'].parent/'tree.npy',V/'checkpoints/24_63_20.npz',
       V/'M.npy',V/'context.npz',V/'trees/T167_refined.npy',V/'trees/T212_refined.npy',
       *[V/(k+'.py') for k in ('schur_fast','shared_residue','orientation','joint_tree_1body','onebody_residue','lambda_floor_polish','common','table','chemistry','raw_check')],
       V/'moves.cpp',*[C/(k+'.py') for k in ('guard131','mega_compile','verify131','stream38_cczif','stream47_cczif','stream47_staged_cczif','stream47_hybrid_cczif')],O/'dfthcsos/verify.py']}
    rss={k:data(k+'.json')['peak_bytes'] for k in ['spec_peak','hybrid_peak','fit_peak','more_peak','raw_pins']}
    rss['compiler']=max(v['peak_bytes'] for v in c.values())
    rss['summary']=peak()
    rss['peak_single']=max(rss.values())
    rss['conservative_overlapping_workers']=rss['compiler']+max(rss['raw_pins'],rss['fit_peak'],rss['more_peak'],rss['hybrid_peak'],rss['spec_peak'])
    assert rss['conservative_overlapping_workers']<250000000
    cases={key:m for key,m in raw.items() if not key.endswith('_source') and not key.endswith('_uniform')}
    counts=dict(mixed=len(cases),pass_mixed=sum(m['pass_chemistry'] for m in cases.values()),
        all_refits=len(raw)-6,continuous_sources=sum(not m['words'] for m in raw.values()),
        best_mixed=min(cases,key=lambda k:cases[k]['e2_mHa']),best_ccx_1588=min(v['observed_mean_one_way_pass'] for v in c.values() if v['A']==1588))
    print(counts,rss)
    assert counts['pass_mixed']==0 and counts['best_ccx_1588']>2840
    assert raw['11_native_uniform']['pass_chemistry'] and raw['15_native_uniform']['pass_chemistry']
    assert not any(n.split('.')[0] in ('torch','cupy','cuda','pycuda') for n in sys.modules)
    save('results.json',dict(verdict='KILL',scope='tested zero-carrier LSB grids and compiler, no global impossibility claim',
        counts=counts,rss=rss,raw_pins=data('raw_pins.json'),sources=sources,chemistry=raw,relaxation=ratios,
        budgets=BUD,tree_results=tree,optimal_orders=prefix,compiler=c))
    print('post-write peak',peak())

