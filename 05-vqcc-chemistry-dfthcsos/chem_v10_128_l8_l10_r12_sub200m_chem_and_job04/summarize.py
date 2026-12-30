# SPDX-License-Identifier: Apache-2.0
from campaign import *
from dfthcsos.scoreinfra import costs_prepare as cp, reference as ref, dfthc_math as dm
def jread(s):return json.loads(Path(s+'.json').read_text())
def group(pattern):return {f.stem:jread(f.stem) for f in sorted(home.glob(pattern+'.json'))}
def resources(n):
    r,b,c=np.load(sources[n])['W'].shape
    g=cp.SpinFreeData_V1(N=76,R=r,B=b,C=c,chi=10,beta=7)
    p=[g.outer_state_prep_qubit_cost(),g.inner_state_prep_qubit_cost()]
    Q=35+sum(int(x['persistent']) for x in p)+max(128-35-(75+r*b).bit_length(),*(int(x['temporary']) for x in p))
    T=int(g.outer_state_prep()+g.inner_state_prep()+g.givens_rotations())
    eff=jread('control_'+n)['lambda_eff']
    limit=math.ceil(.5*(2e8/Q/eff-T))-1
    lead,prices={1501:(328,[160,167,148,170,150,143,138]),1588:(359,[166,175,155,171,156,148,144]),
                 1714:(399,[175,191,164,192,165,159,152])}[76+r*b]
    sweep={}
    for (rank,L),cost in zip(menu,prices):
        def walk(k):
            ccx=(15-k)*lead+k*cost
            return dict(leaders=15-k,followers=k,ccx=ccx,score=eff*Q*(T+2*ccx),max_eff=2e8/(Q*(T+2*ccx)))
        rows=[walk(k) for k in range(1,15)]
        sweep[f'r{rank}L{L}']=dict(assumed_cost=cost,first=next((x for x in rows if x['score']<2e8),None),all=rows)
    return dict(shape=[r,b,c],Q=Q,T=T,lambda_eff=eff,strict_limit=limit,leader=lead,projections=sweep)
def summarize():
    f124=P/'chem_v10_124_j4_j5_47_streaming_a1588_compiler'
    f126=P/'chem_v10_126_neon_phys_graph_tree_and_h2i_snap'
    f127=P/'chem_v10_127_rm3_shared_feature_and_sparse_compiler'
    paths=list(sources.values())+[MP,B/'context.npz',f124/'REPORT.md',f126/'exp3_h2i_onebody_snap.py',f126/'exp3b_exact_manifold_h2i.py',
        f127/'REPORT.md',K/'turbo.py',K/'fine4.py',K/'schur_fast.py',K/'shared_residue.py',K/'inputs.json',K/'context.npz',K/'raw_replay.json',
        ref.PACKAGED_FCIDUMP,ref.PACKAGED_FIXED_SHIFTS,Path(ref.__file__),Path(dm.__file__),Path(cp.__file__)]
    main=dict(scope='Apache-2.0 FeMoCo dfthcsos, CPU only. Errors in mHa. Native Windows peak working set in bytes.',
        raw_target=jread('raw_target'),sources={n:str(v) for n,v in sources.items()},sha256={str(v):sha(v) for v in paths},
        implementation={p.name:sha(p) for p in home.glob('*.py')},
        direct=group('direct_*'),preserved=group('preserve_*'),offset_controls=group('baseline_*'),continuous=group('control_*'),
        hard_curves=group('curve_*'),soft_curves=group('soft_*'),sensitivity=group('sense_*'),nested=group('nested_*'),
        peel=group('peel*'),bounds=jread('core_bound'),dual=jread('symmetric_bound'),smoke=jread('smoke'),derivatives=jread('derivatives'),real_smoke=jread('real_smoke'),
        cost_model={n:resources(n) for n in ('15','24','22','26')},verified_recipes=[],certified=[],kickmix_runs=0,official_new_replays=0,
        interpretation='Direct and preserve tables are discrete. Curves have locked-transition continuous leaders and a discrete child. Exact per-transition ordering uses the fixed-W, hard-projected trial before refitting. Single prices are transferred strict examples, not upper bounds.')
    peaks=[peak()]+[v['rss'] for v in main.values() if isinstance(v,dict) and 'rss' in v]
    peaks.extend(x['rss'] for v in main.values() if isinstance(v,dict) for x in v.values() if isinstance(x,dict) and 'rss' in x)
    peaks.extend(s['peak'] for v in main['peel'].values() for s in v['steps'])
    main['peak_rss_bytes']=max(peaks)
    for k in ('direct','preserved','hard_curves','soft_curves','nested'):
        assert min(v['e2'] for v in main[k].values())>20
        print(k,len(main[k]),min((v['e2'],f) for f,v in main[k].items()))
        for v in main[k].values():
            if 'discrete' in v:assert v['discrete']['e2']>20
            for z in v.get('audit',{}).values():assert z['rank']<=z['bound']
    assert main['peak_rss_bytes']<260_000_000
    print('peak',main['peak_rss_bytes'])
    for n,z in main['cost_model'].items():
        print(n,z['strict_limit'],{k:(None if not v['first'] else (v['first']['followers'],round(v['first']['score']/1e6,3))) for k,v in z['projections'].items()})
    if '--draft' not in sys.argv:
        assert [len(main[k]) for k in ('direct','preserved','soft_curves','hard_curves','nested','sensitivity')]==[84,3,98,112,4,14]
        for n in ('15','24'):
            for r,l in (menu[i] for i in (0,1,3,4,5,6)):
                order=main['sensitivity'][f'sense_{n}_{r}_{l}']['order']
                for k in (1,2,4,6,8,10,12,14):
                    row=main['soft_curves'][f'soft_{n}_{r}_{l}_{k}']
                    assert sorted(int(b) for b in row['audit'])==sorted(order[:k])
        Path('results.json').write_text(json.dumps(main,indent=2,allow_nan=False)+'\n')
    return main
if __name__=='__main__':summarize()
