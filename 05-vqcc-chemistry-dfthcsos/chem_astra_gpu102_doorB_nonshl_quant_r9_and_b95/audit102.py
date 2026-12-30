# SPDX-License-Identifier: Apache-2.0
"""Fresh raw replay and cross-check of all completed experiments. No GPU context."""
from preflight102 import *
from refit102 import residual
def jsfile(f):return json.loads(Path(f).read_text(encoding='utf-8'))
def valid(r):
    assert not r['torch_imported'] and r['CUDA_VISIBLE_DEVICES']=='-1'
    assert r['peak_host_bytes']<=900*1024**2
    return r['peak_host_bytes']
def close(a,b):
    for k in ('error_1','error_2','E_SOS','E_gap','Lambda','lambda_eff'):
        assert abs(a[k]-b[k])<1.e-9,(k,a[k],b[k])
    assert a['gap_in_domain']==b['gap_in_domain']
def inspect_c(rec):
    n=0
    for row in rec['ledger']:
        m=row['move']
        assert m['word_count']==85725 and m['visits']==1143 and m['screened_singles']==342900 and m['screened_pairs']==137160
        assert m['exact_trials']==6858
        assert m['balance_mHa2']<1.e-6 and m['gain_mHa2']>=-1.e-7
        assert m['max_delta_mHa2'] is None or m['max_delta_mHa2']<0
        assert abs(m['after_mHa']-row['fit']['before_mHa'])<1e-7 and row['fit']['balance_mHa2']<1e-4
        if n: assert abs(last-m['before_mHa'])<1e-7
        n+=1
        last=row['fit']['after_mHa']
    assert n>=2
    return dict(passes=n,screened=n*480060,exact_trials=n*6858,accepted=sum(x['move']['accepted'] for x in rec['ledger']),
                pairs=sum(x['move']['pairs'] for x in rec['ledger']),max_abs_balance_mHa2=max(x['move']['balance_mHa2'] for x in rec['ledger']))
def audit():
    checkenv()
    pin=jsfile(HERE/'pins.json')
    assert pin['raw']==PINS and digest(HERE/'fci_cache/receipt.json')==pin['cache']
    hosts=[valid(pin['process'])]
    points={}
    grids={}
    probes={}
    continuous={}
    gpu={}
    kin={}
    raw=Raw();raw.dual();del raw.target
    refs=ref.load_reference(ref.check_fcidump())
    fix=ref.load_fixed_shifts()
    print('raw source',PINS,flush=True)
    for name,(d,p,h,x) in sources.items():
        path=verify(d,p+'/state.json',h).parent
        assert digest(HERE/'inputs'/name/'state.json')==h
        z=states.read(path); states.read(HERE/'inputs'/name)
        assert np.array_equal(z['tie'].ravel(),np.arange(len(z['u'])))
        points[name]=HERE/'inputs'/name
    for name,(d,p,h) in extra.items():assert digest(verify(d,p,h))==digest(HERE/'inputs'/name)==h
    for path in sorted((HERE/'runs').glob('B95*/k*/state.json')):
        points[path.parent.parent.name+'/'+path.parent.name]=path.parent
    for name,path in points.items():
        receipt=jsfile(path/'cpu.json')
        assert receipt['state_sha256']==digest(path/'state.json') and digest(path/'corrected.npz')==receipt['corrected_sha256']
        hosts.append(valid(receipt['process']))
        inp=states.read(path)
        z=np.load(path/'corrected.npz')
        assert np.array_equal(z['u'],inp['u'])
        r=dm.evaluate_dfthc_vectors(np.vstack((z['one'],z['u'])),z['w'],z['o'],raw.S,raw.beta,refs,energy_upper=ref.UPPER_ENERGY)
        close(r,receipt['official'])
        assert abs(r['error_2']*1000-receipt['e_c_mHa'])<1e-7
        if name in sources:assert abs(r['error_2']*1000-sources[name][-1])<1e-6
        else:assert receipt['reference_reparsed'] and receipt['gamma']==0 and receipt['beta']==1e-5 and receipt['shape']==[15,95,29]
        continuous[name]=dict(state_sha256=receipt['state_sha256'],e_c_mHa=receipt['e_c_mHa'],official=r,steps=receipt['steps'])
        print('continuous',name,receipt['e_c_mHa'],flush=True)
        gc.collect()
    for name,path,h,target in [
      ('SHL320',HERE/'inputs/shl9.npz',extra['shl9.npz'][2],22.27356649388298),
      ('SHL64_native',d101/'runs/probe9_T212_native/grid.npz','99da29ab95122c7ee061ccc9394b4e113d7dff63dd81fd0c39d8ea5cf8961758',24.592932419185768),
      ('SHL64_refined',d101/'runs/probe9_T212_refined/grid.npz','e74a975002afdc867ae6065e54b2d0d21758665f5674985ceec259ed1ff3db86',24.47954434486537)]:
        assert digest(path)==h
        z=np.load(path)
        q,e,w=z['q'],z['e'],z['w']
        g,sg=gauge(q,e)
        assert abs(decode(q,e)*sg[:,None]-decode(g,e)).max()<1e-12
        val=snapeval(raw,refs,g,w,e)
        assert abs(1000*val['error_2']-target)<1.e-7
        probes[name]=dict(sha256=h,e2_mHa=1000*val['error_2'],official=val,one_body='continuous eigenvectors')
        print('probe',name,1000*val['error_2'],flush=True)
        gc.collect()
    r=table(HERE/'inputs/shl11.npz',(refs,fix))
    close(r['official'],pin['inputs']['shl11.npz']['official'])
    probes['SHL1280']=dict(sha256=r['sha256'],e2_mHa=1000*r['official']['error_2'],official=r['official'],one_body='integer words')
    del raw
    gc.collect()
    for path in sorted((HERE/'runs').glob('*/table.npz')):
        name=path.parent.name
        base=jsfile(path.with_name('cpu.json'))
        r=table(path,(refs,fix))
        assert base['sha256']==r['sha256'] and base['passes']==r['passes'] and base['reference_reparsed']
        assert digest(HERE/base['source'])==base['input_sha'] and base['refit']['balance_mHa2']<1.e-4
        close(r['official'],base['official'])
        hosts.append(valid(base['process']))
        g=np.load(path)
        ticks=(g['angle_words'].astype(int)+64)%128-64
        assert np.min(ticks)>=-32 and np.max(ticks)<=31
        assert abs(1000*r['official']['error_2']-base['refit']['after_mHa'])<1.e-7
        z=np.load(HERE/base['source'])
        left=decode(z['q'],z['e']);right=decode(g['angle_words'][76:],g['tree_edges'])
        assert np.max(abs(abs(np.einsum('ij,ij->i',left,right))-1.))<1e-12
        grids[name]=dict(sha256=r['sha256'],official=r['official'],passes=r['passes'],signed_range=[int(ticks.min()),int(ticks.max())],
            refit_cycles=base['refit']['cycles'],refit_balance_mHa2=base['refit']['balance_mHa2'])
        print('table',name,base['e1_mHa'],base['e2_mHa'],base['passes'],flush=True)
        gc.collect()
    pair_audits={}
    onecheck={}
    for path in sorted(HERE.glob('pairs_*.json')):
        c=jsfile(path)
        assert c['sha256']==digest(HERE/c['source'])
        assert c['rows_with_stiff_words']==1143 and c['trials']==c['eliminated']+c['evaluated']
        assert c['improving']==0 and c['evaluated']==0 and c['max_chart_error']<1e-12
        if 'min_bound_mHa2' in c: assert c['min_bound_mHa2']>0
        pair_audits[path.stem]={k:v for k,v in c.items() if k!='process'}
        hosts.append(valid(c['process']))
    for path in sorted((HERE/'runs').glob('*/onecheck.json')):
        c=jsfile(path)
        r=table(path.with_suffix('.npz'),(refs,fix))
        assert c['sha256']==r['sha256'] and c['base']==grids[path.parent.name]['sha256']
        close(c['official'],r['official'])
        assert abs(c['official']['error_2']-grids[path.parent.name]['official']['error_2'])<1e-12
        assert np.array_equal(np.load(path.with_suffix('.npz'))['W'],np.load(path.with_name('table.npz'))['W'])
        hosts.append(valid(c['process']))
        onecheck[path.parent.name]=dict(sha256=c['sha256'],official=r['official'],passes=r['passes'])
        gc.collect()
    for path in sorted((HERE/'runs').glob('*/report.json')):
        rec=jsfile(path)
        name=path.parent.name
        if rec.get('method') in ['C','C_cpu']:
            kin[name]=inspect_c(rec)
        if rec.get('method') in ('C_cpu','D_cpu'):
            for row in rec['ledger']:hosts.append(valid(row['process']))
            continue
        ev=[json.loads(line) for line in (path.parent/'events.jsonl').read_text().splitlines()]
        assert ev[0]['tag']=='start' and ev[-1]['tag']=='clear'
        assert rec['sampled_peak_MiB']==max(row.get('smi_MiB',0) for row in ev)<=1500
        assert rec['allocator_peak_MiB']==max(row['reserved_peak_MiB'] for row in ev)<=1190
        assert rec['peak_host_bytes']<=900*1024**2
        hosts.append(rec['peak_host_bytes'])
        gpu[name]={k:rec[k] for k in ('peak_host_bytes','sampled_peak_MiB','allocator_peak_MiB','wall_s')}
        gpu[name]['pid']=ev[0]['pid']
        gpu[name]['samples']=sum('smi_MiB' in row for row in ev)
    hosts.append(valid(cpu_info()))
    for f in HERE.glob('screen_*.json'):
        rec=jsfile(f)
        assert rec['sha256']==digest(HERE/rec['path']) and rec['eliminated']+rec['zero']+rec['evaluated']==rec['trials']==342900
        hosts.append(valid(rec['process']))
    return dict(pair_audits=pair_audits,onecheck=onecheck,raw_replayed=True,inputs=PINS,continuous=continuous,probes=probes,tables=grids,polish=kin,gpu=gpu,host_peak_bytes=max(hosts),
              sampled_peak_MiB=max(row['sampled_peak_MiB'] for row in gpu.values()),allocator_peak_MiB=max(row['allocator_peak_MiB'] for row in gpu.values()),
              process=cpu_info(),new_certified=False,uploads=0)
if __name__=='__main__':
    data=audit()
    if '--check' in sys.argv:
        prev=jsfile(HERE/'audit102.json')
        for k in ('continuous','probes','tables','polish','gpu','inputs','pair_audits','onecheck'):assert data[k]==prev[k],k
        print('Independent replay matched all frozen scores and hashes.')
    else:savejson(HERE/'audit102.json',data)



