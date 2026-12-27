# SPDX-License-Identifier: Apache-2.0
"""Replay actual draw results and check the release decision from evidence.
Run in the unzipped evidence directory. Requires only Python 3.11+."""
from pathlib import Path
import json,sys,csv,statistics,hashlib,math,re
root=Path(__file__).resolve().parent
def read(n):return json.loads((root/n).read_text(encoding='utf-8-sig'))
def digest(s):return hashlib.sha256(s).hexdigest()
salts=['']+['council5-55-'+c for c in 'ABCD']
manifest=root/'EVIDENCE.sha256'
if manifest.is_file():
    for line in manifest.read_text(encoding='utf-8').splitlines():
        h,n=line.split('  ',1)
        p=(root/n).resolve()
        assert p.is_relative_to(root) and digest(p.read_bytes())==h,n
inputs={x['tag']:x['sha256'] for x in read('inputs.json')}
assert inputs['baseline47']=='7ff5af6fe753b63a8f8d2bf8ace4601648c5c0135c677452fd42eb9558dc365a'
assert inputs['extracted_leaf53']=='4ce9c989f40f6ecfbf57479f1777a0dbafa4b1ff61d793fd160d82e2f3428319'
assert inputs['official_verifier']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
assert inputs['official_kickmix']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'

out={}
for name in ['Clean','Full']:
    info=read(name+'/receipts/resources55.json')
    sha=info['sha256']
    assert info['Q']==889 and info['num_bits']<699050 and info['Z_POW']==0
    assert (info['S'],info['E'],info['width'],info['disjoint'])==(70,4095,12,True)
    base=Path(name)/'receipts'/sha[:16]
    out[name]=dict(binary=info,draws={})
    same={}
    for provider,n in [('engine',5),('official',3)]:
        records=[read(base/f'{provider}-{i}.json') for i in range(n)]
        failures=[]
        for i,r in enumerate(records):
            assert r['circuit_sha256']==sha and r['status']=='PASS'
            assert r['num_qubits']==889 and r['num_bits']==info['num_bits'] and r['num_ops']==info['ops']
            assert r['salt']==salts[i] and r['verified_shots']==102400 and r['workers']==2
            assert r['verifier_sha256']==inputs['official_verifier'] and r['kickmix_sha256']==inputs['official_kickmix']
            assert (r['m'],r['n'],r['degree'],r['r'],r['log2_delta'])==(4095,70,12,2016,-128)
            assert r['max_toffoli_count']==info['static_T']
            counts=r['shot_operation_counts']
            assert not counts.get('Z_POW',0)
            assert sum(counts.get(k,0)for k in ('CCX','CCZ','CSWAP'))/102400==r['toffoli_count']
            assert abs(889**2*r['repetition_factor']*r['toffoli_count']-r['score'])<0.001
            if provider=='engine':
                for key in ('value','phase'):
                    assert sum(len(fb[key])for fb in r.get('failed_batches',[]))==r[key+'_errors']
                same[i]=r
                for b in r.get('failed_batches',[]):failures.append(dict(salt=r['salt'],**b))
            else:
                cmd=r['command']
                assert cmd[-6:]==['--format','kmb','--max-workers','2','--salt',r['salt']]
                assert not any(t in cmd for t in ('--seed','--batch-size','--num-shots'))
                for k in ('salt','num_qubits','num_bits','num_ops','score','toffoli_count','value_errors','phase_errors','verified_shots','reaction_depth','max_toffoli_count'):
                    assert r[k]==same[i][k],(name,k,r[k],same[i][k])
        obj=dict(shots=n*102400,mean_score=statistics.fmean(d['score']for d in records),
                 mean_t=statistics.fmean(d['toffoli_count']for d in records),
                 seconds=[d['seconds']for d in records],
                 value_errors=sum(d['value_errors']for d in records),
                 phase_errors=sum(d['phase_errors']for d in records))
        if provider=='engine':obj['failed_batches']=failures
        if provider=='official':
            assert len(records)==3
            obj['matching_engine_draws']=3
        out[name]['draws'][provider]=obj
    replay=read(Path(name)/'receipts'/f'replay-{sha[:16]}.json')
    assert replay['target']==sha and replay['shots']==1536
    original=next(d for d in replay['cases'] if (d['batch'],d['lane'])==(249,211))
    assert original['weight']==31
    out[name]['replay']=dict(shots=replay['shots'],value_errors=sum(len(d['failed_value_lanes'])for d in replay['cases']),
        phase_errors=sum(len(d['failed_phase_lanes'])for d in replay['cases']),historical_wrong_wires=len(original['wrong_bits']))
    logdir=root/name/'receipts'
    for k in ('engine','official'):
        logs=sorted(logdir.glob(k+'-*.log'))
        assert logs
        txt=logs[-1].read_text(encoding='utf8',errors='replace')
        peak=int(re.search(r'Memory peak bytes (\d+)',txt).group(1))
        # WSL's two output streams may overlap in the Windows log. For each
        # official run we also record the live cgroup limits independently.
        cap_source=txt
        if k=='official':
            fn='src-scope.txt' if name=='Clean' else 'full-scope.txt'
            cap_source=(root/fn).read_text(encoding='utf-8-sig')
            assert 'Swap max 0' in cap_source and 'CPU 200000 100000' in cap_source
        cap=int(re.search(r'Maximum (\d+)',cap_source).group(1))
        assert peak<=cap<=3*1024**3
        assert int(re.search(r'oom_kill (\d+)',txt).group(1))==0
        out[name]['draws'][k].update(peak_bytes=peak,cap_bytes=cap)
a,b=[out[n]['draws'] for n in ('Clean','Full')]
promotion=all(b[p]['value_errors']==b[p]['phase_errors']==0 and b[p]['mean_score']<a[p]['mean_score'] for p in a)
assert not promotion
assert read('isolated-build.json')['sha256']==out['Clean']['binary']['sha256']
assert read('isolated-build.json')['byte_comparison']=='all bytes equal'
assert read('Rebuild/receipts/resources55.json')==out['Clean']['binary']
assert read('Rebuild/receipts/dynamic-km.json')['errors']==0
assert read('Rebuild/receipts/dynamic-rank.json')['errors']==0
assert read('Rebuild/receipts/hoist5.json')['errors']==0
assert all(x['errors']==0 for x in read('Rebuild/receipts/phase55.json'))
def replay_rows(name,subdir):
    h=out[name]['binary']['sha256']
    return read(Path(name)/'receipts'/subdir/f'replay-{h[:16]}.json')['cases']
for subdir in ('','cross'):
    for x,y in zip(replay_rows('Clean',subdir),replay_rows('Full',subdir),strict=True):
        assert x==y,(x['salt'],x['batch'],x['lane'])
        if subdir:assert x['failed_value_lanes']==[x['lane']]
assert len(replay_rows('Clean','cross'))==sum(o['draws']['engine']['value_errors']for o in out.values())
out['selected']='Clean'
out['strict_all_green']=False
out['reason']='Full failed the zero-error promotion gate. Clean still has a native sample error and a separate historical error.'
print(json.dumps(out,indent=2))
if '--write' in sys.argv:(root/'decision.json').write_text(json.dumps(out,indent=2)+'\n')
