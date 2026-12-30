# SPDX-License-Identifier: Apache-2.0
"""Independent external-control and joint-fit checks. Never imports submitted code."""
from lab import *
from m32_cp_compiler import replay,packed
import v8_cp_plugin as omega
import gzip
def ext(name,policy,raw):
    f=D85/'tables'/(name+'.npz')
    control=read(D85/'receipts'/(name+'.json'))
    manifest=D85/'results'/(name+'_'+policy+'.json')
    cert=read(manifest)
    q,e,w,o=inputs(f)
    assert sha(f)==control['sha256']==cert['archive_sha256']
    vals=assess(q,e,w,o,raw)
    assert all(abs(vals[k]-z)<1.e-10 for k,z in control['official'].items())
    proof=[]
    for row in cert['rows']:
        path=D85/row['trace']
        assert sha(path)==row['trace_sha256']
        obj=json.loads(gzip.decompress(path.read_bytes()))
        k=row['k']
        y=q[:,5*k:5*k+5]
        x=q[:,5*k-5:5*k] if k else np.zeros_like(y)
        assert np.array_equal(obj['prev'],x) and np.array_equal(obj['post'],y)
        r=replay(obj['ops'],list(map(packed,x)),list(map(packed,y)))
        assert (r['ccx'],r['qubits'],r['hmr'])==(row['ccx'],row['nq'],row['hmr'])
        proof.append(dict(k=k,**r,trace=sha(path)))
    return dict(name=name,file=str(f),hash=sha(f),manifest=str(manifest),manifest_hash=sha(manifest),official=vals,
        locks=cert['n'],costs=[x['ccx'] for x in proof[-cert['n']:]],proof=proof,
        model=model(11,w.shape[2],cert['ccx'],vals['lambda_eff']) if len(proof)==15 else None)
def joint(f,raw):
    key=f.stem
    data=dict(np.load(f))
    x=read(f.with_suffix('.json'))
    q,e,w,o=[data[k] for k in ('q','e','w','o')]
    assert digest(q)==x['word_sha256']
    plans=json.loads(gzip.decompress(f.with_suffix('.json.gz').read_bytes()))
    assert omega.compile_suffix(q,plans)==x['proof']
    pre=assess(q,e,w,o,raw)
    z=dict(np.load(f'joint/{key}.fit.npz'))
    post=assess(q,e,z['w'],z['o'],raw)
    log=read(f'joint/{key}.fit.json')['trace']
    for vals,k in ((pre,'start'),(post,'final')):
        assert abs(vals['error_1']**2-log[k]['gram_e1_sq'])<2.e-8
        assert abs(vals['error_2']**2-log[k]['gram_e2_sq'])<2.e-8
    return dict(key=key,pre=pre,post=post,source_hash=sha(f),fit_hash=sha(f'joint/{key}.fit.npz'),
                initial=x['initial'],joint=x['joint'],final=x['final'],ccx=[p['ccx'] for p in x['proof']])
def gauges(c,raw):
    q,e,w,o=inputs(BASE[c])
    tables,error=omega.gauge_check(q,e,dm.reconstruct_u_vectors)
    metrics={m:assess(z,e,w,o,raw) for m,z in tables.items()}
    for a in metrics.values():
        assert max(abs(a[k]-read('bases.json')['bases'][str(c)][k]) for k in ('error_1','error_2','lambda_eff'))<1.e-10
    return dict(c=c,metrics=metrics,hashes={i:digest(z) for i,z in tables.items()},max_sign_error=error,
        changed_words=int((tables[16]!=tables[32]).sum()))
def score():
    raw=reference()
    Path('extras').mkdir(exist_ok=True)
    def one(name,method,*args):
        path=Path(f'extras/{name}.json')
        if not path.exists():
            result=method(*args,raw)
            save(path,dict(**result,pid=os.getpid(),peak_bytes=rss()))
            print(name,rss(),time.strftime('%H:%M:%S'),flush=True)
    for name,p in [('T_42_1_22_6','full'),('V9_42_2_16_12','beam'),('T_37_1_30_6','leader16'),
                   ('T_37_2_30_6','full'),('T_42_4_30_6','full'),('T_42_8_30_6','full')]:
        one('control_'+name,ext,name,p)
    for c in BASE:one('gauge_'+str(c),gauges,c)
    for f in sorted(Path('joint').glob('*.npz')):
        if '.fit.' not in f.name:one('joint_'+f.stem,joint,f)
    for label,f in [('77',PUB),('86',D86/'release/submission.npz')]:
        q,e,w,o=inputs(f)
        assert sha(f)==read(f.with_name('manifest.json')).get('submission_npz_sha256',read(f.with_name('manifest.json')).get('sha256',{}).get('submission.npz'))
        val=assess(q,e,w,o,raw)
        assert val['passes']
        save('extras/lossless_'+label+'.json',dict(file=str(f),digest=digest(q),hash=sha(f),official=val,peak_bytes=rss(),pid=os.getpid()))
if __name__=='__main__':score()
