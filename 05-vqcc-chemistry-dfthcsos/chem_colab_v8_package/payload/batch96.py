# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Bounded prefix searches on a particular hashed grid, followed by terminal interpolation."""
from proof96 import *
def leader_search(q,k,path,profile):
    x,y=col.ends(q,k)
    prior=None
    fronts=([77,96,6,18],[177,96,4,18],[77,128,8,16],[77,8,1,16])
    for front in fronts:
        try:p=planes(q,k,front);break
        except (ValueError,AssertionError):continue
    else:raise ValueError('plane decomposition')
    opts=([[94,12,2,70,2600000,36,24],[189,12,2,70,2600000,36,24],[294,11,2,71,1800000,36,24]]
        if k else [[94,10,8,73,2300000,27,17],[374,12,8,70,3300000,27,17],[294,11,8,71,2300000,27,17]])
    if profile=='tuned':
        opts=([[94,12,2,69,8400000,36,24],[189,12,2,70,4800000,36,24],[294,11,2,71,2000000,36,24]] if k else [[294,11,8,71,3900000,27,17],[196,12,8,69,7800000,27,17],[94,10,8,73,2300000,27,17]])
    if profile=='strong':
        opts=([[94,12,2,69,23000000,36,24],[189,12,2,69,23000000,36,24],[294,13,2,70,27000000,36,24],
        [394,12,2,69,33000000,36,24]] if k else [[374,12,9,68,33500000,27,17],[196,12,8,69,25000000,27,17],[294,11,8,69,32500000,27,17]])
    tried=[]
    for tail in opts:
        opt=front+tail
        try:
            op,st=leaderemit(q,k,p,opt)
            count=attest(op,x,y)
            assert count==st['ccx']
        except (AssertionError,ValueError,StopIteration,IndexError) as exc:tried.append([opt,str(exc)[:65]]);continue
        tried.append([opt,count])
        if prior is None or prior['ccx']>count:
            prior=dict(verify(op,x,y,path),k=k,fb=0,m=30,method='leader38',opts=opt,hi=st['hi'],W=st['W'],lo=st['lo'],stalls=st.get('stalls'),hop=st.get('hop'))
        if count<=((271 if k else 282) if profile in ('strong','tuned') else (274 if k else 284)):break
    if prior is None:prior=emit_leader(q,k,path,False);prior['method']='leader38'
    if (profile=='strong' and k in (0,1)) or profile=='terminal':
        for op,details in stronger_leader(q,k,prior,False):
            if attest(op,x,y)<prior['ccx']:
                prior=dict(verify(op,x,y,path),k=k,fb=0,m=30,**details)
                break
    prior['search']=tried
    return prior
def batch_worker(folder,profile,k):
    checkenv()
    p=folder/'result.npz'
    q=np.load(p)['angle_words'];pure(q)
    rec=json.loads((folder/'result.cpu.json').read_text())
    assert sha(p)==rec['sha256'] and rec['passes']
    mode=json.loads((folder/'config.json').read_text())['batches'].get(str(k))
    target=folder/profile
    target.mkdir(exist_ok=True)
    file=target/f'B{k:02d}.json'
    if file.exists():
        a=json.loads(file.read_text())
        assert a['qhash']==hashlib.sha256(q.tobytes()).hexdigest() and sha(D/a['trace'])==a['sha256']
        return
    if len(q)<1473:
        x,y=col.ends(q,k)
        ops,meta=sym85.compile80(x,y,use_gauge=False,seed=80+k,beam=0)
        row=dict(verify(ops,x,y,target/f'B{k:02d}.json.gz'),k=k,method='full_47',H=meta['H'])
    elif mode:row=compile_batch(q,k,target,mode,profile=='strong')
    else:row=leader_search(q,k,target/f'B{k:02d}.json.gz',profile)
    row.update(qhash=hashlib.sha256(q.tobytes()).hexdigest(),profile=profile,process=cpu_info())
    savejson(file,row)
    print(k,row['method'],row['ccx'],row['nq'],row['checked'],row['killed'],flush=True)
def gather(folder):
    checkenv()
    p=folder/'result.npz'; q=np.load(p)['angle_words'];pure(q)
    rec=json.loads((folder/'result.cpu.json').read_text())
    assert sha(p)==rec['sha256'] and rec['passes']
    rows=[]
    for k in range(15):
        variants=[json.loads(path.read_text()) for path in folder.glob(f'*/B{k:02d}.json')]
        assert variants,(folder,k)
        row=min(variants,key=lambda r:r['ccx'])
        assert row['k']==k and row['qhash']==hashlib.sha256(q.tobytes()).hexdigest()
        trace=D/row['trace']
        assert trace.resolve().is_relative_to(folder.resolve()) and sha(trace)==row['sha256']
        ops=json.loads(gzip.decompress(trace.read_bytes()))
        x,y=col.ends(q,k)
        assert not any(t[0] in ('CCZ','CCZ_IF','Z_POW') for t in ops)
        r=sym85.verify_trace(ops,x,y)
        v=sym87.replay(ops,[sym87.packed(z) for z in x],[sym87.packed(z) for z in y])
        assert all(r[j]==row[j] for j in r)
        assert r['killed']==6 and v['checked']==r['checked']==2*len(q) and v['ccx']==r['ccx'] and v['qubits']==r['nq']
        assert not any(v['errors'].values()) and v['z_pow']==0
        row.update(secondary=v);rows.append(row)
    result=total(rows,q)
    rc=rec['resources'];walk=rc['T_nl']+2*result['ccx']
    result.update(process=cpu_info(),shape=rec['shape'],Q=rc['Q'],T_nl=rc['T_nl'],walk=walk,J=5,source_sha256=sha(p),
        projected_score=walk*rc['Q']*rec['official']['lambda_eff'],score_status='PROJECTED')
    savejson(folder/'proof.json',result)
    print(folder.name,result['ccx'],result['projected_score'],result['checked'],result['killed'],flush=True)
    return result
if __name__=='__main__':
    folder=(D/sys.argv[1]).resolve();assert folder.is_relative_to(D)
    if sys.argv[2]=='gather':gather(folder)
    else:batch_worker(folder,sys.argv[2],int(sys.argv[3]))


