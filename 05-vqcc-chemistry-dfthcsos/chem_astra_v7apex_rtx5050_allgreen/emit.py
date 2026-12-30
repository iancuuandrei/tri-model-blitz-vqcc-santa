# SPDX-License-Identifier: Apache-2.0
"""Emit and prove the exact 15 loaders. Cache only by actual word-transition hash."""
from common import np,sys,os,json,Path,sha,HERE,check,save,time
from orientation import plant,pure,controls,planted_shift,G16
import hashlib,gzip
from cost80 import costs
from trace80 import verify_trace
from leaders import compile_leader_38,lift_G16_to_G185
from short_leaders import compile_leader_38 as short38
from fusion80 import compile80
from chains80 import narrow
from v7_tools80 import modes
from certify import widths

def leader(aw,k):
    n=len(aw)
    assert n in (1346,1473)
    if n==1346:
        padded=np.zeros((1353,75),'u1')
        padded[:n]=aw
        padded[n:]=planted_shift(1353)[n:]
        aw=padded
    g=controls(len(aw))
    if n==1473:assert g==lift_G16_to_G185(G16)
    from compact import fixed
    y=aw[:,k*5:k*5+5]
    x=aw[:,(k-1)*5:k*5] if k else np.zeros_like(y)
    d=(((x^y)[:,:,None]>>np.arange(6))&1).astype('u1').reshape(len(aw),30)
    for seed,lock,anc in [(77,13,9 if k==0 else 2),(177,13,8 if k==0 else 2),(6174,14,None),(80,12,None),(213,11,None),(777,10,None)]:
        try:
            ops,s=(compile_leader_38 if n==1473 else short38)(aw,k,g,seed=seed,
                     n_threads=1,pairs_cached=fixed(d,seed+7919*k),lock_slack=12,n_pref_lock=lock,n_keep_anc_override=anc,d_target_list=[18,16,14,12])
            return ops,dict(s,solver='3+8',seed=seed,n_pref_lock=lock,keep_anc=anc,extended_to=len(aw))
        except (ValueError,AssertionError) as err:
            print('retry',k,seed,repr(err),flush=True)
    raise RuntimeError(('3+8',n,k))
def transition(aw,k,fast=True):
    y=aw[:,k*5:k*5+5]
    x=aw[:,(k-1)*5:k*5] if k else np.zeros_like(y)
    from tail83 import extend
    px,py=extend(x,y)
    m,L=modes(px,py)
    key=hashlib.sha256(bytes([k])+x.tobytes()+y.tobytes()).hexdigest()
    dest=Path('proof')/(key+'.json.gz')
    if dest.exists():
        desc=json.loads(gzip.decompress(dest.read_bytes()))
        ops,s=desc['ops'],desc['stats']
        v=verify_trace(ops,x,y)
        assert all(s[a]==b for a,b in v.items())
        return dict(s,trace=dest.as_posix(),trace_sha256=sha(dest))
    now=time.perf_counter()
    choices=[]
    if k and (m<=25 or L<15):
        for seed in [80,81,77]:
            try:
                if L==6:
                    ops,s=narrow(x,y,((x>>6)^((x>>5)&1))[::16],seed,use_gauge=True)
                else:
                    ops,s=compile80(px,py,seed=seed,beam=0 if fast else 12,use_gauge=True)
                v=verify_trace(ops,x,y)
                assert v['ccx']==s['ccx']==s['low']+s['high']+s['writes']
                choices.append((ops,dict(s,**v)))
                break
            except (AssertionError,ValueError) as exc:print('4+7',k,repr(exc),flush=True)
    if not choices or choices[0][1]['ccx']>=(273 if len(aw)==1473 else 258):
        ops,s=leader(aw,k)
        v=verify_trace(ops,x,y)
        assert v['ccx']==s['ccx']==s['low']+s['high']+s['writes']
        choices.append((ops,dict(s,**v)))
    ops,s=min(choices,key=lambda p:p[1]['ccx'])
    s.update(k=k,m=m,L=L,mixed_at_M16=pure(aw),sha256_transition=key,FWD=True,REV=True,HMR_phase_zero=True)
    b=json.dumps(dict(stats=s,ops=ops),default=lambda v:v.item(),separators=(',',':')).encode()
    dest.write_bytes(gzip.compress(b,compresslevel=2,mtime=0))
    print('emit',k,m,L,s['ccx'],s['nq'],round(time.perf_counter()-now,3),flush=True)
    return dict(s,trace=dest.as_posix(),trace_sha256=sha(dest))

def measure(p,receipt=None):
    p=Path(p)
    rec=json.loads((receipt or p.with_suffix('.official.json')).read_text())
    assert rec['gate'] and rec['archive_sha256']==sha(p)
    z=dict(np.load(p,allow_pickle=False))
    aw,_=plant(z['angle_words'],z['tree_edges'])
    assert hashlib.sha256(aw.tobytes()).hexdigest()==rec['post_sha256']
    info=widths(aw,z['tree_edges'])
    tasks=[transition(aw,k) for k in range(15)]
    lam=float(rec['post_sign']['lambda_eff'])
    model=costs(z['W'].shape,lam=lam)
    Q,nl=model['Q'],model['T_nl']
    ccx=sum(t['ccx'] for t in tasks)
    qmax=max(t['nq'] for t in tasks)
    assert qmax<=128 and all((r['m'],r['L'])==(s['m'],s['L']) for r,s in zip(tasks,info['loaders']))
    obj=dict(archive_sha256=sha(p),post_sha256=rec['post_sha256'],mixed_at_M16=info['mixed_at_M16'],
             loaders=tasks,ccx_pass=ccx,Q=Q,T_nl=nl,T=nl+2*ccx,max_loader_qubits=qmax,lambda_eff=lam,
             model_score=lam*Q*(nl+2*ccx),verified_address_directions=30*len(aw),
             mutations_rejected=sum(t['killed'] for t in tasks),torch=False,peak_rss=check(),salts_run=0)
    save(p.with_suffix('.emitted_ccx.json'),obj)
    print(p,ccx,qmax,obj['model_score'],flush=True)
    return obj

if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        from orientation import protected_tree
        rng=np.random.default_rng(43)
        for n in (1473,1346):
            w=(rng.integers(-32,32,(n,75))%128).astype('u1')
            aw,_=plant(w,protected_tree())
            for k in [0,1]:transition(aw,k)
            w[:,10:15]=w[:,5:10]
            w[:,10:14]=(rng.integers(-32,32,(n,4))%128).astype('u1')
            aw,_=plant(w,protected_tree())
            transition(aw,2)
        check()
    else:
        for name in sys.argv[1:]:measure(Path(name))


