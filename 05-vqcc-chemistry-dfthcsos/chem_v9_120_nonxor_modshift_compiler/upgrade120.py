# SPDX-License-Identifier: Apache-2.0
"""Replay archived #38 logical witnesses and run independent compiler trials."""
from audit120 import *
import gzip, traceback
import engines as eg, follow112 as f, emit115 as steering
from native import each,pack,linear
D38=S/'chem_v4_council/council_04/c4_leader_breaker_astra'
def d38(w):
    rows=json.loads((D38/'trace_index.json').read_text())
    with gzip.open(D38/'circuits.jsonl.gz','rb') as stream:
        for line in stream:
            meta=json.loads(line)
            if not meta['id'].startswith('pass_B'):continue
            k=meta['k']
            assert sha(line)==rows[meta['id']]['logical_sha256']
            raw=kc.encode_kmb(meta['ops'])
            orig=P100/f'release/angle_k_{k}.kmb'
            if raw==orig.read_bytes():r=json.loads((ROOT/f'champion/original_{k}.json').read_text())
            else:r=save(f'champion/upgrade/angle_k_{k}.kmb',raw,*ends(w,k),'trajectory' if k else 'strict',38100+k)
            dump(f'champion/trace_{k}.json',dict(logical_sha256=sha(line),identical_to_original=raw==orig.read_bytes(),receipt=r))
            print('38',k,r['ccx'],flush=True)
def dynamic(x,y,carrier=True):
    d=x^y
    par=((x>>5)^(x>>6))&1
    carriers={}
    cx=[]
    if carrier:
        assert np.array_equal(((y>>5)^(y>>6))&1,par)
        for j in range(5):
            carriers[17+j*7]=pack(par[::8,j])
            cx.append(('CX',16+7*j,17+7*j))
            d[:,j]&=63
    e,meta=eg.leader(d,120,terminal=True,carriers=carriers,speed=1,nseeds=1)
    return cx+e.ops+cx[::-1],meta|dict(counts=e.stats)
def steer(x,y,reduced=False):
    # Compile a linear encoding of the complete XOR word. Only B0 needs
    # five additional pure-high parities, handled separately.
    d=x^y
    choices=[i for i in range(35) if i%7<6]
    bits=np.unpackbits(d[:,:,None],axis=-1,bitorder='little')[:,:,:7].reshape(len(x),35)
    a=np.arange(len(x))
    F=bits[:,choices]
    mixed=F^F[a%16]^F[(a//16)*16]^F[0]
    phi,fan=eg.d._gf2_col_basis(mixed if reduced else F)
    r=len(fan)
    p=np.zeros_like(d)
    for i,c0 in enumerate(phi):
        p[:,i//6]|=bits[:,choices[c0]]<<(i%6)
    p|=(p&32)<<1
    res=steering.compile_mixed(p*0,p,r,seed=120,tries=1,swaps=32,search=1)
    ops=kc.decode_kmb(res.pop('kmb'))[-1]
    # The sign-pair bracket is only a change of basis. Re-target independent
    # output coordinates with a reversible linear conjugation.
    ops=ops[5:-5]
    piv=[choices[i] for i in phi]
    perm=list(range(128))
    old=[11+choices[i] for i in range(r)]
    new=[11+c for c in piv]
    for i,j in zip(old,new):perm[i]=j
    for i,j in zip(sorted(set(new)-set(old)),sorted(set(old)-set(new))):perm[i]=j
    def rename(o):
        tag,*a=o
        lim=len(a)-(tag in ('HMR','NEG','Z','CZ'))
        return (tag,*[perm[t] for t in a[:lim]],*a[lim:])
    # All gauges are independent of low. B0 gauge corrections follow this bracket.
    post=[('CX',11+piv[i],11+choices[j]) for i,m in enumerate(fan) for j in each(m) if choices[j]!=piv[i]]
    post+=[('CX',16+7*j,17+7*j) for j in range(5)]
    out=list(reversed(post))+list(map(rename,ops))+post
    par=((d>>5)^(d>>6))&1
    if par.any():
        from modshift_compile import alpha_layer, join
        out=join(out,alpha_layer(par[::16],1,'xor')[0])
    if reduced:
        approx=(F[:,phi]@eg.matrix(fan,30).T)&1
        err=F^approx
        if err.any():
            from modshift_compile import alpha_layer, join
            low=err[:16]^err[0]
            assert np.array_equal(err,err[a//16*16]^low[a%16])
            def words(a):
                q=(a.reshape(len(a),5,6)@(1<<np.arange(6))).astype('u1')
                return q|((q&32)<<1)
            extra,stat=alpha_layer(words(err[::16]),7,'xor')
            e=eg.Emit()
            wires,stack=eg.w.wires(e,eg.w.by_degree(i for i in range(1,16) if i.bit_count()>1))
            masks=eg.w.anf([sum(int(z)<<(7*j) for j,z in enumerate(row)) for row in words(low)])
            for j,o in enumerate(masks):e.lin(wires[j],o)
            eg.w.close(e,stack)
            out=join(out,extra,e.ops)
            res['separable_ancillary_ccx']=stat['alpha']+sum(e.stats.values())
    return out,res
def trial(w,k,name,fn,mode):
    path=ROOT/f'champion/{name}_{k}.json'
    if path.exists() and 'receipt' in json.loads(path.read_text()):return
    x,y=ends(w,k)
    t=time.monotonic()
    try:
        ops,meta=fn(x,y)
        raw=kc.encode_kmb(ops)
        nq,nb,decoded=kc.decode_kmb(raw)
        symbolic(decoded,nq,nb,x,y,mode=='strict',False)
        count=sum(o[0]=='CCX' for o in ops)
        print(name,k,count,'compile_s',round(time.monotonic()-t,2),peak(),flush=True)
        result=dict(ccx=count,Q=nq,meta=meta,mode=mode,sha256=sha(raw),symbolic=True,peak_bytes=peak())
        result['receipt']=save(f'champion/alternatives/{name}_{k}.kmb',raw,x,y,mode,12100+k)
        dump(path,result)
    except Exception as e:
        traceback.print_exc()
        dump(path,dict(failed=repr(e),peak_bytes=peak()))
def dense(w):
    x,y=ends(w,10)
    d=x^y
    X,fan,h,low,sp=f.model(d)
    assert sp and len(fan)==16
    rng=np.random.default_rng(120)
    delta=d.copy()
    addr=np.arange(len(x))
    for mask in (9,11,13):
        coeff=rng.integers(0,65536,len(X))
        vals=np.array([eg.dot(int(j),fan) for j in coeff],dtype=np.uint64)
        for j in range(5):
            delta[:,j]^=((vals[addr//16]>>(7*j))&127).astype('u1')*((addr&mask)==mask)
    assert len(f.model(delta)[1])==16 and not f.model(delta)[4]
    target=x^delta
    best,log=f.candidates47(delta,trials=2)
    assert best
    raw,meta=best
    save('champion/dense16.kmb',raw,x,target,'strict',12016,meta=meta,trial_log=log)
    np.savez('champion/dense16.npz',prev=x,next=target)
if __name__=='__main__':
    w=champion()
    if '38' in sys.argv:d38(w)
    if 'dense' in sys.argv:dense(w)
    if 'all' in sys.argv:os.environ['COUNT_LIVE']='0'
    if 'trials' in sys.argv or 'all' in sys.argv:
        for k in (1,4,10,0,2,3,5,6,7,8,9,11,12,13,14):
            trial(w,k,'dynamic',lambda x,y:dynamic(x,y,k>0),'trajectory' if k else 'strict')
            trial(w,k,'steer',steer,'strict')
            if k in (4,5,7,8,10,12,14):trial(w,k,'reduced',lambda x,y:steer(x,y,True),'strict')
            gc.collect()
