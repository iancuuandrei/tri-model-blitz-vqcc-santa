# SPDX-License-Identifier: Apache-2.0
"""Search odd edges. All previous transition XORs stay bit-exact for projection."""
from recover93 import *
from controls93 import PILOT
import columns93 as col
from functools import lru_cache
def components(locks):
    st=0;out=[]
    for j in range(1,16):
        if j not in locks:out.append(list(range(st,j)));st=j
    return out
def shift_bill(q,H,group):
    v=np.arange(64,dtype=np.uint8)
    def cost(j):
        sl=slice(5*j,5*j+5)
        cur=q[:,sl,None]
        return H[:,sl,None]*(bank.signed(cur^v)-bank.signed(cur))**2
    return sum(map(cost,group))
def conditional(q,H,k,groups):
    l=next(g for g in groups if g[-1]==k-1)
    r=next(g for g in groups if g[0]==k)
    a=shift_bill(q,H,l);b=shift_bill(q,H,r)
    d=np.bitwise_xor(*col.ends(q,k))
    price=np.empty_like(a)
    shifts=np.empty_like(a,dtype='u1')
    v=np.arange(64)
    for i in range(0,len(q),48):
        sl=slice(i,i+48)
        x=((d[sl,:,None]&63)^v)
        full=np.take_along_axis(b[sl,:,:,None],x[:,:,:,None]^v,axis=2)+a[sl,:,None,:]
        shifts[sl]=full.argmin(-1)
        price[sl]=full.min(-1)
    return price,shifts,l,r
def project(q,H,k,groups,ms,seeds):
    price,shifts,l,r=conditional(q,H,k,groups)
    for m in ms:
        best=None
        for seed in seeds:
            p=bank.output_basis(m,seed)
            bills,d=bank.prices(price,p,True)
            s=bills[:-1].reshape(92,16,-1).sum(1).argmin(1)
            ids=np.r_[np.repeat(s,16),bills[-1].argmin()]
            z=(bills[np.arange(len(q)),ids]).sum()
            if best is None or z<best[0]:best=z,seed,p,bank.unpack5(d[np.arange(len(q)),ids])
        z,seed,p,nxt=best
        old=np.bitwise_xor(*col.ends(q,k))
        change=np.take_along_axis(shifts,nxt[...,None],axis=-1)[...,0]
        trial=q.copy()
        for cc,moves in [(l,change),(r,(nxt^old^change)&63)]:
            for j in cc:
                sl=slice(5*j,5*j+5)
                trial[:,sl]=bank.physical(q[:,sl]^moves,q[:,sl])
        assert abs(z-(H*(bank.signed(trial)-bank.signed(q))**2).sum())<1e-12
        for cc in groups:
            for j in cc[1:]:
                assert np.array_equal(np.bitwise_xor(*col.ends(q,j)),np.bitwise_xor(*col.ends(trial,j)))
        delta=np.bitwise_xor(*col.ends(trial,k))
        bank.materialize(bank.pack5(delta),p,15)
        assert np.array_equal(delta&63,nxt)
        assert sym.rank(sym.payload(delta))==m
        yield dict(price=z,seed=seed,m=m,k=k,components=[l,r],changes=int((trial!=q).sum())),trial
def follow(x,y,k,m):
    import follower93 as f
    X,idx,fan=f.coeffs(x,y)
    assert len(idx)==m
    for join,seed in [(1,89),(1,189),(0,89)]:
        try:head=f.front(X,fan,join,seed);break
        except ValueError:pass
    else:raise ValueError('front')
    best=None
    for t in range(891,901):
        try:last=f.group(X,f.G555[2],fan,{20:8,22:12}[m],t)
        except ValueError:continue
        order=sorted(range(5),key=lambda j:sum((p[1]|p[2])>>j&1 for p in last['pairs']))
        for j in order:
            if sum((p[1]|p[2])>>j&1 for p in last['pairs'])>38:continue
            for ss in (89,189,289,389,489,589,689,789):
                try:
                    ops,st=f.assemble(x,y,head+[dict(last,late=j)],k,ss,True)
                    row=sym.verify_trace(ops,x,y)
                    assert row['ccx']==st['ccx']
                except (ValueError,AssertionError):continue
                row.update(phase_all_outcomes=True,z_pow=0,m=m,method='89-555',options=[join,seed,t,j,ss],k=k)
                if best is None or row['ccx']<best[1]['ccx']:best=ops,row
                if row['ccx']<={20:228,22:238}[m]:return best
                break
        if best:break
    if not best:raise ValueError('89-555 did not fit')
    return best
def dump(dest,q,meta,labels):
    proof=emit(q,meta,dest)
    for label in labels:
        k,m=label['k'],label['m']
        x,y=col.ends(q,k)
        ops,row=follow(x,y,k,m)
        f=dest/f'B{k}.json.gz'
        f.write_bytes(gzip.compress(json.dumps(dict(k=k,ops=ops),separators=(',',':'),default=js).encode(),mtime=0))
        assert json.loads(gzip.decompress(f.read_bytes()))['ops']==[list(t) for t in ops]
        row.update(proof=f.name,trace_sha256=digest(f))
        proof.append(row)
    return proof
def read(source):
    path=(HERE/source).resolve()
    assert path.is_relative_to(HERE) or path.is_relative_to(PILOT/'runs')
    receipt=json.loads(path.with_suffix('.cpu.json').read_text())
    assert receipt['passes'] and receipt['sha256']==digest(path)
    x=Raw()
    with np.load(path) as a:
        q,w,x.e=a['angle_words'],a['W'],a['tree_edges'];o=a['H2_I']-w.sum(1)
    assert np.array_equal(q,om.replant(q,x.e,gauge(len(q))))
    return path,x,q,w,o
def init(source,tag):
    path,x,q,w,o=read(source)
    if (path.parent/'hybrid.json').exists():
        parent=json.loads((path.parent/'hybrid.json').read_text())
        m=parent['base']
        labels=parent['labels']
    else:
        root=HERE if path.is_relative_to(HERE) else PILOT
        m=json.loads((root/'prep'/path.parent.parent.name/'meta.json').read_text())
        if 'locks' not in m:m.update(locks=[14])
        labels=[]
    locks=m['locks']+[t['k'] for t in labels]
    groups=components(locks)
    g,H=gradient(x,q,w,o,.09)
    root=HERE/'hybrids'/tag
    root.mkdir(parents=True)
    records=[]; choices={}
    for k in [13,11,9,7,5,3,1]:
        if k in locks:continue
        for v,z in project(q,H,k,groups,[22,20],[87,89,93]):
            records.append(v)
            print(tag,v,flush=True)
            if v['m'] not in choices or v['price']<choices[v['m']][0]['price']:choices[v['m']]=v,z
    savejson(root/'search.json',dict(source=source,source_sha256=digest(path),proxies=records,locks=locks,process=cpu_info()))
    paths=[]
    for rank,(pick,z) in choices.items():
        dest=root/f"m{rank}";dest.mkdir()
        f=dest/'table.npz';store(x,z,w,o,f)
        savejson(dest/'hybrid.json',dict(source=source,base=m,labels=labels+[pick],source_sha256=digest(path),table_sha256=digest(f)))
        paths.append(str(f))
    subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),*paths],check=True)
def finalize(dest):
    path=dest/'table.npz'
    info=json.loads((dest/'hybrid.json').read_text())
    q=np.load(path)['angle_words']
    assert info['table_sha256']==digest(path)
    proof=dump(dest,q,info['base'],info['labels'])
    savejson(dest/'recovery.json',dict(proof=proof,table_sha256=digest(path),process=cpu_info()))
    print('costs',dest,[(t['k'],t['ccx']) for t in proof],flush=True)
def refit(src,mode):
    path=(HERE/src/'table.npz').resolve()
    assert path.is_relative_to(HERE)
    info=json.loads((path.parent/'hybrid.json').read_text())
    assert info['table_sha256']==digest(path)
    x=Raw()
    with np.load(path) as a:
        q,w,x.e=a['angle_words'],a['W'],a['tree_edges'];o=a['H2_I']-w.sum(1)
    orig=q.copy()
    locks=info['base']['locks']+[l['k'] for l in info['labels']]
    parts=components(locks);start=min(locks)-1
    assert start>=1
    roots([len(cc) for cc in parts if cc[0]>=start])
    meta=dict(kind='omega',depth=14-start)
    dest=path.parent/mode;dest.mkdir()
    trace=[]
    for t in range(2):
        w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
        if t==0:
            q,ev=refine(x,q,w,o,meta,11,.026)
        w,o,rec=fit(x,q,w,o,110 if t==0 else 156,.08 if t==0 else .60,1.05e-6 if t==0 else 1.55e-6,.01935)
        trace.append(rec)
        if t==0:q,ev=refine(x,q,w,o,meta,12,.02)
    w,o=rotate(w,o,iters=380)
    h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
    q[:N],_=free_one(h,q[:N],x.e,start*5,12)
    q=polish_one_shared(x,q,w,o,start)
    q[:N],_,_=pairs(h,q[:N],x.e,start*5,4)
    q=om.replant(q,x.e,gauge(len(q)))
    o=offsets(x,q,w,o)
    for k in locks:assert np.array_equal(np.bitwise_xor(*col.ends(orig,k)),np.bitwise_xor(*col.ends(q,k)))
    f=dest/'table.npz';store(x,q,w,o,f)
    info.update(source=src,source_sha256=digest(path),table_sha256=digest(f),trace=trace,process=cpu_info())
    savejson(dest/'hybrid.json',info)
    subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),str(f)],check=True)
if __name__=='__main__':
    if sys.argv[1]=='init':init(*sys.argv[2:])
    if sys.argv[1]=='proof':
        for name in sys.argv[2:]:finalize(HERE/name)
    if sys.argv[1]=='refit':refit(*sys.argv[2:])
