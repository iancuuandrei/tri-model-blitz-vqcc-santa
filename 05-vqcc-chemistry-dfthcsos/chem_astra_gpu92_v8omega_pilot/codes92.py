# SPDX-License-Identifier: Apache-2.0
"""Code projection and symbolic circuit witnesses. No cost estimates in the simulator."""
from pathlib import Path
import numpy as np,ctypes as ct,io,json,gzip,hashlib
from scipy.optimize import linear_sum_assignment
import bank_solver82 as bank, omega_cotrain85 as om
from lsb92 import build_cross_lsb_rref
import sym26 as n26
HERE=Path(__file__).parent
def ptr(a):return ct.c_void_p(a.ctypes.data) if a is not None else None
def masks(d,L):
    # 30 payload channels. Prioritize signed high bits while covering all L local modes.
    base={30:[0,0,0,1,2,3],60:[0,0,1,2,4,5],80:[0,1,1,3,4,7],120:[0,1,3,6,7,7],
          160:[1,3,7,7,7,7],186:[3,6,7,7,7,7]}[d]
    p=np.zeros((30,9),dtype='i4')
    for ch in range(30):
        z=base[ch%6]+int(d==186 and ch==0)
        p[ch,0]=z
        for t in range(z):
            p[ch,t+1]=n26.pattern(n26.ORDER[(t+(ch//6)*3+ch%6)%L])
    assert p[:,0].sum()==d
    return p
def gauge(n):
    v=np.r_[0,np.random.default_rng(6174).integers(1,32,(n+15)//16-1)]
    return ((v[np.arange(n)//16,None]>>np.arange(5))&1).astype('u1')
def local(y,h,b,d,L,sweeps=10,runs=2,accelerated=False):
    # Conditional table minimizes over the shared root exactly. Optimize binary masks
    # low-to-high and high-to-low, alternating exact legal within-rho permutations.
    y=np.ascontiguousarray(y,'f8');h=np.ascontiguousarray(h,'f8')
    n,nodes,j=y.shape
    dep=nodes-1
    assert dep in (1,2) and j==5 and y.shape==h.shape
    native=ct.CDLL(str(HERE/'local92.dll'))
    p=masks(d,L)
    cost=np.empty((n,5,64**dep),'f4')
    native.make_cost(n,dep,ptr(y),ptr(h),ptr(cost))
    assert np.isfinite(cost).all()
    ranges=[(0,76)]+[(s,s+b) for s in range(76,n,b)]
    best=None
    for attempt in range(runs):
        order=np.arange(n,dtype='i4')
        delta=np.zeros((n,5),dtype='i4')
        rng=np.random.default_rng(92+attempt)
        for i,j in ranges:
            if attempt:rng.shuffle(order[i:j])
        if accelerated:
            from rank_order92 import presort
            order=presort(y,h,b,p,attempt)
        history=[]
        for step in range(sweeps):
            if accelerated and dep==2 and step==0:
                jl=ct.CDLL(str(HERE/'joint92.dll'))
                jl.simultaneous(n,ptr(cost),ptr(order),ptr(p),ptr(delta))
            else:
                native.optimize(n,dep,ptr(cost),ptr(order),ptr(p),ptr(delta),step)
            if step>=2 and step<sweeps-2:
                for i,j in ranges:
                    bill=np.empty((j-i,j-i),'f8')
                    native.matrix(j-i,dep,ptr(cost[i:]),ptr(delta[i:]),ptr(bill))
                    slot,source=linear_sum_assignment(bill.T)
                    order[i:j]=source+i
            v=cost[order[:,None],np.arange(5),delta].sum(dtype=float)
            history.append(float(v))
        if best is None or v<best[0]:best=v,order,delta,history
    v,order,delta,history=best
    # Exact backtrace in FP64 for the selected discrete deltas.
    idx=np.arange(64,dtype='i4')
    path=[np.zeros_like(delta)]
    for k in range(dep):path.append(path[-1]^((delta>>(6*k))&63))
    cost2=sum(h[order,k,:,None]*(bank.signed(t[:,:,None]^idx)-y[order,k,:,None])**2 for k,t in enumerate(path))
    root=cost2.argmin(-1)
    assert np.isclose(v,cost2.min(-1).sum(),rtol=1.e-6,atol=1.e-13)
    ans=np.stack([root^t for t in path],axis=1)
    return order,ans,dict(proxy=history,masks=p.tolist(),L=L,d=d)
def project85(q,h,P,planted,seed=85,trials=6,initial=None,target=None):
    if not planted:return om.project_chain(q,h,P,12,trials=trials,seed=seed,initial=initial,target=target)['words']
    n,d,_=q.shape
    f=np.ascontiguousarray(bank.features(12)@(1<<np.arange(12)),'u2')
    pp=np.ascontiguousarray(P@(1<<np.arange(30)),'u4')
    h=np.ascontiguousarray(h,'f8')
    target=np.ascontiguousarray(bank.signed(q) if target is None else target,'f8')
    out=np.empty(q.shape,'u1')
    start=None if initial is None else np.ascontiguousarray(initial&63,'u1')
    bill=np.empty((n+15)//16)
    lib=ct.CDLL(str(HERE/'planted92.dll'))
    assert lib.project85(n,d,len(P),12,2,ptr(f),ptr(pp),ptr(h),ptr(target),ptr(start),trials,seed,ptr(out),ptr(bill))==0
    assert abs(bill.sum()-(h*(bank.signed(out)-target)**2).sum())<1.e-11
    words=bank.physical(out,q)
    assert np.array_equal(bank.syndrome(words,P),bank.syndrome(words[::16,0],P)[np.arange(n)//16,None]+np.zeros((n,d),int))
    om.validate_chain(words,P,12)
    return words
def project(q,e,w,H,dep,kind,d,L,accelerated=False):
    n=len(q)
    g=gauge(n)
    head=75-5*(dep+1)
    shape=(n,dep+1,5)
    assert np.array_equal(g,g[::16][np.arange(n)//16])
    if kind=='local':
        post=om.replant(q,e,g)
        src=post[:,head:].reshape(shape)
        # Disjoint terminal leaves have payloads independent of the chosen row gauge.
        order,ans,info=local(bank.signed(src),H[:,head:].reshape(shape),w.shape[1],d,L,accelerated=accelerated)
        out=om.replant(q[order],e,g)
        assert np.array_equal(out[:,head:]&63,post[order,head:]&63)
        out[:,head:]=bank.physical(ans.reshape(n,-1),out[:,head:])
    else:
        info={}
        P=bank.output_basis(16,87) if kind=='omega' else build_cross_lsb_rref(d)[1]
        perm=om.joint_order(q,e,w,H,g,locks=dep,L=12,sweeps=3,seed=85)
        order,out=perm['order'],perm['q']
        src=out[:,head:].reshape(shape)
        dest=project85(src,H[order,head:].reshape(shape),P,kind=='plant')
        info.update(P=P.tolist(),proxy=perm['history'].tolist())
        out[:,head:]=dest.reshape(n,-1)
    assert sorted(order[:76])==list(range(76)) and np.all((order[76:]-76)//w.shape[1]==np.arange(n-76)//w.shape[1])
    return out,order,info
def pack(q):return q.astype(np.int64)@(1<<np.arange(0,35,7,dtype=np.int64))
def localproof(x,y,info):
    # Recover coefficients directly from measured deltas, including the 1-row tail.
    a,b=pack(x),pack(y)
    n=len(a)
    h=(n+31)//32
    assert np.all(((x^y)>>6)==(((x^y)>>5)&1))
    data=(a^b).tolist()
    hi=[0]*h
    terms=[]
    for ch,(axis,row) in enumerate(zip(n26.PHYS,info['masks'])):
        masks=row[1:1+row[0]]
        codes={n26.mix(masks,i):i for i in range(1<<len(masks))}
        assert len(codes)==1<<len(masks)
        f=[0]*len(masks);g=[0]*len(masks)
        for j in range(h):
            chunk=data[32*j:32*j+32]
            target=sum(((item>>next(n26.ones(axis)))&1)<<i for i,item in enumerate(chunk))
            if len(chunk)==1:hi[j]^=axis*target;continue
            for offset in range(2):
                v=target^(offset*((1<<len(chunk))-1))
                if (v&65535) in codes and (v>>16) in codes:
                    hi[j]^=offset*axis
                    u0,u1=codes[v&65535],codes[v>>16]
                    for i in n26.ones(u0):f[i]|=1<<j
                    for i in n26.ones(u0^u1):g[i]|=1<<j
                    break
            else:raise ValueError((ch,j,'not local'))
        for i,p in enumerate(masks):terms.append((f[i],p|(p<<16),g[i],p<<16,axis))
    c=n26.Circuit('hmr').build(hi,[0]*32,terms,n)
    stream=io.BytesIO()
    rec=n26.record(stream,'local',c,a,b)
    rank=n26.rk([sum((data[j+i]^data[j])<<(35*(j//16)) for j in range(0,n-15,16)) for i in range(1,16)])
    assert len(terms)==info['d'] and rank<=info['L']
    rec.update(L16=rank,d_budget=len(terms),short_bank_rows=(n-1)%16+1)
    return c.ops,rec
def plantproof(x,y,r):
    import sym87 as s
    H,P,_,_=build_cross_lsb_rref(r)
    assert not H.reshape(r,5,6)[:,:,3:].any()
    prev,post=pack(x).tolist(),pack(y).tolist()
    controls=[sum(int(b)<<(7*(j//6)+j%6) for j,b in enumerate(row)) for row in H]
    cb=s.Builder(len(x),16,prev,post,True,controls)
    cb.high_basis()
    pivots=[j for j,_ in cb.p_rows]
    pairs=[(1,3),(2,7),(4,12),(8,10),(5,15),(6,14)]
    # L=12 consists of all ANF monomials except 9,11,13, exactly the
    # three low parity checks from #85 on 4-tuples (0,1,8,9), etc.
    mon=[v for pair in pairs for v in pair]
    delta=[(a^b)&sum(63<<(7*i) for i in range(5)) for a,b in zip(prev,post)]
    D=[n26.anf((delta[j:j+16]+[delta[j]]*15)[:16]) for j in range(0,len(x),16)]
    assert not any(row[v] for row in D for v in [9,11,13])
    for m in mon:cb.open(m)
    hi=s.columns([row[0] for row in D],35)
    corr={}
    for m,l in pairs:
        left=s.columns([row[m] for row in D],35)
        right=s.columns([row[l] for row in D],35)
        for j in range(35):
            if j in pivots or j%7==6:continue
            f,g=left[j],right[j]
            if not f|g:continue
            cb.paired(m,l,f,g,1<<j)
            hi[j]^=f&g
            corr[m|l]=corr.get(m|l,0)^(1<<j)
    for j,f in enumerate(hi):
        if j not in pivots and j%7!=6 and f:cb.fan(cb.high.solve(f),1<<j)
    for v,z in corr.items():cb.fan(1<<cb.open(v),z)
    ops=cb.finish()
    rec=s.replay(ops,prev,post)
    rec.update(nq=rec['qubits'],pure_high=r,msb_support=0,high_ccx=len(cb.hstack),L16=12,phase_all_outcomes=True)
    count=0
    for bad in [ops+[('X',11)],ops+[('X',0)],ops+[('X',46)],ops+[('Z',0,0)]]:
        try:s.replay(bad,prev,post)
        except ValueError:count+=1
    assert count==4
    rec['mutations']=count
    return ops,rec
def prove(q,meta,folder):
    import sym85 as s
    kind=meta['kind'];out=[]
    for k in range(15-meta['depth'],15):
        x,y=np.hsplit(q[:,5*k-5:5*k+5],2)
        if kind=='local':ops,r=localproof(x,y,meta['code'])
        elif kind=='plant':ops,r=plantproof(x,y,meta['d'])
        else:
            P=np.array(meta['code']['P'],'u1')
            bank.materialize(bank.pack5(x^y),P,12)
            ops,z=s.compile80(x,y,beam=96)
            r=s.verify_trace(ops,x,y)
            assert r['ccx']==z['ccx']
            r.update(**{t:z[t] for t in ['m','L','evictions','solver']},phase_all_outcomes=True)
        payload=json.dumps(dict(k=k,ops=ops),separators=(',',':'),default=lambda z:z.item()).encode()
        dst=folder/f'B{k}.json.gz'
        dst.write_bytes(gzip.compress(payload,mtime=0))
        assert json.loads(gzip.decompress(dst.read_bytes()))['ops']==[list(t) for t in ops]
        r.update(k=k,proof=dst.name,trace_sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
        if 'nq' not in r:r['nq']=r['q']
        assert r['nq']<=128
        out.append(r)
    return out



