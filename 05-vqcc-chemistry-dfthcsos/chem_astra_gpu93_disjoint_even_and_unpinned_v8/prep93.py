# SPDX-License-Identifier: Apache-2.0
"""Joint address and disjoint endpoint schedules. One-body rows have no exemption."""
from controls93 import *
from weights92 import *
from codes92 import om,gauge,ct,ptr,masks
from recover92 import store
import itertools
from scipy.optimize import milp,LinearConstraint,Bounds
def base(c):
    name=NAMES[c==42]
    src=HERE/'prep'/name
    m=json.loads((src/'meta.json').read_text())
    assert digest(src/'seed.npz')==m['seed_sha256']
    with np.load(src/'seed.npz') as z:
        H=z['H'][np.argsort(z['perm'])][:,np.argsort(m['edge_order'])]
    root,refpath=sources()[c]
    v=states.read(root/'continuous/gap_corrected')
    assert digest(refpath)==m['teacher_sha256']
    assert digest(root/'continuous/gap_corrected/state.json')==m['continuous_sha256']
    with np.load(refpath) as z:
        q,e,w=z['angle_words'],z['tree_edges'],z['W']
        o=z['H2_I']-w.sum(1)
    return q,e,w,o,H,v,m
def schedule(e,H,n,variant,kind):
    # Reverse topological elimination. Each paired slot prefers the softer
    # split for the even member. Sum of minimum stiffness prices endpoint choice.
    left=list(range(75)); rows=[]
    def sinks():
        return [i for i in left if not np.isin(e[i],e[[j for j in left if j>i]]).any()]
    def cost(i,j):
        a,b=H[:,i],H[:,j]
        m=np.minimum(a,b)
        return (m**(1. if variant==0 else .76)).sum()
    key=lambda i:H[:,i].sum()
    while len(rows)<n:
        can=sinks()
        count=min(2,n-len(rows),len(can)//10)
        if count:
            pairs=list(itertools.combinations(can,2))
            x=np.array([cost(i,j) for i,j in pairs])
            mat=np.array([[float(i in pair) for pair in pairs] for i in can])
            model=milp(x/x.mean(),integrality=np.ones(len(x)),bounds=Bounds(0,1),
                constraints=[LinearConstraint(mat,0,1),LinearConstraint(np.ones((1,len(x))),5*count,5*count)],
                options={'presolve':True,'threads':1})
            assert model.success
            chosen=sorted((pairs[i] for i in np.flatnonzero(model.x>.5)),key=lambda t:cost(*t))
            # Distribute hard/soft pair prices across the 5-bit lanes.
            for k in range(count):
                group=chosen[k::count]
                oriented=[tuple(sorted(t,key=key,reverse=True)) for t in group]
                rows.append([*map(list,zip(*oriented))])
            for i,j in chosen:left.remove(i);left.remove(j)
        else:
            even=[];odd=[]
            for _ in range(5):
                i=min(sinks(),key=key);left.remove(i);even.append(i)
            for i in even:
                j=min(sinks(),key=lambda j:cost(i,j));left.remove(j);odd.append(j)
            rows.append([odd[::-1],even[::-1]])
    order=np.array(left+[j for g in rows[::-1] for l in g for j in l])
    inv=order.argsort()
    assert np.array_equal(order[inv],np.arange(75))
    for i,j in itertools.combinations(range(75),2):
        if set(e[i])&set(e[j]):assert inv[i]<inv[j]
    return order
def conditional(q,h):
    n=len(q)
    lib=ct.CDLL(str(HERE/'local92.dll'))
    dest=np.empty((n,5,64),'f4')
    target=np.ascontiguousarray(bank.signed(q),'f8')
    h=np.ascontiguousarray(h,'f8')
    lib.make_cost(n,1,ptr(target),ptr(h),ptr(dest))
    return dest
def bounds(n):
    return [(0,76)]+[(s,s+127) for s in range(76,n,127)]
def omega_perm(pairs,cost,order,rng,rank=None,sweeps=5):
    n,dep=pairs.shape[:2]
    d=np.ascontiguousarray((pairs[:,:,0]^pairs[:,:,1])&63,'i4')
    costs=np.ascontiguousarray(cost,'f4')
    lib=ct.CDLL(str(HERE/'quad93.dll'))
    lib.quad93.restype=ct.c_double
    return lib.quad93(n,5*dep,127,sweeps,int(rng.integers(1<<28)),ptr(order),ptr(d),ptr(costs),ptr(rank))
def local_perm(y,h,cost,order,mask,rng,attempt):
    n,dep=y.shape[:2]
    price=np.empty((n,dep,5,6),'f4')
    a,b=y[:,:,0],y[:,:,1]
    for bit in range(6):
        def distance(v):
            l=v%(1<<bit)
            return np.minimum(l+1,(1<<bit)-l)
        v=np.minimum(h[:,:,0]*distance(a)**2,h[:,:,1]*distance(b)**2)
        price[:,:,:,bit]=np.where(((a.astype(int)^b.astype(int))>>bit)&1,-1.,1.)*(v*1.e6)**(.7 if not attempt else .44)
    lib=ct.CDLL(str(HERE/'swaps92.dll'))
    lib.swaps(n,dep,127,ptr(price),ptr(mask),ptr(order),5,int(rng.integers(1<<28)))
    native=ct.CDLL(str(HERE/'local92.dll'))
    ds=[np.zeros((n,5),'i4') for k in range(dep)]
    costs=[np.ascontiguousarray(cost[:,k]) for k in range(dep)]
    for s in range(12):
        for k in range(dep):
            native.optimize(n,1,ptr(costs[k]),ptr(order),ptr(mask),ptr(ds[k]),s)
        if 2<=s<10:
            for i,j in bounds(n):
                bill=np.zeros((j-i,j-i),'f8')
                for k,delta in enumerate(ds):
                    block=np.empty_like(bill)
                    native.matrix(j-i,1,ptr(costs[k][i:]),ptr(delta[i:]),ptr(block))
                    bill+=block
                _,source=linear_sum_assignment(bill.T)
                order[i:j]=source+i
    return ds
def local_finish(y,h,d):
    t=np.arange(64)
    vals=h[:,0,:,None]*(bank.signed(t)-y[:,0,:,None])**2+h[:,1,:,None]*(bank.signed(t^d[...,None])-y[:,1,:,None])**2
    root=vals.argmin(-1)
    return np.stack((root,root^d),axis=1)
def projection(q,e,H,n,kind,variant):
    rng=np.random.default_rng(9300+variant)
    head=75-10*n; a=len(q)
    seed=om.replant(q,e,gauge(a))
    pairs=seed[:,head:].reshape(a,n,2,5)
    y=bank.signed(pairs);h=H[:,head:].reshape(a,n,2,5)
    cost=np.stack([conditional(pairs[:,k],h[:,k]) for k in range(n)],1)
    mask=masks(80,8)
    P=bank.output_basis(16,87)
    rankcost=None
    if kind=='omega' and variant>=2:
        # Keep peak RSS bounded by processing one delta at a time.
        rankcost=[]
        for k in range(n):
            price=np.empty((a,16384),'f4')
            for i in range(0,a,64):price[i:i+64]=bank.prices(cost[i:i+64,k],P,False)[0]
            rankcost.append(price)
    best=None; attempts=[]
    for attempt in range(2 if kind=='local' else 3):
        order=np.arange(a,dtype='i4')
        if attempt:
            for i,j in bounds(a):rng.shuffle(order[i:j])
        if kind=='local':
            ds=local_perm(y,h,cost,order,mask,rng,attempt)
        else:
            omega_perm(pairs,cost,order,rng)
            if rankcost:
                for it in range(4):
                    price=np.zeros((93,a),'f4')
                    for mat in rankcost:
                        for b in range(92):
                            s=mat[order[16*b:16*b+16]].sum(0).argmin()
                            price[b]+=mat[:,s]
                    omega_perm(pairs,cost,order,rng,rank=price*(.45+it*.28),sweeps=2)
        post=om.replant(q[order],e,gauge(a))
        inp=post[:,head:].reshape(a,n,2,5)
        if n<=2:assert np.array_equal(inp&63,pairs[order]&63)
        out=inp.copy()
        for k in range(n):
            if kind=='omega':
                out[:,k]=om.project_chain(inp[:,k],h[order,k],P,12,trials=8,seed=93+attempt)['words']
            else:
                signed=bank.signed(inp[:,k])
                if n>2:
                    v=conditional(inp[:,k],h[order,k]);ord2=np.arange(a,dtype='i4')
                    lib=ct.CDLL(str(HERE/'local92.dll'))
                    for t in range(7):lib.optimize(a,1,ptr(v),ptr(ord2),ptr(mask),ptr(ds[k]),t)
                out[:,k]=bank.physical(local_finish(signed,h[order,k],ds[k]),inp[:,k])
        bill=(h[order]*(bank.signed(inp)-bank.signed(out))**2).sum((2,3))
        price=bill.sum()
        attempts.append(dict(attempt=attempt,cost_per_pair=bill.sum(0),total=price,one=bill[:76].sum()))
        print('projection',kind,n,attempt,price,flush=True)
        if best is None or price<best[0]:best=price,order,post,out
    price,order,post,out=best
    for i,j in bounds(a):assert np.array_equal(np.sort(order[i:j]),np.arange(i,j))
    dest=post.copy();dest[:,head:]=out.reshape(a,-1)
    return dest,order,post,dict(P=P.tolist()) if kind=='omega' else dict(masks=mask.tolist(),d=80,L=8),attempts
def prepare(name):
    kind,c,n,v=name.split('_')[1:]
    c,n,v=map(int,(c,n,v))
    root=HERE/'prep'/name
    assert not (root/'seed.npz').exists()
    root.mkdir(exist_ok=True)
    x=Raw()
    q,e,w,o,H,src,m=base(c)
    if n>2:
        need=2 if n==4 else 4
        gate=HERE/f'gate_{kind}_{c}_{need}.json'
        receipt=json.loads(gate.read_text())
        assert receipt['passes'] and receipt['reference_reparsed'] and digest(HERE/receipt['path'])==receipt['sha256']
    order=schedule(e,H,n,v,kind)
    orig=decode(q,e)
    q=q[:,order]; e=e[order]; H=H[:,order]
    assert np.array_equal(orig,decode(q,e))
    x.e=e
    store(x,q,w,o,root/'reorder.npz')
    subprocess.run([sys.executable,'-B',str(HERE/'receipt92.py'),str(root/'reorder.npz')],check=True)
    before=json.loads((HERE/'controls.json').read_text())['base'+str(c)]
    after=json.loads((root/'reorder.cpu.json').read_text())
    assert before['official']==after['official'] and after['passes']
    words,perm,baseq,code,attempts=projection(q,e,H,n,kind,v)
    assert np.max(1-abs((decode(baseq,e)*orig[perm]).sum(1)))<1e-12
    tp=perm[76:]-76
    guide=w.reshape(-1,c)[tp].reshape(w.shape)
    U=src['u'][tp];W=src['w'].reshape(-1,c)[tp].reshape(w.shape)
    np.savez(root/'seed.npz',u=U,w=W,o=src['o'],e=e,perm=perm,q=words,baseq=baseq,guide=guide,go=o,H=H[perm])
    meta=dict(name=name,c=c,depth=n,kind=kind,code=code,locks=list(range(14,14-2*n,-2)),d=80 if kind=='local' else 16,
        L=8 if kind=='local' else 12,edge_order=order,attempts=attempts,teacher_sha256=m['teacher_sha256'],continuous_sha256=m['continuous_sha256'],
        address_changes=int((perm!=np.arange(len(q))).sum()),mixed_bank_patch_ccx=0,seed_sha256=digest(root/'seed.npz'),
        reordering_preserves_all_metrics=True,process=cpu_info())
    savejson(root/'meta.json',meta)
    print('READY',name,peak_rss(),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:prepare(name)

