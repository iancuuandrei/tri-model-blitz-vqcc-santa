# SPDX-License-Identifier: Apache-2.0
"""Weighted information-set GF(2) rank reduction with protected loader checks."""
from refine import *
from audit import audit,bits,vectors,add,span,affine
def check_columns(plans):
    m=np.zeros(450,dtype=np.uint64);off=0
    for p in plans:
        a=(np.asarray(p['idx'])[:,None]*6+np.arange(6)).ravel()
        m[a]|=np.asarray(p['P']).ravel().astype(np.uint64)<<off
        off+=p['k']
    return [int(v) for v in m]
def least_cost_basis(order,fixed,limit):
    # Each returned relation is a basis element of the kernel of the existing local checks.
    basis={};out=[]
    for j in order:
        move=add(basis,fixed[j],1<<int(j))
        if move is not None:
            out.append(move)
            if len(out)==limit:break
    return out
def move_idx(x):
    while x:
        a=x&-x;yield a.bit_length()-1;x^=a
def maskbytes(n,rows):
    return np.unpackbits(np.frombuffer(b''.join(v.to_bytes((n+7)//8,'little') for v in rows),np.uint8).reshape(len(rows),-1),axis=1,bitorder='little')[:,:n]
def protect(q,offered,difficulty,d,seed):
    # Solve exact affine labels on every one-body address and a stiffness-selected set of hard rows.
    x=bits(q);m=len(x)
    a=np.column_stack([np.ones(m,int),np.arange(m)[:,None]>>np.arange(11)&1]).astype('u1')
    f=np.hstack((x,a))
    full=span(vectors(f))
    na=len(full)-d-4
    chosen=np.r_[np.arange(76),76+np.argsort(-difficulty)[:na-76]]
    # Generate independent new functionals modulo the prior kernel.
    b={};rng=np.random.default_rng(seed)
    library=[]
    for j,u in enumerate(vectors(f[chosen])):
        rel=add(b,u,1<<j)
        if rel is not None:library.append(rel)
    pool=maskbytes(f.shape[1],library)
    synd=f@pool.T&1
    assert not synd[chosen].any()
    coeff=span([]);cols=[]
    for j,vec in enumerate(vectors(synd)):
        if add(coeff,vec,0) is None:cols.append(j)
    assert len(cols)>=d
    # Mix selected checks including the four spare directions.
    while True:
        t=rng.integers(2,size=(d,len(cols)),dtype='u1')
        if len(span(vectors(t.T)))==d:break
    H=t@pool[cols]&1
    residual=f@H.T&1
    assert not residual[chosen].any()
    return H,residual,chosen
def decode_global(q,local,orders,price,d,seed):
    # Price the d cheapest independent local null moves, including all their pivot bits.
    difficulty=[]
    for row,order in enumerate(orders):
        moves=least_cost_basis(order,local,d+7)
        costs=[sum(price[row,t] for t in move_idx(x)) for x in moves]
        difficulty.append(sum(sorted(costs)[:d]))
    H,synd,selected=protect(q,local,np.asarray(difficulty),d,seed)
    data=vectors(H[:,:450]);rhs=vectors(synd.T)
    z=bits(q)
    bill=0.
    for i,order in enumerate(orders):
        rem=rhs[i+76]
        if not rem:continue
        s={};ld={};cod=[];weights=[]
        # Gaussian elimination in cost order gives the systematic solution on the cheapest columns.
        for j in order:
            m=add(ld,local[j],1<<int(j))
            if m is None:continue
            u=0;p=0.
            for k in move_idx(m):u^=data[k];p+=price[i,k]
            cod.append((p,u,m))
            if len(cod)>=d+15:break
        cycles=[]
        for p,u,m in sorted(cod):
            x=add(s,u,m)
            if x is not None:cycles.append(x)
        if len(s)<d:raise RuntimeError(('low span',i,d))
        edit=0
        while rem:
            u,m=s[rem.bit_length()-1];rem^=u;edit^=m
        # Improve the signed linear-price surrogate in the joint kernel.
        for _ in range(2):
            for cy in cycles:
                if sum(price[i,k]*(1-2*((edit>>k)&1)) for k in move_idx(cy))<0:edit^=cy
        for k in move_idx(edit):z[i+76,k]^=1;bill+=price[i,k]
    out=(z.reshape(len(q),75,6)@(1<<np.arange(6))).astype('u1')
    out|=(out>>5)<<6
    m=np.column_stack((z,np.ones(len(q),'u1'),np.arange(len(q))[:,None]>>np.arange(11)&1)).astype('u1')
    assert not (m@H.T&1).any() and np.array_equal(q[selected],out[selected])
    return out,H,selected,bill
def run_global(tag,ds):
    z,w,o,t,one,meta=from_screen(tag);local=check_columns(meta['plans'])
    g,h,e=prices(z,w,t,True)
    p=bits(z).reshape(len(z),75,6)
    jump=(1.-2.*p)*np.array([1.,2.,4.,8.,16.,-32.])
    base=h[:,:,None]*jump*jump
    price=np.maximum(.07*base,base+g[:,:,None]*jump).reshape(len(z),450)
    order=np.argsort(price,axis=1,kind='stable')
    print("start",tag,e,"free bits",np.quantile((price<1.e-21).sum(1),[0,.25,.5,.75,1.]),flush=True)
    for d in ds:
        q=np.vstack((one,z))
        out,H,chosen,bill=decode_global(q,local,order,price,d,7300+d)
        check(out,meta['plans'],0)
        new,one=out[76:],out[:76]
        u=decode(new,t);y=y_of(u,w)
        oh=absorb_one(raw,y,w,o,decode(one,t),cut=.01945)
        oh=active_offsets(raw,y,w,oh,decode(one,t),cut=.01948)
        wf,of=gap_retract(raw,y,w,oh)
        wf,of=rotate(wf,of,iters=100)
        s=energy(u,wf,of,one,t)
        log=dict(meta)
        log.update(global_H=H,protected=chosen,final=s,extra=d,projection_price=bill*4e6*STEP**2)
        print(tag,d,round(log['projection_price'],4),"changed",int((z!=new).sum()),s,stats(),flush=True)
        store_screen(tag+'g'+str(d),new,wf,of,t,one,log)
if __name__=="__main__":
    run_global(sys.argv[1],list(map(int,sys.argv[2:])))