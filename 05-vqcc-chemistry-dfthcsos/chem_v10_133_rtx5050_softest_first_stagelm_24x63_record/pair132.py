# SPDX-License-Identifier: Apache-2.0
"""Banked trellis with exact matched one-body reranking and free-prefix relaxation."""
from projection import *
from gauge import rephase,grid,integer
def loss(H,x,e):
    return float(np.linalg.norm(co.matched(H,decode(x,e))[0])*1000)
def refine(H,x,e,stop,n):
    start=loss(H,x,e)
    v,d=fit_one(H,x,e,np.arange(75)>=stop,n)
    if d>start:v,d=x,start
    v,check=rephase(v,e,stop)
    return v,loss(H,v,e)
def order_rows(x,e,H):
    # Interleave stiff and soft eigenvectors, place high weights in L12's
    # free slots, and balance weights in the four parity quartets for L10.
    _,_,_,val,_=co.matched(H,decode(x,e))
    _,amp=co.chart_gradient(x,e,np.zeros((N,N)))
    rank=np.argsort(-np.sum((val[:,None]*amp[:,35:])**2,1))
    slots=np.array([i+16*h for i in [6,15,7,14,0,2,4,9,11,13,8,10,12,1,3,5] for h in range(5) if i+16*h<N])
    v=x.copy(); v[slots]=x[rank]
    return v
def tags_for(z,P,k,nt):
    lookup=i32(np.bitwise_xor.reduce((((np.arange(64)[:,None]>>np.arange(6))&1)[None,:,:]*P[:,None,:]),axis=2))
    tags=[];bound=0.
    block=512 if k<=14 else 96
    for start in range(0,len(z),block):
        guard(t)
        v=solve(z[start:start+block],lookup,k)
        banks=len(v)//16
        b=v[:banks*16].view(banks,16,-1).sum(1)
        if len(v)%16:b=t.cat([b,v[banks*16:].sum(0,keepdim=True)])
        val,btag=b.topk(nt,largest=False)
        bound+=float(val[:,0].sum())
        tags.append(btag.repeat_interleave(16,0)[:len(v)])
        del v,b
    return t.cat(tags),bound
def recover(z,first,tag,P,l,K):
    delta,price=terminal(z,tag,P,l,K=K)
    leader=first[rngs(len(z))[:,None],rngs(5),delta].long()
    return (cpu(t.cat([leader,leader^delta],1))+32)%64-32,cpu(price).astype(float)
def choose(job,x,e,w,o,j,r,l,seedbase):
    compiled()
    stop=(j-1)*5; sl=slice(stop,stop+10)
    H=hamiltonian(job.p,decode(x[N:],e).reshape(*w.shape[:2],N),w,o)
    z,first=costs(job,x,e,w,o,j,True)
    # Price the separate 1-body rows strongly. For each of five banks,
    # rerank the best trellis labels by the actual 76x76 matched residual.
    z[:N]*=2/.14
    k=30-r
    ntrials=3 if r==16 else 2
    nt=8
    trials=[]; best=np.inf
    for a in range(ntrials):
        seed=seedbase+13*j+a
        P=draw(seed,k)
        tags,bound=tags_for(z,P,k,nt)
        winner,price=recover(z,first,tags[:,0],P,l,48)
        opts=[winner[:80]]
        for tt in range(1,nt):
            opts.append(recover(z[:80],first[:80],tags[:80,tt],P,l,48)[0])
        base=x[:N].copy()
        base[:,sl]=winner[:N]
        exact0=loss(H,base,e)
        base,d=refine(H,base,e,stop,80)
        # Compare complete candidate banks after jointly solving the free
        # prefix. All previous pairs and the mixed bank's 2-body rows stay put.
        changes=[]
        for h in range(5):
            ix=slice(16*h,min(N,16*h+16))
            picked=0
            origin=base.copy()
            for b in range(1,nt):
                v=origin.copy()
                v[ix,sl]=opts[b][ix]
                v,new=refine(H,v,e,stop,36)
                if new<d:
                    base,d,picked=v,new,b
            if picked:winner[h*16:h*16+16]=opts[picked][h*16:h*16+16]
            changes.append(picked)
        base,d=refine(H,base,e,stop,240)
        assert np.array_equal(base[:,sl],winner[:N])
        two=float(price[N+4:].sum())
        merit=two+0.0015*(d/10)**2+0.02*max(d/12-1,0)**2
        tr=dict(seed=seed,bank_labels=changes,unconstrained_price=bound,two_body_price_outside_shared_bank=two,exact_e1_before=exact0,exact_e1_after=d,merit=merit)
        trials.append(tr)
        log('pair_trial',j=j,rank=r,**tr,**stats())
        if merit<best:
            best=merit;chosen=winner.copy();vbest=base.copy();basis_seed=seed
    x[:,sl]=chosen
    x[:N]=vbest
    return dict(basis_seed=basis_seed,projections=trials)
def optimize1(H,v,e,j):
    # Exact coordinate moves across the two members of a lane, with
    # identical XOR displacements. The full codeword remains invariant.
    stop=5*(j-1)
    phases=[]
    v,d=refine(H,v,e,stop,420)
    seq=np.random.default_rng(132+j)
    for it in range(5):
        old=d
        for lane in seq.permutation(5):
            c=stop+lane
            cand=np.broadcast_to(v[:,None,:],(N,64,75)).copy()
            delta=(v[:,c].astype(int)^v[:,c+5].astype(int))&63
            cand[:,:,c]=np.arange(-32,32)
            cand[:,:,c+5]=((delta[:,None]^np.arange(-32,32))+32)%64-32
            U=decode(cand.reshape(-1,75),e).reshape(N,64,N)
            rows=decode(v,e)
            E,_,_,val,_=co.matched(H,rows)
            for i in seq.permutation(N):
                A=val[i]*np.outer(rows[i],rows[i])
                partial=E-A
                costs=val[i]*np.einsum('ij,ij->i',U[i]@partial,U[i])
                a=int(costs.argmin())
                if costs[a]<costs[int(v[i,c])+32]-1e-14:
                    trial=rows.copy();trial[i]=U[i,a]
                    Es,_,_,vs,_=co.matched(H,trial)
                    if np.vdot(Es,Es)>=np.vdot(E,E) or not np.array_equal(vs,val):continue
                    v[i]=cand[i,a];rows[i]=U[i,a]
                    E=partial+val[i]*np.outer(rows[i],rows[i])
            assert loss(H,v,e)<=d+1e-7
            v,d=refine(H,v,e,stop,90)
        phases.append(d)
        if old-d<.002:break
    v,d=refine(H,v,e,stop,650)
    return v,d,phases
def chain(p,name,r,plan,parent=None):
    for k in range(len(plan)+1):
        key=f'{name}_k{k}'
        if (ROOT/'waves'/f'{key}.npz').exists():state,rec=load(key)
        elif parent and k<=parent[1]:
            state,rec=load(parent[0]+'_k'+str(k))
            persist(key,state,dict(rec,shared_anchor=rec['name']))
        elif not k:
            state=source(p,r,'natural')
            x,e,w,o,L,spec=state
            v=decode(x[N:],e).reshape(*w.shape[:2],N)
            m,H=co.summary(p.chem,tensor(v,w),w,o)
            x[:N]=order_rows(x[:N],e,H)
            x[:],check=rephase(x,e,75)
            rec=dict(e_c=p.error(gpu(v),gpu(w)),e1_partial=loss(H,x[:N],e),**check,**m)
            persist(key,state,rec)
        else:
            guard(t);start=clock()
            j=16-2*k
            old,e,w,o,L,spec=state;L=L.copy();spec=spec.copy()
            x,check=rephase(old,e,5*(j+1))
            job=init(p,x,e,w,L)
            rank,l=plan[k-1]
            pr=choose(job,x,e,w,o,j,rank,l,130000)
            L.extend([j-1,j]);spec[j]=(rank,l)
            job.x=job.join(gpu(x[N:]*STEP),gpu(w))
            job.active[:,gpu(locked(L),t.bool)]=False
            y,w,o,rec=relax(p,job,32,128)
            x[N:]=y
            x[:,locked(L)]=integer(x[:,locked(L)])
            H=hamiltonian(p,decode(y,e).reshape(*w.shape[:2],N),w,o)
            x[:N],rec['e1_partial'],phases=optimize1(H,x[:N],e,j)
            x,endcheck=rephase(x,e,(j-1)*5)
            assert np.array_equal(x[:,locked(state[-2])],old[:,locked(state[-2])])
            rec.update(seconds=clock()-start,one_body_polish=phases,post_gauge=endcheck,**check,**pr)
            del job
            flush()
            state=persist(key,(x,e,w,o,L,spec),rec)
        if rec['e_c']>18.2 or rec['e1_partial']>19:
            log('stop_chain',key=key,e2=rec['e_c'],e1=rec['e1_partial'])
            break
def main():
    p=Problem()
    for flag in sys.argv[1:]:
        if flag=='P1':chain(p,flag,15,[(12,12)]*4+[(20,12)]*3)
        elif flag=='P2':chain(p,flag,15,[(12,12)]*3+[(16,12)]+[(20,12)]*3,('P1',3))
        elif flag=='R16':chain(p,flag,15,[(16,12)]*4+[(20,12)]*3)
        elif flag=='T24':chain(p,flag,24,[(12,12)]*2+[(16,10),(16,12)]+[(20,12)]*2)
        else:raise ValueError(flag)
if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        traceback.print_exc()
        failed=True
    else:failed=False
    done(t,'_'.join(sys.argv[1:]))
    if failed:raise SystemExit(1)

