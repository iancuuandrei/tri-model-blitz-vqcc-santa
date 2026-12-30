# SPDX-License-Identifier: Apache-2.0
"""Sector rematching under moving high and low labels and live parity checks."""
from quartets import *
from descent import *
def additional(c,ix,allow,K=12):
    tag=c.T[0]
    inv,code=eliminate(c.P)
    raw=inv[tag]
    n=len(ix)
    price=t.empty((n,65536),device='cuda',dtype=t.float32)
    codec.lib('coset',(256,n),(256,1),c.data[ix].contiguous(),code,raw,price)
    vals,idx=price.topk(K,largest=False)
    top=(code[idx]^raw[:,None]).contiguous()
    pos,rids,src=allow
    out=t.empty(len(src),device='cuda',dtype=t.float32)
    fn('replace',(len(src),1),(128,1),rids,i32(ix[src]),top,vals.contiguous(),c.data,out,K)
    return out
def rearrangement(parts,ix,seed,iters=8):
    n=len(ix)
    rng=np.random.default_rng(seed)
    Q=quads(n)
    free=np.setdiff1d(np.arange(n),Q)
    best=None
    for t0 in range(iters+1):
        chosen=(np.arange(len(Q))+t0+rng.integers(0,2,size=len(Q)))%4
        byslot=np.zeros((n,3),dtype='i4')
        x=Q[np.arange(len(Q)),chosen]
        byslot[x]=Q[np.arange(len(Q))[:,None],(chosen[:,None]+np.arange(1,4))%4]
        slots=np.sort(np.r_[x,free])
        groups=np.maximum(-1,(slots-N)//95)
        sections=[slots[groups==s] for s in np.unique(groups)]
        dst=np.concatenate([np.repeat(u,len(u)) for u in sections])
        src=np.concatenate([np.tile(u,len(u)) for u in sections])
        active=np.flatnonzero(np.isin(dst,x))
        a=gpu(dst,t.long);b=gpu(src,t.long)
        allow=(active,i32(byslot[dst[active]]),gpu(src[active],t.long))
        mat=0
        for c in parts:
            v=c.assign(ix[b],a)
            if c.terminal:
                v[gpu(active,t.long)]=additional(c,ix,allow)
            mat=mat+v
        perm=np.arange(n)
        j=0
        mat=cpu(mat)
        for u in sections:
            l=len(u)
            v=mat[j:j+l*l].reshape(l,l)
            perm[u]=u[linear_sum_assignment(v)[1]]
            j+=l*l
        ix=ix[gpu(perm,t.long)]
        if t0%2==1:
            for c in parts:
                if not c.terminal:c.retag(ix,rng)
        total=0.;one=0.
        for c in parts:
            if c.terminal:
                d,cost0=c.trace(ix,16)
            else:cost0=cpu(c.assign(ix,rngs(n)))
            total+=float(cost0.sum());one+=float(cost0[:N].sum())
        if best is None or total<best[0]:
            best=total,ix,[(c.lo.copy(),c.hi.copy()) for c in parts]
        log('remap',it=t0,edits=int((perm!=np.arange(n)).sum()),total=total,one=one,two=total-one)
    _,ix,param=best
    for c,(lo,hi) in zip(parts,param):
        c.lo=lo;c.hi=hi;c.update()
    return ix
def run_arm(p,name,spec,seed=711,base='margin',steps=8700,one=.09,term=.9,K=8,tries=3,iters=8):
    q,e,w,o,g,h=profile(p,base)
    s=layout(spec)
    log('begin111',name=name,seed=seed,layout=s,base=base,mode='remap',steps=steps,one=one,term=term,K=K,tries=tries,iters=iters)
    q,e,g,h=arrange(q,e,g,h,s,seed,steps,one,term)
    a=cost(q,g,h)*float(4e6*STEP**2);a[:N]*=one
    parts=[Part(i,j,m,seed,a,True) for i,j,m in groups(s)]
    ix=match(parts,q,95,seed,7,tries)
    ix=gpu_quads(parts,ix,95,K)
    ix=rearrangement(parts,ix,seed,iters)
    order=cpu(ix)
    out=q[order].copy()
    for c in parts:
        out[:,c.sl],val=c.trace(ix,40)
        log('project',edge=c.j,nodes=c.dim,k=c.k,one=float(val[:N].sum()/one),two=float(val[N:].sum()))
    check(out,s,True)
    w=w.reshape(-1,w.shape[-1])[order[N:]-N].reshape(w.shape)
    save('runs/'+name+'.json',dict(layout=s,seed=seed,omit=True,take=order.tolist(),parts=[dict(lo=[cpu(v).tolist() for v in c.lo],hi=[cpu(v).tolist() for v in c.hi],P=c.P.tolist()) for c in parts]))
    audit_trial(name,re.rawmodel(e),out,w,o,s,True,'projection')
def initialize():
    global fn
    compiled()
    fn=Native(Path('remap.cu').read_text(encoding='utf-8-sig'),['replace'])
def main(p,args):
    for arg in args:
        if arg.startswith('fix:'):
            fix(p,arg[4:],'projection','f'+arg[4:],10,4)
        else:
            tag,spec,seed,*extra=arg.split(',')
            run_arm(p,tag,spec,int(seed),*[t0(v) for t0,v in zip([str,int,float,float,int,int,int],extra)])
        flush()
        if Path('halt').exists():break
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:initialize();main(Problem(),sys.argv[1:])
    finally:finish()
