# SPDX-License-Identifier: Apache-2.0
from sweep import *
import itertools
def gpu_quads(parts,ix,b=95,K=6):
    n=len(ix)
    banks=[np.arange(i,min(n,i+16)) for i in range(0,n,16)]
    a=np.concatenate([np.repeat(u,len(u)) for u in banks])
    z=np.concatenate([np.tile(u,len(u)) for u in banks])
    dst,src=gpu(a,t.long),gpu(z,t.long)
    perms={k:np.array(list(itertools.combinations(range(k),4)),dtype='i4') for k in (16,13)}
    ids=i32(np.concatenate([perms[len(u)]+u[0] for u in banks]))
    regular=t.zeros(len(a),device='cuda',dtype=t.float32)
    penalty=t.zeros(len(ids),device='cuda',dtype=t.float32)
    fn=Native(Path('quad.cu').read_text(encoding='utf-8-sig'),['scorequad'])
    for c in parts:
        if not c.terminal:
            regular+=c.assign(ix[src],dst)
            continue
        tag=c.T[0]
        inv,code=eliminate(c.P)
        raw=inv[tag]
        scores=t.empty((n,65536),device='cuda',dtype=t.float32)
        codec.lib('coset',(256,n),(256,1),c.data[ix].contiguous(),code,raw,scores)
        top=scores.topk(K,largest=False).indices.int().contiguous()
        out=t.empty_like(penalty)
        fn('scorequad',((len(ids)+127)//128,1),(128,1),top,scores,ids,out,K,len(ids),0)
        penalty+=out
        del scores
    sector=np.maximum(-1,(np.arange(n)-N)//b)
    y=cpu(regular)
    y[sector[a]!=sector[z]]=1e23
    cost=cpu(penalty)
    solver=ct.CDLL(str(ROOT/'quad.dll')).bank
    solver.restype=ct.c_double
    i=j=0
    idx=np.arange(n,dtype='i4')
    total=0.
    for u in banks:
        m=len(u)
        choices=perms[m]
        plan=np.arange(m,dtype='i4')
        val=solver(m,len(choices),ptr(choices),ptr(cost[i:]),ptr(y[j:]),ptr(plan))
        if val<1e18:
            idx[u]=u[plan]
            total+=val
        i+=len(choices);j+=m*m
    assert np.array_equal(sector,sector[idx]) and len(np.unique(idx))==n
    log('quad',n=n,K=K,total=total,changed=int((idx!=np.arange(n)).sum()),**stats())
    return ix[gpu(idx,t.long)]
def projection(p,name,spec,seed,base='margin',steps=8500,one=.065,term=.8,K=7,tries=3):
    q,e,w,o,g,h=profile(p,base)
    s=layout(spec)
    log('begin111',name=name,seed=seed,layout=s,base=base,mode='quartet',steps=steps,one=one,term=term,K=K,tries=tries)
    q,e,g,h=arrange(q,e,g,h,s,seed,steps,one,term)
    a=cost(q,g,h)*float(4e6*STEP**2)
    a[:N]*=one
    parts=[Part(i,j,m,seed,a,True) for i,j,m in groups(s)]
    ix=match(parts,q,95,seed,7,tries)
    ix=gpu_quads(parts,ix,95,K)
    order=cpu(ix)
    out=q[order].copy()
    for c in parts:
        out[:,c.sl],val=c.trace(ix,40)
        log('project',edge=c.j,nodes=c.dim,k=c.k,one=float(val[:N].sum()/one),two=float(val[N:].sum()))
    rank=check(out,s,True)
    w=w.reshape(-1,w.shape[-1])[order[N:]-N].reshape(w.shape)
    save('runs/'+name+'.json',dict(layout=s,seed=seed,omit=True,take=order.tolist(),parts=[dict(lo=[cpu(v).tolist() for v in c.lo],hi=[cpu(v).tolist() for v in c.hi],P=c.P.tolist()) for c in parts]))
    audit_trial(name,re.rawmodel(e),out,w,o,s,True,'projection')
def main(p,args):
    for arg in args:
        if arg.startswith('fit:'):
            fast(p,arg[4:],2,4)
        else:
            tag,spec,seed,*extra=arg.split(',')
            projection(p,tag,spec,int(seed),*extra)
        flush()
        if Path('halt').exists():break
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:compiled();main(Problem(),sys.argv[1:])
    finally:finish()
