# SPDX-License-Identifier: Apache-2.0
"""Search independent groups of full M16 banks inside each weight sector.
Preserve partial banks and cross-sector groups through each recombination."""
from high111 import *
def mosaic(parts,ix,b,seed,rounds):
    rng=np.random.default_rng(seed)
    n=len(ix)
    groups=[]
    for i in [0,*range(N,n,b)]:
        end=N if i==0 else i+b
        inside=np.arange((i+15)//16*16,end//16*16)
        if len(inside):groups.append(inside.reshape(-1,16)[:,0]//16)
    nb=(n+15)//16
    dst=np.concatenate([np.repeat(a,len(a)) for a in [np.arange(N)]+[np.arange(i,i+b) for i in range(N,n,b)]])
    src=np.concatenate([np.tile(a,len(a)) for a in [np.arange(N)]+[np.arange(i,i+b) for i in range(N,n,b)]])
    dst,src=gpu(dst,t.long),gpu(src,t.long)
    # A matrix-pair list for the merged live slots of each sector.
    bankgroups=np.concatenate(groups)
    live=[(a[:,None]*16+np.arange(16)).ravel() for a in groups]
    nd=gpu(np.concatenate([np.repeat(a,len(a)) for a in live]),t.long)
    ns=gpu(np.concatenate([np.tile(a,len(a)) for a in live]),t.long)
    def score(index):return sum(c.assign(index,rngs(n)) for c in parts)
    def assign(index,x,y,split):
        val=cpu(sum(c.assign(index[y],x) for c in parts))
        take=np.arange(n)
        l=0
        for sl in split:
            m=len(sl);a=val[l:l+m*m].reshape(m,m)
            take[sl]=sl[linear_sum_assignment(a)[1]]
            l+=m*m
        return index[gpu(take,t.long)]
    initial=float(score(ix).sum())
    for i in range(rounds):
        base=score(ix)
        old=[c.hi[0].clone() for c in parts]
        for c in parts:
            which=bankgroups[rng.random(len(bankgroups))<[.28,.6,.85,.25][i%4]]
            c.hi[0][gpu(which,t.long)]=gpu(rng.integers(c.S,size=len(which)),t.long)
            c.update()
        idx=ix
        for _ in range(3):
            idx=assign(idx,nd,ns,live)
            for c in parts:c.retag(idx,rng,True)
        val=score(idx)
        active=np.zeros(nb,bool)
        change=cpu(val-base)
        for g,sl in zip(groups,live):
            if change[sl].sum()<0:active[g]=True
        hit=gpu(active,t.bool)
        for c,prev in zip(parts,old):
            c.hi[0]=t.where(hit,c.hi[0],prev)
            c.update()
        ix=t.where(hit[rngs(n)//16],idx,ix)
        if i%4==3:
            for c in parts:c.retag(ix,rng)
            ix=assign(ix,dst,src,[np.arange(N)]+[np.arange(i,i+b) for i in range(N,n,b)])
    final=float(score(ix).sum())
    log('mosaic',seed=seed,before=initial,after=final)
    assert final<=initial*1.001
    return ix
def screen4(p,tag,spec,seed,one=.065,steps=6800,rounds=15):
    q,e,w,o,g,h=profile(p,'margin')
    s=layout(spec)
    log('begin111',name=tag,base='margin',seed=seed,layout=s,mode='sectors',one=one,steps=steps,rounds=rounds)
    q,e,g,h=arrange(q,e,g,h,s,seed,steps,one,1.)
    C=cost(q,g,h,.018)*float(4e6*STEP**2);C[:N]*=one
    parts=[Part(i,j,m,seed,C,True) for i,j,m in groups(s)]
    assert all(c.pair and not c.terminal for c in parts)
    ix=match(parts,q,95,seed,9,4)
    ix=mosaic(parts,ix,95,seed,rounds)
    order=cpu(ix)
    out=q[order].copy()
    for c in parts:out[:,c.sl],val=c.trace(ix)
    check(out,s)
    w=w.reshape(-1,w.shape[-1])[order[N:]-N].reshape(w.shape)
    save('runs/'+tag+'.json',dict(layout=s,seed=seed,omit=True,take=order.tolist(),parts=[dict(lo=[cpu(v).tolist() for v in c.lo],hi=[cpu(v).tolist() for v in c.hi],P=c.P.tolist()) for c in parts]))
    r=audit_trial(tag,re.rawmodel(e),out,w,o,s,True,'projection')
    return r['e2_mHa']+.003*r['e1_mHa']
def run(p):
    for base,spec,tries in [('fourdeep','8-20+10-20+12-20+14-20',8),('threeplus','8-24+10-20+12-20+14-20',5),('three18','10-20+12-20+14-18',6)]:
        pool=[]
        for i in range(tries):
            tag=base+str(i)
            val=screen4(p,tag,spec,1901+117*i,[.03,.07,.05,.10][i%4])
            pool.append((val,tag))
            flush()
            if Path('halt').exists():return
        for _,tag in sorted(pool)[:2]:
            refine(p,tag,'retag_'+tag,13)
            flush()
            if any(json.loads(x)['kind']=='fit111' and json.loads(x).get('name','').startswith('target_retag_'+tag+'_') and json.loads(x).get('ok') for x in Path('events.jsonl').read_text().splitlines()):break
            if Path('halt').exists():return
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    os.environ['BRANCH111']='1'
    start()
    try:compiled();run(Problem())
    finally:finish()
