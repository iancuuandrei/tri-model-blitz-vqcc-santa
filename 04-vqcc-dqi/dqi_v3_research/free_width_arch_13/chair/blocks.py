# SPDX-License-Identifier: Apache-2.0
"""A complete local gate map for every odd q-adic jump. Schedule chosen
by the test harness. No claim for coherent choice of the schedule.
Uses the sign chain of study 12, now including the live scaled coordinates.
"""
from first_column import *
from odd import all_digits,decode,marks,special,moments

def invert_here(s,c,items,prior,last):
    n=pt.norm(s,c)
    if prior:
        prior,previous=prior
        pt.pay_scale(s,n,previous)
    pt.tower(s,n)
    t=pt.subnorm(s,n)
    pt.tower(s,t)
    if prior:
        dn,dt,dp=prior
        pt.replay_cut(s,n,dn)
        pt.replay_cut(s,t,dt)
    q=pt.subnorm(s,t)
    g.emit_inv3_inplace(s,q)
    u,dt=pt.cut(s,t,q)
    pt.subnorm(s,u,s.hmr(q))
    pt.tower(s,u,True)
    p,dn=pt.cut(s,n,u)
    pt.subnorm(s,p,s.hmr(u))
    if prior:pt.pay(s,dp,p)
    pt.tower(s,p,True)
    scales=pt.act(s,c,items,p)
    pt.tower(s,p)
    if not last:
        return (dn,dt,s.hmr(p)),scales
    # Last visit closes its own debts as well as the earlier ones.
    u=pt.subnorm(s,p);dp=s.hmr(p)
    n=pt.norm(s,c);pt.pay_scale(s,n,scales);pt.tower(s,n)
    pt.replay_cut(s,n,dn)
    pt.inverse_sign(s,n,u,dp)
    pt.tower(s,u);du=s.hmr(u)
    t=pt.subnorm(s,n);pt.tower(s,t)
    pt.replay_cut(s,t,dt)
    e=pt.subnorm(s,t);q=s.alloc(3)
    add(s,e,q);g.emit_inv3_inplace(s,q)
    pt.inverse_sign(s,t,q,du)
    pt.pay_inv3(s,e,s.hmr(q))
    pt.subnorm(s,t,s.hmr(e))
    pt.tower(s,t,True);pt.subnorm(s,n,s.hmr(t))
    pt.tower(s,n,True);pt.norm(s,c,n)
    return None


def grid(s,X,l,back):
    for i in (range(l-1,-1,-1) if back else range(l)):
        split(s,X[2*i:],back)

def multiply(s,F,d,output,l):
    if not output:return
    for pt0,line in enumerate(table(len(output))):
        x,end=hold(s,F,powrow(pt0,len(F)))
        y,fin=hold(s,d,powrow(pt0,len(d)))
        if l:
            q=M.mul(pt0,pt0)^pt0^2048
            c=powrow(q,l+1)[-1]
            line=[M.div(v,c) for v in line]
        ag.spread(s,x,y,output,line)
        fin();end()

@cache
def adjustment_many(r,l):
    out=blank(r,2*l)
    if r:
        for t,line in enumerate(table(r)):
            q=M.mul(t,t)^t^2048
            qs=powrow(q,l+1)
            row=[M.div(M.mul(v,w),qs[-1]) for v in qs[:-1] for w in (1,t)]
            out^=mul(np.asarray(line,dtype=np.int32)[:,None],np.array([row],np.int32))
    return out.tolist()

def open_step(s,F,G,Z,d):
    e=len(Z)//2;l=e+1
    assert len(d)==2*l and e>=1
    grid(s,d,l,True)
    if not G:
        grid(s,Z+F,e,True)
        return []
    aux=s.alloc(24);mask=Z+[aux[:12],aux[12:]]
    target=mask+G
    grid(s,target,l,True)
    multiply(s,F,d,target,0)
    s.swap(sum(d,[]),sum(mask,[]))
    old=s.hmr(sum(Z,[]),release=False)+s.hmr(aux)
    grid(s,Z+F,e,True)
    return old

def close_step(s,F,G,Z,d,old):
    r=len(G);e=len(Z)//2;l=e+1
    grid(s,Z+F,e,False)
    if not r:
        grid(s,d,l,False)
        return
    grid(s,d+G,l,False)
    for row,t in zip(adjustment_many(r,l),G,strict=True):
        for v,x in zip(row,d,strict=True):
            if v:axpy(s,x,t,v)
    extra=max(0,2*l-len(F));assert extra<=len(Z)
    pad=F+Z[:extra]
    grid(s,pad,l,False)
    prior=None
    for i in range(l):
        x=d[2*i:2*i+2]
        for j in range(i):
            right=d[2*j:2*j+2];u=2*(i-j)
            s.emit_bipartite(both(pad[u:u+2]),both(right),both(x),tensor())
            xorprod(s,pad[u-1],right[1],x[0])
        h=mul_digit(s,pad[:2],x,True)
        item=(x,(h[:12],h[12:]),False,True)
        prior=invert_here(s,pad[:2],[item],prior,i==l-1)
    assert prior is None
    grid(s,pad,l,True)
    grid(s,d,l,True)
    pt.pay(s,old,sum(d,[]))
    multiply(s,F,d,G,l)
    grid(s,d,l,False)

def simulate(r,e,input):
    l=e+1;h=2*e+1;n=len(input);v=input.T.astype(np.int32)
    assert len(v)==2*(r+h)+1 and r+h<=35
    F=v[:r+1];G=v[r+1:2*r+1];d=v[-2*l:]
    assert eval_q(F).any(axis=0).all() and d[:2].any(axis=0).all()
    assert not v[2*r+1:-2*l].any()
    if r==0:assert (F==1).all()
    goal=np.vstack((br.prod(F,decode(d))^br.timesq(G,l),br.timesq(F,e)))
    # All unused words are real spectators with nonzero bit planes.
    spectator=[((1<<n)-1)//3]*((71-len(v))*12)
    start=pack(v)+spectator
    s=g.ExactGateSim(start,n,24,852)
    before=s.v.copy()
    w=[list(range(12*i,12*(i+1))) for i in range(len(v))]
    F=w[:r+1];G=w[r+1:2*r+1];Z=w[2*r+1:-2*l];d=w[-2*l:]
    old=open_step(s,F,G,Z,d)
    equal(s,d+G+Z+F,goal);no_scratch(s)
    assert s.v[12*len(v):852]==before[12*len(v):852]
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    close_step(s,F,G,Z,d,old)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert a==(42*(r+2*l) if r else 0)
    assert rec['return_T']==(42*r+291*l+81+141*l*(l-1)//2 if r else 0),rec
    assert rec['peak_Q']<=(876 if r else 852)
    rec.update(input_sha=sha(input),output_sha=sha(goal.T.astype(np.uint16)),pending_at_phase=pending,r=r,e=e,h=h)
    return rec

def gather(raw,blocks,freq):
    t,hist,m=all_digits(raw)
    ends,pos=marks(t);eq(pos,m)
    n=len(m);D=blank(36,n);A=blank(35,n);D[35-m,np.arange(n)]=1
    for j in range(34,-1,-1):
        for count,i in br.groups(ends[j]):
            if not count:continue
            e=count-1;h=2*e+1;r=34-j
            digit=t[2*(j-e):2*(j+1),i]
            f=D[:r+1,i];g=A[:r,i]
            if e:
                blocks.setdefault((r,e),[]).append(np.vstack((f,g,blank(2*e,len(i)),digit)).T.astype(np.uint16))
                freq[h]+=len(i)
            D[:r+h+1,i]=br.prod(f,decode(digit))^br.timesq(g,e+1)
            A[:r+h,i]=br.timesq(f,e)

def main():
    check7();quick='--fast' in sys.argv
    hold=read(ROOT13/'receipts'/'distribution.json')['VERIFIED']
    fresh=np.hstack([moments(np.array(r['roots'],np.int32)[:,None],np.array(r['amplitudes'],np.int32)[:,None]) for r in hold['examples']])
    blocks={};groups0={}
    for name,data in [('directed',data6()[COHORTS['directed']][:,:70].T.astype(np.int32)),('missing',fresh),('synthetic',special().T)]:
        freq=Counter();gather(data,blocks,freq)
        groups0[name]={str(k):v for k,v in sorted(freq.items())}
    assert groups0['missing']=={'3':6}
    assert groups0['directed']=={'3':57,'5':39,'7':50}
    assert set(e for r,e in blocks)==set(range(1,18))
    probes={}
    for r,e in sorted(blocks):
        if quick and (r,e) not in [(32,1),(0,17),(3,2),(1,4),(27,1),(2,2),(1,1)]:continue
        arr=np.vstack(blocks[r,e]);probes[str((r,e))]=simulate(r,e,arr)
    print('VERIFIED natural+synthetic',len(probes),sum(r['rows'] for r in probes.values()),groups0,flush=True)
    # Extra exercise of the largest degree-three clock on all weighted
    # tail pairs. The jump is imposed. These are not natural exceptions.
    src=fixture(quick)[-(1297 if quick else 102400):,:70]
    n=len(src);pieces=[]
    for i in range(0,n,2048):
        t=src[i:i+2048].T.astype(np.int32)
        f=br.unit(len(t[0]));g0=blank(0,len(t[0]))
        for j in range(34,2,-1):
            d=t[2*j:2*j+2];idle=~d.any(axis=0)
            a=br.prod(f,d)^br.timesq(g0)
            a[-1,idle]=1;f[-1,idle]=0
            f,g0=a,f
        pieces.append(np.vstack((f,g0,blank(2,len(f[0])),t[:4])).T.astype(np.uint16))
    largest=simulate(32,1,np.vstack(pieces))
    print('VERIFIED forced largest',n,largest['peak_Q'],largest['forward_T'],largest['return_T'],largest['sign_lane_pairs'],flush=True)
    finish13('blocks',dict(local=probes,origins=groups0,forced=largest,
             scope='Independent local h>=3 clock with incoming e supplied. Amplified test injects h=3 at the last block of weighted tails. Not a controlled selection.'),
         dict(build=False,new_score=None,net_saving=None,missing=['coherent selection and orientation','raw input gates and global integration']))
if __name__=='__main__':main()
