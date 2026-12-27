"""Literal lowtof arithmetic. Root decoder and complete phase. No circuit generation."""
from common import *
from collections import Counter
def scaled(step,e):
    return (step<<e) if e>=0 else (step+(1<<(-1-e)))>>(-e)
def root(n):
    a=n>>10
    d=a+a+1
    t=n-(d<<9)
    u=(t^(t>>31))>>6
    stair=np.where(n>>21,0,1+2*(u>=4)+2*(u>=6)+2*(u==7))
    z=(((d<<10)-n)<<6)+2*stair-1
    r=z-((1536**2)<<6)
    q=1
    for j in range(25):
        b=(r>=0).astype(I)
        q=q*2+b
        if j<24:
            r=sx(r+(1-2*b)*scaled(4*q+3-2*b,22-2*j),27-j)
    return d,z,q,r
def div(d,q,r):
    n=(q<<2)+((r&7)>>1)
    r=sx(n-(d<<15)-(d<<14),28)
    y=1
    for j in range(25):
        b=(r>=0).astype(I)
        y=y*2+b
        if j<24:
            r=sx(r+(1-2*b)*scaled(d,13-j),27-j)
    return y
def probe():
    log=load(LOW/'lowtof.json')
    out={'stages':log['stages'],'gate_types':log['gates'],'peak':log['allocator_peak'],'events':[(e['label'],67-e['free']) for e in log['events']]}
    out['rows']=[(e['stage'],len(e['target']),len(e['carry_pool']),len(e['undo_extra']),e['forward'],e['undo']) for e in log['rows']]
    out['charge']=price(log['margin'],33,1)
    tn=0
    ph={}
    cnt=Counter()
    for x in chunks():
        n,k=norm(x)
        d,z,q,r=root(n)
        y=div(d,q,r)
        w=(y<<k)&((1<<36)-1)
        tn+=len(x)
        target=reference(x)
        theta=np.zeros_like(x)
        for j,c in enumerate(log['fit']['angles']):
            np.add(theta,((w>>j)&1)*np.int64(c if c<(1<<63) else c-(1<<64)),out=theta)
        check(ph,'lowtof',x,theta,target)
        check(ph,'raw',x,w<<28,target)
        sq=q*q
        # q includes 2^25 and has physical step 2^-15. q^2+n estimates 1024D.
        rec=(sq+(n<<30)+(1<<39))>>40
        table(ph,'q_n_D',rec!=d,x)
        t=(sq+(1<<29))>>30
        table(ph,'reflect_without_n',t!=1024*d-n,x)
        a=(sq-(1<<29))>>40
        table(ph,'q_only',a!=(n>>10),x)
        table(ph,'q_only_naive_floor',(sq>>40)!=(n>>10),x)
        # With one measurement per erased bit, each of the 12 sign coefficients must vanish.
        for j in range(12):cnt['debt_bit'+str(j)]+=int((((n>>10)^a)>>j&1).sum())
        for h in range(0,7):
            qi=(q>>h)<<h
            for where,qp in [('trunc',qi),('mid',qi+(1<<h)//2),('ceil',qi+(1<<h)-1)]:
                table(ph,'qonly_'+where+str(h),((qp*qp-(1<<29))>>40)!=(n>>10),x)
        err=sq-((1024*d-n)<<30)
        cnt['maxerr_sq_q30']=max(cnt['maxerr_sq_q30'],int(np.abs(err).max()))
        # On the q,n route one only needs to know which 1024-wide bin contains t.
        for h in range(10,17):
            qp=((q>>h)<<h)+(1<<(h-1))
            table(ph,'q_n_mid'+str(h),((qp*qp+(n<<30)+(1<<39))>>40)!=d,x)
    assert tn==N and ph['lowtof']['margin']==17348404 and ph['q_only']['failures']==0
    out.update(full=ph,debt=cnt)
    return out
if __name__=='__main__':
    data=probe()
    print(data['full'],data['debt'])
    dump('reflection',data,[LOW/'lowtof.py',LOW/'lowtof.json',LOW/'sweep.cpp',LOW/'kernel.cpp'])
