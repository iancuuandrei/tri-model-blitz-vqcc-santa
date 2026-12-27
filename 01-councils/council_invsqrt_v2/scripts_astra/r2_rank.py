"""Exact exclusion of a Clifford-only replacement at a fixed guard
entrance, including previously under-sampled small-input signs. Also
check the inverse CENTRE bound with a fixed k and all non-data held fixed."""
from r2_sign import *
def roots():
    x=np.arange((1<<20)+1,(1<<20)+65537,dtype=I)
    q=np.array([math.isqrt(int(j))>>3 for j in x],I)
    a=((x-64*(q|1)**2)&32767)|(((~q)&127)<<15)
    b=((x-16*(2*q+1)**2)&32767)|((q&127)<<15)
    out={}
    for key,u,v in [('f',a,b),('r',b,a)]:
        base={}
        for w in [(1<<len(x))-1]+words(u):rankput(base,w)
        start=len(base)
        for w in words(v):rankput(base,w)
        out[key]=dict(initial=start,joint=len(base),increase=len(base)-start)
    return out
def probe(name,p):
    prev=load(HERE/f'r2_sign_{name}.json')['clifford']
    wanted={(r['start'],r['mask']) for r in prev if r['sample_ok']}
    tested={};x=np.r_[np.arange(1,65537),np.arange(N-124,N+1),np.random.default_rng(42).integers(1,N+1,2750)]
    def f(i,e,bs,m,q,z,c,one):
        ind=(i+24,m)
        if ind not in wanted:return
        B={}
        for t,lab in taps(q,one):rankput(B,t)
        n=len(B);rankput(B,z)
        tested[ind]=dict(start=i+24,mask=m,rank=n,augmented=len(B))
    run(program(p.read_text().splitlines()[23:]),x,f,False)
    assert set(tested)==wanted
    left=sum(r['rank']==r['augmented'] for r in tested.values())
    return dict(paid_branches=len(prev),excluded_initial=len(prev)-len(tested),extra=list(tested.values()),survivors=left)
if __name__=='__main__':
    data=dict(root=roots())
    refs=[HERE/'r2_sign.py',HERE/'r2_root.py']
    for name,p in [('cut',OUT/'invsqrt.kmx'),('lane',LO/'invsqrt.kmx')]:
        data[name]=probe(name,p)
        refs.extend([HERE/f'r2_sign_{name}.json',p])
    print(data)
    report('rank',data,refs)
