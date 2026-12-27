from r2_verify import *
from r2_encoder import check
from core import plus
from r2_bound import read
def verify(d):
    m=d['m'];w=m+4
    H=np.zeros(1<<m,np.int64)
    for i,fr in enumerate(d['frames']):
        for x in range(len(H)):
            u=x^fr['pol']
            for k,(a,b) in enumerate(fr['gates']):
                u|=((u>>a)&(u>>b)&1)<<(k+m)
            b=check(fr['quadratic'],u)^sum((u&v)==v for v in fr['other'])%2
            H[x]|=b<<i
    v=list(range(m));target=list(range(m,m+w))
    c=Tape(34);c.tag('HEAD');c.alloc(10);adders=[]
    for j in [m+1]+list(range(m,-1,-1))+[0]:
        p=len(c.ops);plus(c,[ONE]+v+[ONE],target[j:])
        ops=c.ops[p:];adders.append((j,ops,c.rev(ops)))
    rng=random.Random(8125);n=1<<(m+w)
    a=np.arange(n,dtype=np.int64)
    val=a>>m;x=a&((1<<m)-1);odd=(1<<(m+1))+(x<<1)+1
    h=H[x]
    sim=Sim(n,34,rng);sim.load(v,x);sim.load(target,val);init=sim.q.copy()
    # all frame controls are computed from the independently replayed ANF program
    def apply(i,rev):
        j,f,g=adders[i]
        control=sim.M if not i else 0 if i==len(adders)-1 else bits((h>>j)&1)
        for t in target[j:]:sim.q[t]^=control
        sim.run(g if rev else f)
        for t in target[j:]:sim.q[t]^=control
    for i in range(len(adders)):apply(i,False)
    sim.test(target,val-2*h*odd);sim.test(v,x)
    for i in reversed(range(len(adders))):apply(i,True)
    assert not sim.sign and sim.q==init
    return dict(assignments=n,price=d['products'],mismatches=0)
if __name__=='__main__':
    out={k:verify(d) for k,d in read('head').items()}
    print(out)
    save('framecheck',out)