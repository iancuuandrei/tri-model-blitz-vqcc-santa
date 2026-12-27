"""Reprice both lane counts on the same weights, scan fixtures and independent masks."""
from r2_base import *
import chien as ch
import statistics,inspect
from collections import Counter
def price(w):
    em,cl,checks=ch.ns['plan'](ch.SCAN,w)
    H=[r for r in ch.ns['minimal_relations'](ch.SCAN) if cl[r.bit_length()-1]>=0]
    d=len(H)
    assert d==len(checks)
    cols=[0]*4026
    for j,r in enumerate(H):
        for i in ch.bits(r):cols[i]|=1<<j
    touched=[bool(e or c>=0) for e,c in zip(em,cl)]
    assert sum(touched)==sum(bool(x)for x in cols)
    static=11*4026-d
    # Generalize all three Round 1 test functions. No changes to mask semantics or phase checks.
    ns=dict(vars(ch),H=H,Hix={r.bit_length()-1:i for i,r in enumerate(H)},
            hix={ch.low(r):i for i,r in enumerate(H)},emits=em,cl=cl)
    for f in (ch.shorten,ch.allocate,ch.fixture):
        body=inspect.getsource(f).replace('255-len(zeros)',f'{d}-len(zeros)').replace('[-1]*14',f'[-1]*{w}').replace('44031-',f'{static}-')
        exec(body,ns)
    rng=Random(521)
    fixtures=[ns['fixture'](k,rng,'uniform')for k in (0,1,2,3,15,17,20,25,27,29,30,31,32,33,34,35)]
    fixtures+=[ns['fixture'](35,rng,'zero')]
    assert max(site[3] for f in fixtures for site in f['bills'])<=w
    rr=Random(582783);g=[];counts=Counter()
    for trial in range(4096):
        v=[0]+[rr.getrandbits(12)for _ in range(4025)]
        m=ch.choose(v,True);Z=[i for i,x in enumerate(v)if x==m]
        old=static-sum(6 if touched[i] else 11 for i in Z)
        loss=rank(cols[i] for i in Z)
        if trial<24:assert d-len(ns['shorten'](Z))==loss
        new=static-11*len(Z)+loss
        g.append((old,new,old-new,len(Z),loss));counts[len(Z)-loss]+=1
    stats=list(map(statistics.fmean,zip(*g)))
    out=dict(lanes=w,checks=d,static=static,touched=sum(touched),sample=stats,
        diff_sd=statistics.stdev(x[2] for x in g),zero_dependencies=counts,
        static_guard_ceiling=11*4026,fixtures=fixtures)
    print(w,d,static,sum(touched),stats,counts)
    return out,g
if __name__=='__main__':
    a,x=price(14);b,y=price(25)
    assert a['sample'][2]==24.81103515625
    diff=[[i[0]-j[0],i[0]-j[1]]for i,j in zip(x,y)]
    delta=list(map(statistics.fmean,zip(*diff)))
    print('vs release baseline',delta)
    dump('scan.json',dict(original=a,wide=b,old14_minus_wide25=delta,sd=list(map(statistics.stdev,zip(*diff)))))
