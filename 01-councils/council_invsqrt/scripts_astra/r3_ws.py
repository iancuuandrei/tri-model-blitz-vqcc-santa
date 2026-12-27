from r3_numeric import *
import polynomial_dd,lift,oracle
from core import Tape
def wprobe(model,mid,emit=False,Q=35):
    cfg=dict(wspec(model))
    table=wtable(model)
    reg=load('d6')['p']
    lo=int(reg.min());hi=int(reg.max())
    P=np.arange(lo,hi+1,dtype=np.int64)
    U=2*P+table[(P>>(cfg['L']-1))+len(table)//2]
    stat=dict(model=model,mid=mid,ncoef=len(cfg['terms']),lo=int(U.min()),hi=int(U.max()),overflow=int(((U<-(1<<20))|(U>=1<<20)).sum()))
    if stat['overflow']:return stat
    if not emit:return stat
    del U,P,reg
    spec=polynomial_dd.plan(cfg,mid)
    if not spec:return dict(stat,no_plan=True)
    c=Tape(Q);c.alloc(8);c.tag('HO_pre')
    try:
        wires=lift.emit(c,list(range(20)),spec)
        stat.update(stages=c.summary(),products=c.toffolis_exp()+c.toffolis_exp(c.rev(c.ops)))
    except Exception as e:stat.update(fail=repr(e)[:170])
    return stat
if __name__=='__main__':
    out={}
    for s in ('w718','w717','w618','w617','w708','w718','w728'):
        for off in [0,-1,-2,1,-3,2,3]:
            model=s+str(off)
            a=wprobe(model,10)
            print(model,a['hi'],a['overflow'],a['ncoef'],flush=True)