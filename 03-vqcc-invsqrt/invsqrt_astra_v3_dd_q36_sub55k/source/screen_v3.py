"""Bit 7 split correction search. Costs use the actual complementary rotation columns."""
from v3_model import *
try:
    from quick import fastwords as route,quick_front
except OSError:
    route=words
    quick_front=load
def adjust(tab,slot,off):
    if slot<0:return tab+off
    bit=((np.arange(1<<19,dtype='i4')>>(slot//2))^(slot&1))&1
    return ((tab+off)&~1)|bit
def fast_screen(F,settings,exact=True):
    k,q,D,P=quick_front(F) if F else load(F)
    tgt,tol=reference()
    vals=np.flatnonzero(np.bincount(P+(1<<18),minlength=1<<19))
    z=np.arange(1<<19,dtype='i4')-(1<<18)
    best=[]
    for h,cut,slot,off in settings:
        tag=f'F{F}_H{h}_C{cut}_P{slot}_O{off}'
        tab=adjust(table(F,h,cut),slot,off)
        raw=2*(vals-(1<<18))+tab[vals]
        coll=int(len(raw)-len(np.unique(raw)))
        wr=int(np.count_nonzero(((raw)<-(1<<19))|((raw)>=(1<<19))))
        print(tag,'wrap',wr,'coll',coll,'min/max',raw.min(),raw.max(),flush=True)
        if wr: continue
        U=(P*2+tab[P+(1<<18)])^(k>=9).astype('i4')
        W=route(k,q,U)
        for n in (32,33):
            r=fit(W,tgt,tol,n)
            print(tag,{k:v for k,v in r.items() if k!='angles'},flush=True)
            out=dict(**r,F=F,h=h,cut=cut,slot=slot,off=off,coll=coll,wrap=wr)
            (ROOT/f'{tag}_r{n}.json').write_text(json.dumps(out,indent=2))
            if r['margin']>0 and not coll:best.append(out)
    return best
if __name__=='__main__':
    for F in (4,5):
        fast_screen(F,[(5,14,13,-1),(6,14,13,-2),(5,14,12,-1),(6,14,12,-2),(5,14,-1,-1),(6,14,-1,-2)])
    fast_screen(0,[(5,14,-1,0),(5,14,13,0),(5,14,12,-1)])
