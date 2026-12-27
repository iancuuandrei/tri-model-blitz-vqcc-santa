from screen import *
from router import observable
from folded import correction
from core import *
def fit(t,h,codes=(0,1,3,2),mode=4,free=False,fmt=True):
    try:
        t.prepare(h,codes,mode)
    except AssertionError as e:
        print("overflow",e);return
    if mode==4:
        for i in range(0,1048576,65536):
            ix=slice(i,i+65536)
            t.w[ix]=observable(t.w[ix]>>t.k[ix],t.k[ix])
        t.error=((t.w.astype(np.uint64)<<28)-t.tar).view(np.int64)
    r=t.lp(mask=None if free else 0)[0]
    if fmt:print(brief(r),flush=True)
    return r
if __name__=='__main__':
    t=Chart('root');h=correction()
    fit(t,h)
    for shift in range(-7,1):
        for par in range(4):
            h=spec(8,13,4,shift,0)
            h=h&~1|(par if par in (0,1) else ((np.arange(4096)>>1)&1 if par==2 else (np.arange(4096)&1)))
            r=fit(t,h,fmt=False)
            print('bias',shift,par,r and round(r['bound']),flush=True)
