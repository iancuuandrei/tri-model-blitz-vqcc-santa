"""Retain only a few fractional columns in the explicit folded rows."""
import fit as ft
from budget import *
def shortened(p,bits,bias,trace=False):
    a=2*(p>>13)+1;w=(p>>6)&127;r=w&1
    d=8-bits; half=1<<(d-1)
    g=(((147456+49152*a*a+5*a*a*a-97536*a)>>9)-128*r+half+bias)>>d
    g+=((p&63)<<bits)
    cols=[(g,bits+6)]
    for i in range(7):
        row=((3*a<<i)+half)>>d
        g=g+((w>>i)&1)*row
        cols.append((g,bits+6))
    result=2*p-2*(p&63)+2*(g>>bits)+r
    if trace:return result,cols
    return result
def run():
    db=stored();q=db[:65536]['q'].astype(np.int64);k=db[:65536]['k'].astype(np.int64)
    p=db[:65536]['p5'].astype(np.int64)^np.maximum(0,k-7)
    base=[(p,19),(q,7),(np.minimum(k,7),3),(np.ones_like(p),1)]
    ret=[]
    opts=[]
    for b in range(1,6):
        valid=[]
        for bias in range(-96,65,4):
            allp=db[:65536]['p5'].astype(np.int64)^np.maximum(0,k-7)
            v=shortened(allp,b,bias)
            if np.all(v<524288) and np.all(v>=-524288) and np.all((allp^v)>=0):
                valid.append((np.mean(np.abs(v-fold(allp,'661'))),bias))
        if valid: opts.append((b,min(valid)[1]))
    for b,offset in sorted(opts,key=lambda z:abs(z[0]-3)):
        u,cols=shortened(p,b,offset,True)
        end=[(u,20),(q,7),(np.minimum(k,7),3),(np.ones_like(p),1)]
        total=rank(base+end+cols)
        lower=2*total-rank(base)-rank(end)
        ft.corr=lambda p,style:shortened(p,b,offset)
        w,e,bad,unique=ft.evaluate(db,5,'short')
        fit=ft.fit(w,e,db['tol'])
        print(b,offset,lower,len(bad),fit['min_slack'],fit['charge'],flush=True)
        ret.append(dict(bits=b,offset=offset,lower=lower,rank=total,invalid_count=len(bad),**unique,**fit))
        (ROOT/'short.json').write_text(json.dumps(ret,indent=2)+'\n')
        del w,e
if __name__=='__main__':run()
