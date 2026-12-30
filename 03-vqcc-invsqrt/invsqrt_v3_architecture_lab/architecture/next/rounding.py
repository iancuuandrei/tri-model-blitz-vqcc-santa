"""Numerical probes of coupled rounding in linear DIV1. Use one thread."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'new_linear'))
import fit as ft
from screen import np, inputx, N, wrap, main, second, tapered, reference, observable, ideal
from fold import fold

def quotient(g,d,mode):
    f=4
    r=g<<f
    out=-(r<0).astype(np.int64)
    for i in range(5,-13,-1):
        s=(r<0).astype(np.int64)
        j=-(i+f)
        if j<=0: v=d<<(-j)
        else:
            a=(d>>(j-1))&1
            b=((d>>(j-2))&1) if j>=2 else ((d>>7)&1)
            t=mode[j-1]
            if t=='0': c=a
            elif t=='1': c=s
            elif t=='2': c=1-s
            elif t=='3': c=np.where(s,a,b)
            elif t=='4': c=np.where(s,b,a)
            elif t=='5': c=np.where(s==ref,a,b)
            elif t=='6': c=np.where(s==ref,b,a)
            elif t=='7': c=np.where(s==last,a,b)
            elif t=='8': c=np.where(s==last,b,a)
            if j==1:ref=s
            last=s
            v=(d>>j)+c
        r=wrap(r+(2*s-1)*v,i+10+f)
        out=2*out+(r>=0)
    return ~out,r

def screen():
    # Unscaled quotient screen for x>=4, before phase fitting.
    modes=['00000000','12000000','21000000','33333333','44444444','13333333','24444444','14444444','23333333','12333333','21444444','12555555','12666666','12777777','12888888','12121212','12121200','12123434','12124343']
    results=[]
    for mode in modes:
        bad=outside=0
        worst=fe=0
        for i in range(0,N,65536):
            x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
            k,n,q,d,g=inputx(x)
            D,r=quotient(g,d,mode)
            if mode=='00000000': assert np.array_equal(D,~tapered(g,d,5,12,4)[0])
            p=second(D,d)^np.maximum(k-7,0)
            u=ideal(p+.5)
            y,v=main(q,u)
            fe=max(fe,float(np.max(np.abs(D+.5+4096*g/d))))
            err=np.abs(y-2**36/np.sqrt(n))/(2**12/np.sqrt(n))
            bad+=int(np.sum((err>=1)&(x>=4)));worst=max(worst,float(err[x>=4].max()))
            outside+=int(np.count_nonzero((y<1<<25)|(y>=1<<26)|(u<-(1<<19))|(u>=(1<<19))|((u^p)<0)))
        results.append(dict(mode=mode,fail_y=bad,ratio=worst,invalid=outside,first=fe))
        print(mode,bad,round(worst,6),outside,round(fe,6),flush=True)
        (HERE/'screen.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':screen()
