# SPDX-License-Identifier: Apache-2.0
"""Does the entire x=1..15 block admit arithmetic addresses at a single scale?
Force the actual complete hybrid numerical oracle and calibrated idle selector."""
from ride65 import *
from operator import xor
def study():
    h=variant(6);model=controls();mods=np.array(model['fit']['mods'],I)
    data=[]
    for xi in range(1,16):
        t=1/math.sqrt(xi)
        alts=[]
        for m in range(8):
            f=t-m/8
            if f<.125-1e-10 or f>.25+1e-10:continue
            val=(256/f)**2
            n0=int(round(val))
            n=np.arange(max(1<<20,n0-32),min(1<<22,n0+33),dtype=I)
            k,o,q,r=M.norm_root(n)
            D=M.div2_dividend(M.div1(q,r)[0],k)
            x=np.full(len(n),xi,I)
            rows=[]
            for mark in range(4):
                z=D^mark;_,P=M.quotient(M.div2(q,z)[0])
                u=2*P+h[(P>>7)+2048];s=np.full_like(k,8)
                bm=express(np.rec.fromarrays([q,u,s],names='q,U,k'),model['taps'])
                y,v=main(q,u^bm);W=route(y,s).astype(U)
                e=((W<<28)+(np.full_like(W,m)<<61)+subset_sum(W,mods).astype(U)-refs()[x-1,0]).view(I)
                ok=(y>=1<<25)&(y<1<<26)&((u^P)>=0)&(u>=-(1<<19))&(u<1<<19)
                margins=refs()[x-1,1].view(I)-np.abs(e)
                rows.append(dict(mark=mark,legal=[[int(n[p]),int(margins[p])] for p in np.flatnonzero(ok&(margins>=model['fit']['min_margin']))],best=int(margins[ok].max(initial=-(1<<62)))))
            alts.append(dict(octant=m,ideal=val,rows=rows))
        print(xi,[(v['octant'],[len(a['legal']) for a in v['rows']]) for v in alts])
        data.append(dict(x=xi,alternatives=alts))
    write('scale8_alias',dict(choices=data,fit='cube3',window_n=32,threshold=model['fit']['min_margin']))
if __name__=='__main__':study()
