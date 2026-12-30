# SPDX-License-Identifier: Apache-2.0
from common import *
def inspect(tag):
    sys.path.insert(0,str(BASE/'work'/tag));from core import Tape,K
    from front import front_start,div1,div2
    from folded import h1
    from bm import mainstage
    from endpoint import endpoint
    from scale import saturate
    from angles import fit
    from oracle import words
    x=np.array([4,7,10,16,64,256]);n=len(x)
    c=Tape(36);c.variant='root'
    s=K.Sim(n,36);s.set_word(range(22),x)
    start=s.q.copy();idx=0;ver=[]
    def see(title,*items):
        nonlocal idx
        s.run(c.ops[idx:]);idx=len(c.ops)
        def output(V):
            return sum(s.q[v].astype(I)<<i for i,v in enumerate(V)).tolist()
        print(title,[(V,output(V))for V in items],flush=True)
        ver.append((title,s.q.copy(),idx))
    F,d,v=front_start(c);D=div1(c,d,v);see('root',F,v,D)
    F=saturate(c,F,D,v);see('pre',F,v,D)
    P=div2(c,D,v);see('P',F,v,P)
    U=h1(c,P);see('U',F,v,U)
    cfg=fit()
    r,f=mainstage(c,U,v,F,cfg);see('raw',F,v,r)
    undo=c.rev(c.ops[:]);endpoint(c,F,v,r,cfg);f()
    see('end',F,v,r)
    print('oracle',[z.tolist()for z in words(x,'root')],flush=True)
    for i in range(len(ver)-2,0,-1):
        a,b,j=ver[i-1];d,t,k=ver[i]
        rows=c.rev(c.ops[j:k]);s.run(rows)
        print(d,'to',a,'errors',[np.flatnonzero(s.q[:,g]^b[:,g]).tolist()for g in range(n)],'check',[(int(y),int(s.q[y,0]))for y in [28,27,26,24,5]],flush=True)
    print('recipe',len(undo))
if __name__=='__main__':inspect(sys.argv[1])
