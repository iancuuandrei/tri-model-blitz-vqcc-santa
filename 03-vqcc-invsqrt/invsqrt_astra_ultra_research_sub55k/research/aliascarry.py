# SPDX-License-Identifier: Apache-2.0
"""Stress the folded overflow interface independently, including previously
unreachable columns near the top end of the signed quotient."""
from common import *
def check(tag):
    sys.path.insert(0,str(BASE/'work'/tag))
    from core import Tape,K
    from folded import correction,low_words,h1
    H=correction()
    def get(f):
        c=Tape(36);c.variant='root'
        c.tag('FIVE');c.alloc(7);P=list(range(19))
        L=f(c,P)
        return c,L
    c,y=get(h1);d,(T,L,C)=get(low_words)
    out=[];acts=[];kept=0;bad_c=0
    for j in range(-262144,262144,65536):
        a=np.arange(j,j+65536,dtype=I)
        e=2*a+H[(a>>7)+2048];valid=(e<524288)&(e>=-524288)&((a^e)>=0)
        s=K.Sim(len(a),36)
        s.set_word(range(19),a&524287)
        s.run(c.ops)
        v=sum(s.q[w].astype(I)<<i for i,w in enumerate(y));v=(v+524288)%1048576-524288
        bad=(v!=e)&valid
        s=K.Sim(len(a),36);s.set_word(range(19),a&524287);s.run(d.ops)
        lo=sum(s.q[w].astype(I)<<i for i,w in enumerate(L+C))
        # Before the lift, C0 and C1 are the low two digits of C.
        cnt=(lo>>7)&3;check=(e>>8)-(a>>7)
        mis=cnt!=(check&3)
        kept+=int(valid.sum());bad_c+=int(np.sum(mis&valid))
        idx=np.flatnonzero(bad)
        print(j,len(idx),'low',int(np.sum(mis&valid)),a[idx[:9]],a[idx[-3:]],flush=True)
        for t in idx:out.append([int(w[t])for w in (a,e,v,lo,cnt,check,mis)])
    print('sample',out[:4],out[-4:])
    write('carryfull_'+tag,dict(valid=kept,full_low_mismatch=bad_c,count=len(out),sample=out[:30],last=out[-30:],tested=524288,layout=['P','model','emitted','low9','carry2','C','carryMismatch']))
if __name__=='__main__':check(sys.argv[1])
