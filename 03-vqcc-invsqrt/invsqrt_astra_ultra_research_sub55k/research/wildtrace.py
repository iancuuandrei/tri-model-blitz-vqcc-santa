# SPDX-License-Identifier: Apache-2.0
"""Search for delayed repairs on new netlists. Trace individual Boolean
outcomes. For large supports only the control, product and HMR cuts matter."""
from time_span import *
def fromlines(lines):
    out=[]
    for i,line in enumerate(lines):
        t=line.split();p=t[0]
        q=[int(v[1:]) for v in t if v.startswith('q')]
        b=int(t[-1][1:])if 'if' in t else None
        h=int(t[2][1:])if p=='HMR' else int(t[1][1:])if p in ('BIT_STORE0','BIT_INVERT')else None
        out.append((p,b,h,q))
    return out
class History(Trace):
    def __init__(self,P,x,active=(),at=()):
        self.x=x;self.n=len(x);self.lines=P
        self.one=M=(1<<len(x))-1
        self.last=a=[pack((x>>j)&1)for j in range(22)]+[0]*14
        self.states={};self.hm={};self.ghosts={};self.gates={};self.nonlin=[]
        self.pay={};self.active=[];self.lastshot={}
        original=a[:];B=[0]*4096;st=[]
        for i,(p,b,h,q) in enumerate(P):
            if i in at:self.states[i]=a[:]
            if p=='PUSH_CONDITION':
                st.append((b,B[b]));continue
            if p=='POP_CONDITION':st.pop();continue
            if p in ('CCX','CCZ'):
                for j in ([b] if b!=None else [])+[m for m,x in st]:
                    self.ghosts[j]=True
                    self.pay.setdefault(j,[]).append(i)
            if (b is not None and not B[b])or (st and not all(s for m,s in st)):continue
            self.active.append(i)
            if p in ('HMR','CCX','CSWAP'):
                self.states[i]=a[:];self.nonlin.append(i);self.gates[i]=p,q
            if p=='HMR':
                self.hm[i]=(h,a[q[0]]);a[q[0]]=0;B[h]=int(h in active)
            elif p=='BIT_STORE0':B[h]=0
            elif p=='BIT_INVERT':B[h]^=1
            elif p=='X':a[q[0]]^=M
            elif p=='CX':a[q[1]]^=a[q[0]]
            elif p=='CCX':a[q[2]]^=a[q[0]]&a[q[1]]
            elif p=='SWAP':a[q[0]],a[q[1]]=a[q[1]],a[q[0]]
            elif p=='CSWAP':
                u=a[q[0]]&(a[q[1]]^a[q[2]])
                a[q[1]]^=u;a[q[2]]^=u
        assert original==a
        self.tx={i:b for i,(b,v) in self.hm.items() if b in self.ghosts}
        self.states[len(P)]=a[:]
def go(tag='key11'):
    f=BASE/f'work/{tag}/output/invsqrt.kmx'
    lines=f.read_text().splitlines();P=fromlines(lines)
    ends=list(range(8400,len(P)-400,1650))+[len(P)]
    x=sample(12544);history=History(P,x,at=set(ends));data={}
    for i,e in enumerate(ends):
        s=max(0,e-2980)
        q=history.snapshots(s,e)
        ok=[j for j in q if q[j]['free']]
        if not ok:continue
        z=history.snapshots(s,e,True)
        for j in ok:
            b=history.tx[j];t=z[j]['terms']
            h=dict(bit=b,terms=t,length=len(t),end=e,uses=history.pay[b])
            if j not in data or data[j]['length']>len(t):data[j]=h
    print(tag,'pass',[(j,z['bit'],z['length'])for j,z in data.items()],flush=True)
    write(f'wildtrace_{tag}',dict(tag=tag,digest=sha(f),chain=data,sample=len(x),milestones=ends))
if __name__=='__main__':go(*sys.argv[1:])
