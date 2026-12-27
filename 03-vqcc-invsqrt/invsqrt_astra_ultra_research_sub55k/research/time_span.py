# SPDX-License-Identifier: Apache-2.0
"""Search for later free sign repairs. Each witness obstruction only uses actual legal x.
At a fixed transcript the linear span of Z/CZ is invariant under invertible affine gates.
Track it backwards, adjoining monomials introduced by nonlinear operations or by undoing HMR.
"""
from common import *
from collections import Counter,defaultdict
def source(tag='r69'):
    return (BASE/tag/'output/invsqrt.kmx').read_text(encoding='ascii').splitlines()
def pack(a):return int.from_bytes(np.packbits(a,bitorder='little'),'little')
def sample(n,seed=88642):
    n0=min(512,n//5)
    x=np.r_[np.arange(1,n0+1),np.random.default_rng(seed).integers(n0+1,N+1,n-n0)]
    x[-15:]=[521286,1048576,1048575,1048577,2097152,2097153,2097151,262143,262144,262145,3133452,940782,521287,521285,3133451]
    return x
class Lin:
    def __init__(self,n,vec=False):
        self.b={};self.vec=vec;self.columns=[];self.n=n
    def add(self,x,ex=None,solve=False):
        if not x:return 0
        if not self.vec:
            while x:
                k=x.bit_length();y=self.b.get(k)
                if y is None:
                    if not solve:self.b[k]=x
                    return None
                x^=y
            return 0
        r=0
        while x:
            k=x.bit_length();t=self.b.get(k)
            if t is None:
                if not solve:
                    self.b[k]=(x,r^(1<<len(self.columns)))
                    self.columns.append(ex)
                return None
            x^=t[0];r^=t[1]
        return r
    def answer(self,x):
        r=self.add(x,solve=True)
        if r is not None:return [self.columns[k] for k in range(r.bit_length()) if r>>k&1]
class Trace:
    def __init__(self,lines,x,at=None):
        self.x=x;self.n=len(x);self.lines=lines
        self.one=M=(1<<len(x))-1
        self.last=ll=[pack(((x>>i)&1).astype(np.uint8)) for i in range(22)]+[0]*14
        self.states={};self.hm={};self.ghosts={};self.gates={};self.nonlin=[]
        for i,s in enumerate(lines):
            tok=s.split(); op=tok[0];a=[int(w[1:]) for w in tok[1:] if w.startswith('q')]
            if at is not None and i in at:self.states[i]=ll[:]
            if 'if' in tok:
                if op in ('CCX','CCZ','PUSH_CONDITION'):self.ghosts[int(tok[-1][1:])]=True
                continue
            if op=='X':ll[a[0]]^=M
            elif op=='CX':ll[a[1]]^=ll[a[0]]
            elif op=='SWAP':ll[a[0]],ll[a[1]]=ll[a[1]],ll[a[0]]
            elif op in ('CCX','CSWAP','HMR'):
                self.states[i]=ll[:]
                self.nonlin.append(i)
                if op=='HMR':
                    bit=int(tok[2][1:]);self.hm[i]=(bit,ll[a[0]])
                    ll[a[0]]=0
                elif op=='CCX':ll[a[2]]^=ll[a[0]]&ll[a[1]]
                else:
                    t=ll[a[0]]&(ll[a[1]]^ll[a[2]]);ll[a[1]]^=t;ll[a[2]]^=t
                self.gates[i]=op,a
        assert ll[22:]==[0]*14 and all(ll[i]==pack(((x>>i)&1).astype(np.uint8)) for i in range(22))
        self.tx={i:b for i,(b,v) in self.hm.items() if b in self.ghosts}
        self.states[len(lines)]=ll[:]
    def snapshots(self,start,end,vec=False):
        lin=Lin(self.n,vec);lin.add(self.one,('one',))
        out={}
        def gen(i,p=None):
            ll=self.states[i]
            for a,x in enumerate(ll):
                if not x or (p is not None and p!=a):continue
                lin.add(x,(i,a))
                for b in range(36 if p is not None else a):
                    if b!=a and ll[b]:lin.add(x&ll[b],(i,a,b))
        gen(end)
        for i in reversed(self.nonlin):
            if i>=end or i<start: continue
            if i in self.tx:
                val=self.hm[i][1]
                obs=lin.answer(val)
                out[i]=dict(bit=self.tx[i],rank=len(lin.b),free=obs is not None,terms=obs)
            op,t=self.gates[i]
            gen(i,t[-1])
            # For a Fredkin both outputs change by the same product and
            # their parity survives. One newly added pivot suffices.
        print(start,end,'rank',len(lin.b),'ghosts',len(out),'hits',[i for i in out if out[i]['free']],flush=True)
        return out
def go():
    seed=88642; size=9216
    x=sample(size,seed)
    segs=[(8080,10600),(10600,12850),(12850,15050),(15050,17600),(17600,20050)]
    L=source();b=Trace(L,x,{s[1] for s in segs})
    out={}
    for s,e in segs:
        t=b.snapshots(s,e)
        if any(m['free'] for m in t.values()): t=b.snapshots(s,e,True)
        out[f'{s}-{e}']=t
    write('phase_span',dict(code=digest(('\n'.join(L)+'\n').encode()),seed=seed,N=size,x_sha256=digest(x.tobytes()),windows=out))
if __name__=='__main__': go()
