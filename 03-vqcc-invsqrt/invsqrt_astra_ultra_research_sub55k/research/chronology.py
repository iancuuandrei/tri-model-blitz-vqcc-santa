# SPDX-License-Identifier: Apache-2.0
"""Record #69 logical adder interfaces from the generator, not a disassembly.
Compute GF(2) growth, and search for deferred phase identities on the legal image.
"""
from time_span import *
sys.path.insert(0,str(BASE/'r69'))
from build import make
from oracle import config
import core
from core import NW,K,ONE
from contextlib import contextmanager
from bisect import bisect_right,bisect_left
@contextmanager
def markers():
    meta={}
    def decorate(fn,kind):
        def wrap(c,src,tgt,cin=None,*args,**kwargs):
            key=-100-len(meta)
            stage=c.tags[-1][1]
            meta[key]=dict(stage=stage,kind=kind,src=list(src),tgt=list(tgt),cin=cin,free=len(c.free))
            c.ops.append(('CBEG',key))
            ans=fn(c,src,tgt,cin,*args,**kwargs)
            c.ops.append(('CEND',key))
            return ans
        return wrap
    old=NW.game_add,core.partial_bank,NW.fwd
    try:
        NW.game_add=decorate(old[0],'game')
        core.partial_bank=decorate(old[1],'partial')
        NW.fwd=decorate(old[2],'fwd')
        yield meta
    finally:
        NW.game_add,core.partial_bank,NW.fwd=old
def tagrows():
    with markers() as meta:
        c,d=make(config('root'))
    assert c.toffolis_exp()==1465.75
    rows=[]
    for i,op in enumerate(c.ops):
        if op[0] in ('CBEG','CEND') and op[1] in meta:
            if op[0]=='CBEG':meta[op[1]]['begin']=i+1
            else:
                r=meta[op[1]];r['end']=i;r['T']=c.toffolis_exp(c.ops[r['begin']:i])
                rows.append(r)
    for j,r in enumerate(rows):
        r['id']=j
    return c,rows
def rank(w):
    b=Lin(0)
    for x in w:b.add(x)
    return len(b.b)
class Wave:
    def __init__(self,x):
        self.x=x;self.n=len(x)
        c,self.rows=tagrows()
        self.one=M=(1<<len(x))-1
        self.last=ll=[pack(((x>>i)&1).astype(np.uint8)) for i in range(22)]+[0]*14
        self.tap=tap={r[k] for r in self.rows for k in ('begin','end')}
        self.c=c;self.live={};self.pivot={};self.ghosts={};self.choices={};self.keyshots={}
        self.snap=[]
        guarded=set()
        for i,o in enumerate(c.ops):
            g=o[0]
            if i in tap or g in ('CCX','CSWAP','ANDC','HMR','ANDE'):
                self.live[i]=ll[:]
                self.snap.append(i)
                self.pivot[i]=None
                self.choices[i]=guarded.copy()
            if g in ('CCX','ANDC','CSWAP'):
                _,a,b,w=o
                p=ll[a]&(ll[b]^(ll[w] if g=='CSWAP' else 0))
                ll[w]^=p
                if g=='CSWAP':ll[b]^=p
                self.pivot[i]=w
            elif g=='HMR':
                _,q,b=o;self.ghosts[i]=(b,ll[q]);ll[q]=0;self.pivot[i]=q
            elif g=='ANDE':
                _,a,b,w=o;assert ll[w]==ll[a]&ll[b]
                ll[w]=0;self.pivot[i]=w
            elif g=='CANDC':guarded.add(o[3])
            elif g=='CANDE':guarded.discard(o[3])
            elif g=='CX' and o[3] is None: ll[o[2]]^=ll[o[1]]
            elif g=='X' and o[2] is None: ll[o[1]]^=M
            elif g=='SWAP':ll[o[1]],ll[o[2]]=ll[o[2]],ll[o[1]]
        self.live[len(c.ops)]=ll[:];self.choices[len(c.ops)]=set();self.snap.append(len(c.ops))
        assert ll[22:]==[0]*14 and all(ll[i]==pack(((x>>i)&1).astype(np.uint8)) for i in range(22))
        for r in self.rows:
            a=self.live[r['begin']];b=self.live[r['end']]
            pre=rank(a+[M]);post=rank(b+[M]);both=rank(a+b+[M])
            r.update(in_rank=pre,out_rank=post,rank_gain=both-pre,reverse_gain=both-post)
    def carries(self,r):
        q=self.live[r['begin']];v=self.live[r['end']];M=self.one
        src=r['src'];tgt=r['tgt'];cin=r['cin']
        if any(isinstance(i,int) and i<0 for i in src):return {}
        def val(s):return M if s==ONE else 0 if s==None else q[s]
        a=val(cin);cs={}
        for i,t in enumerate(tgt):
            s=val(src[i]) if i<len(src) else 0
            c=q[t]^s^v[t]
            if c!=a:
                if i==len(tgt)-1:break
                return {}
            if i:cs[i]=c
            a=a^((a^s)&(a^q[t]))
        return cs
    def add_values(self,L,i,idx=None):
        w=self.live[i];bad=self.choices[i]
        for j in (range(36) if idx is None else [idx]):
            if j in bad or not w[j]:continue
            L.add(w[j],(i,j))
            for k in range(j if idx is None else 36):
                if k not in bad and k!=j and w[k]:L.add(w[k]&w[j],(i,j,k))
    def after(self,low,high,vec=False):
        L=Lin(self.n,vec);L.add(self.one,('one',))
        last=self.snap[bisect_left(self.snap,high)]
        self.add_values(L,last)
        out={}
        ends={r['end']:r for r in self.rows if low<=r['end']<=high}
        for i in reversed(self.snap):
            if i>high or i<low:continue
            w=self.pivot.get(i)
            if w is not None:self.add_values(L,i,w)
            if i not in ends:continue
            r=ends[i];cs=self.carries(r)
            if not cs:continue
            f={k:L.answer(v) for k,v in cs.items()}
            free={k:v for k,v in f.items() if v is not None}
            # To find linear combinations of ghosts that merge, reduce their
            # residues modulo the free span without polluting the next window.
            sub=Lin(self.n,True)
            deps=[]
            if not vec:
                for k,v in cs.items():
                    a=v;z=0
                    while a:
                        p=a.bit_length()
                        if p in L.b:a^=L.b[p];continue
                        if p in sub.b:
                            t,b=sub.b[p];a^=t;z^=b;continue
                        sub.b[p]=(a,z^(1<<k));break
                    if a==0 and z:deps.append([h for h in range(k) if (z>>h)&1]+[k])
            out[r['id']]=dict(span=len(L.b),length=len(cs),free=free,relations=deps)
        return out
def run():
    z=Wave(sample(12288))
    ids=[r['id'] for r in z.rows if r['kind']!='fwd']
    spans={}
    for i in range(0,len(ids),10):
        group=ids[i:i+10]
        n=group[0]
        lo=z.rows[n]['begin']
        hi=z.rows[min(group[-1]+4,len(z.rows)-1)]['end']
        d=z.after(lo,hi)
        for k in group:
            if k in d:spans[k]=d[k]
    for r in z.rows:
        i=r['id'];d=spans.get(i,{})
        print(i, r['stage'], r['kind'],len(r['tgt']),r['free'],r['T'],r['rank_gain'],r['reverse_gain'],d.get('span',''),','.join(map(str,d.get('free',{}))),d.get('relations',[]),flush=True)
    write('carry_inventory',dict(sample=len(z.x),sha_sample=digest(z.x.tobytes()),rows=z.rows,spans=spans))
if __name__=='__main__':run()
