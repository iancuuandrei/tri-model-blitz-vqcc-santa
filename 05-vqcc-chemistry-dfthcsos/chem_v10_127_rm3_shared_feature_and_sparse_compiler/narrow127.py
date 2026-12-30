# SPDX-License-Identifier: Apache-2.0
"""Paired writes with a sliding GF(2) basis over five bank labels and two class bits."""
from emit127 import *
from features127 import mobius,rank
from functools import lru_cache
def lowbasis(e,n,start,size,kind,clean):
    mons={1<<i:start+i for i in range(n)}
    for m in range(1,size):
        if m not in mons:
            u=mons[m&-m];v=mons[m^(m&-m)]
            t=e.feature(u,v,kind)
            mons[m]=t
            clean.append((t,u,v))
    return mons
def cleanall(e,clean):
    for rec in reversed(clean):e.release(*rec)
def maskof(code,lookup):
    return sum(1<<lookup[i] for i in each(code))
@lru_cache(maxsize=16384)
def anf32(v):
    assert 0<=v<1<<32
    for s,mask in zip([1,2,4,8,16],[0x55555555,0x33333333,0x0f0f0f0f,0x00ff00ff,0xffff]):v^=(v&mask)<<s
    return v
def split(v):
    # ANF in the two high class bits. Extrapolate missing classes to avoid artificial differences.
    a,b,c,d=[v>>(32*i)&0xffffffff for i in range(4)]
    y=a^b;z=a^c
    tag=((y^(0xffffffff*(y&1)))>>1)|(((z^(0xffffffff*(z&1)))>>1)<<31)
    return tag,anf32(a),y&1,z&1,anf32(a^b^c^d)&15
def simplify(v,H):
    # For 94 banks the last two z labels can be chosen to keep the corresponding tag bits zero.
    a=v&0xffffffff
    if H<96:
        z=(a^v>>64)&1
        for i in range(H-64,32):
            if (a>>i&1)^z:v|=1<<(64+i)
    return v
def minspan(seq):
    # Row basis of the bit-by-event matrix. Track the dual change on physical XOR functions.
    cols={}
    for i,x in enumerate(seq):
        for j in each(x):cols[j]=cols.get(j,0)|(1<<i)
    rows=[[val,1<<j] for j,val in cols.items()]
    rows.sort()
    # Pivot from left. When row t changes by row p, dual p changes by dual t.
    leaders={}
    for k,(v,u) in enumerate(rows):
        while v:
            lead=v&-v
            if lead not in leaders:leaders[lead]=k;break
            prev=leaders[lead]
            v^=rows[prev][0];rows[prev][1]^=rows[k][1]
        rows[k][0]=v
    # Eliminate equal trailing positions using later-leading rows.
    ends={}
    for head,k in reversed(sorted(leaders.items())):
        v=rows[k][0]
        while v.bit_length() in ends:
            prev=ends[v.bit_length()]
            v^=rows[prev][0];rows[prev][1]^=rows[k][1]
        ends[v.bit_length()]=k
        rows[k][0]=v
    return [(v,x) for v,x in rows if v]
def schedule(tags,steps,cap):
    # Each step is consumed atomically. Use a single block if possible. Otherwise use greedy longest legal prefixes.
    sizes=[len(x) for x in steps]
    loc=[i for i,n in enumerate(sizes) for _ in range(n)]
    idx=np.cumsum([0]+sizes).tolist()
    def trial(l,r):
        offset=idx[l];basis=minspan(tags[offset:idx[r]])
        delta=[0]*(r+1);records=[]
        for v,x in basis:
            i=loc[offset+(v&-v).bit_length()-1];j=loc[offset+v.bit_length()-1]
            delta[i]+=1;delta[j+1]-=1
            records.append((i,j,v<<offset,x))
        return max(np.cumsum(delta))<=cap,records
    rows=[];l=0
    while l<len(steps):
        ok,b=trial(l,len(steps))
        if ok:rows+=b;break
        lo=l+1;hi=len(steps)
        while hi-lo>1:
            mid=(lo+hi)//2
            if trial(l,mid)[0]:lo=mid
            else:hi=mid
        ok,b=trial(l,lo);assert ok
        rows+=b;l=lo
    control=[0]*len(tags)
    for i,(_,_,v,t) in enumerate(rows):
        for bit in each(v):control[bit]|=1<<i
    assert [lin([v[3] for v in rows],x) for x in control]==tags
    return rows,control
class Sliding:
    def __init__(self,e,H,clean):
        self.e=e;self.H=H
        self.labels=lowbasis(e,5,4,32,'labels',clean)
        self.joint={}
        if H>96:
            self.joint[0]=e.feature(9,10,'joint');clean.append((self.joint[0],9,10))
            for j in range(1,H-96):
                self.joint[j]=e.feature(self.joint[0],self.labels[j],'joint')
                clean.append((self.joint[j],self.joint[0],self.labels[j]))
    def adjust(self,v):return maskof(anf32(v),self.labels)
    def toggle(self,key,t=None):
        # q9,q10 carry y,z. Tag contains B,C on nonzero labels.
        e=self.e
        B=(key&((1<<31)-1))<<1;C=(key>>31)<<1
        x=self.adjust(C);z=self.adjust(B)
        correction=self.adjust(B&C)
        if self.joint:correction|=1<<self.joint[0]
        if t is not None:e.add(correction,t)
        e.add(x,9);e.add(z,10)
        if t is None:
            t=e.feature(9,10,'stream')
            e.add(z,10);e.add(x,9)
            e.add(correction,t)
            return t
        e.release(t,9,10);e.add(z,10);e.add(x,9)
    def decode(self,part):
        _,val,b,c,j=part
        return maskof(val,self.labels)|(b<<9)|(c<<10)|(maskof(j,self.joint) if self.joint else 0)
def writes(w,active,p):
    m=1<<p;H=(len(w)+m-1)//m
    z=np.pad(w,((0,m*H-len(w)),(0,0))).reshape(H,m,-1).transpose(1,0,2)
    poly=mobius(z^z[0])
    plan=[]
    for j,b in active:
        hs=[pack((poly[i,:,j]>>b)&1) for i in range(m)]
        f=pack(z[0,:,j]>>b&1)
        if p==4:
            hs=[simplify(t,H) for t in hs];f=simplify(f,H)
        # Factoring the constant h=0 slice makes all controls nonconstant-free.
        const=f&1;f^=const*((1<<(128 if p==4 else H))-1)
        corrections=0
        for i in range(1,m):
            if hs[i]&1:
                hs[i]^=(1<<(128 if p==4 else H))-1
                corrections^=1<<i
        target=11+7*j+b
        for i in range(1,m-1,2):
            l=i;t=i+1
            f^=hs[l]&hs[t];corrections^=1<<(l|t)
            plan.append((target,[l,t],[hs[t],hs[l]],0,0))
        plan.append((target,[m-1],[hs[m-1]],0,0))
        if p==4:f=simplify(f&((1<<H)-1),H)
        plan.append((target,[],[f],corrections,const))
    return plan,H
def circuit(w,active,p):
    e=Emit(w.shape[1]);plan,H=writes(w,active,p)
    clean=[];low=lowbasis(e,p,0,1<<p,'low',clean)
    if p==4:
        s=Sliding(e,H,clean)
        pieces=[split(v) for _,_,vs,_,_ in plan for v in vs]
        tags=[x[0] for x in pieces]
        rows,ctrl=schedule(tags,[x[2] for x in plan],len(e.free))
        first={};last={}
        for i,(l,r,_,x) in enumerate(rows):
            first.setdefault(l,[]).append((i,x));last.setdefault(r,[]).append((i,x))
        live={}
    else:
        high=lowbasis(e,6,5,H,'high',clean)
    ix=0
    for step,(target,L,V,fix,const) in enumerate(plan):
        if p==4:
            for i,key in first.get(step,[]):live[i]=s.toggle(key)
            wires=[s.decode(pieces[ix+i])^maskof(ctrl[ix+i],live) for i in range(len(V))]
            ix+=len(V)
        else:
            wires=[]
            for v in V:
                vec=np.array([v>>k&1 for k in range(H)],'u1')
                wires.append(maskof(pack(mobius(vec)),high))
        if len(L)==2:
            u,v=[low[l] for l in L]
            e.add(wires[0],u);e.add(wires[1],v);e.ccx(u,v,target,'writes')
            e.add(wires[1],v);e.add(wires[0],u)
        elif L:
            if wires[0]:
                u=next(each(wires[0]));mask=wires[0]^(1<<u)
                e.add(mask,u);e.ccx(u,low[L[0]],target,'writes');e.add(mask,u)
        else:
            if const:e.x(target)
            e.add(wires[0]^maskof(fix,low),target)
        if p==4:
            for i,key in last.get(step,[]):s.toggle(key,live.pop(i))
    cleanall(e,clean)
    return e
def sample(a,j,r):
    assert r<=6*j
    base=load(a)['angle_words'][:,:j].astype('u1')
    active=[(i%j,5-i//j) for i in range(r)]
    w=np.zeros_like(base)
    for i,b in active:w[:,i]|=base[:,i]&(1<<b)
    return w,active
def mixed_rank(w,m):
    ix=np.arange(len(w))
    g=w^w[ix%m]^w[ix//m*m]^w[0]
    return rank([int.from_bytes(row.tobytes(),'little') for row in g])
def choose(w,active):
    candidates=[circuit(w,active,p) for p in (4,5)]
    return min(zip([4,5],candidates),key=lambda x:sum(x[1].count.values()))
def narrow(a,j,r):
    w,active=sample(a,j,r)
    p,e=choose(w,active)
    assert mixed_rank(w,16)==r
    return verify(f'n_{a}_{j}_{r:02}',e,w,dict(r=r,split=p,active=active,rank8=mixed_rank(w,8),rank16=mixed_rank(w,16)),shots=16)
if __name__=='__main__':
    for a in (1588,1501):
        for j in ([2,5,4,3] if a==1588 else [5,4,3]):
            ranks=[6,7,8,12] if j==2 else sorted({6,8,10,12,15,18,2*j,3*j,4*j,6*j}|(set(range(1,11)) if a==1588 else set()))
            for r in ranks:narrow(a,j,r)
