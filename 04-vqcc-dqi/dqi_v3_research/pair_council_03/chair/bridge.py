# SPDX-License-Identifier: Apache-2.0
"""Real gates with an explicit input contract. No coefficient-preparation charge included."""
from dual import base,sha,np,run,inputs,cross
import json,sys
from check import pack,terms,directed,vmul
from boolean import mul
from retain import Retain, N,T,Z,W,H,B6,B12,D6,c,split,eval_form
from collections import Counter

def normbit():
    # One component of alpha^2 + alpha beta + C beta^2 decomposed by coordinates of alpha.
    U,V=map(list,zip(*(split(v,c,64) for v in B12)))
    p=[(a,b,1) for a,b,y in N if not b and y&1]
    for j,e in enumerate(B6):
        a=sum(((D6[u]>>j)&1)<<i for i,u in enumerate(U))
        b=sum((D6[mul(e,v)]&1)<<i for i,v in enumerate(V))
        assert a and b and a!=b
        p.append((a,b,1))
    for x in range(4096):assert eval_form(p,x)==(eval_form(N,x)&1)
    return p
N1=normbit()

class Narrow(Retain):
    # Local simulator addresses 0..47 active, 48..83 available, 84 deliberately idle.
    def alloc(self,n=1):
        assert len(self.free)>n
        return super().alloc(n)
    def scale(self,d,targets,divide,ctrl=None,shifts=None):
        def low(n):
            t=self.form(T,n,3)
            return t,self.form(Z,t,3)
        def undo(n,t,z):
            self.form(Z,t,3,z);self.form(T,n,3,t)
        if shifts is None:shifts=[0]*len(targets)
        narrow=len(self.free)==36 # one coherent selector already live
        n=self.form(N,d,6)
        t,z=low(n);w=self.form(W,n+z,6)
        undo(n,t,z);h=self.form(H,d+w,12)
        if narrow:self.form(N1,d,1,erase=[n[0]])
        # Each shift is Frobenius, so h^(2^i) is inverse to d^(2^i) off zero.
        zm=self.one if ctrl is None else self.v[ctrl]
        for j in d:zm&=self.one^self.v[j]
        for v,i in zip(targets,shifts,strict=True):
            assert all(not (self.v[j]&zm) for j in v)
            first=h if divide else d
            temp=self.product(first,i,v,0)
            self.swap(v,temp,ctrl)
            if ctrl is not None:self.swap(d,h,ctrl)
            payer=first if ctrl is not None else (d if divide else h)
            self.product(payer,i,v,0,erase=temp)
            if ctrl is not None:self.swap(d,h,ctrl)
        if narrow:
            # form(k=1) in the inherited emitter expects a vector, so form into zero by hand
            from retain import pivots
            q=self.alloc();n[0]=q
            for a,b,y in N1:
                assert y==1
                i,j,seq=pivots(a,b)
                for l,r in seq:self.cx(d[l],d[r])
                if j is None:self.cx(d[i],q)
                else:self.ccx(d[i],d[j],q)
                for l,r in reversed(seq):self.cx(d[l],d[r])
        self.form(H,d+w,12,h)
        t,z=low(n);self.form(W,n+z,6,w)
        undo(n,t,z);self.form(N,d,6,n)
    def data(self):return [[self.v[j] for j in word] for word in self.words]
    def finish(self):
        r=self.result()
        assert r['Q']<=876
        return self.data(),r

def strip(block,buf,n,part):
    # block is arbitrary (possibly dirty) tail. buf is seven existing words of the 66.
    m=Narrow(block,n,terms)
    assert len(m.v)==85
    for v in buf:m.v.extend(v)
    src=[list(range(i,i+12)) for i in range(85,169,12)]
    R=src[:4];D=src[4:];t=m.words
    h=[R[0],m.alloc(12),m.alloc(12)]
    m.add(R[0],t[0])
    for i in (1,2,3):
        q=h[i] if i<3 else t[i]
        m.add(R[i],q)
        for j in range(1,i+1):m.product(D[j-1],0,h[i-j],0,target=q)
        if i<3:m.add(q,t[i])
    # Pay each measured bit against every live factor, after removing the linear summand.
    # Split off all but one product by a zero-cost conditional phase for each binary term.
    for i in (2,1):
        m.add(R[i],h[i])
        if i==1:
            m.product(D[0],0,h[0],0,erase=h[1])
        else:
            from boolean import bits
            for bit in range(12):
                m.measure(h[2][bit])
                for a,b in [(D[0],h[1]),(D[1],h[0])]:
                    for form,mask in terms:
                        if not ((mask>>bit)&1):continue
                        L=bits(form);prep=[(v[j],v[L[0]]) for v in (a,b) for j in L[1:]]
                        for x,y in prep:m.cx(x,y)
                        m.pay(a[L[0]],b[L[0]])
                        for x,y in reversed(prep):m.cx(x,y)
                m.finish_measure()
    assert [[m.v[i] for i in w] for w in src]==buf
    m.stage("four residual moments XOR")
    out,r=m.finish();assert r['T']==252 and r['Q']==864
    part.append(r)
    return out

def convert(block,n,part,reverse):
    def rescale(m):
        b,v,a,u=m.words
        for x,y in ((a,u),(b,v)):
            m.scale(x,[y,y],not reverse,shifts=(1,6))
        m.stage("multiply or divide by position^66")
    def update(m):
        x,y,a,u=m.words
        def add():
            m.add(u,x);m.product(a,0,u,0,target=y)
        if reverse:m.swap(x,y)
        else:add()
        m.scale(x,[y],not reverse)
        if reverse:add()
        else:m.swap(x,y)
        m.stage("remove or restore first pair and E1")
    if reverse:
        m=Narrow(block,n,terms)
        rescale(m);update(m)
        block,r=m.finish();part.append(r)
    m=Narrow(block,n,terms)
    block,r=m.solve(reverse);part.append(r)
    assert r['Q']==876
    if not reverse:
        m=Narrow(block,n,terms)
        update(m);rescale(m)
        block,r=m.finish();part.append(r)
    return block

def forward(block,buf,n,part):return convert(strip(block,buf,n,part),n,part,False)
def backward(block,buf,n,part):return strip(convert(block,n,part,True),buf,n,part)
def combine(parts):
    op=Counter()
    for r in parts:op.update(r["ops"])
    return dict(T=op['CCX']+op['CSWAP'],peak_Q=max(z['Q'] for z in parts),ops=dict(op),pieces=parts)
def pair_tests():
    # Component-only cases, including all 4095 nonzero possible equal scaled amplitudes.
    p=directed();n=len(p)
    a=p[:,:2];f=p[:,2:].copy()
    syn=np.zeros((n,4),dtype=np.uint16)
    for i in range(4):
        syn[:,i]=f[:,0]^f[:,1];f=vmul(f,a)
    # Avoid a costly per-exponent reference in large runs.
    exp=np.ones_like(a)
    for bit in bin(4095-66)[2:]:
        exp=vmul(exp,exp)
        if bit=='1':exp=vmul(exp,a)
    initial=vmul(p[:,2:],exp)
    actual=pack(np.column_stack([a[:,1],initial[:,1],a[:,0],initial[:,0]]))
    assert convert(pack(syn),n,[],False)==actual
    assert convert(actual,n,[],True)==pack(syn)
    return n
def main():
    fast="--fast" in sys.argv
    if fast:
        from dual import directed as vectors
        x=vectors()
        import ctypes as C
        f=C.CDLL(str(base/"tmp"/"dual.dll")).dual
        f.argtypes=[C.c_int]+[C.c_void_p]*6;f.restype=C.c_int
        top=np.empty((len(x),7),dtype=np.uint16);nxt=np.empty((len(x),4),dtype=np.uint16)
        S=np.empty_like(x);z=np.empty_like(x);row=np.zeros(20,np.int64)
        assert f(len(x),*(a.ctypes.data for a in [x,top,nxt,S,z,row]))==0
    else:
        x=inputs();top,nxt,S,z,_=run(x)
        cross(x,nxt,S,z)
        ref=json.loads((base/"receipts"/"dual.json").read_text())["VERIFIED"]["all_words_sha256"]
        assert {k:sha(a) for k,a in dict(pairs=x,s=S,joint=z,residual_next4=nxt,top7=top).items()}==ref
    n=len(x)
    buf=pack(top);block=pack(S[:,66:]);goal=pack(z[:,66:])
    probe=strip(block,buf,n,[])
    assert probe==pack(nxt^S[:,66:])
    a=[];b=[]
    after=forward(block,buf,n,a)
    assert after==goal and buf==pack(top)
    before=backward(after,buf,n,b)
    assert before==block and buf==pack(top)
    f,r=combine(a),combine(b)
    print("VERIFIED",n,[(t["T"],t["peak_Q"],t["ops"]["HMR"]) for t in (f,r)],flush=True)
    if fast:return
    extra=pair_tests()
    assert f["T"]==r["T"] and f["peak_Q"]==r["peak_Q"]==876
    reg={"VERIFIED":{"scope":"66-word state encodes padded residual D,R. Top 7 within state. No price for preparing this state or converting to residual moments. Only S66..69 exchanged with b,v,a,u.",
        "same_weighted_n":102400,"common_directed":40,"new_directed":114,"E2_rescaling_only_extra":extra,
        "pair_sha256":sha(x[:102440]),"top7_sha256":sha(top),"input_suffix_sha256":sha(S[:,66:]),
        "norm_bit_verified":4096,"value_errors":0,"phase_coefficient_errors":0,
        "weighted_HMR_coefficients":(f["ops"]["HMR"]+r["ops"]["HMR"])*102400,
        "joint_both_senses_T":f["T"]+r["T"],"forward":f,"reverse":r}}
    (base/"receipts"/"bridge.json").write_text(json.dumps(reg,indent=2)+"\n",encoding="utf-8")
    print("VERIFIED extended E2",extra,flush=True)
if __name__=="__main__":main()
