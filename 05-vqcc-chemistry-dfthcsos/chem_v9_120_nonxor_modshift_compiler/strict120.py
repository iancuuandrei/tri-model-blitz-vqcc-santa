# SPDX-License-Identifier: Apache-2.0
"""Strict arbitrary-word loader for two genuinely unequal modular shifts.
Low/high split 5|6. Keep just the b-1 active carry-source bits of one lane.
All AND targets and base copies are measured with exact quadratic corrections.
"""
from modshift_compile import *
from banks import anf
from native import dot
from matrix120 import core_fixture

def monomials(e,lo,n,stack):
    masks=[ONE]
    for j in range(1,n):
        if j.bit_count()==1:v=1<<(lo+j.bit_length()-1)
        else:
            k=j&-j
            u,v=masks[k],masks[j^k]
            t=e.scratch(u,v,'monomials')
            stack.append((t,u,v))
            v=1<<t
        masks.append(v)
    return masks
def high_form(values,M):
    return dot(sum(int(v)<<i for i,v in enumerate(anf(values))),M)
def scratch_column(e,col,L,H):
    """Write a Boolean table on a prefix of the 11-bit address space.
    Pair L_i*H_i + L_j*H_j with one product plus pure high and low terms.
    Return the original ANF for exact HMR uncomputation later."""
    data=np.zeros((len(H)*32,),dtype=np.uint8)
    data[:len(col)]=col
    Z=data.reshape(-1,32).copy()
    for m in (1,2,4,8,16):
        ix=np.arange(32)
        ix=ix[ix&m!=0]
        Z[:,ix]^=Z[:,ix^m]
    W=[high_form(row,H) for row in Z.T]
    phases=[]
    for i,mask in enumerate(W):
        for j in each(mask):phases.append(tuple(q for q in (L[i].bit_length()-1,j) if q!=128))
    t=e.alloc()
    lin=W[0]
    for i in range(1,32,2):
        j=i+1
        if j==32:
            e.gate(L[i],W[i],1<<t,'B_load')
        else:
            e.gate(L[i]^W[j],L[j]^W[i],1<<t,'B_load')
            lin^=L[i|j]^high_form(Z[:,i]&Z[:,j],H)
    e.ops+=linear(lin,t)
    return t,phases

def carry_stage(e,B,a,b,L,H):
    """z ^= alpha ^ (carry vector of B + alpha). B itself comes from the core."""
    ah=np.zeros((len(H)*2,5),dtype='u1')
    ah[:len(a)]=a
    if len(ah)>len(a):ah[-1]=ah[-2]
    def forms(j,i):
        x=(ah[:,j]>>i)&1
        return high_form(x[::2],H),high_form(x[::2]^x[1::2],H)
    def materialize(j,i):
        u,v=forms(j,i)
        if v==0:return u,None
        if v==ONE:return u^(1<<4),None
        t=e.scratch(1<<4,v,'alpha')
        return u^(1<<t),(t,1<<4,v)
    for j in range(5):
        history=[]
        c0=0
        base=18+7*j-b
        for i in range(b-1):
            t,phases=scratch_column(e,(B[:,j]>>(7-b+i))&1,L,H)
            u,temp=materialize(j,i)
            e.ops+=linear(u^c0,base+i)
            w=e.scratch((1<<t)^c0,u^c0,'carry')
            history.append((w,t,phases,i,c0))
            c0^=1<<w
            if temp:e.undo(*temp)
        u,v=forms(j,b-1)
        e.ops+=linear(u^c0,base+b-1)
        e.gate(1<<4,v,1<<(base+b-1),'alpha')
        for w,t,phases,i,c0 in reversed(history):
            u,temp=materialize(j,i)
            e.undo(w,(1<<t)^c0,u^c0)
            if temp:e.undo(*temp)
            e.measure(t,phases)
def strict_transition(core,X,Y,prev_a,next_a,b):
    A=len(X)
    assert X.shape==Y.shape==(A,5)
    e=Emit()
    stack=[]
    L=monomials(e,0,32,stack)
    H=monomials(e,5,(A+31)//32,stack)
    for B,a in ((X,prev_a),(Y,next_a)):
        if a.any():carry_stage(e,B,a,b,L,H)
    for u,v,w in reversed(stack):e.undo(u,v,w)
    assert len(e.free)==82
    return join(core,e.ops),dict(core=sum(o[0]=='CCX' for o in core),**e.stats)
def run(A,b,mode,ops,x,y):
    prev=alpha(A,b,mode,120)
    nxt=alpha(A,b,mode,603)
    p=shift(x,prev,b)
    q=shift(y,nxt,b)
    assert not np.array_equal(prev,nxt)
    output,meta=strict_transition(ops,x,y,prev,nxt,b)
    raw=kc.encode_kmb(output)
    save(f'strict/A{A}_{mode}_b{b}.kmb',raw,p,q,'strict',13120+b+A,
         components=meta,prev_a_sha256=digest(prev),next_a_sha256=digest(nxt),b=b,alpha_mode=mode,K=64,r=16)
    assert sum(meta.values())==sum(o[0]=='CCX' for o in output)
if __name__=='__main__':
    os.environ['COUNT_LIVE']='0'
    for A in (1501,1588):
        core,x,y,_=core_fixture(A,64,16)
        for b,mode in itertools.product((3,4,7),('affine','perbank')):
            run(A,b,mode,core,x,y)
            gc.collect()
