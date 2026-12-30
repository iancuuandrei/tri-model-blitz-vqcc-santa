# SPDX-License-Identifier: Apache-2.0
"""Exact legal changes of quantized words for the six-feature and three-quad branches.
All coordinates here are POST-gauge six-bit payloads, with sign extension for angle costs.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from v7_tools80 import low_features,quad_indices,check_syndromes,modes,gf_rank

BIN=np.arange(64,dtype=np.int32)
VAL=(BIN^32)-32
EXT=(VAL%128).astype('u1')
F=low_features()
FUNCTIONS=(((np.arange(128)[:,None]>>np.arange(7))&1)@np.column_stack((np.ones(16,int),F)).T%2).astype('u1')
assert len(np.unique(FUNCTIONS,axis=0))==128
def split_rank(m):
    return [m//5+int(i<m%5) for i in [0,2,4,1,3]]
def permutations(cost,block=127):
    n=len(cost)
    order=[]
    for i in [0,*range(76,n,block)]:
        size=76 if i==0 else block
        order.extend(i+linear_sum_assignment(cost[i:i+size,:size].T)[1])
    order=np.array(order)
    assert np.array_equal(np.sort(order),np.arange(n))
    assert np.all(order[:76]<76) and np.all((order[76:]-76)//block==np.arange(n-76)//block)
    return order
def word_cost(z,h,g=None):
    v=VAL-z[...,None]
    a=h[...,None]*v*v
    if g is not None:a+=g[...,None]*v
    return a
def delta_costs(z,h,g=None):
    # For each possible XOR, price all 64 choices of the preceding full word.
    n=len(z);C=np.zeros((n,5,64));A=np.zeros_like(C,dtype='u1')
    for j in range(5):
        a,b=65+j,70+j
        ca=word_cost(z[:,a],h[:,a],g[:,a] if g is not None else None)
        cb=word_cost(z[:,b],h[:,b],g[:,b] if g is not None else None)
        for k in range(0,n,96):
            s=slice(k,k+96)
            x=ca[s,None,:]+cb[s][:,BIN[:,None]^BIN]
            A[s,j]=x.argmin(2);C[s,j]=x.min(2)
    return C,A
def lookup(A,d):
    return A[np.arange(len(A))[:,None],np.arange(d.shape[1]),d]
def delta_words(x,A,d):
    y=x.copy()
    b=lookup(A,d)
    y[:,65:70]=EXT[b];y[:,70:75]=EXT[b^d]
    return y
def cost_index(C,d):
    return C[np.arange(len(C))[:,None],d]
def feature_best(delta):
    vals=delta@FUNCTIONS.T
    return FUNCTIONS[vals.argmin(1)]

def six_lane(cost,width,initial=None,rounds=4,fit_fan=True):
    # Each lane has width independent (systematic high) bits, then learned parity bits.
    # Fan bits are fitted jointly with a free intercept per bank at the WORD loss.
    n=len(cost)
    C=np.pad(cost,((0,-n%16),(0,0))).reshape(-1,16,64)
    H=len(C);r=6-width;offsets=np.arange(H*16).reshape(H,16)
    def loss(d):return C.reshape(-1,64)[offsets,d]
    if initial is None:
        d=np.zeros((H,16),'u1')
        for b in range(5,-1,-1):
            on=(BIN>>b)&1
            delta=C[:,:,on==1].min(2)-C[:,:,on==0].min(2)
            move=feature_best(delta) if b>=r else (delta.sum(1,keepdims=True)<0).astype('u1')
            d|=move<<b
        fan=[1<<b for b in range(r,6)]
    else:
        d=np.array(initial['bank_words'],'u1')
        fan=initial['fan'].copy()
    for turn in range(rounds):
        if fit_fan:
            for b in range(r):
                base=d&np.uint8(63^(1<<b))
                v=loss(base)
                delta=loss(base^(1<<b))-v
                u=(d>>r).astype('i4')
                masks=np.arange(1<<width)
                options=(np.bitwise_count(u[:,:,None]&masks)&1).astype('u1')
                same=(delta[:,:,None]*options).sum(1)
                other=delta.sum(1,keepdims=True)-same
                p=np.minimum(same,other).sum(0).argmin()
                d=base|((options[:,:,p]^(other[:,p]<same[:,p])[:,None])<<b)
                for i in range(width):fan[i]=(int(fan[i])&~(1<<b))|(((int(p)>>i)&1)<<b)
        before=loss(d).sum()
        for i in range(width-1,-1,-1):
            delta=loss(d^fan[i])-loss(d)
            d^=feature_best(delta)*fan[i]
        for b in range(r):
            d^=((loss(d^(1<<b))-loss(d)).sum(1,keepdims=True)<0).astype('u1')<<b
        if abs(before-loss(d).sum())<1.e-23 and turn:break
    return d.ravel()[:n],dict(bank_words=d.tolist(),fan=fan)

def six_project(z,h,m,initial=None,g=None,rounds=4,fit_fan=True):
    C,A=delta_costs(z,h,g)
    d=np.empty((len(z),5),'u1')
    lanes=[]
    for j,width in enumerate(split_rank(m)):
        d[:,j],state=six_lane(C[:,j],width,None if initial is None else initial[j],rounds,fit_fan)
        lanes.append(state)
    x=EXT[np.rint(z).clip(-32,31).astype(int)&63]
    return delta_words(x,A,d),lanes,d

def six_fit(z,h,g,m,cycles=5,color=None):
    C,A=delta_costs(z,h,g)
    n=len(z);order=np.arange(n);d=np.zeros((n,5),'u1');t=[]
    lanes=None
    for it in range(cycles+1):
        cand=[]
        for j,width in enumerate(split_rank(m)):
            d[:,j],state=six_lane(C[order,j],width,None if lanes is None else lanes[j],4,True)
            cand.append(state)
        lanes=cand
        cost=float(lookup(C[order],d).sum())
        if t:assert cost<=t[-1]+1.e-11
        t.append(cost)
        if it==cycles:break
        bill=np.zeros((n,127))
        for start in [0,*range(76,n,127)]:
            s=slice(start,start+(76 if not start else 127));a=d[s]
            bill[s,:len(a)]=sum(C[s,j][:,a[:,j]] for j in range(5))
            if color is not None:
                bill[s,:len(a)]+=1.e30*(color[s,None]!=color[None,s])
        order=permutations(bill)
    x=EXT[np.rint(z[order]).clip(-32,31).astype(int)&63]
    y=delta_words(x,A[order],d)
    return y,order,dict(lanes=lanes,trace=t)

def check_six(y,book,m):
    d=(y[:,65:70]^y[:,70:75])&63
    assert np.array_equal(d,np.stack([np.asarray(a['bank_words']).ravel()[:len(y)] for a in book],1))
    for j,w in enumerate(split_rank(m)):
        v=np.asarray(book[j]['bank_words'],'u1')
        f=np.asarray(book[j]['fan'],'u1')
        assert len(f)==w and gf_rank((f[:,None]>>np.arange(6))&1)==w
        diff=v^v[:,:1]
        args=diff>>(6-w)
        bits=(args[:,:,None]>>np.arange(w))&1
        assert np.array_equal(np.bitwise_xor.reduce(bits*f,axis=2),diff)
        for bit in bits.transpose(0,2,1).reshape(-1,16):assert np.any((FUNCTIONS==bit).all(1))
    assert modes(y[:,65:70],y[:,70:75])[0]<=m
def pair_prices(c):
    # input A x 4 x U -> best price and actual pair for each possible XOR.
    u=np.arange(c.shape[-1]);X=u[:,None]^u
    v=c[:,0,None,:]+c[:,1,:][:,X]
    return v.min(2),v.argmin(2)
def quad_prices(c):
    # Return the minimum price of four symbols at every prescribed total XOR.
    left,a=pair_prices(c[:,:2]);right,b=pair_prices(c[:,2:])
    v,p=pair_prices(np.stack((left,right),1))
    return v,(p,a,b)
def quad_reconstruct(states,tag):
    p,a,b=states;rows=np.arange(len(tag))
    left=p[rows,tag];right=left^tag
    i=a[rows,left];j=b[rows,right]
    return np.stack((i,i^left,j,j^right),1)

def quad_lane(z,h,width,ids,g=None,dolow=True):
    # Common low syndrome per row over the whole chain. Optimize high parts exactly
    # at each 4-row intersection with a free quad total shared by all batch nodes.
    n,t=z.shape;r=6-width;U=1<<width;S=1<<r
    inds=np.arange(U);mask=np.arange(S)
    opt=(inds[None,:]<<r)|mask[:,None]
    C=word_cost(z,h,g)
    low=C.reshape(n,t,U,S).min(2).sum(1).argmin(1)
    def solve():
        table=opt[low]
        prices=np.take_along_axis(C,table[:,None,:],axis=2)
        out=prices.argmin(2)
        charge=prices.min(2)
        for i in range(0,len(ids),32):
            idx=ids[i:i+32]
            subset=prices[idx].transpose(0,2,1,3).reshape(-1,4,U)
            costs,states=quad_prices(subset)
            tags=costs.reshape(len(idx),t,U).sum(1).argmin(1)
            rows=quad_reconstruct(states,np.repeat(tags,t)).reshape(len(idx),t,4).transpose(0,2,1)
            out[idx]=rows
            charge[idx]=np.take_along_axis(prices[idx],rows[...,None],axis=3)[...,0]
        return (out<<r)|low[:,None],charge.sum(1)
    word,charge=solve()
    if dolow:
        for _ in range(2):
            new=sum(C[np.arange(n)[:,None],j,(word[:,j,None]&~(S-1))^mask] for j in range(t)).argmin(1)
            if np.array_equal(low,new):break
            low=new
            word,charge=solve()
    return word.astype('u1'),charge

def quad_fit(z,h,m,count,g=None,cycles=2,order=None):
    n=len(z);head=14-count
    ids=quad_indices(n).reshape(-1,4)
    if order is None:order=np.arange(n)
    t=[];best=None
    for it in range(cycles+1):
        x=EXT[np.rint(z[order]).clip(-32,31).astype(int)&63]
        price=np.zeros(n)
        for j,width in enumerate(split_rank(m)):
            sl=slice(5*head+j,75,5)
            words,cost=quad_lane(z[order,sl],h[order,sl],width,ids,None if g is None else g[order,sl])
            x[:,sl]=EXT[words];price+=cost
        t.append(float(price.sum()))
        if best is None or t[-1]<best[0]:best=t[-1],x,order
        if it==cycles:break
        # The lowest-curvature rows absorb the shared parity changes. Balance each
        # group across quads with a Hungarian assignment, then re-solve exactly.
        bill=np.zeros((n,127))
        for start in [0,*range(76,n,127)]:
            s=slice(start,start+(76 if not start else 127))
            ss=slice(5*head,75)
            y=VAL[x[s,ss]&63]
            a=h[s,ss];b=-2*a*z[s,ss]
            if g is not None:b+=g[s,ss]
            bill[s,:len(y)]=a@(y*y).T+b@y.T
        order=permutations(bill)
    return best[1],best[2],t

def check_quad(x,m,count):
    for k in range(15-count,15):
        a=x[:,(k-1)*5:k*5];b=x[:,k*5:k*5+5]
        assert not check_syndromes(a,b).any()
        assert all(not ((a[:,j]^b[:,j])&((1<<(6-w))-1)).any() for j,w in enumerate(split_rank(m)))
        p,l=modes(a,b)
        assert p<=m and (l<=12 or len(x)%16==2)

