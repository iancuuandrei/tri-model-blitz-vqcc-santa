# SPDX-License-Identifier: Apache-2.0
"""Single-thread lane projection independent of the GPU trellis.
Each lane has a linear 2- or 3-bit label. At each address, the node labels
along a chain are equal up to a per-bank XOR correction. For fixed labels,
the three omitted coefficients are restored by minimizing a four-row
min-plus XOR convolution, including the free common parity of the chain.
"""
from controls import *
from scipy.optimize import linear_sum_assignment
import ctypes as ct
from onebody_residue import evaluate as ev1
lib=ct.CDLL(str(ROOT/'local111.dll'))
def ptr(a):return ct.c_void_p(a.ctypes.data)
def anneal(q,e,H,locked,seed,n=110):
    a=np.ascontiguousarray((q.astype(int)+64)%128-64,'i4')
    b=np.ascontiguousarray(e,'i4')
    d=np.ascontiguousarray(-locked.astype(int),'i4')
    old,ev,_=ev1(q,e,H)
    V=np.ascontiguousarray(ev,'f8');HH=np.ascontiguousarray(H,'f8')
    for j,temp in enumerate((0.,2.e-7,0.,6.e-8,0.)):
        lib.anneal(ptr(a),ptr(b),ptr(d),ptr(V),ptr(HH),n if temp else 24,70,ct.c_double(temp),ct.c_double(temp*.008),ct.c_uint64(seed+j),7)
        z=(a%128).astype('u1')
        assert np.array_equal(q[:,locked],z[:,locked])
        loss=ev1(z,e,H)[0]
        if loss<old:q,old=z,loss
    return q,old
def metric(x,q,e,w,o):
    U=co.decode(q[N:],e)
    Y=co.tensor(U,w)
    a=co.proj(U)
    dY=Y@(Y.T@Y-x.M)
    dP=w@dY.reshape(15,29,-1)
    grad=2*(full(dP.reshape(-1,D))@U[...,None])[...,0]
    g,amp=co.chart_gradient(q[N:],e,grad)
    yy=Y.reshape(15,29,-1)
    h=((w@(yy@tr(yy)))*w).sum(-1).reshape(-1,1)*amp**2
    H=x.base-full(o.ravel()@Y)
    V=co.decode(q[:N],e)
    err,ev,v,vals,order=co.matched(H,V)
    g1,amp=co.chart_gradient(q[:N],e,2*vals[:,None]*(V@err))
    h1=(amp*vals[:,None])**2
    return np.vstack([2*g1,g])/co.STEP,np.maximum(np.vstack([2*h1,h]),1.e-24)
def structure(n,kind):
    idx=list(range(16-2*n,15,2)) if n<=7 else {8:[2,3,5,6,8,10,12,14],9:[2,3,5,6,8,9,10,12,14],
        10:[2,3,4,6,7,8,9,10,12,14],11:[2,3,4,5,7,8,9,10,11,12,14]}[n]
    layout={j:(16 if j==14 and kind=='mix' else 20) for j in idx}
    chains=[]
    for j,m in layout.items():
        if chains and j==chains[-1][1]:chains[-1][1]+=1
        else:chains.append([j-1,j+1,m])
    return layout,chains
def order_tree(e,h,chains,seed,steps):
    spec=np.asarray([[a*5,(b-a)*5,(m-30 if b-a==2 else 30-m)] for a,b,m in chains],'i4')
    order=np.arange(75,dtype='i4')
    z=np.ascontiguousarray(np.log2(np.maximum(1e-22,h)),'f8')
    E=np.ascontiguousarray(e,'i4')
    fn=lib.arrange
    fn.restype=ct.c_double
    loss=fn(len(h),len(spec),ptr(spec),ptr(E),ptr(z),ptr(order),seed,steps,ct.c_double(.095),ct.c_double(.89),ct.c_double(.68))
    return order
def quad(n):
    return np.array([[i,i+1,i+8,i+9] for a in range(0,n,16) for i in [a,a+2,a+4] if i+9<n],int)
def check(q,spec):
    ranks=audit(q)['M16']
    for j,m in spec.items():
        d=q[:,j*5:j*5+5]^q[:,j*5-5:j*5]
        assert not np.bitwise_xor.reduce(d[quad(len(q))],axis=1).any(),j
        assert ranks[j]<=m,(j,ranks)
    assert np.all(q>>6==(q>>5)&1)
def lane(q,g,h,k,rng,free_pair=True):
    # The low k coefficients form an identity. Random cross-terms on the other bits.
    n,width=q.shape
    p=np.r_[1<<np.arange(k),rng.integers(1,1<<k,size=6-k)]
    lut=np.bitwise_xor.reduce(((np.arange(64)[:,None]>>np.arange(6))&1)*p,axis=1)
    domain=np.arange(64)
    idx=domain^domain[:,None]
    dx=((domain+32)%64-32)-((q.astype(int)[:,:,None]+64)%128-64)
    a=h[:,:,None]*dx**2
    price=np.maximum(.08*a,a+g[:,:,None]*dx)
    if width==2 and free_pair:
        # Minimize over the free lane label at each address using delta prices.
        delta=np.empty((n,64));root=np.empty((n,64),dtype='u1')
        for s in range(0,n,160):
            v=price[s:s+160,0,:,None]+price[s:s+160,1][:,idx]
            delta[s:s+160]=v.min(1);root[s:s+160]=v.argmin(1)
        Q=quad(n)
        cost=np.empty((n,1<<k));words=np.empty((n,1<<k),int)
        for t in range(1<<k):
            code=np.flatnonzero(lut==t)
            L=len(code);mix=np.arange(L)[:,None]^np.arange(L)
            a=delta[:,code]
            cost[:,t]=a.min(1)
            words[:,t]=code[a.argmin(1)]
            first=a[Q[:,0],:,None]+a[Q[:,1]][:,mix]
            second=a[Q[:,2],:,None]+a[Q[:,3]][:,mix]
            both=first.min(1)+second.min(1)
            pick=both.argmin(1)
            r=np.arange(len(Q))
            u=first.argmin(1)[r,pick];v=second.argmin(1)[r,pick]
            cost[Q,t]=both.min(1)[:,None]/4
            words[Q,t]=code[np.stack((u,u^pick,v,v^pick),1)]
        chosen=np.add.reduceat(cost,np.arange(0,n,16),axis=0).argmin(1)[np.arange(n)//16]
        d=words[np.arange(n),chosen]
        f=root[np.arange(n),d]
        out=np.stack((f,d^f),1)
        return (out|((out&32)<<1)).astype('u1')
    tags=np.arange(1<<k)
    lo=np.stack([price[:,:,lut==i].min(-1) for i in tags],2)
    bank=np.arange(n)//16
    high=np.zeros(((n+15)//16,width),int)
    for it in range(3):
        for j in rng.permutation(width):
            cond=sum(lo[:,i][np.arange(n)[:,None],tags^high[bank,i,None]] for i in range(width) if i!=j)
            possible=np.stack([(cond+lo[:,j,tags^t]).min(-1) for t in tags],1)
            high[:,j]=np.add.reduceat(possible,np.arange(0,n,16),axis=0).argmin(-1)
    center=sum(lo[:,i][np.arange(n)[:,None],tags^high[bank,i,None]] for i in range(width)).argmin(-1)
    need=high[bank]^center[:,None]
    price[lut!=need[:,:,None]]=1e12
    words=price.argmin(-1)
    Q=quad(n)
    # Convolve on each syndrome coset after translating to its linear kernel.
    code=np.flatnonzero(lut==0)
    L=len(code);mix=np.arange(L)[:,None]^np.arange(L)
    roots=need[Q]
    ax=roots[:,:,:,None]^code
    v=price[Q[:,:,None,None],np.arange(width)[None,None,:,None],ax]
    def pair(a,b):
        x=v[:,a,:,:,None]+v[:,b][:,:,mix]
        return x.min(-2),x.argmin(-2)
    first,fi=pair(0,1);second,se=pair(2,3)
    cost=first[:,:,:,None]+second[:,:,mix]
    total=cost.min(-2).sum(1).argmin(-1)
    choose=cost.argmin(-2)[np.arange(len(Q))[:,None],np.arange(width),total[:,None]]
    other=choose^total[:,None]
    u=np.take_along_axis(fi,choose[:,:,None],axis=-1)[:,:,0]
    w=np.take_along_axis(se,other[:,:,None],axis=-1)[:,:,0]
    words[Q]=roots^code[np.stack((u,u^choose,w,w^other),1)]
    assert np.array_equal(lut[words],need)
    return (words|((words&32)<<1)).astype('u1')
def run_arm(n,kind,base,seed,steps=2800):
    label=f'cpuF{n:02d}_{kind}_{seed}'
    with np.load(ROOT/'checks'/f'{base}.npz') as z:
        q,e,w=z['angle_words'],z['tree_edges'],z['W']
        o=z['H2_I']-w.sum(1)
    x=re.rawmodel(e)
    g,h=metric(x,q,e,w,o)
    spec,chains=structure(n,kind)
    order=order_tree(e,h,chains,seed,steps)
    assert np.max(abs(co.decode(q,e)-co.decode(q[:,order],e[order])))<2e-12
    e=x.e=e[order];q=q[:,order].copy();g,h=g[:,order],h[:,order]
    rng=np.random.default_rng(seed)
    # Hard rows first in each bank, with the highest-cost rows in unconstrained slots.
    weights=np.zeros(len(q))
    for a,b,m in chains:
        mass=h[:,5*a:5*b].reshape(len(q),b-a,5)
        weights+=(np.sort(mass,axis=1)[:,:-1].sum((1,2)))
    ix=np.arange(len(q)); inside=np.isin(ix,quad(len(q)))
    for seg in [ix[:76]]+[ix[t:t+95] for t in range(76,len(q),95)]:
        slot=seg[np.lexsort((seg%8,seg%2,inside[seg]))]
        ix[slot]=seg[np.argsort(-weights[seg])]
    if seed<12400:ix=np.arange(len(q))
    q,g,h=q[ix],g[ix],h[ix]
    w=w.reshape(-1,29)[ix[76:]-76].reshape(w.shape)
    locked=np.zeros(75,bool)
    for a,b,m in chains:
        locked[5*a:5*b]=True
        for j in range(5):
            sl=slice(5*a+j,5*b,5)
            q[:,sl]=lane(q[:,sl],g[:,sl],h[:,sl],3 if m==16 and j!=4 else 2,rng,seed>=12400)
    check(q,spec)
    log('cpu_arm',name=label,layout=spec,seed=seed,base=base)
    u=co.decode(q[N:],e)
    w=co.exact_refit(u,w,x.M,4)
    y=co.tensor(u,w)
    w,o=co.gap_retract(x,y,w,o)
    w,o=rotate(w,o,140)
    for i in range(3):
        y=co.tensor(u,w)
        H=x.base-full(o.ravel()@y)
        q[:N],v=anneal(q[:N],e,H,locked,seed+7*i)
        if v>.0197:
            o=co.absorb_one(x,y,w,o,co.decode(q[:N],e),cut=.0196)
            w,o=co.gap_retract(x,y,w,o)
        w,o,st=co.fit(x,q,w,o,135 if i==0 else 300,12.+13*i,[1.6e-6,2.4e-6,3.8e-6][i],.01975)
        check(q,spec)
        m=re.screen(x,q,e,w,o)
        path=export(label+'_fit'+str(i),q,e,w,o)
        log('endpoint',name=path.stem,sha256=sha(path),layout=spec,**m)
        if m['e2_mHa']>21.0 or (m['e2_mHa']<19.96 and m['e1_mHa']<19.96 and m['lambda_eff']<=46.95):break
    assert peak()<850000000
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and os.environ['COUPLED_GPU']=='0'
    for arg in sys.argv[1:]:
        n,kind,base,s=arg.split(',')
        run_arm(int(n),kind,base,int(s))
        if (ROOT/'cpu_pause').exists():break



