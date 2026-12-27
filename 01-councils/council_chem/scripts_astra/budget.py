"""No circuit files. Check price, Boolean degree-of-freedom counts and synthetic endpoint algebra at J=8."""
from cliffs import *
def check_shape(R,B,C,b,slots,lam=47.5):
    J=8; K=10
    A=76+R*B; H=ceil(A/32); h=(H-1).bit_length()
    D=26+H-1-h
    temp=D+2
    assert 5+h+8*b+temp<=128
    # Raw high prefix is a down-set. Zeta evaluation is triangular over GF(2).
    bank=np.arange(H)
    zeta=(bank[:,None]&bank[None,:])==bank[None,:]
    assert np.all(np.diag(zeta)) and not np.triu(zeta,1).any()
    # Quadratic gauge registers replace eight monomials at 8 full followers.
    # Last loader keeps 3, charges its own recomputation of the other 5.
    O=K*D-8*8-3
    r=J*(b-1)
    prod_bits=2*(31+H-1)+r
    tensor_bits=31*(A//32-1)*r
    print('shape',R,B,C,b,'H,D,base,width,full bits,product bits',H,D,O,5+h+J*b+temp,tensor_bits,prod_bits)
    for P in slots:
        cost=O+K*P
        th,q,*_=cell(R,B,C,b,8,lam,cost,temp)
        print('P,CCX,score,ratio',P,cost,lam*(th+2*cost)*q,6881997448.62/(lam*(th+2*cost)*q))
    # Synthetic mixed products: closed intervals cover padded coordinates.
    # Draw two separate masks for each product, one on the first three slots
    # freely per transition and one on the five padded slots shared at both ends.
    rng=np.random.default_rng(8731)
    a=np.arange(A); lo=a%32; hi=a//32
    tags=np.array([3,5,6,9,10,12,17,18])
    gauge=((lo[:,None]&tags)==tags).astype(np.uint8)
    def mobius(tab):
        coeff=tab.copy()
        for b0 in range((len(tab)-1).bit_length()):
            ids=np.arange(len(tab))
            ids=ids[(ids&(1<<b0))!=0]
            coeff[ids]^=coeff[ids^(1<<b0)]
        return coeff
    def basis(values,m,skip,inputs):
        # Truth tables propagated from address bits and the inherited gauge wires.
        array=np.empty((A,m),np.uint8)
        array[:,0]=1
        built=0
        for j in range(1,m):
            low=j&-j
            if j==low: array[:,j]=(values&low)!=0
            elif j in skip: array[:,j]=inputs[:,list(skip).index(j)]
            else:
                array[:,j]=array[:,j^low]&array[:,low]
                built+=1
        return array,built
    records=[[] for _ in range(K)]
    def draw(N):
        l=rng.integers(0,2,(2,32,N),dtype=np.uint8)
        m=rng.integers(0,2,(2,H,N),dtype=np.uint8)
        u=l[:,lo]^m[:,hi]
        return u[0]&u[1],mobius(l[0]),mobius(m[0]),mobius(l[1]),mobius(m[1])
    P=slots[-1];assert P%2==0
    d=np.zeros((K,A,r),np.uint8)
    # Each ring edge (a,b) contributes one product family to both deltas.
    # This enforces the five slots clearing by the end, even on the wrap edge.
    for k in range(K):
        Z,*coeff=draw(P//2)
        f=rng.integers(0,2,(P//2,r),dtype=np.uint8)
        records[k].append((coeff,f.copy()))
        d[k]^=(Z@f)&1
        f[:,:3*(b-1)]=rng.integers(0,2,(P//2,3*(b-1)),dtype=np.uint8)
        records[(k+1)%K].append((coeff,f.copy()))
        d[(k+1)%K]^=(Z@f)&1
    delta=np.zeros((K,A,J,b),np.uint8)
    delta[:,:,:,:b-1]=d.reshape((K,A,J,b-1))
    delta[0,:,:,-1]=gauge;delta[-1,:,3:,-1]=gauge[:,3:]
    endpoints=np.bitwise_xor.accumulate(delta,axis=0)
    assert not endpoints[-1,:,3:,:].any()
    charged=0
    for k in range(K):
        before=endpoints[k-1] if k else np.zeros_like(delta[0])
        keep=0 if k==0 else (3 if k==9 else J)
        for start,end in ((before,endpoints[k]),(endpoints[k],before)):
            assert np.array_equal(start[:,:keep,-1],gauge[:,:keep])
            low,nl=basis(lo,32,tags[:keep],start[:,:keep,-1])
            high,nh=basis(hi,H,[],None)
            out=start.copy()
            local=nl+nh
            for (f1,g1,f2,g2),fan in records[k]:
                u=((low@f1)^(high@g1))&1
                v=((low@f2)^(high@g2))&1
                local+=fan.shape[0]
                out[:,:,:b-1]^=(((u&v)@fan)&1).reshape(A,J,b-1)
            if k in (0,9):out[:,keep:,-1]^=low[:,tags[keep:]]
            assert np.array_equal(out,end)
            charged+=local
    assert charged==2*cost
    print('synthetic endpoint checks',2*K*A,'degree products for both passes',charged,'padding OK')
if __name__=='__main__':
    check_shape(9,127,45,7,[120,60])
    check_shape(8,127,48,7,[136,74])
    check_shape(9,105,45,7,[150,88])
    check_shape(36,31,12,6,[322,250])
    cell(58,11,5,3,1,flo,0)
    cell(58,11,5,3,1,47.5,8200)
    for b in (6,7):cell(36,31,12,b,8,47.5,3003)
    peak()
