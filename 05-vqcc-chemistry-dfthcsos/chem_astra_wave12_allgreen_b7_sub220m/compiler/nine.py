# SPDX-License-Identifier: Apache-2.0
"""Nine-symbol decomposition with a reversible tail and a shared gauge."""
from flow import *
from linear import mul
def mapping(A):
    a=np.arange(A)
    assert 1536<A<=1728
    if A<=1600:
        high=np.where(a<1472,a>>3,((a>>3)&7)|(((a&7)^np.where((a&512)!=0,0,7))<<3)|((a>>3)&64))
        low=np.where(a<1472,a&7,8)
        addr=high*9+low
        assert high.max()==183 and len(np.unique(addr))==A
        return addr
    mid=((a>>3)&7)|((a&6)<<2)
    high=np.where(a<1536,(a>>3&224)|mid,mid|((a&1)<<5)|(a&192))
    low=np.where(a<1536,(a&1)|((a>>5)&6),8)
    addr=high*9+low
    assert high.max()==191 and len(np.unique(addr))==A
    return addr
def labels(A,J,seed=7087):
    pos=mapping(A)
    H=int(pos.max()//9)+1
    rng=Random(seed);G=[rng.getrandbits(H) for j in range(J)]
    G[0]=0
    v=np.array([[g>>h&1 for g in G] for h in range(H)],np.int64)[pos//9]
    v[:,0]=(pos%9==8) if H==184 else ((pos%9&3)==3)
    return v,G
def solution(d,k,G,effort=8,seed=None,budget=300000):
    A,J=d.shape; start=time.monotonic()
    pos=mapping(A);H=int(pos.max()//9)+1
    D=np.zeros((H*9,J),np.int64)
    D[pos]=d^((d&32)<<1)
    # Extend only noncontractual cells by the same additive rule. Low 8
    # appears in at least one full bank. This preserves affine parity checks.
    present=np.zeros((H,9),bool);present.ravel()[pos]=True
    missing=np.flatnonzero(~present[:,8])
    assert np.all(present[:,:8]) and present[0,8]
    D[missing*9+8]=D[missing*9]^D[0]^D[8]
    assert k>0 and 75-k*J>=J and (D<64).all()
    vals=cols(D,7)
    mixed=[]
    for col in vals:
        v=0
        for i in range(H):
            x=(col^(col>>(9*i)))&511
            v|=((x>>1)^(-(x&1)&255))<<(8*i)
        mixed.append(v)
    ids,fan=reduce_basis(mixed)
    fans=[sum(1<<j for j in f) for f in fan]
    rows=[sum(((mixed[j]>>(8*i))&255)<<(8*m) for m,j in enumerate(ids)) for i in range(H)]
    planes=low3(rows,len(fans),717+139*k,8)
    pairs=[(y<<1,z<<1,Y,X,mul(s,fans)) for y,z,X,Y,s in planes]
    print('planes',len(fans),len(pairs),time.monotonic()-start,flush=True)
    seed=seed or (50231+100*k)
    row,*args=schedule(pairs,k,G,H,11,J,3,seed,effort,("flag" if H==184 else True),9,budget)
    writer=FlowWriter(11,7,3,H,J)
    writer.M=9
    buf=writer.output(vals,pairs,*args)
    assert writer.ccx==row['ccx']+(6 if H==184 else 7)
    row.update(ccx=writer.ccx,sha256=hashlib.sha256(buf).hexdigest(),rank=len(fans),qubits=int.from_bytes(buf[20:24],'little'),radix=9)
    return row,buf
def pilot(A,J,k):
    rng=np.random.default_rng(433)
    v,G=labels(A,J)
    q=rng.integers(0,64,(A,J,2))
    q^=(((q&32)<<1)^(v[...,None]<<6))
    t=time.monotonic()
    row,buf=solution(q[...,0]^q[...,1],k,G,budget=500000)
    print(J,row,time.monotonic()-t,flush=True)
    file=Path('ninepilot'+str(J)+'.kmb');file.write_bytes(buf)
    c=kmb.Circuit.from_file(file,11,7,J)
    gates=prove.parse(c)
    for i in [0,1]:
        print('symbolic',chainproof.simulate(gates,A,cols(q[...,i],7),cols(q[...,1-i],7),c.num_qubits))
if __name__=='__main__':pilot(*map(int,sys.argv[1:]))

