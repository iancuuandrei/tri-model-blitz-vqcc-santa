# SPDX-License-Identifier: Apache-2.0
from tree65 import *
from time_span import Lin
def reduce(space):
    piv={}
    def mod(x):
        for k,r in sorted(piv.items(),reverse=True):
            if (x>>k)&1:x^=r
        return x
    for v in space:
        r=mod(v)
        if r:piv[r.bit_length()-1]=r
    return mod
def raw(X,E):
    red=reduce(X);resid=[]
    Z=Lin(255,True)
    lin=Lin(255,True)
    labels=[]
    for i,f in enumerate(X):
        if lin.add(f,i) is None:labels.append(i)
    assert labels[0]==0
    seq=[X[j] for j in labels[1:]]
    values=[red(E)]+[red(x&y) for x in seq for y in seq]
    for v in values:
        if Z.add(v,v) is None:resid.append(1<<(len(Z.b)-1))
        else:resid.append(Z.add(v,solve=True))
    assert len(Z.b)<=64
    return labels[1:],resid
def read(name):
    A=Path('scratch/leaf65_h03bs.txt').read_text().splitlines();F=[list(map(int,s.split())) for s in A]
    B=Path('scratch/leaf65_h1_'+name+'.txt').read_text().splitlines()
    return [(F[j],j,c,z,v) for j,c,z,v in (list(map(int,a.split()))for a in B)]
def prep(name,n=1,minc=41):
    X=columns(3);C=X[:26+n];M=(1<<63)-1
    data=read(name);args=[];blob=b''
    for i in sorted(range(len(data)),key=lambda i:data[i][0][0]-data[i][2]):
        (h,l,a,b,s,t),j,c,z,v=data[i]
        if c<minc or h-c>88:continue
        hi=par(C,l)^(par(C,a)&par(C,b))
        assert hi.bit_count()==h
        sub=hi&par(C,z)
        assert sub.bit_count()==h-c
        assert not ((M^par(C,v))&(hi^sub))
        labels,rs=raw([p&sub for p in C],M&sub)
        blob+=struct.pack('<ii',i,len(labels))+np.array(rs,dtype='<u8').tobytes()
        args.append((i,j,h,c,h-c,len(labels)))
    print('candidates',len(args),args[:20])
    f=Path('scratch/qfit65_'+name+'.bin')
    with f.open('xb') as fp:fp.write(blob)
def answer(name,i,a,b,n=1):
    X=columns(3);C=X[:26+n];M=(1<<63)-1
    (h,l,fiA,fiB,s,t),j,c,z,v=read(name)[i]
    hi=par(C,l)^(par(C,fiA)&par(C,fiB))
    sub=hi&par(C,z)
    labels,_=raw([p&sub for p in C],M&sub)
    def cv(a):return sum(1<<j for k,j in enumerate(labels) if (a>>k)&1)
    A,B=cv(a),cv(b)
    L=solve([k&sub for k in C],sub&(M^(par(C,A)&par(C,B))))
    assert L is not None
    h0=(X[0]^hi)&par(X,s)&par(X,t)
    h1=hi&(par(C,v)^(par(C,z)&(par(C,L^v)^(par(C,A)&par(C,B)))))
    assert h0==4095<<3 and h1==M^h0
    r=dict(fi=[l,fiA,fiB],h0=[s,t],h1=[v,z,L^v,A,B],carry=n,profile=[h,255-h],i=i)
    print(r);write('leaf65_'+name+'_hit',r)
if __name__=='__main__':
    args=[sys.argv[2]]+list(map(int,sys.argv[3:]))
    (prep if sys.argv[1]=='prep' else answer)(*args)
