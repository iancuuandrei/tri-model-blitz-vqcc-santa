"""One overlapping digit. Correct only the residual, at a single boundary."""
from model import *

def table_from_bounds(M,margin=20000000):
    # Table on the five upper magnitude and residual bits, four divisor bits.
    # Split dyadic intervals only if a common answer is impossible.
    @lru_cache(None)
    def split(corner,size):
        section=tuple(slice(k,k+s) for k,s in zip(corner,size))
        values=M[section].min(axis=(0,1,2))
        good=np.flatnonzero(values>=margin)
        if len(good):
            t=min((int(index)-22 for index in good),key=lambda j:(abs(j),j))
            return 1,dict(v=t)
        choices=[]
        for axis in range(3):
            if size[axis]==1:continue
            dims=list(size)
            dims[axis]//=2
            start=list(corner);start[axis]+=dims[axis]
            nl,lo=split(corner,tuple(dims))
            nh,hi=split(tuple(start),tuple(dims))
            choices.append((nl+nh,dict(axis=axis,lo=lo,hi=hi)))
        return min(choices,key=lambda p:p[0])
    count,data=split((0,0,0),M.shape[:3])
    return dict(shape=list(M.shape[:3]),leaves=count,root=data)

def decode(data):
    tbl=np.zeros(data['shape'],np.int64)
    def fill(block,node):
        if 'v' in node:
            block[:]=node['v']
            return 1
        left,right=np.split(block,2,axis=node['axis'])
        return fill(left,node['lo'])+fill(right,node['hi'])
    assert fill(tbl,data['root'])==data['leaves']
    return tbl

@lru_cache(None)
def rule():
    return decode(json.loads((ROOT/'onebit.json').read_text()))

def correction9(z,a,d,tbl=None):
    if tbl is None:tbl=rule()
    i=np.minimum((np.abs(z)*tbl.shape[0])>>8,tbl.shape[0]-1)
    j=((a+512)*tbl.shape[1])>>10
    k=(d-256)>>4
    t=tbl[i,j,k]
    return 2*((3*z*z+64)//128+np.sign(z)*t)

def first9(g,d,trace=False,tbl=None):
    r=g.copy()
    z=np.zeros_like(g)
    pre=[]
    for j in range(5,-4,-1):
        a=np.where(r>=0,1,-1)
        if j>=0:r-=a*(d<<j)
        else:r=2*r-a*d
        z=2*z+a
        if trace:pre.append(r.copy())
    k=correction9(z,r,d,tbl)
    init=8*(r+d)-k
    v=init.copy()
    tail=np.zeros_like(g)
    post=[]
    for j in range(9,-1,-1):
        s=np.where(v>=0,1,-1)
        v-=s*((d<<(j-6)) if j>=6 else ((d+(1<<(5-j)))>>(6-j)))
        tail=2*tail+s
        if trace:post.append(v.copy())
    E=512*(z-1)+tail-(v<0)
    if trace:return ~E,z,r,k,init,tail,v,pre,post
    return ~E

def restore9(D,d,tbl=None):
    E=~D
    b=E>>10
    # The lower nine signed digits have the same polarities as bits
    # one through nine of E. Only the leading sign has been absorbed.
    L=sum((2*((E>>(j+1))&1)-1)*(d<<(j-6) if j>=6 else (d+(1<<(5-j)))>>(6-j)) for j in range(9))
    z0=4*(E>>8)+2
    chi=(3*z0*z0+2048)>>12
    # 16*b*d needs just b mod 4 and d mod 4 here.
    t=L+chi
    eta=(16*(b&3)*(d&3)+8*d+t+32)%64-32
    v=(t-eta)>>3
    sign=(v>=d).astype(np.int64)
    m=b+sign
    a=v-2*sign*d
    z=2*m+1
    k=correction9(z,a,d,tbl)
    r=chi-eta-k
    return z,a,k,r,sign,eta

def unroll(D,d,z,last):
    E=~D;off=E-512*(z-1)
    assert np.all((-1024<=off)&(off<1024))
    r=last.copy()
    for j in range(10):
        a=2*(((off+1024)>>(j+1))&1)-1
        v=d<<(j-6) if j>=6 else (d+(1<<(5-j)))>>(6-j)
        r+=a*v
        assert np.array_equal(a>0,r>=0)
    return r
def undo_head(z,a,d):
    v=a.copy()
    for j in range(-3,6):
        s=2*(((z+511)>>(j+4))&1)-1
        if j<0:
            assert not ((v+s*d)&1).any()
            v=(v+s*d)>>1
        else:v+=s*(d<<j)
        assert np.array_equal(s>0,v>=0)
    return v

if __name__=='__main__':
    from overlap import envelope9
    path=ROOT/'slack_refined.npy'
    raw=np.load(path) if path.exists() else envelope9(2,mb=5,rb=6,db=4)
    M=raw.reshape(32,32,2,16,45).min(axis=2)
    data=table_from_bounds(M)
    tbl=decode(data)
    assert np.take_along_axis(M,(tbl+22)[:,:,:,None],axis=3).min()>=20000000
    print(data['leaves'],int(tbl.min()),int(tbl.max()))
    (ROOT/'onebit.json').write_text(json.dumps(data,separators=(',',':'))+'\n')

