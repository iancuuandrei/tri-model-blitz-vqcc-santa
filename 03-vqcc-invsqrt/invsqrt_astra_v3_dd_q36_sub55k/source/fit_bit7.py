"""Use the feasible angle vector as an oracle for allowable integer bin corrections."""
from bias_v3 import *
import scipy.optimize as so
def oracle(spec):
    key=ROOT/f'oracle_{spec["n"]}_{spec["h"]}_{spec["off"]}_{spec["parity"]}.npz'
    if key.exists():
        z=np.load(key)
        return z['h'],z['slack']
    k,q,D,P=load(5)
    tgt,tol=reference()
    s=spec['shift'];pa=spec['parity']
    c=fasttab(5,s,spec['h'],pa,spec['off'],spec['mode'])
    ib=(P+(1<<18))>>s
    n=spec['n'];drop=33-n
    a=np.asarray(spec['angles'][::-1],'u8')
    tables=[]
    for j in range(0,n,11):
        u=a[j:j+11]; z=np.zeros(1<<len(u),'u8')
        for r,v in enumerate(u):z[1<<r:2<<r]=z[:1<<r]+v
        tables.append(z)
    slack=np.empty((7,len(c)),'i8')
    for diff in (0,-1,1,-2,2,-3,3):
        U=(P*2+c[ib]+2*diff)^(k>=9).astype('i4')
        W=fastwords(k,q,U)
        tot=(((W>>33)-7).astype('u8')<<np.uint64(61))
        tot=-tot
        for j,z in enumerate(tables):tot-=z[(~W>>(drop+11*j))&(len(z)-1)]
        m=tol-np.abs((tot-tgt).view('i8'))
        m[abs(U)>=(1<<19)]=-10**16
        b=np.full(len(c),10**16,'i8')
        np.minimum.at(b,ib,m)
        slack[diff+3]=b
        print('oracle',diff,b.min(),(b<=0).sum(),flush=True)
        if diff==0:assert b.min()==spec['margin'],(b.min(),spec['margin'])
    np.savez(key,h=c>>1,slack=slack)
    return c>>1,slack
def features(g,hi):
    T=np.arange(-4096,4096,dtype='i8')
    M=np.where(T<0,~T,T)
    # 3 (M^2+M)/32768 = (3M)/8 - sum_ij 3*2^(i+j-15)(M_i xor M_j).
    B=np.zeros_like(M)
    free={}
    def add(name,x,e):
        if e>=0:B[:]+=x<<e
        elif e>=-6:free[name]=x
    for i in range(12):
        add(f'{i}',(M>>i)&1,i+g-3)
    for i in range(12):
        for j in range(i+1,12):
            add(f'{i}.{j}',-((M>>i)^(M>>j))&0 if False else -(((M>>i)^(M>>j))&1),i+j+g-15)
    free['raw0']=T&1
    B*=3
    return T,M,B,free
def compress(spec,h,sl,g,hi,margin,sec=12):
    T,M,B,free=features(g,hi)
    lo=h.copy();up=h.copy()
    for d in (1,2,3):
        lo-=(sl[3-d]>=margin)&(lo==h-d+1)
        up+=(sl[3+d]>=margin)&(up==h+d-1)
    care=(sl[3]<10**15)
    m=(1<<g)
    low=m*lo-B; upper=m*(up+1)-1-B
    bins=((T+4096)>>(13-hi))
    # Bound coefficients of the rounded low order pair weights.
    bounds=[]
    for name in free:
        if name=='raw0':bounds.append((-m,m));continue
        pos=list(map(int,name.split('.')))
        val=3*2.**(sum(pos)+g-(3 if len(pos)==1 else 15))
        bounds.append((math.floor(val),math.ceil(val)))
    F=np.array(list(free.values())).T.astype('i4')
    nfeat=F.shape[1]
    sub=F@np.asarray([b[0] for b in bounds],dtype='i4')
    low-=sub;upper-=sub
    # Remove wide constraints as long as all admitted binary choices satisfy them.
    nbin=1<<hi
    fmax=np.sum(np.maximum(F,0)*np.asarray([b-a for a,b in bounds]),axis=1)
    fmin=np.sum(np.minimum(F,0)*np.asarray([b-a for a,b in bounds]),axis=1)
    bl=np.full(nbin,-10000);bu=np.full(nbin,10000)
    np.maximum.at(bl,bins[care],(low-fmax)[care])
    np.minimum.at(bu,bins[care],(upper-fmin)[care])
    take=care & ((low>bl[bins]+fmin)|(upper<bu[bins]+fmax))
    A=np.c_[F[take],np.eye(nbin,dtype='i4')[bins[take]]]
    lb=np.r_[np.zeros(nfeat),bl];ub=np.r_[[v-u for u,v in bounds],bu]
    print('milp',g,hi,margin,A.shape,flush=True)
    obj=np.r_[np.ones(nfeat),np.zeros(nbin)]
    opt=so.milp(obj,integrality=np.ones(len(lb)),bounds=so.Bounds(lb,ub),constraints=so.LinearConstraint(A,low[take],upper[take]),options={'time_limit':sec,'threads':1,'mip_rel_gap':0.15})
    if opt.x is None:
        print(opt.message,flush=True);return
    x=np.rint(opt.x).astype('i8')
    coeff=x[:nfeat]+np.array([b[0] for b in bounds])
    vals=x[nfeat:]
    # Recenter each high-bin constant using its feasible interval.
    r=B+F@coeff
    left=np.full(nbin,-10000);right=np.full(nbin,10000)
    np.maximum.at(left,bins[care],(m*lo-r)[care]);np.minimum.at(right,bins[care],(m*(up+1)-1-r)[care])
    vals=(left+right)//2
    newh=(r+vals[bins])>>g
    assert np.all((newh[care]>=lo[care])&(newh[care]<=up[care]))
    newmargin=int(sl[(newh-h+3)[care],np.flatnonzero(care)].min())
    print('solution',g,hi,int(np.sum(coeff)),newmargin,'range',vals.min(),vals.max(),flush=True)
    out=dict(spec=spec,g=g,hi=hi,coef={k:int(v) for k,v in zip(free,coeff) if v},vals=vals.tolist(),min_margin=newmargin)
    (ROOT/f'packed_g{g}_h{hi}_r{spec["n"]}_m{margin}.json').write_text(json.dumps(out,indent=2))
    return out
if __name__=='__main__':
    spec=json.loads(Path(sys.argv[1]).read_text())
    h,sl=oracle(spec)
    for margin in (min(spec['margin'],30000000),1):
        for g,hi in [(1,5),(2,5),(2,6),(3,6),(3,7),(4,7)]:
            if compress(spec,h,sl,g,hi,margin):break
