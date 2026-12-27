"""Exact #44 dyadic oracle. Inspect carried kernel and validate the low-bit HMR identity."""
from r2_fuse import *
sys.path.insert(0,str(CHAMP))
import numeric,router,angles,exception
from scale import specs,cols
def proj(bits,f):
    ext,terms=f
    xs=bits.copy()
    for i,j in ext:xs.append(xs[i]&xs[j])
    r=xs[0]*0
    for part in terms:
        t=xs[0]*0+1
        for b in part:t&=xs[b]
        r^=t
    return r
def projected(q,y,r,k):
    _,g,p=specs()
    bits=cols(y,25)+cols(q,3)+cols(r,2)
    return int(np.sum(proj(bits,g)!=(k>=8))),int(np.sum(proj(bits,p[0])[:63]!=(k!=9)[:63]))
def hmr_check(d,y,r,N):
    # signs before row -j are complements of raw y bits 8-j.
    z=[None]+[(~y>>(8-j))&1 for j in range(1,8)]
    rem=(r&1)^1
    for j in range(1,7):
        a=d>>(j-1)&1;b=d>>max(0,j-2)&1;v=z[j]
        if j==2:v=1-z[j]
        if j in (3,4):v=a^((a^b)&(1^z[j]^z[2]))
        if j==5:v=a^((1^a)&(z[j]^z[2]^b))
        if j==6:v=a
        rem^=(d>>j&1)^v
    assert np.all((N&1)==rem)
    # HMR outcome 0 is trivial, outcome 1 has residual exponent below.
    assert not np.any((N&1)^rem)
def run_mode(mode):
    base=load('c7');truths=load('truth');delta=np.array(angles.fit()['delta'],np.int64)
    w=np.empty(N,np.int64);e=np.empty(N,np.int64)
    stats=Counter();sps=[np.zeros(1<<(7+j),np.int8) for j in range(1,9)]
    for x in chunks():
        I=idx(x);z=base[I];k=main_k(x,'c7')
        d=z['d'].astype(np.int64);q=d>>1
        u=z['u'].astype(np.int64);h=(k>=4).astype(np.int64)
        if mode=='floor':u=(u&~1)+h
        if mode=='ceil':u=((u+1)&~1)+h
        if mode=='two':u=(u&~3)+2*h+(np.minimum(k,7)>>1&1)
        if mode=='challenge':u=(u&~1)+((k>>1)&1)
        y,r=numeric.main(q,u)
        if x[0]==1:
            a,b=projected(q[:255],y[:255],r[:255],k[:255]);stats['old_g_errors']=a;stats['old_p9_errors']=b
        hmr_check(d,y,r,u)
        W=router.observable(y,k);w[I]=W
        e[I]=(W<<28)+(exception.offset(x)<<61)-truths[I,0]
        sl=truths[I,1]-abs(e[I]+scatter(W,delta))
        stats['old_angle_bad']+=int((sl<0).sum());stats['old_angle_margin']=min(stats.get('old_angle_margin',1<<63),int(sl.min()))
        D=d<<12;M=((1<<27)+D//2)//D
        rr=(1<<27)+u-M*D
        s=(rr<0).astype(np.int64)
        stats['illegal_CH']+=int(np.sum(abs(rr)>=D))
        stats['prefix_bad']+=int(np.sum((y>>19)!=(M-s)))
        for j,t in enumerate(sps,1):
            g=(y>>(19-j))&((1<<j)-1)
            key=((q&127)<<j)+g
            np.bitwise_or.at(t,key,(1<<s).astype(np.int8))
            pred=(2*g+1-(1<<j)+(M<<(j+1)))*D>(1<<(28+j))
            stats['pred'+str(j)]+=int(np.sum(pred!=s))
        stats['u_overflow']+=int(np.sum((u>=524288)|(u< -524288)))
    stats['conflicts']=[int(np.sum(t==3)) for t in sps]
    del base,z
    fitres=solve(w,e,truths[:,1],33,bound=1e13)
    print(mode,dict(stats),fitres['fit'],fitres['numerical_bound'],peak(),flush=True)
    save('native_'+mode,dict(stats=stats,fit=fitres,rot_price=price(33,fitres['fit']['margin'],2)))
if __name__=='__main__':
    for name in ['floor','ceil','two','base']:run_mode(name)