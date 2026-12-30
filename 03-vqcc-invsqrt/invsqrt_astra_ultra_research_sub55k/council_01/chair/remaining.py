# SPDX-License-Identifier: Apache-2.0
"""Separated rational witnesses on every layout surviving the streamed
integer certificate search. A survivor gets both U0 options and all scales."""
from rotation import *
def ids(file,m):
 n=32+(m==2)
 a=np.fromfile(file,'<i4')
 assert len(a)%n==0
 a=a.reshape(-1,n)
 assert np.all(a[:,3]==n-6)
 return [int(i)for i in a[a[:,1]!=1,0]]
def run(m,stage=2):
 lab=('Down','Up','Trit')[m]
 keep=ids(BASE/f'scratch/cert{lab}{stage}.bin',m)
 print('pending',len(keep),keep[:10],flush=True)
 assert len(keep)<90
 proofs={}
 for d in keep:
    c=200000+d
    path=BASE/f'scratch/wca{c}.bin';assert not path.exists()
    prep('finish'+str(m)+'_'+str(d),{c:pp(d&1023,d>>10)},0)
    R=np.memmap(path,mode='r',dtype=np.dtype(TS.descr[4:]),shape=(N,))
    s=1048575;a=R['W0'][s:];b=R['W1'][s:]
    assert np.all(R['k'][s:]==0)
    if m!=2:
        W=(a+m)>>1;V=(b+m)>>1;nom=W<<29
        same=(W==V)&((W>>24)==1);n=25
    else:
        def enc(w):
            z=w&3
            return (w>>2)|(((z==1)|(z==2)).astype(U)<<24)|((z==3).astype(U)<<25)
        W=enc(a);V=enc(b)
        nom=(a>>2)<<30;unif=(W>>23)&1
        assert np.all(unif==1)
        same=W==V;n=26
        del unif
    E=(nom-refs()[s:,0]).view(I);T=refs()[s:,1].view(I)
    del V,nom
    rank=np.flatnonzero(same)
    chosen=rank[worst_rows(T[rank]-np.abs(E[rank]),590)]
    del rank
    for _ in range(60):
       u=solve_lp(W[chosen],E[chosen],T[chosen],n)
       f=T-np.abs(E+subset_sum(W,u['mods']));f[~same]=1<<61
       if f.min()>=u['upper']-32 or u['upper']<0:
          r=solve_lp(W[chosen],E[chosen],T[chosen],n,True)
          proofs[d]=dict(assignment=pp(d&1023,d>>10),ceiling=r['bound'],witnesses=[[s+int(chosen[j])+1,int(W[chosen[j]]),a0,b0]for j,a0,b0 in r['dual']],immutable=int(same.sum()),tested=len(chosen))
          print(d,r['bound'],len(chosen),flush=True);break
       chosen=np.unique(np.r_[chosen,worst_rows(f,70)])
    del R,a,b,W,E,T,same,f
    assert path.resolve().parent==BASE/'scratch'
    path.unlink()
 dump('remaining'+lab+str(stage),dict(cases=keep,tests=proofs))
if __name__=='__main__':run(*map(int,sys.argv[1:]))
