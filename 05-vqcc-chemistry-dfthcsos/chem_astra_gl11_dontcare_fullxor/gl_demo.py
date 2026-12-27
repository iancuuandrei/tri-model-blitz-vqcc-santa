# SPDX-License-Identifier: Apache-2.0
"""A complete search of a 1024-element shear subgroup with genuinely scattered holes."""
from ablation import *
from ctypes import c_void_p
def derivatives(delta):
    a=wordcols(delta);B=[];D=[];basis={}
    for x in a:
        if add(basis,x,0)!=None:continue
        L=[(x>>(16*j))&65535 for j in range(64)]
        U=[L[j]^((x>>(1024+j*16))&65535) for j in range(13)]
        r=U[0]
        M=[v^r^(-((v^r)&1)&65535) for v in U]
        z=solve(span([x&6 for x in M[:12]]),M[12]&6)
        M[12]=mul(z,M[:12]) if z!=None else M[12]&6
        V=[v^r^(-((U[j]^r)&1)&65535) for j,v in enumerate(M)]+[r]*51
        B.append(L);D.append(V)
    return np.array(B,np.uint16),np.array(D,np.uint16)
def run(source,root):
    root=Path(root);root.mkdir(exist_ok=True)
    words=np.load(source)['angle_words'];price=CDLL(str(Path('shear.dll').resolve())).price
    price.argtypes=[c_void_p,c_void_p,c_int,c_void_p];price.restype=None
    summary=[]
    for k in range(15):
        d=words[:,k*5:k*5+5]^(words[:,k*5-5:5*k] if k else 0)
        B,D=derivatives(d);cost=np.zeros(1024,np.int32)
        price(B.ctypes.data,D.ctypes.data,len(B),cost.ctypes.data)
        best=min(range(1,1024),key=lambda j:(int(cost[j]),j.bit_count(),j))
        row=construct(d,k,False,root,shear=best)
        assert sum((n+1)//2 for n,_ in row['ranks'])==cost[best]
        delta_ccx=int(cost[0]-cost[best])
        hist=np.bincount(cost)
        dist=sum((i&best).bit_count()%2 for i in range(A,2048))
        summary.append(dict(k=k,mask=best,off_domain_in_lower_half=dist,subgroup=1024,ccx_nonidentity=row['ccx'],
           ccx_identity=row['ccx']+delta_ccx,gain_including_identity=max(0,delta_ccx),rank_hist={int(i):int(hist[i])for i in np.flatnonzero(hist)},proof=row))
        print(k,best,dist,row['ccx'],delta_ccx,flush=True)
    dump(root/'shears.json',dict(rows=summary,saving=sum(x['gain_including_identity'] for x in summary)))
if __name__=='__main__':run(*sys.argv[1:])
