# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Modified by Astra 96. Extracted math and symbolic functions. See NOTICE.
from weights94 import *
def accept(q,loc,turns,u,w,tree,y,M,rows,e,U,perm,z,alpha):
    n=len(loc)
    if not n:return q,0,0.
    ans=q.copy(); d=proj(decode(turns,tree))-proj(u[loc])
    C=np.zeros((n,len(w),w.shape[2]))
    C[np.arange(n),loc//w.shape[1]]=w.reshape(-1,w.shape[2])[loc]
    C=C.reshape(n,-1)
    a=C@y;cc=C@C.T;aa=a@a.T;ad=a@d.T;dd=d@d.T
    rd=y.T@(y@d.T)-M@d.T;dr=d@rd
    lin=np.einsum("ij,ji->i",a,rd);mu=cc.diagonal();norm=dd.diagonal()
    de=z[loc,None]*(d-(d@proj(U.T[perm]).T)@proj(rows))
    rho=de@de.T
    extra=alpha*(2*(de@pack(e))+rho.diagonal())
    active=np.ones(n,bool);total=0.
    while np.any(active):
        r=ad.diagonal();f=4*lin+2*mu*dr.diagonal()+2*aa.diagonal()*norm+2*r*r+4*mu*r*norm+mu**2*norm**2+extra
        f[~active]=np.inf;j=f.argmin()
        if f[j]>=-1.e-16:break
        total+=f[j];active[j]=False
        ans[loc[j]]=turns[j]
        b=dd[j];s=ad[j].copy();t=ad[:,j].copy();cross=cc[:,j]
        lin+=aa[:,j]*b+t*(s+mu[j]*b)
        dr+=np.outer(s,b)+np.outer(b,s+mu[j]*b)
        lin+=cross*dr[j]
        aa+=np.outer(t,cross)+np.outer(cross,t+norm[j]*cross)
        ad+=np.outer(cross,b)
        extra+=2*alpha*rho[j]
    return ans,int((~active).sum()),float(total)

