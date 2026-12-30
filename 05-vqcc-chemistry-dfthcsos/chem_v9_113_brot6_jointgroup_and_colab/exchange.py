# SPDX-License-Identifier: Apache-2.0
"""Retest group assignments without imposing disjoint sets of atoms."""
from finish import *
def exchange(e,q,w,seed):
    r,b,c=w.shape;u=decode(e,q)
    p=proj(u);f=p.reshape(-1,D)
    y=(T(w)@p).reshape(-1,D)
    g=f@f.T;h=np.empty_like(g)
    m=matrix()
    for i in range(0,len(f),100):h[i:i+100]=(f[i:i+100]@m)@f.T
    del m
    x=f@y.T;h-=x@x.T
    q1=q.copy()
    order=np.random.default_rng(seed).permutation(r)
    gains=[]
    for j in order:
        # All rows, including those in other groups, are legal replacements.
        ix=np.arange(j*b,j*b+b)
        G=g[np.ix_(ix,ix)];X=x[:,j*c:j*c+c]
        Y=h[:,ix]+X@X[ix].T
        diag=np.diag(h)+(X*X).sum(1)
        def value(H):
            d=np.linalg.eigvalsh((H+H.T)*.5)[-c:].clip(0)
            return d@d
        L=np.linalg.inv(np.linalg.cholesky(G))
        old=value(L@Y[ix]@L.T)
        price=((w[j]@(w[j].T@G@w[j]))*w[j]).sum(-1)/np.diag(np.linalg.inv(G))
        best=old
        for a in np.argsort(price)[:4]:
            z=np.delete(np.arange(b),a)
            inv=np.linalg.inv(np.linalg.cholesky(G[np.ix_(z,z)]))
            S=g[:,ix[z]]@inv.T
            C=Y[:,z]@inv.T
            H=inv@C[ix[z]]
            den=1.-(S*S).sum(1)
            ok=den>1.e-6;ok[ix]=False
            den=den.clip(1.e-6)
            A=S@H
            d=(diag+((A-2*C)*S).sum(1))/den
            v=(C-A)/np.sqrt(den[:,None])
            val=np.where(ok,2*(v*v).sum(1)+np.maximum(d,0)**2,-np.inf)
            R=np.empty((b,b));R[:-1,:-1]=H
            for k in np.argpartition(-val,6)[:6]:
                R[:-1,-1]=R[-1,:-1]=v[k];R[-1,-1]=d[k]
                now=value(R)
                if now>best+1.e-13:
                    best=now;pair=(a,k)
        if best>old:
            a,k=pair;q1[j,a]=q.reshape(-1,75)[k]
            gains.append([int(j),int(a),int(k),float(best-old)])
    return q1,gains
def unique(u):
    v=u.reshape(-1,N)
    keep=[]
    G=(v@v.T)**2
    for j in range(len(G)):
        if not np.any(G[j,:j]>1-1.e-12):keep.append(j)
    return v[keep]
def two(u):
    r,b,_=u.shape
    # A and B may have different ranks after dropping exact copies.
    A,B=[unique(x) for x in (u[:r//2],u[r//2:])]
    if len(A)>len(B):A,B=B,A
    def white(x):
        return np.linalg.solve(np.linalg.cholesky((x@x.T)**2),proj(x))
    a=white(A);b=white(B)
    L,s,V=np.linalg.svd(a@b.T,full_matrices=False)
    m=matrix()
    def h(A):
        out=np.empty((len(A),len(A)))
        for j in range(0,len(A),96):out[j:j+96]=(A[j:j+96]@m)@A.T
        return out
    x=h(a);y=h(b)
    norm=np.vdot(m,m)
    del m,a,b
    f=L.T@x@L;g=V@y@V.T
    t=np.outer(s,s)
    den=1.-t*t;sel=den>1.e-11
    sq=norm-np.vdot(y,y)-np.sum((f-t*g)[sel]**2/den[sel])
    check=norm-np.vdot(x,x)-np.vdot(y,y)+np.vdot(g,g)-np.sum((g-t*f)[sel]**2/den[sel])
    assert abs(check-sq)<1.e-9
    return dict(two_supergroups_mHa=float(1000*np.sqrt(sq)),reverse_mHa=float(1000*np.sqrt(check)),
                half_ranks=[len(A),len(B)],singular=int((~sel).sum()))
def assignment(r):
    e,q,w=read('best_'+str(r));u=decode(e,q)
    value=replay(u,w);info=dict(shape=list(w.shape),pre=value,exchange=[],passes=[])
    final='assigned_'+str(r)
    for it in range(2):
        t,gains=exchange(e,q,w,it)
        val=1e7;take=0
        for n in [len(gains),max(1,len(gains)//3),1]:
            test=q.copy()
            for j,a,k,delta in sorted(gains,key=lambda x:-x[-1])[:n]:test[j,a]=q.reshape(-1,75)[k]
            trial=decode(e,test)
            g,val,_=covariance(trial,u,w,w.shape[2],6)
            if val<value and gains:
                take=min(n,len(gains));q,u,w,value=test,trial,g,val;break
        info['exchange'].append(dict(step=it,trials=gains,accepted=take,mHa=value))
        print(r,'exchange',len(gains),take,value,peak(),flush=True)
        for k in range(4):
            trial,ct,kept=sweep(e,q,u,w,[1.45,1.15,.95,1.8][k])
            v=decode(e,trial);g,y,_=covariance(v,u,w,w.shape[2],5)
            if y<value:q,w,u,value=trial,g,v,y
            info['passes'].append([k,ct,kept,value])
        write(final,e,q,w)
    w,value,_=covariance(u,u,w,w.shape[2],100)
    write(final,e,q,w)
    e,q,w=read(final);u=decode(e,q);psd=replay(u,w)
    assert abs(psd-value)<1e-5
    info.update(psd_mHa=psd,psd_gram_mHa=value,sha256=sha(final+'.npz'),**two(u))
    Path(final+'.json').write_text(json.dumps(info,indent=2))
    print(r,'PSD',psd,info['two_supergroups_mHa'],peak(),flush=True)
    s=signed(u,3500,4e-12)
    z=unique(u);low=float(np.linalg.eigvalsh((z@z.T)**2)[0])
    # Frobenius normal residual for coalesced raw coordinates is at most
    # max_j ||L_j||_2^2 times the whitened residual.
    high=float(np.linalg.eigvalsh((u@T(u))**2).max())
    if low>1.e-11:
        s['signed_lower_mHa']=float(np.sqrt(max(0,s['signed_mHa']**2-(1000*high*s['normal_residual']/low)**2)))
    info.update(**s,unique_rows=len(z),min_unique_gram=low,max_block_gram=high,peak=peak())
    Path(final+'.json').write_text(json.dumps(info,indent=2))
    print(r,s,peak(),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:assignment(int(s))
