# SPDX-License-Identifier: Apache-2.0
from masked import *
# One exact leave-one-out candidate comparison per old row. G^{-1} gives
# the dual norms. For a batch of replacements, retest the joint objective.
def swap(src,name,cut=1150,count=20,K=400):
    e,w,bits,U=get(src);keep,B=mask(U,cut);X,Y,S0=I[keep],J[keep],S[keep]
    Z=np.ascontiguousarray(modes(K)[:,keep])
    old=U[cut:].copy();rng=np.random.default_rng(411)
    n=len(old);history=[]
    def pack(v):
        return np.ascontiguousarray((v[:,X]*v[:,Y])*S0)
    F=pack(old);c,z=fit2(F,Z);best=float(np.linalg.norm(z)*1e3)
    log(name,'initial',best)
    for it in range(count):
        inv=np.linalg.inv(F@F.T);v=inv.diagonal()
        cc=np.einsum('ij,ij->i',c,c)
        step=rng.uniform(1.45,3.8,n)
        h=c@z;h*=((step/cc)[:,None]);h+=F
        trial=np.empty_like(old)
        for k in range(n):
            A=np.zeros((N,N));A[X,Y]=A[Y,X]=h[k]/S0
            trial[k]=optimize(e,A,B,w[cut+k],bits,3)
        T=pack(trial)
        # Also evaluate new masked residual atoms, seeded by high-energy coordinates.
        score=(z*z).sum(0)
        cand=[]
        for a in np.argsort(-score)[:40]:
            r=z[:,a]@z
            for t in range(2):
                H=np.zeros((N,N));H[X,Y]=H[Y,X]=r/S0
                if t==0:
                    d,V=np.linalg.eigh(H);wi=solve(e,H,V[:,np.argmax(abs(d))],sweeps=0)[0]
                else:wi=canon(e,u[None],bits)[0]
                u=optimize(e,H,B,wi,bits,4)
                p=(u[X]*u[Y])*S0
                r=(z@p)@z
            cand.append(u)
        trial=np.vstack((trial,cand));T=pack(trial)
        # Exact candidate gains for matching indices, plus all-to-all on the new fields.
        M=T@F.T;L=M@inv
        sq=np.einsum('ij,ij->i',T,T)-np.einsum('ij,ij->i',L,M)
        rz=T@z.T;rr=np.einsum('ij,ij->i',rz,rz)
        ll=L[:n].diagonal()/v
        gain=(rr[:n]+2*ll*np.einsum('ij,ij->i',rz[:n],c)+cc*ll*ll)/np.maximum(1.e-16,sq[:n]+ll*ll*v)-cc/v
        ll=L[n:]/v
        G=(rr[n:,None]+2*ll*(rz[n:]@c.T)+cc*ll*ll)/np.maximum(1.e-16,sq[n:,None]+ll*ll*v)-cc/v
        changes=[(gain[i],i,i) for i in np.flatnonzero(gain>1.e-16)]
        for t in range(len(G)):
            i=G[t].argmax()
            if G[t,i]>1.e-16:changes.append((G[t,i],i,t+n))
        changes.sort(reverse=True)
        taken=set();ok=[]
        for g,i,t in changes:
            if i not in taken:ok.append((g,i,t));taken.add(i)
        while ok:
            V=old.copy()
            for g,i,t in ok:V[i]=trial[t]
            Fp=pack(V)
            try:
                cp,zp=fit2(Fp,Z)
                val=float(np.linalg.norm(zp)*1e3)
            except np.linalg.LinAlgError:val=float('inf')
            if val<best:
                old=V;best=val;c=cp;z=zp;F=Fp;w[cut:]=canon(e,old,bits)
                np.savez(name+'.npz',tree_edges=e,words2=w,bits=bits)
                break
            ok=ok[:len(ok)//2]
        history.append([it,len(ok),int(sum(t>=n for _,i,t in ok)),best])
        log(name,*history[-1])
        save(name+'.json',dict(method='masked_swap',src=src,K=K,cut=cut,history=history,peak_bytes=peak()))
    del T,M,L,F,Fp,z,zp,c,cp,h,Z
    measure(name)
if __name__=='__main__':swap(*sys.argv[1:3],*map(int,sys.argv[3:]))


