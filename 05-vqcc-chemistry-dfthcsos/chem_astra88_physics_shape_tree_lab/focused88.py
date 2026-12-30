# SPDX-License-Identifier: Apache-2.0
"""Additional single-checkpoint nearest-rounding search. Kept apart from
the joint tree tournament. Rerank all entrants by packed physical error."""
from geometry88 import *
def main():
    out={}
    for c in [42,37]:
        u,w,o,e,Z,h,v=trialset(c)
        src=np.load(TREE);best=np.load('optimal_lowquant_tree.npy')
        mass=h@(u*u);ind=np.argsort(-h)
        rec=[]
        for seed in range(5):
            s=src if seed==0 else best if seed==1 else masked(mass,src,seed*17)
            for k,steps in [(184,30000),(512,7500),(1397,2800)]:
                x=ind[:k];s=improve(s,u[x]**2,h[x],1,1000+c+seed*3+k,steps)
            q=words(u,s)
            y=decode(q,s)
            E=error(y,w)
            a=f'focused_{c}_{seed}.npy';np.save(a,s)
            rec.append(dict(seed=seed,path=a,tree_sha=sha(a),raw=E,sign=check(s)))
            print(c,seed,E,flush=True)
        g=min(rec,key=lambda f:f['raw']);t=np.load(g['path'])
        q=words(u,t)
        u2=decode(q,t)
        q1=words(np.linalg.eigh(hprime(u2,w,o))[1].T,t)
        Q=chart0(np.vstack([q1,q]),t)
        d=decode(Q,t);root=check(t)[1]
        m=0.
        for j in range(32):
            z=Q^((64*((j>>(np.arange(75)%5))&1)).astype('u1'))
            m=max(m,np.max(np.abs(decode(z,t)-(-1)**((j&root).bit_count())*d)))
        assert m<1.e-14
        r=metric(t,Q,w,o)
        assert abs(1000*r['error_2']-g['raw'])<1.e-7
        out[c]=dict(trials=rec,winner=g,max_vec_err=m,official=r)
        dump('focused.json',out)
if __name__=='__main__':main()
