# SPDX-License-Identifier: Apache-2.0
"""m=6: use a parity code to guarantee full-domain injectivity at the
U boundary. During MAIN fix the independent low wire via affine CNOTs
only. Find a certificate by constraining only mandatory decision rows.
"""
from short_parity import *
def observables(db,f):
    p=db['p'].astype(np.int64)
    u=2*p+(f[(p>>6)+8192]&~1)
    w0=np.empty(N,np.int64);w1=np.empty_like(w0)
    for sl in batches():
        q=db['q'][sl].astype(np.int64)
        y,_=E.main_m(q,u[sl],6)
        w0[sl]=T.obs_standard(y,db['k'][sl].astype(np.int64))
        y,_=E.main_m(q,u[sl]|1,6)
        w1[sl]=T.obs_standard(y,db['k'][sl].astype(np.int64))
    return u,[w0,w1]
def taps6(db,u):
    # All pre-tail values of R are independent of U0 down to t=1.
    v=db['q'].astype(np.int64)-64;d=2*v+129
    k=np.minimum(7,db['k'].astype(np.int64))
    cols=[];keys=[]
    def add(key,val,lo,hi):
        for j in range(lo,hi):
            cols.append(((val>>j)&1).astype(np.uint8));keys.append((key,j))
    add('const',np.ones_like(u),0,1)
    add('v',v,0,6);add('k',k,0,3)
    add('seed',u-16,1,21)
    # The shifted origin has been removed in the initial signed remainder.
    r=(1<<27)+u-3*d*(1<<18)
    add('init',r,18,23)
    for t in range(17,0,-1):
        r-=np.where(r<0,-d,d)*(1<<t)
        add('post'+str(t),r,t,min(23,t+9))
    return keys,np.column_stack(cols)
def run(j):
    db=front(j);ref=cache();t,q,c=formula(j)
    f=q+c+1
    u,ww=observables(db,f)
    er=[((w.astype(np.uint64)<<28)-ref['ref']).view(np.int64)for w in ww]
    fs=(f&~1)+(t&1)
    assert not all_pairs(fs)
    p=db['p'].astype(np.int64);old=(p>>6)&1
    g=2*p+f[(p>>6)+8192]
    base=np.where(g&1,ww[1],ww[0])
    cfg=lp(base,SPECS[j]['lp'],ref,0)
    assert cfg['margin']>0
    def slack(config):
        return np.array([ref['tol']-np.abs(e+apply(w,config['delta'])+config['bias']) for w,e in zip(ww,er)])
    records=[]
    for sol in (cfg,None):
        if sol is None:
            sol,both=fit(ww,er,ref['tol'],cfg,allow=True,mask=0)
        else:both=slack(sol)
        lim=int(both.max(0).min())
        mins=both.min(0)
        ix=np.flatnonzero(mins<lim)
        keys,A=taps6(db[ix],u[ix])
        target=both[:,ix].argmax(0)^old[ix]
        rank,s,null=analyze(A,target)
        print(j,'margin',lim,'decisions',len(ix),'rank',rank,'solved',s is not None,flush=True)
        if s is None:
            order=np.argsort(mins[ix])
            lo=0;hi=len(order)
            while hi-lo>1:
                mid=(lo+hi)//2
                t0=order[:mid]
                if analyze(A[t0],target[t0])[1] is not None:lo=mid
                else:hi=mid
            lim=int(mins[ix[order[lo]]])
            t0=order[mins[ix[order]]<lim]
            rank,s,null=analyze(A[t0],target[t0])
            assert s is not None
            print('adjusted',lim,len(t0),flush=True)
        for t0 in sorted(null,key=lambda z:z.bit_count()):
            if (s^t0).bit_count()<s.bit_count():s^=t0
        used=[x for i,x in enumerate(keys) if s>>i&1]
        decision=old.copy()
        for sl in batches():
            keys1,A1=taps6(db[sl],u[sl])
            assert keys==keys1
            if s:decision[sl]^=np.bitwise_xor.reduce(A1[:,[i for i in range(len(keys)) if s>>i&1]],1)
        w=np.where(decision,ww[1],ww[0])
        cn=np.where(decision,both[1],both[0])
        assert int(cn.min())>=lim
        test=lp(w,sol,ref,0)
        print('true',int(cn.min()),len(used),test.get('margin'),test.get('negative_screen'),flush=True)
        records.append(dict(cnot=used,reoptimized=test,minimum_before_refit=int(cn.min()),
            forced=int(np.sum(mins<lim)),reachable_U_code=[int((u+old-16).min()),int((u+old-16).max())]))
    save('idle%d.json'%j,dict(N=N,variant=SPECS[j]['name'],grid=1<<20,duplicate_values=all_pairs(fs),candidates=records))
if __name__=='__main__':
    for j in (0,1):run(j)
