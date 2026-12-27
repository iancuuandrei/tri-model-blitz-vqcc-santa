# SPDX-License-Identifier: Apache-2.0
"""Exact sign gauges, first-body offset fit and guard-band check for an integer table."""
import argparse,hashlib
import numpy as np
from scipy.optimize import minimize,linear_sum_assignment
from chem import N, scale, i, j, step, decode, factors, problem, exact, pack, square
from pathlib import Path
import json

def signed(u,edges,gauges=None):
    """Choose the subtree orientation for every word using a prescribed signed gauge.
    A negative radius is passed up to the parent. Only the root's sign is discarded.
    Input u can be continuous, in which case this also rounds to the nearest grid.
    """
    u=u.copy()
    if gauges is None:gauges=np.zeros((*u.shape[:-1],N-1),int)
    z=np.empty((*u.shape[:-1],N-1),int)
    for k in reversed(range(N-1)):
        a,b=edges[k]
        x,y=u[...,a].copy(),u[...,b].copy()
        n=np.rint(np.arctan2(y,x)/step).astype(int)
        q=(n%64)^((((n>>5)&1)^gauges[...,k])<<6)
        z[...,k]=q
        u[...,a]=np.hypot(x,y)*np.where(((n-q)%128)==0,1.,-1.)
    return z

def gauge_check(words,edges):
    v=decode(words*step,edges)
    candidates=[]
    for mode,g in [('signed',None),('unsigned',(words>>5)&1)]:
        w=signed(v,edges,g)
        err=float(np.max(abs(pack(v)-pack(decode(w*step,edges)))))
        assert err<2.e-13
        candidates.append((mode,err,int((w!=words).sum())))
    return candidates

def one(v,h):
    d,Q=np.linalg.eigh(h)
    a,b=linear_sum_assignment(-abs(v@Q))
    paired=np.empty_like(d);paired[a]=d[b]
    residual=h-v.T@(paired[:,None]*v)
    cost=np.linalg.norm(residual)
    correction=np.empty_like(d)
    correction[b]=np.sum((v@residual)*v,axis=1)[a]
    return cost,residual-(Q*correction)@Q.T,d,Q

def metrics(v,w,o,G,h,const,full=True):
    x=factors(v[N:].reshape(*w.shape[:2],N),w)
    h1=h-square(o.ravel()@x)
    e1,_,d,_=one(v[:N],h1)
    lam=abs(d).sum()+.25*((abs(o+w.sum(1))+abs(w).sum(1))**2).sum()
    gap=float(const)+abs(d).sum()-d.sum()+.5*(o**2).sum()
    res=dict(error_1=float(e1),Lambda=float(lam),E_gap=float(gap),
        lambda_eff=float(np.sqrt(gap*(2*lam-gap))) if 0.<gap<2*lam else None)
    if full:res['error_2']=float(np.linalg.norm(x.T@x-G))
    return res

def optimize_one(u,w,e,ref,initial=None,iters=350):
    """Solve SOS gap minimization, then optimize the offsets against the decoded H1 rows."""
    x=factors(u,w)
    h=ref['h']; const=float(ref['const'])
    hx=h[i,j]*scale
    if initial is None:
        o=np.linalg.solve(x@x.T+1e-4*np.eye(len(x)),x@hx)
    else:o=initial.ravel().copy()
    def f(o,eps,v=None):
        h1=h-square(o@x)
        if v is None:d,Q=np.linalg.eigh(h1)
        else:err,g,d,Q=one(v,h1)
        sm=np.hypot(d,eps)
        gap=const+sm.sum()-d.sum()+.5*(o@o)
        grad=o-x@(((Q*(d/sm-1))@Q.T)[i,j]*scale)
        if v is None:return gap,grad
        excess=max(0.,3.914901-gap)
        return (.5*err**2+.004*gap+excess**2),(-x@(g[i,j]*scale)+(.004-2*excess)*grad)
    for eps in (.003,.0001,.000003):
        o=minimize(f,o,args=(eps,),method='L-BFGS-B',jac=True,
          options={'maxiter':iters,'gtol':1.e-10,'ftol':1.e-14}).x
    _,Q=np.linalg.eigh(h-square(o@x))
    t1=signed(Q.T,e)
    v=decode(t1*step,e)
    o=minimize(f,o,args=(1.e-7,v),method='L-BFGS-B',jac=True,
        options={'maxiter':iters,'ftol':1.e-14,'gtol':1.e-10}).x
    return o.reshape(w.shape[0],w.shape[2]),t1

def guard(path,output):
    """Move along analytic normal directions to leave platform-independent margin."""
    z=dict(np.load(path))
    ref=problem(); words=z['angle_words']; e=z['tree_edges']
    w=z['W']; o=z['H2_I']-w.sum(1)
    v=decode(words*step,e); u=v[N:].reshape(*w.shape[:2],N)
    print('gauge audit',gauge_check(words,e))
    print('original',metrics(v,w,o,**ref))
    p=pack(u); G=ref['G']; h=ref['h']
    x=factors(u,w)
    R=x.T@x-G
    gw=p@((x@R).reshape(w.shape[0],-1,len(scale)).transpose(0,2,1))
    # Keep w o fixed when opening the two-body and gap margins. This avoids
    # traversing the discontinuous one-body eigenvector assignment boundary.
    onorm=np.sum(o**2,axis=1)[:,None,None]
    wr=(w@o[...,None])*o[:,None,:]/onorm
    gw-=((gw@o[...,None])*o[:,None,:]/onorm)
    a=np.sqrt(1+2*5.e-8/np.sum(o**2))
    w=w+(1./a-1.)*wr-(6.e-9*.02/2)*gw/np.sum(gw**2)
    o=o*a
    x=factors(u,w)
    err,g,_,_=one(v[:N],h-square(o.ravel()@x))
    de=-x@(g[i,j]*scale)/err
    # Backtrack if the one-body matcher changes branches.
    for size in (6.e-9,1.e-9,1.e-10,1.e-11,1.e-12,0.):
        trial=o-size*de.reshape(o.shape)/np.dot(de,de)
        m=metrics(v,w,trial,**ref,full=False)
        if m['error_1']<.02 and m['E_gap']>3.91489801:
            o=trial
            break
    z['U']=u;z['W']=w;z['H2_I']=o+w.sum(1)
    report=metrics(v,w,o,**ref);print('guarded',report)
    assert report['error_1']<.02 and report['error_2']<.02 and report['E_gap']>3.914898 and report['Lambda']>49
    np.savez(output,**z)
    Path(output+'.json').write_text(json.dumps(report,indent=2)+'\n')

def finish(source,output):
    ref=problem();d=np.load(source)
    w,e,t=d['w'],d['edges'],d['t']
    assert np.max(abs(t/step-np.rint(t/step)))<1.e-7
    u=decode(t,e)
    o,w1=optimize_one(u,w,e,ref)
    allwords=np.vstack((w1,signed(u,e).reshape(-1,N-1)))
    v=decode(allwords*step,e)
    report=metrics(v,w,o,**ref)
    print('fit',report)
    if 0<report['E_gap']<2*report['Lambda'] and report['E_gap']>3.914898 and report['Lambda']>49 and max(report['error_1'],report['error_2'])<=.02:
        from dfthcsos.scoreinfra.reference import load_fixed_shifts
        np.savez(output,U=v[N:].reshape(u.shape),W=w,H2_I=o+w.sum(1),tree_edges=e,angle_words=allwords,**load_fixed_shifts())
    Path(output+'.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('output');p.add_argument('--guard',action='store_true')
    a=p.parse_args()
    (guard if a.guard else finish)(a.source,a.output)
