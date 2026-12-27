# SPDX-License-Identifier: Apache-2.0
"""Exact sign gauges, first-body offset fit and guard-band check for an integer table."""
import argparse,hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment
from chem import N, scale, i, j, step, decode, factors, exact, pack, square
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


def problem():
    import importlib.util
    d=Path(sys.argv[1])
    spec=importlib.util.spec_from_file_location('reference',d/'scoreinfra/reference.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    z=module.load_reference(module.check_fcidump())
    shifts=module.load_fixed_shifts()
    S=np.zeros((N,N));S[i,j]=S[j,i]=shifts['Hsym_lower']
    beta=float(shifts['H1_I'])-np.trace(S)*.5
    M=z['tei'][i[:,None],j[:,None],i,j]
    C=np.outer(S[i,j],i==j)
    G=(M+.5*(C+C.T))*scale*scale[:,None]
    return dict(G=G,h=z['h1_thc']-56.5*S+np.eye(N)*beta,const=module.UPPER_ENERGY-z['ecore']+113*beta)
if __name__=='__main__':
    import sys
    public=Path('inherited/public.npz')
    assert hashlib.sha256(public.read_bytes()).hexdigest()=='ac97465f1d42cd5301387d7b5345e9bd3146bc2c69321536fecd3b73b460f8ba'
    guard(public,'reguarded.npz')
    a=np.load('reguarded.npz');b=np.load('inherited/guarded.npz')
    for key in b:
        m=float(np.max(abs(a[key]-b[key])))
        print(key,m)
        if key in ['angle_words','tree_edges']:assert m==0
