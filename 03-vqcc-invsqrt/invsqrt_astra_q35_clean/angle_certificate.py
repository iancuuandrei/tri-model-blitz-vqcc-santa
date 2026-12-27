#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate and independently check rational dual certificates for this exact phase basis.
The chart fixes the integer number of turns already selected on each x.
"""
from __future__ import annotations
from pathlib import Path
from fractions import Fraction
import hashlib, json, math, sys, os, warnings
from itertools import chain
import numpy as np
from generator import ROOT,sha,check
S=Path(os.environ.get("VQCC_REFS",ROOT.parents[2]/"00-alphaevolve-arena/research/sota_repos"))
sys.path.insert(0,str(S/'manwithacat-tools/scripts'))
os.environ['QHDL_INVSQRT_REF_CACHE']=str(ROOT/'analysis/reference.npz')
import qhdl_bitsim as B
SOURCE=ROOT/'output/invsqrt.kmx'
DEST=ROOT/'analysis/angle_certificate.json'
N=3_133_452
def matrix(xs=None):
    ops,hdr,xq,nq=B.load(SOURCE)
    inds=[i for i,o in enumerate(ops) if o.code==B.C_ZPOW and o.angle%(1<<61)]
    check(len(inds)==33,'expected 33 non-T phases')
    units=[ops[i].angle if ops[i].angle<(1<<63) else ops[i].angle-(1<<64) for i in inds]
    check(all(0<u<1<<61 for u in units),'choose the bracketing T grid individually')
    s=B.BitSim(ops,num_qubits=nq,x_qubits=xq,rows=xs)
    m=np.empty((len(inds),s.n),np.int8)
    def capture(i,sim):
        check(ops[i].cond<0 and sim.act is None,'guarded rotation')
        m[inds.index(i)]=B.unpack_bits(sim.q[ops[i].q[0]],sim.n)
    s.run(snaps=inds,on_snap=capture)
    check(s.x_restored() and s.scratch_clean() and not s.dirty,'failed zero-branch simulation')
    if xs is None: target,tol=B.invsqrt_reference()
    else:
        rs=[math.isqrt((1<<130)//int(x)) for x in xs]
        target=np.array([((r+1)//2)%(1<<64) for r in rs],np.uint64)
        tol=np.array([r>>25 for r in rs],np.int64)
    e=(s.phase_units()-target).view(np.int64)
    return m,e,tol.astype(np.int64),units,inds

def exact_dual(M):
    """Solve M.T @ w = (0,...,0,1) by exact elimination on a simplex support."""
    n,c=M.shape
    rows=[[Fraction(int(v)) for v in column]+[Fraction(j==c-1)] for j,column in enumerate(M.T)]
    piv=[]
    for j in range(n):
        pos=next((k for k in range(len(piv),len(rows)) if rows[k][j]),None)
        if pos is None:continue
        row=rows.pop(pos)
        a=row[j]
        row=[v/a for v in row]
        for k,r in enumerate(rows):
            if r[j]:rows[k]=[x-r[j]*y for x,y in zip(r,row)]
        rows.insert(len(piv),row)
        piv.append(j)
    check(all(r[-1]==0 for r in rows[len(piv):]),'inconsistent rational support')
    lam=[Fraction(0)]*n
    for i,p in enumerate(piv):lam[p]=rows[i][-1]
    check(min(lam)>=0 and sum(lam)==1,'dual infeasible')
    d=math.lcm(*(x.denominator for x in lam))
    z=[int(x*d) for x in lam]
    check(all(sum(zz*int(v) for zz,v in zip(z,column))==0 for column in M.T[:-1]),'bad cancellation')
    return z

def witness(a,e,t,u,pool,j=None,fixed=None):
    from scipy.optimize import linprog,OptimizeWarning
    n=len(pool)
    x=a[:,pool].T
    if j is not None:
        shift=fixed-u[j]
        err=e[pool]+x[:,j]*np.int64(shift)
        x=np.delete(x,j,axis=1)
    else:
        err=e[pool]
        shift=0
    M=np.column_stack([np.vstack([x,-x]),np.ones(2*n,dtype=np.int8)])
    rhs=np.r_[t[pool]-err,t[pool]+err]
    scale=max(1<<26,abs(shift)//32)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
        sol=linprog(np.r_[np.zeros(x.shape[1]),-1.0],A_ub=M,b_ub=rhs/scale,bounds=(None,None),method='highs-ds',
            options=dict(threads=1,parallel=False,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    check(sol.success,sol.message)
    hit=np.flatnonzero(sol.ineqlin.marginals < 0)
    weights=exact_dual(M[hit])
    num=sum(int(rhs[i])*w for w,i in zip(weights,hit))
    den=sum(weights)
    support=[[int(pool[i%n])+1,1 if i<n else -1,w] for w,i in zip(weights,hit) if w]
    return dict(column=j,fixed_units=fixed,numerator=num,denominator=den,upper_floor=num//den,terms=support)

def build():
    a,e,t,u,inds=matrix()
    slack=t-np.abs(e)
    check(int(slack.min())==38906787,'unexpected margin')
    pool=np.unique(np.r_[np.arange(512),np.argpartition(slack,1050)[:1050],np.linspace(0,N-1,200,dtype=int)])
    optimum=witness(a,e,t,u,pool)
    print('full basis margin',int(slack.min()),'dual integer upper',optimum['upper_floor'],flush=True)
    records=[]
    for j in range(len(u)):
        for f in [0,1<<61]:
            r=witness(a,e,t,u,pool,j,f)
            if r['numerator']>=0:
                err=e+np.int64(f-u[j])*a[j]
                more=np.unique(np.r_[pool,np.argpartition(t-np.abs(err),2000)[:2000]])
                r=witness(a,e,t,u,more,j,f)
            records.append(r)
        print('column',j,'bounds',*[r['upper_floor'] for r in records[-2:]],flush=True)
    data=dict(circuit=sha(SOURCE),n=N,chart='same integer unwrap as the generation at every x',units=u,
              ops=inds,primal_minimum=int(slack.min()),worst_x=int(slack.argmin())+1,primal_failures=int((slack<0).sum()),
              full=optimum,restricted=records)
    DEST.write_text(json.dumps(data,indent=1)+'\n')
def verify():
    d=json.loads(DEST.read_text())
    check(sha(SOURCE)==d['circuit'] and d['n']==N,'different circuit')
    rows=[d['full']]+d['restricted']
    xx=sorted({x for rec in rows for x,s,w in rec['terms']})
    check(all(1<=x<=N for x in xx),'illegal x')
    index={x:i for i,x in enumerate(xx)}
    a,e,t,u,inds=matrix(np.array(xx,dtype=np.int64))
    check(inds==d['ops'] and u==d['units'],'different basis')
    proof=set()
    for rec in rows:
        j=rec['column'];grid=rec['fixed_units']
        acc=[0]*len(u)
        num=den=0
        for x,s,w in rec['terms']:
            check(type(w)==int and w>0 and s in (1,-1),'invalid dual multiplier')
            i=index[x];ee=int(e[i])
            if j is not None:ee+=int(a[j,i])*(grid-u[j])
            num+=w*(int(t[i])-s*ee)
            den+=w
            for k in range(len(u)):acc[k]+=w*s*int(a[k,i])
        check(den>0 and not any(v for k,v in enumerate(acc) if k!=j),'dual fails to eliminate a free angle')
        check(num==rec['numerator'] and den==rec['denominator'] and num//den==rec['upper_floor'],'wrong exact bound')
        if j is not None and num<0:proof.add((j,grid))
    excluded=[j for j in range(len(u)) if (j,0) in proof and (j,1<<61) in proof]
    result=dict(sha256=d['circuit'],checked_duals=len(rows),distinct_witness_inputs=len(xx),
                fixed_chart_margin_floor=d['full']['upper_floor'],primal_minimum_recorded=d['primal_minimum'],
                negative_bounds=len(proof),excluded_columns=excluded,all_33_excluded=len(excluded)==33,
                largest_restricted_floor=max(r['upper_floor'] for r in d['restricted']))
    print(json.dumps(result),flush=True)
    (DEST.parent/'angle_proof_check.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    if '--build' in sys.argv:build()
    verify()
