# SPDX-License-Identifier: Apache-2.0
"""Numerical cross-check of production formulas via independent FP64 host calculations."""
from common150 import *
import job_04dd_v10_a100_planted_purehigh_sub235m as job
from measure import src150,schur156
from chem150 import vectors,basis,xy,residual,shape,idx,jdx,mul
F=next(w.parent.glob("chem_v10_147_*"))
job.runtime_path(F)
z=dict(np.load(c/'11_127_37/candidate.npz'))
ed=z['tree_edges'];q=z['angle_words'][76:]
W,C,S,beta,base=basis(z);r,b0,k=W.shape
U=vectors(z);u=U[76:]
h,grad=job.cpu_diagonal(q,W,ed,F)
assert np.max(abs(h-schur156(q,ed,W)))<1e-12
Y=xy(U,W);E=residual(Y,S)
Z=(W@Y.reshape(r,k,-1)).reshape(len(u),-1)
A0=Z@E
mass=np.einsum('ij,ij->i',Z,Z)
sq=(W**2).sum(-1).ravel()
known=np.load(src150/'diag_37.npz')['e2'][76:]
rows=[]
for j in (0,25,74):
    support=np.zeros(76)
    support[ed[j]]=1.
    for a0,b1 in ed[j+1:]:support[b1]=support[a0]
    # The derivative is the odd quarter-turn component on the affected subtree.
    qp=q.astype(float);qp[:,j]+=32
    v=job.decode156(qp,ed)*support
    assert np.max(abs((v*v).sum(1)-u**2@support))<2e-13
    acc=-u*support
    trace=[];first=[]
    for start in range(0,len(u),64):
        sl=slice(start,start+64)
        P,D,D2=u[sl],v[sl],acc[sl]
        F1=(D[:,idx]*P[:,jdx]+P[:,idx]*D[:,jdx])*mul
        G=(D2[:,idx]*P[:,jdx]+P[:,idx]*D2[:,jdx]+2*D[:,idx]*D[:,jdx])*mul
        tr=mass[sl]*(F1**2).sum(1)+((Z[sl]*F1).sum(1))**2+(A0[sl]*G).sum(1)+sq[sl]*((F1@E)*F1).sum(1)
        trace.extend(4*tr);first.extend(4*(A0[sl]*F1).sum(1))
    row=dict(edge=j,trace=sum(trace),max_diag_difference=float(np.max(abs(known[:,j]-trace))),
             max_gradient_difference=float(np.max(abs(grad[:,j]-first))))
    print(row,flush=True)
    assert row['max_diag_difference']<2e-11 and row['max_gradient_difference']<2e-11
    rows.append(row)
del E,Y,Z,A0
cases=[]
for name in job.NAMES:
    r,b0,c0=map(int,name.split('_'))
    size=r*b0*75
    n=540 if r==9 else 500
    counts=job.front_schedule(size,n)
    assert counts[-1]==size and np.all(np.diff(counts)>0)
    cases.append(dict(name=name,stages=len(counts),front=int(np.sum(counts<=15000)),angles=size))
# Exercise the exact 500-stage discrete scheduler without simulating an LM solve.
car=job.make_car5_rows(len(U))
x,mid=job.chart156(U,ed,car)
plan=job.GridLock(len(U),'P11_m20_m16_m14','independent')
th=x[76:]+mid[76:]
for target in job.front_schedule(h.size,500):
    m,val=plan.freeze_two(th,h,grad,int(target))
    th[m]=val/job.STEP156
proof=plan.freeze_one(x[:76],np.ones_like(x[:76]))
assert np.array_equal(np.rint(th).astype(int)%128,plan.q[76:])
g.safe_dump_json('tests156.json',dict(cpu_formula_checks=rows,schedule=cases,planes=proof,flips=plan.flips,
                                      peak=g.peak_rss_bytes()))
print('500-stage host test passed',plan.flips,g.peak_rss_bytes(),flush=True)

