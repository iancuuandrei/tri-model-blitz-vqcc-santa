# SPDX-License-Identifier: Apache-2.0
"""m=6: encode the old T0 in the parity of the corrected word.
Recalibrate on a physically constrained mask with no independent phase.
The odd/even branches of T have disjoint images, and the intervals
for T and T+2 are disjoint by direct exhaustive verification.
"""
from short_audit import *
def lp(w,base,ref,mask=0):
    e=((w.astype(np.uint64)<<28)-ref['ref']).view(np.int64)
    tol=ref['tol']
    cfg=base
    ix=np.argpartition(tol-np.abs(e+apply(w,cfg['delta'])+cfg['bias']),400)[:400]
    bits=np.arange(33,dtype=np.int64)
    sign=(mask>>bits)&1
    const=0 if not mask else (1<<33)-mask
    for _ in range(25):
        a=((w[ix,None]>>bits)&1)-sign
        A=np.column_stack([np.r_[a,-a],np.ones(2*len(ix))])
        b=np.r_[(tol[ix]-e[ix])/S-const,(tol[ix]+e[ix])/S+const]
        fit0=linprog([0]*33+[-1],A_ub=A,b_ub=b,bounds=(None,None),options=dict(threads=1))
        if not fit0.success:raise RuntimeError(fit0.message)
        z=fit0.x*S
        if z[-1]<-50:return dict(mask=mask,negative_screen=float(z[-1]))
        dd=np.rint(z[:-1]).astype(np.int64);bias=int(const*S-dd@sign)
        adj=e+apply(w,dd)+bias
        margin=tol-np.abs(adj)
        if margin.min()>=z[-1]-40:break
        ix=np.union1d(ix,np.argpartition(margin,200)[:200])
    return dict(mask=mask,margin=int(margin.min()),failures=int((margin<=0).sum()),
            worst_x=int(margin.argmin()+1),bias=bias,delta=dd.tolist(),
            phase=objective(int(margin.min()))if margin.min()>0 else None)
def run(j):
    db=front(j);ref=cache();t,q,c=formula(j)
    base=q+c+1
    rows=[]
    for name,f in [('published_by_lane',base),('even', (base&~1)+(t&1)),('odd',(base&~1)+1-(t&1)),
            ('ceil_even',((base+1)&~1)+(t&1)),('ceil_odd',((base+1)&~1)+1-(t&1))]:
        duplicates=all_pairs(f)
        if name!='published_by_lane':assert not duplicates
        u,w=evaluate(db,f)
        fit=lp(w,SPECS[j]['lp'],ref,0)
        row=dict(j=j,name=name,grid_repeats=duplicates,umin=int(u.min()),umax=int(u.max()),fit=fit)
        print(j,name,duplicates,fit.get('margin'),fit.get('negative_screen'),flush=True)
        rows.append(row)
    save('parity%d.json'%j,rows)
if __name__=='__main__':
    for j in (0,1):run(j)
