# SPDX-License-Identifier: Apache-2.0
"""Protected focused continuation versus naive full release of the angular chart."""
from small import *
def polish_grid(q,w,plans,book,steps):
    # Generate joint syndrome proposals, score each distinct-row projected update
    # by its exact Gram perturbation. Refresh all targets and weights after each sweep.
    for _ in range(steps):
        th=STEP*signed(q);h=chart(th,w,True);_,g=chart(th,w)
        trial,_=project(th-g/(2*h*1.005),h,plans,fixed=book)
        z=signed(trial)*STEP-th
        gains=-z*(g+z*h)
        used=set();groups=[]
        for p in plans:groups.append(p['idx']);used.update(p['idx'])
        groups.extend([[k] for k in range(23) if k not in used])
        gain=np.stack([gains[:,v].sum(1) for v in groups],axis=1)
        order=np.argsort(-gain.ravel());n=len(groups)
        u=decode(q,tree);p,y,r=model(u,w)
        count=0;changed=set()
        coeff=np.zeros((120,90))
        for t,ix in enumerate(idx):coeff[ix,t*15:t*15+15]=w[t]
        cand=[];rows=[]
        for k in order:
            v,b=divmod(k,n);a=groups[b]
            if gain[v,b]<1.e-14:break
            old=q[v].copy();old[a]=trial[v,a]
            cand.append(old);rows.append(v)
        if not rows:break
        v0=decode(np.array(cand),tree)
        diff=(v0[:,i]*v0[:,j]-u[rows][:,i]*u[rows][:,j])*sc
        for t,b in enumerate(rows):
            if b in changed:continue
            c=coeff[b];a=c@y;d=diff[t];mu=c@c;h0=d@d;ab=a@d
            delta=4*(a@r@d)+2*mu*(d@r@d)+2*(a@a)*h0+2*ab**2+4*mu*ab*h0+mu**2*h0*h0
            if delta<-1.e-15:
                count+=1;q[b]=cand[t];changed.add(b)
                y+=np.outer(c,d);r+=np.outer(a+mu*d,d)+np.outer(d,a)
        if not count:break
        verify_book(q,plans,book)
        w=refit(STEP*signed(q),w,2)
    return q,w
def focused(q0,w0,plans,kind,rhos):
    start=signed(q0)*STEP;w=w0.copy();trace=[]
    h0=chart(start,w,True)
    initial,first=project(start,h0,plans,kind)
    # First projection itself is an incumbent. The angular chart stays local to the incumbent.
    q=initial.copy();tags=first
    w=refit(STEP*signed(q),w,6)
    best=check_error(q,w)
    trace.append(dict(stage='entry',hard=best))
    for n,rho in enumerate(rhos):
        th=STEP*signed(q);h=chart(th,w,True)
        soft=h<=np.quantile(h,.72)
        stiff_mult=np.where(soft,1.,6.)
        scale=1./np.sqrt(h*stiff_mult+np.median(h)*.002)
        def fg(x):
            t=th+scale*x.reshape(th.shape)
            f,g=chart(t,w);pen,pg=quadratic(t,h*stiff_mult,q,rho)
            return (f+pen)*1e5,((g+pg)*scale).ravel()*1e5
        lo=np.maximum(-32*STEP-th,-2.5*STEP)/scale;hi=np.minimum(31*STEP-th,2.5*STEP)/scale
        res=minimize(fg,np.zeros(th.size),jac=True,method='L-BFGS-B',bounds=np.column_stack([lo.ravel(),hi.ravel()]),
                     options=dict(maxiter=28,ftol=1.e-14,gtol=1.e-8,maxcor=9))
        temp=th+scale*res.x.reshape(th.shape)
        wt=refit(temp,w,2)
        new,book=project(temp,chart(temp,wt,True),plans,kind,None if n<3 else tags)
        wn=refit(STEP*signed(new),wt,4)
        verify_book(new,plans,book)
        before=check_error(new,wn)
        new,wn=polish_grid(new,wn,plans,book,4)
        val=check_error(new,wn)
        keep=val<best
        if keep:best=val;q,w,tags=new,wn,book
        trace.append(dict(stage=n,rho=rho,continuous=2000*math.sqrt(chart(temp,wt)[0]),hard=before,
                          after_polish=val,accepted=keep,best=best,steps=res.nit))
    q,w=polish_grid(q,w,plans,tags,10)
    w=refit(signed(q)*STEP,w,28)
    verify_book(q,plans,tags)
    return q,w,tags,trace
def run():
    data=json.loads(Path('m24/summary.json').read_text())
    rows=[v for v in data['rows'] if not v['tag'].startswith(('focus_','hard_'))]
    q=canonical(hard['q'],tree);w=hard['w']
    for kind in ['sep','affine']:
        for k in range(9):
            if k==0 and kind=='affine':continue
            plans=build([(5,15),(15,23)],[k,k])
            suffix=kind+str(k)
            v,tags=project(signed(q)*STEP,chart(signed(q)*STEP,w,True),plans,kind)
            ww=refit(signed(v)*STEP,w,6)
            v,ww=polish_grid(v,ww,plans,tags,34)
            ww=refit(signed(v)*STEP,ww,28)
            rows.append(describe('hard_'+suffix,v,ww,plans,tags,[]))
            v,b,tags,trace=focused(q,w,plans,kind,[.18,.32,.6,1.05,1.8,3.2])
            rows.append(describe('focus_'+suffix,v,b,plans,tags,trace))
            store_rows(rows,data['checks'],data['rhos'])
if __name__=='__main__':run()