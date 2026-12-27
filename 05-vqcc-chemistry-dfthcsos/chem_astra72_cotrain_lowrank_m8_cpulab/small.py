# SPDX-License-Identifier: Apache-2.0
"""Reduced Council S2 lab. No use of the 76-orbital chemistry gate for this different objective."""
from v5 import *
from audit import audit
from scipy.optimize import minimize
import time, csv
source='r2_main_shl40_pair.npz';cp24='basin_S2_k0.01.npz'
hard=load(source);base=load(cp24)
M=np.load('m24.npy');idx=base['tie'];tree=hard['edges']
assert sha('m24.npy')=='aa7b1da629ef8da51f5746620b5aed8dd2962eadad13a21eb7fdb4034c6c1a97'
assert sha(source)=='ffc2d6af8d571f2c124c3fba3b6052e772232a7931cd6109e15b35a78f124068'
assert sha(cp24)=='20a1fbadedc64bbd9edc171de2d1d5e01f8dff2cc81d53f59bb10705b7c21f95'
i,j=np.tril_indices(24);sc=np.sqrt(1.+(i!=j))
rev=np.maximum.outer(np.arange(24),np.arange(24));rev=rev*(rev+1)//2+np.minimum.outer(np.arange(24),np.arange(24))
both=np.argsort(idx.ravel()).reshape(120,2)
assert (np.bincount(idx.ravel())==2).all() and (idx%8==np.arange(40)%8).all()
def add(x):return x.reshape(240,-1)[both].sum(1)
def model(u,w):
    p=(u[:,i]*u[:,j]*sc)[idx]
    y=(w.transpose(0,2,1)@p).reshape(-1,300)
    return p,y,y.T@y-M
def check_error(q,w):
    u=decode(q,tree)
    e=np.linalg.norm(model(u,w)[2])*1e3
    # Independent factorization through the official X reconstruction kernel.
    X=dm.reconstruct_x(u[idx],w).reshape(-1,24,24)
    F=X[:,i,j]*sc
    e2=np.linalg.norm(F.T@F-M)*1e3
    assert abs(e-e2)<1e-8
    return float(e)
def chart(th,w,curv=False):
    c=np.cos(th);s=np.sin(th)
    u=np.zeros((120,24));u[:,0]=1.
    amp=np.empty_like(th)
    for k,(a,b) in enumerate(tree):
        amp[:,k]=u[:,a];u[:,a]=amp[:,k]*c[:,k];u[:,b]=amp[:,k]*s[:,k]
    p,y,r=model(u,w)
    a=add(w@y.reshape(6,15,300))
    if curv:return ((a*a).sum(1)[:,None]*amp**2).clip(1.e-14)
    v=2*((a@r/sc)[:,rev]@u[:,:,None])[:,:,0]
    g=np.empty_like(th)
    for k in reversed(range(23)):
        a,b=tree[k]
        g[:,k]=amp[:,k]*(c[:,k]*v[:,b]-s[:,k]*v[:,a])
        v[:,a]=c[:,k]*v[:,a]+s[:,k]*v[:,b]
    return .25*np.vdot(r,r),g
def refit(th,w,n):
    # Council update: exact best PSD rank-15 block in a 40-ray span holding others fixed.
    u=dm.reconstruct_u_vectors(th/np.pi,tree)
    p,y,r=model(u,w)
    w=w.copy();Q,T=np.linalg.qr(p.transpose(0,2,1));target=Q.transpose(0,2,1)@M@Q
    for _ in range(n):
        for a in range(6):
            R=y@Q[a];R[a*15:a*15+15]=0.
            v,L=np.linalg.eigh(target[a]-R.T@R)
            w[a]=np.linalg.solve(T[a],L[:,-15:]*np.sqrt(v[-15:].clip(0)))
            y[a*15:a*15+15]=w[a].T@p[a]
    return w
def hard_moves(q,w,plans,book,steps):
    # Gauss-Newton block proposals, exact chemistry acceptance for the simultaneous batch.
    best=check_error(q,w)
    for _ in range(steps):
        th=STEP*signed(q);h=chart(th,w,True);_,g=chart(th,w)
        orig=best
        for safety in [1.05,1.35,1.8]:
            p,_=project(th-g/(2*h*safety),h,plans,fixed=book)
            if np.array_equal(p,q):continue
            val=check_error(p,w)
            if val+1.e-10<best:
                q=p;best=val;break
        if orig==best:break
        w=refit(STEP*signed(q),w,2)
        best=check_error(q,w)
    return q,w
def train(q0,w0,plans,kind,rhos):
    # Quadratic penalty continuation. The envelope is differentiated only with z and h frozen.
    th=signed(q0)*STEP;w=w0.copy();trace=[];best=np.inf
    for n,rho in enumerate(rhos):
        h=chart(th,w,True)
        z,book=project(th,h,plans,kind)
        scale=1./np.sqrt(h+np.median(h)*.003)
        def fg(x):
            t=th+scale*x.reshape(th.shape)
            f,g=chart(t,w);pen,pg=quadratic(t,h,z,rho)
            return (f+pen)*1e4,((g+pg)*scale).ravel()*1e4
        low=(-32*STEP-th)/scale;high=(31*STEP-th)/scale
        result=minimize(fg,np.zeros(th.size),jac=True,method='L-BFGS-B',bounds=np.column_stack([low.ravel(),high.ravel()]),
                  options=dict(maxiter=22,ftol=1.e-13,gtol=1.e-8,maxcor=9))
        th=th+scale*result.x.reshape(th.shape)
        w=refit(th,w,2)
        q,tags=project(th,chart(th,w,True),plans,kind)
        verify_book(q,plans,tags)
        wc=refit(STEP*signed(q),w,3)
        e=check_error(q,wc)
        trace.append(dict(rho=rho,hard=e,continuous=2000*math.sqrt(chart(th,w)[0]),steps=result.nit))
        if e<best:best=e;winner=q,wc,tags
    q,w,tags=winner
    q,w=hard_moves(q,w,plans,tags,10)
    w=refit(signed(q)*STEP,w,28)
    verify_book(q,plans,tags)
    return q,w,tags,trace
def derivative(q,w):
    rng=np.random.default_rng(42);t=signed(q)*STEP
    z=t+rng.normal(size=q.shape)*.003;h=chart(t,w,True)
    v=rng.normal(size=q.shape);v/=np.linalg.norm(v)
    def fg(x):
        f,g=chart(x,w);a,b=quadratic(x,h,q,.27);return f+a,g+b
    emp=(fg(z+v*1e-6)[0]-fg(z-v*1e-6)[0])/2e-6
    analytic=np.vdot(v,fg(z)[1])
    assert abs(emp-analytic)<1e-9 and abs((emp-analytic)/emp)<1.e-5
    return dict(numeric=emp,analytic=analytic)
def describe(tag,q,w,plans,book,trace):
    verify_book(q,plans,book)
    ex=q[idx.ravel()]
    for p in plans:
        y=parity(ex[:,p['idx']],p['P']).reshape(30,8)
        assert not (y^y[:,:1]^y[:1,:]^y[0,0]).any()
    # Full 240 tied two-body slots. All physical batches padded to J=5.
    row,detail=audit(ex,True)
    unique,_=audit(q,False)
    assert row['width8']<=128
    p=Path('m24')/(tag+'.npz')
    np.savez(p,q=q,w=w,edges=tree,tie=idx)
    z=load(p)
    e=check_error(z["q"],z["w"])
    result=dict(tag=tag,k=sum(p['k'] for p in plans),e2_mHa=e,ccx=row['CCX8_anf'],ccx_unique=unique['CCX8_anf'],
              mixed_sum=sum(row['delta_mixed']),transition_columns=sum(b['transition_M8']['output_rank'] for b in detail),
              peak_width=row['width8'],sha256=sha(p))
    dump(p.with_suffix('.json'),dict(result=result,plans=plans,labels=book,trace=trace,expanded=row,loaders=detail,unique=unique))
    print(tag,e,result['ccx'],result['transition_columns'],stats()['peak_RSS_bytes'],flush=True)
    return result
def main():
    Path('m24').mkdir(exist_ok=True)
    q=canonical(hard['q'],tree);w=hard['w']
    baseline=check_error(q,w);print("S2",baseline,flush=True)
    testinfo=dict(projection=test(),derivative=derivative(q,w))
    print(testinfo,flush=True)
    rows=[describe('council',q,w,[],[],[])]
    rhos=[.04,.09,.18,.35,.7,1.4,2.8,5.6,11.2]
    h=chart(signed(q)*STEP,w,True)
    for kind in ['sep','affine']:
        for k in [0,1,2,3,4,5,6,7,8]:
            if k==0 and kind=='affine':continue
            plans=build([(5,15),(15,23)],[k,k])
            z,book=project(signed(q)*STEP,h,plans,kind)
            suffix=kind+str(k)
            rows.append(describe('post_'+suffix,z,w,plans,book,[]))
            qw=refit(STEP*signed(z),w,28)
            rows.append(describe('refit_'+suffix,z,qw,plans,book,[]))
            v,b,tags,trace=train(q,w,plans,kind,rhos)
            rows.append(describe('joint_'+suffix,v,b,plans,tags,trace))
            store_rows(rows,testinfo,rhos)
def store_rows(rows,checks,rhos):
    zero={r['tag'].split('_')[0]:r for r in rows if r['k']==0}
    for r in rows:
        base=zero[r['tag'].split('_')[0]]
        r['delta_e2_mHa']=r['e2_mHa']-base['e2_mHa']
        r['delta_ccx']=r['ccx']-base['ccx']
        r['delta_M_at_B63_rate']=r['delta_ccx']*2*390*46.92998997874666/1e6
    dump('m24/summary.json',dict(inputs={s:sha(s) for s in [source,cp24,'m24.npy']},rows=rows,checks=checks,rhos=rhos,system=stats()))
    with open('m24/curve.csv','w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
if __name__=="__main__":main()