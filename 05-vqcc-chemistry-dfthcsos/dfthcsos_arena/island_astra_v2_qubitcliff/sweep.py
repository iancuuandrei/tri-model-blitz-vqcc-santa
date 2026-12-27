# SPDX-License-Identifier: Apache-2.0
"""Full nondominated-shape sweep, using exact SpinFreeData_V1 PREPARE costs."""
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
import json
from bounds import CACHE
SAMPLE_SCORE=3355599588.3155365
def ilog(x):
    return np.ceil(np.log2(x)).astype(int)
def qr(x,m):
    k=np.maximum(0,(np.log2(x/m)*.5).astype(int))
    a=1<<k
    d=a*np.where(x>2*m*a*a,2,1)
    return d,(x+d-1)//d+m*(d-1)
def model(r,b,c,bits):
    k=r*c
    j=ilog(k+76)
    x=j+10
    size,rom=qr(k+76,x)
    outer=8*j+rom+2*x+1+qr(k+76,1)[1]
    qo=ilog((k+76)/size)+size*x+j-2
    b2=ilog(b)+11
    block=qr(k*b,b2)[0]
    while True:
        bad=(ilog(k*((b+block-1)//block))+(block-1)*b2>=75*bits)
        if not np.any(bad):break
        block=np.where(bad,block//2,block)
    qi=ilog(b+1)-2+ilog(k*((b+block)//block))+(block-1)*b2
    step=np.minimum(block,1<<np.floor(np.log2(b)).astype(int))
    inner=k*((b+step)//step)+step*b2+qr(k,b+1)[1]+b+1+76+b2+8*ilog(b+1)
    per=2*j+22+ilog(b+1)+2+b2+10+ilog(r)+2
    return outer+inner+150*(2*bits-1),per,np.maximum(qo,qi)
def check(r,b,c,bits,row):
    m=SpinFreeData_V1(int(r),int(b),int(c),76,10,int(bits))
    p=m.outer_state_prep_qubit_cost()
    q=m.inner_state_prep_qubit_cost()
    expected=(m.outer_state_prep()+m.inner_state_prep()+m.givens_rotations(),
              p['persistent']+q['persistent'],max(p['temporary'],q['temporary']))
    assert tuple(row)==expected,(r,b,c,bits,row,expected)
def grid():
    # c > b is redundant for Gram accuracy. Explicitly count the unrestricted
    # grid separately, as greater c might improve the normalization.
    m=[]
    for b in range(1,16384//300+1):
        for c in range(1,16384//b+1):
            lo=(300+c-1)//c
            hi=16384//(b*c)
            if hi>=lo:
                rr=np.arange(lo,hi+1,dtype=np.int32)
                m.append(np.stack((rr,rr*0+b,rr*0+c)))
    return np.concatenate(m,axis=1)
def main():
    ranks=json.loads(Path('rank_bounds.json').read_text())
    lb=np.full(55,100000000)
    for k,item in ranks['cross_rank'].items():
        if int(k)<55:lb[int(k)]=item['min_R']
    r,b,c=grid()
    count=len(r)
    raw=r*b*c
    with np.load(CACHE/'femoco_ref_cache.npz') as data:
        h=data['H2_mat']
        eye=(data['rows']==data['cols'])*1.
        trace=(eye@h@eye-b*np.trace(h))/np.sqrt(76.**2-152.*b+2926.*b*b)
        del h
    passed=(r>=lb[b])&(r*np.minimum(b,c)>=290)&(trace<=.02000001)
    with np.load(CACHE/'femoco_ref_cache.npz') as f:
        base=float(22140.27335+f['ecore']-113*f['beta_1'])
    eff=np.sqrt(3.914898*base)
    out=dict(precision=[9,10,11,12],shape_count=count,necessary_conditions_passed=int(np.sum(passed)),
             score_multiplier_lower_bound=eff,score_multiplier_for_estimates=48.,
             objective='Exact PREPARE and Givens, direct unary QROM estimate or zero ANGLES floor. No fitted chemistry implied.',
             caps={},samples_checked=0)
    r,b,c,raw=(a[passed] for a in (r,b,c,raw))
    address=76+r*b
    sel=ilog(address)
    rng=np.random.default_rng(42)
    floors={};best={};front={}
    for bits in out['precision']:
        t,p,temp=model(r,b,c,bits)
        for i in rng.choice(len(r),size=min(1024,len(r)),replace=False):
            check(r[i],b[i],c[i],bits,(t[i],p[i],temp[i]))
            out['samples_checked']+=1
        for j in range(1,14):
            # A unary iteration ladder needs at most sel-1 working qubits.
            fit=2*sel-1+j*bits<=128
            q=p+temp+bits*j
            ta=2*((75+j-1)//j)*(address-2)
            tot=t+ta
            def entry(k,zero=False):
                return dict(R=int(r[k]),B=int(b[k]),C=int(c[k]),brot=bits,J=j,
                            rows=int(address[k]),selector=int(sel[k]),Q=int(q[k]),T_prep_givens=int(t[k]),
                            T_angles=0 if zero else int(ta[k]),score=float(q[k]*(t[k]*eff if zero else tot[k]*48.)))
            for cap in (4096,8192,16384):
                ok=fit&(raw<=cap)
                if not ok.any():continue
                if j==1:
                    k=np.argmin(np.where(ok,q*t,np.inf))
                    a=entry(k,True)
                    if cap not in floors or floors[cap]['score']>a['score']:floors[cap]=a
                k=np.argmin(np.where(ok,q*tot,np.inf))
                a=entry(k)
                if cap not in best or best[cap]['score']>a['score']:best[cap]=a
                # Pareto envelope over Q and the stated direct unary T model.
                z=np.full(int(q.max())+1,2**60,np.int64)
                np.minimum.at(z,q[ok],tot[ok])
                for iq in np.flatnonzero(z<np.minimum.accumulate(np.r_[2**60,z[:-1]])):
                    if (cap,iq) not in front or front[cap,iq][0]>z[iq]:
                        ix=int(np.argmax(ok&(q==iq)&(tot==z[iq])))
                        front[cap,iq]=(int(z[iq]),entry(ix))
    for cap in (4096,8192,16384):
        low=np.inf
        curve=[]
        for (f,q),(t,a) in sorted(front.items()):
            if f==cap and t<low:
                curve.append(a);low=t
        out['caps'][cap]=dict(after_bounds=int(np.sum(raw<=cap)),zero_angles_floor=floors.get(cap),direct_QROM_estimate=best.get(cap),pareto=curve)
    print(out['shape_count'],out['necessary_conditions_passed'],out['samples_checked'],best,floors)
    Path('sweep.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
