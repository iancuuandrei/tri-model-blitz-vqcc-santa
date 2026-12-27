# SPDX-License-Identifier: Apache-2.0
"""Fixed-offset null-space refit, using the V4 CPU Gram normal form."""
from refine import *
def polish(tag,steps=175):
    q,w,o,t,one,meta=from_screen(tag)
    check(np.vstack((one,q)),meta['plans'],0)
    z=materialize(np.vstack((one,q)),w,o,t)
    f=FixedGap(z,M)
    const=meta['final']['Lambda']-dm.lambda_h2(w,o);gap=meta['final']['E_gap']
    le=lambda wp:np.sqrt(gap*(2*(const+dm.lambda_h2(wp,o))-gap))
    def merit(z,eta):
        w,e2sq,ge,v,g=f.evaluate(z)
        gz=f.left.transpose(0,2,1)@(ge+eta*g)@f.right
        return float((.25*e2sq+eta*v)*1.e6),(gz*f.scale).ravel()*1.e6
    x=f.x0
    print(tag,"input",np.sqrt(f.e02)*1000,le(w),stats(),flush=True)
    for eta in [2.e-6,8.e-7,2.e-7,1.e-8]:
        opt=minimize(merit,x,args=(eta,),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1.e-13,gtol=1.e-8,maxcor=14,maxls=40))
        lo=0.;hi=1.
        if le(f.transform(opt.x))>46.9348:
            for _ in range(32):
                mid=.5*(lo+hi)
                if le(f.transform(x+mid*(opt.x-x)))<=46.9348:lo=mid
                else:hi=mid
        else:lo=1.
        x=x+lo*(opt.x-x)
        ww,e,_,_,_=f.evaluate(x)
        print(tag,eta,opt.nit,lo,np.sqrt(e)*1000,le(ww),stats(),flush=True)
        assert np.max(np.abs((ww-w)@o[:,:,None]))<1e-12
        if lo<1.:break
    wf,of=rotate(ww,o,iters=180)
    s=energy(decode(q,t),wf,of,one,t)
    assert abs(s['e2_mHa']-np.sqrt(e)*1000)<1.e-7
    meta.update(before_polish=meta['final'],final=s)
    store_screen(str(tag)+'f',q,wf,of,t,one,meta)
    print(tag,s,flush=True)
if __name__=="__main__":
    for tag in sys.argv[1:]:polish(tag)
