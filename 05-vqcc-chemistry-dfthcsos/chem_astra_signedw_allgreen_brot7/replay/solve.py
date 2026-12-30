# SPDX-License-Identifier: Apache-2.0
# Modified for signed fits. Allow 2e-10 absolute jitter in fp32 Armijo tests.
from fit import *
def solver(F,x,hist=10,eps=.002):
    x=x.clone()
    pre=F.pre(x,eps)
    m=hist
    s=x.new_zeros(m,x.numel())
    y=t.zeros_like(s)
    rho=x.new_zeros(m)
    base=x.clone()
    grad=t.zeros_like(x)
    cost=x.new_full((),float('inf'))
    rss=cost.clone()
    step=x.new_zeros(())
    slope=x.new_zeros(())
    count=x.new_zeros(())
    gamma=x.new_full((),.02)
    def loop():
        val,g,err=F.value_grad(x)
        accept=(val<=cost+.0001*step*slope+2e-10) | ((step<1.e-5)&t.isfinite(val))
        ds=x-base
        dg=g-grad
        prod=ds@dg
        good=(prod>1.e-21)&accept
        base.copy_(t.where(accept,x,base))
        grad.copy_(t.where(accept,g,grad))
        cost.copy_(t.where(accept,val,cost))
        rss.copy_(t.where(accept,err,rss))
        count.add_(accept)
        # Rejected moves do not update curvature. Keep the existing pairs.
        for arr,new in ((s,ds),(y,dg),(rho,1/prod.clamp(min=1.e-21))):
            arr.copy_(t.where(good,t.cat([arr[1:],new.unsqueeze(0)]),arr))
        a=[]
        d=grad
        for k in range(m-1,-1,-1):
            coeff=(s[k]@d)*rho[k]
            a.append(coeff)
            d=d-coeff*y[k]
        scaled=F.h0(d,pre)
        gamma.copy_(t.where(good,(prod/(dg@F.h0(dg,pre)).clamp(min=1.e-21)).clamp(.000001,10),gamma))
        d=scaled*gamma
        for k in range(m):
            coeff=(y[k]@d)*rho[k]
            d=d+(a[-1-k]-coeff)*s[k]
        slope.copy_(-(d@grad))
        step.copy_(t.where(accept,1.,step*.25))
        x.copy_(base-step*d)
    start=time.monotonic()
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):loop()
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph):loop()

    def solve(x0,steps):
        x.copy_(x0)
        base.copy_(x)
        cost.fill_(float('inf'))
        gamma.fill_(.02)
        for arg in [s,y,rho,grad,step,slope,count]:arg.zero_()
        for k in range(0,steps,120):
            for a,b in zip(pre,F.pre(base,eps)):a.copy_(b)
            x.copy_(base)
            step.zero_()
            for idx in range(min(steps-k,120)):
                graph.replay()
                if idx%24==23:t.cuda.synchronize()
            t.cuda.synchronize()
        return base.clone()
    return solve

