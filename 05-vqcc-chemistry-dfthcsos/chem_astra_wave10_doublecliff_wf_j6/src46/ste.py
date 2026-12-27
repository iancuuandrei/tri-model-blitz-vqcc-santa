# SPDX-License-Identifier: Apache-2.0
"""Hard forward quantization of all orbital angles with identity pullback."""
from fit import *
def hard_phase(F,x,step,rounds=10):
    # All shadow coordinates are now free. The exact rounding branch of
    # Chart.value_grad is active, including on perturbed (off-grid) probes.
    F.mask.fill_(1)
    F.frac.fill_(1)
    F.ste.fill_(1)
    F.metric.zero_()
    F.penalty.zero_()
    tested=accepted=edits=0
    a,w=F.split(x)
    a.copy_(t.round(a/step)*step)
    start=float(F.value_grad(x)[2].sqrt())
    for k in range(rounds):
        val,grad,_=F.value_grad(x)
        ga,gw=F.split(grad)
        z,g,m,mu=F.stiffness(x)
        scale=2*(mu+.00006*mu.mean())*(m.square()+.0015**2)
        Q=F.inverse(w,g,.00018)
        dw=(Q@gw.unsqueeze(-1)).squeeze(-1)
        # One grid step plus an inverse-metric correction of the weights.
        change=ga.abs()*step-.5*scale*step**2
        diff=t.topk(change.flatten(),256,sorted=True)
        cand=diff.indices
        best=float(val);candidate=None
        for num in (256,96,32,12,4,1):
            ids=cand[:num]
            da=t.zeros_like(ga)
            da.view(-1)[ids]=ga.view(-1)[ids].sign()*step*.91
            for rate in (.0,.025):
                nxt=asvec(a-da,w-rate*dw)
                v,_,_=F.value_grad(nxt)
                tested+=1
                if float(v)<best:
                    best=float(v)
                    candidate=(nxt,num)
        if candidate is None:break
        x,num=candidate
        accepted+=1;edits+=num
        a,w=F.split(x)
        a.copy_(t.round(a/step)*step)
    err=float(F.value_grad(x)[2].sqrt())
    return x,dict(start=start,finish=err,tested=tested,accepted=accepted,edits=edits)
