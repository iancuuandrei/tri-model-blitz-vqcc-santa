# SPDX-License-Identifier: Apache-2.0
from io import StringIO
from continuant import Continuant
from field import EXP, mul, inv, apply, PUBLIC
from random import Random

def make(t, constructor=Continuant, do_emit=True, test=False):
    buf=StringIO()
    c=constructor(buf.write if do_emit else None,0)
    h=c.begin(2*t)
    with c.solve(h) as (u,v,high):
        print('apex',len(c.live), c.peak, flush=True)
        if test: return c,buf.getvalue(),u,v,high
    c.finish(h)
    print(c.peak, c.width,sum(c.t.values()),c.t,flush=True)
    return c,buf.getvalue()

def shots(t, count=1024):
    rng=Random(310)
    cases = []
    for i in range(count):
        k = i%(t+1)
        support = rng.sample(range(4095),k)
        weights = [rng.randrange(1,4096) for _ in support]
        if i%7==0 and k>=2:
            weights[0]=0
            for j in range(1,k):
                weights[0] ^= mul(weights[j],EXP[(support[j]-support[0])%4095])
        row=[0]*(2*t)
        for a,w in zip(support,weights):
            for j in range(2*t):
                row[j] ^= mul(w,EXP[((j+1)*a)%4095])
        cases.append((row,support,weights))
    return cases

def simulate(t):
    import kickmix as km
    import numpy as np
    from dqi.verify_submission_dqi import to_bits
    c,src=make(t)
    k=km.Circuit(src)
    print(k.operation_statistics(),flush=True)
    cases=shots(t)
    sim=km.Simulator(batch_size=len(cases),seed=120)
    sim.clear_for_shot()
    reg=lambda x:km.array([km.q(i) for i in x])
    data=to_bits(np.array([[apply(PUBLIC,x) for x in row] for row,*_ in cases]),12)
    sim.write_across_shots(reg(range(24*t)),data)
    sim.do(k)
    output=sim.read_across_shots(reg(range(c.peak)))
    output[:24*t]^=data
    print('wrong',np.where(output.any(axis=0))[0][:20],np.where(sim.read_phase_flipped_across_shots())[0][:20],flush=True)
    assert not output.any() and not sim.read_phase_flipped_across_shots().any()
if __name__=='__main__':
    make(35,do_emit=False)
    simulate(7)
    simulate(35)
