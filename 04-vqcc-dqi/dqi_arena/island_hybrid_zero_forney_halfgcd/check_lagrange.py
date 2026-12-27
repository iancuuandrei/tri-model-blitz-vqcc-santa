# SPDX-License-Identifier: Apache-2.0
"""Test the polynomial alone (including its deallocation) against exact roots."""
from io import StringIO
from lagrange import Lagrange
from field import EXP, polynomial_mul, mul, total, apply, PUBLIC
from check_core import shots
from theory import value


def estimate():
    c=Lagrange()
    h=c.begin(70)
    with c.solve(h) as (u,v,high):
        with c.lagrange(u,high):
            pass
        h[35:]=high
    c.finish(h)
    print(c.peak, c.width, sum(c.t.values()), c.t, flush=True)


def check(n=7,count=1024):
    import kickmix as km
    import numpy as np
    from dqi.verify_submission_dqi import to_bits
    from random import Random
    rng=Random(8823)
    cases=shots(n,count)
    src,expected=[],[]
    for i,(h,positions,weights) in enumerate(cases):
        u=[rng.randint(1,4095)]
        for p,w in zip(positions,weights):
            u=polynomial_mul(u,[EXP[p],1])
        u += [0]*(n+1-len(u))
        high=h[n:]
        src.append(u+high)
        expected.append(value(u,high,[]))
    buf=StringIO()
    c=Lagrange(buf.write,0)
    u,high=c.words(n+1),c.words(n)
    out=c.words(n)
    with c.lagrange(u,high) as (_,e):
        for x,y in zip(e,out):
            c.linear(x,y)
    circuit=km.Circuit(buf.getvalue())
    print(n, c.peak,len(circuit),sum(c.t.values()),flush=True)
    sim=km.Simulator(batch_size=count,seed=1337)
    sim.clear_for_shot()
    reg=lambda x: km.array([km.q(i) for i in x])
    sim.write_across_shots(reg(range((2*n+1)*12)),to_bits(np.array(src),12))
    sim.do(circuit)
    result=sim.read_across_shots(reg([i for word in u+high+out for i in word]))
    result ^= to_bits(np.array([a+b for a,b in zip(src,expected)]),12)
    residual=sim.read_across_shots(reg(sorted(set(range(c.peak))-c.live)))
    errors=[np.where(mask)[0] for mask in (result[:12*(2*n+1)].any(axis=0),
              result[12*(2*n+1):].any(axis=0),residual.any(axis=0),sim.read_phase_flipped_across_shots())]
    print('input, E, scratch, phase', [(len(x),x[:10]) for x in errors],flush=True)
    if len(errors[1]):
        k=errors[1][0]
        print('index',k,'input',src[k], 'expected',expected[k],'diff', (2**np.arange(12) @ result[12*(2*n+1):,k].reshape(-1,12).T).tolist())
    assert not any(len(e) for e in errors)


if __name__=='__main__':
    estimate()
    check(3)
    check(7)
    check(35)
