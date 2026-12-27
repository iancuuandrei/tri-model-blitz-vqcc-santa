# SPDX-License-Identifier: Apache-2.0
"""Cost and reversible implementation of the split solver's Mobius bridge.

This module is a comparison path. The default submission uses the unsplit
continuant. The bridge acts on a regular boundary, u[0]*v[0] != 0, with
u,v arranged in descending order. Internal residual pivots may be zero.
"""
from io import StringIO
from random import Random
import json
from field import EXP, mul, sq, inv, polynomial_mul as conv, total
from tight import Tight


class Bridge(Tight):
    def inverse_unit(self,row):
        # The input series is 1 + z^2 row. Strip binomials 1+c z^i
        # and then reinsert their reciprocals. The stored coefficient
        # at degree i only participates as the control for its own step.
        a = [None,None]+row
        n = len(a)
        for undo in (False,True):
            pivots = range(2,(n+1)//2)
            for i in (reversed(pivots) if undo else pivots):
                if undo:
                    self.linear(a[i],a[2*i],sq())
                for k in range(2*i+1,n):
                    if 3*i>=n or n-i<=k<3*i:
                        continue
                    self.product(a[i],a[k-i],a[k])

    def common_scale(self,u,v,h,ratio,back):
        with self.reciprocal(v) as iv:
            with self.dot([(u,iv if ratio else v)]) as a:
                with self.reciprocal(a) as ia:
                    for i,x in enumerate(h):
                        h[i] = self.rescale(x,ia,a) if back else self.rescale(x,a,ia)

    def bridge(self,u,v,last,h,back):
        # W=[u*S] beginning at coefficient 2*k. Compute vW, apply
        # 1+z^2*vW -> (1+z^2*vW)^(-1), and then multiply by u/v.
        k = len(last)
        assert len(u)==k+1 and len(v)==k and len(h)>=k
        for row in (u,v):
            self.normalize(row,False)
        def first():
            self.stage = 'bridge first'
            if back:
                self.common_scale(u[0],v[0],h,False,True)
                self.shear(v[1:],h,True)
            else:
                self.shear(u[1:],h)
            self.moments(u[:0:-1],last,h[:k])
            if back:
                self.shear(u[1:],h,True)
            else:
                self.shear(v[1:],h)
                self.common_scale(u[0],v[0],h,False,False)
        def last_stage():
            self.stage = 'bridge last'
            if back:
                self.common_scale(u[0],v[0],h,True,True)
                self.shear(u[1:],h,True)
                self.shear(v[1:],h)
            else:
                self.shear(v[1:],h,True)
                self.shear(u[1:],h)
                self.common_scale(u[0],v[0],h,True,False)
        (last_stage if back else first)()
        self.stage = 'unit reciprocal'
        self.inverse_unit(h)
        (first if back else last_stage)()
        for row in (v,u):
            self.normalize(row,True)

    def split(self,h,k):
        lo,hi = h[:2*k],h[2*k:]
        state = (self.limit,self.compact) if hasattr(self,'limit') else None
        with self.solve(lo) as (u,v,last):
            a,b = u[::-1],v[::-1]
            self.bridge(a,b,last,hi,False)
            saved = self.limit,self.compact
            with self.solve(hi):
                pass
            self.limit,self.compact = saved
            self.bridge(a,b,last,hi,True)
            u[:],v[:] = a[::-1],b[::-1]
        h[:] = lo+hi
        if state is not None:
            self.limit,self.compact = state


def estimate(k=18):
    c = Bridge()
    h = c.begin(70)
    c.split(h,k)
    c.finish(h)
    return dict(split=k,qubits=c.peak,toffoli=sum(c.t.values()),stages=dict(c.t),
                excluded=['recombination','interpolation','search'])


def reference(u,v,last,h):
    n,k = len(h),len(last)
    w = conv(u,last+h)[k:k+n]
    den = [1,0]+conv(v,w)[:n-2]
    result = conv(u,w)[:n]
    for i in range(n):
        result[i] ^= total(mul(den[k],result[i-k]) for k in range(1,i+1))
    return result


def test_bridge(k=5,n=12,count=256):
    import numpy as np
    import kickmix as km
    from dqi.verify_submission_dqi import to_bits
    buf = StringIO()
    c = Bridge(buf.write,0)
    u,v,z,h = (c.words(i) for i in (k+1,k,k,n))
    out = c.words(n)
    c.bridge(u,v,z,h,False)
    for x,y in zip(h,out):
        c.linear(x,y)
    c.bridge(u,v,z,h,True)
    circuit = km.Circuit(buf.getvalue())
    sim = km.Simulator(batch_size=count,seed=361)
    sim.clear_for_shot()
    reg=lambda x: km.array([km.q(i) for i in x])
    rng = Random(749)
    data,expected = [],[]
    for i in range(count):
        a,b,d,f = ([rng.randrange(4096) for _ in row] for row in (u,v,z,h))
        a[0],b[0] = rng.randrange(1,4096),rng.randrange(1,4096)
        if i%3==0:
            f[0] = mul(inv(a[0]),total(mul(x,y) for x,y in zip(a[:0:-1],d)))
        data.append(a+b+d+f)
        expected.append(data[-1]+reference(a,b,d,f))
    sim.write_across_shots(reg(range(12*len(data[0]))),to_bits(np.array(data),12))
    sim.do(circuit)
    actual = sim.read_across_shots(reg([x for row in u+v+z+h+out for x in row]))
    assert np.array_equal(actual,to_bits(np.array(expected),12))
    assert not sim.read_across_shots(reg(sorted(set(range(c.peak))-c.live))).any()
    assert not sim.read_phase_flipped_across_shots().any()
    print('Bridge cases',count,'PASS',flush=True)


if __name__ == '__main__':
    print(json.dumps(estimate()),flush=True)
    test_bridge()

