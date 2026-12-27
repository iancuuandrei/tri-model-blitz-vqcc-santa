# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
import numpy as np
import json

from bounds import N,D,P,Q,S,unpack
from compact import unit,value_grad,als,proj
from normalize import gauge,decode
from angles import pullback
from sweep import model,check
from pprm import zeta
from compiler import compile_batch,deltas
from audit import audit
from mixing import optimize
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import load_fixed_shifts

class Physical(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(21609)
    def test_isometry(self):
        v=self.rng.normal(size=(5,D))
        x=unpack(v)
        np.testing.assert_allclose(x[:,P,Q]*S,v,atol=1.e-13)
        np.testing.assert_allclose(x.reshape(5,-1)@x.reshape(5,-1).T,v@v.T,atol=1.e-10)
    def test_derivative_constrained(self):
        u=unit(self.rng.normal(size=(2,3,N)))
        w=self.rng.normal(size=(2,3,2))
        a=self.rng.normal(size=(D,4))*.01
        hh=np.sum((a.T@a)**2)
        loss,gu,gw=value_grad(u,w,a,hh)
        du=self.rng.normal(size=u.shape)
        dw=self.rng.normal(size=w.shape)
        def f(t):return value_grad(unit(u+t*du),w+t*dw,a,hh)[0]
        self.assertAlmostEqual((f(1.e-6)-f(-1.e-6))/2.e-6,float(np.sum(gu*du)+np.sum(gw*dw)),places=6)
        np.testing.assert_allclose(np.sum(u*gu,axis=2),0,atol=1.e-12)
    def test_jacobi(self):
        w=self.rng.normal(size=(3,6,5))
        wb=self.rng.normal(size=(3,5))
        t,h,log=optimize(w,wb,4)
        self.assertTrue(np.all(np.diff(log)<=1.e-9))
        x=np.concatenate((w,wb[:,None]),axis=1)
        y=np.concatenate((t,h[:,None]),axis=1)
        np.testing.assert_allclose(x@x.transpose(0,2,1),y@y.transpose(0,2,1),atol=1.e-11)
    def test_sign_lift(self):
        e=np.array([((i-1)//2,i) for i in range(1,76)])
        z=self.rng.integers(0,1024,(42,75))
        v=reconstruct_u_vectors(z/512.,e)
        g=gauge(v,e,10)
        self.assertLess(int(g.max()),512)
        u=decode(g,e,10)[0]
        np.testing.assert_allclose(abs(np.sum(v*u,axis=1)),1.,atol=1.e-12)
        _,live,_=decode(g,e,10,True)
        v0=decode(g,e,10,True)[0]
        g[~live]=355
        np.testing.assert_array_equal(v0,decode(g,e,10,True)[0])
    def test_pullback(self):
        e=np.array([((i-1)//2,i) for i in range(1,76)])
        z=self.rng.integers(0,512,(8,75))
        g=self.rng.normal(size=(8,76))
        coeff=self.rng.normal(size=z.shape)
        v=decode(z,e,10)[0]
        jac,metric=pullback(v,g,z,e)
        d=1.e-4
        dv=(decode(z+d*coeff,e,10)[0]-decode(z-d*coeff,e,10)[0])/(2*d)
        self.assertAlmostEqual(np.sum(dv*g),np.sum(jac*coeff),places=8)
        self.assertAlmostEqual(np.sum(dv**2),np.sum(metric*coeff**2),places=8)

class Circuits(unittest.TestCase):
    def test_non_power_prefix(self):
        for m in [17,33,994,1024]:
            v=[(271*i+1)^(i<<4) for i in range(m)]
            self.assertEqual(zeta(zeta(v)),v)
    def test_spinfree(self):
        for r,b,c in [(18,24,18),(14,21,22),(65,60,26),(65,60,24),(20,20,20),(32,16,16),(40,40,10)]:
            for beta in [7,9,10,11,12]:
                v=[np.array([i]) for i in [r,b,c]]
                a=model(*v,beta)
                check(r,b,c,beta,[t[0] for t in a])
    def test_physical_anchors_and_oracles(self):
        with np.load('ready26.npz') as data:
            z=data['angle_words']
            e=data['tree_edges']
            u=data['U']
            for k,v in load_fixed_shifts().items():np.testing.assert_array_equal(data[k],v)
        a=unit(reconstruct_u_vectors(z[76:]/512,e))
        np.testing.assert_allclose(abs(np.sum(a*u.reshape(-1,N),axis=1)),1.,rtol=0,atol=2.e-12)
        self.assertEqual(z.shape,(3976,75))
        for k,d in enumerate(deltas(z)):
            if k not in [0,12,24]:continue
            c,rank=compile_batch(d)
            self.assertLessEqual(c.qubits,128)
            self.assertEqual(c.cost['Z_POW'],0)
            self.assertEqual(c.cost['CCX'],1117)
            self.assertEqual(audit(c.text,d,12,30),c.cost['HMR'])
            if k==0:
                newer,_=compile_batch(d,quadratic=True)
                self.assertEqual(newer.cost['CCX'],1098)
                self.assertEqual(audit(newer.text,d,12,30),newer.cost['HMR'])
                broken=c.text.copy()
                broken.pop(next(i for i,s in enumerate(broken) if s.startswith('CZ ')))
                with self.assertRaises(AssertionError):audit(broken,d,12,30)

if __name__=='__main__':unittest.main()
