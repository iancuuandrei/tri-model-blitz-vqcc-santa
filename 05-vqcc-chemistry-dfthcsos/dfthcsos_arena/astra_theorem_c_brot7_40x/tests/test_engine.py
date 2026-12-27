# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from align import coordinate
from compact import loss_grad
from compiler7 import carry, deltas, fill_inactive, gauge, make_circuit, mobius, split
from lift import mixture
from model import encode, decode, match, pack, unpack, phi, project, unit
from polish import jacobi
from refit import apply_adj, apply_j


class Algebra(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(349)
        self.edges = np.array([(j//2, j) for j in range(1,76)], dtype=int)

    def test_isometry(self):
        u = unit(self.r.normal(size=(5,76)))
        a = u[:, :, None] * u[:, None, :]
        np.testing.assert_allclose(pack(a), phi(u), atol=1e-14)
        np.testing.assert_allclose(unpack(pack(a)), a, atol=1e-14)
        np.testing.assert_allclose(np.sum(pack(a)**2), np.sum(a*a), rtol=1e-14)

    def test_signs_and_carry(self):
        words = self.r.integers(0,128,(32,75))
        words[:8,0] = 0
        words[8:16,0] = 32
        a = decode(words, self.edges, 7)
        g = gauge(words, self.edges, 7)
        self.assertLess(g.max(), 64)
        w, count = carry(g, self.edges, 7, 4)
        self.assertGreater(count,0)
        np.testing.assert_allclose(phi(a), phi(decode(w, self.edges, 7)), atol=3.e-15)
        np.testing.assert_allclose(phi(a), phi(decode(encode(a,self.edges,7),self.edges,7)), atol=3.e-15)
        series = np.bitwise_xor.accumulate(deltas(w,4),axis=0).transpose(1,0,2).reshape(len(w),-1)
        np.testing.assert_array_equal(series[:,:75],w)
        self.assertFalse(series[:,75:].any())

    def test_interpolation_is_first_order(self):
        w = np.arange(240).reshape(2, 120)+16
        for parts in ("4211","521","431"):
            q, mix = mixture(w, parts, 7, self.r)
            np.testing.assert_allclose(np.einsum("ijk,j->ik",q,mix), w/8.)
        # A matched angular mean does not make the projectors identical.
        words = self.r.integers(72, 300, size=(5,75))
        q, mix = mixture(words, "521", 7, self.r)
        out = np.einsum("ijd,j->id",phi(decode(q,self.edges,7)),mix)
        self.assertGreater(np.linalg.norm(out-phi(decode(words,self.edges,10))),1.e-6)

    def test_linearized_adjoint(self):
        p = self.r.normal(size=(3,7,9))
        x = self.r.normal(size=(3,4,9))
        dw = self.r.normal(size=(3,7,4))
        h = self.r.normal(size=(9,9))
        import refit
        from unittest.mock import patch
        with patch.object(refit,"D",9):
            self.assertAlmostEqual(float(np.vdot(apply_j(x,dw.swapaxes(-1,-2) @ p),h)),
                                   float(np.vdot(dw,apply_adj(p,x,h))),places=9)
        fitted = project(p,x,center=dw,reg=.003)
        grad = p @ (p.swapaxes(-1,-2) @ fitted - x.swapaxes(-1,-2)) + .003*(fitted-dw)
        self.assertLess(np.linalg.norm(grad),1.e-11)

    def test_tangent_loss(self):
        shape = (2,3,2)
        x = self.r.normal(size=2*3*(76+2))
        d = unit(self.r.normal(size=len(x)))
        z = self.r.normal(size=(2926,5))
        _, grad = loss_grad(x,shape,z)
        eps = 2.e-5
        diff = (loss_grad(x+eps*d,shape,z)[0] - loss_grad(x-eps*d,shape,z)[0])/(2*eps)
        self.assertAlmostEqual(diff, float(d @ grad), places=5)

    def test_coordinate_descent(self):
        u = unit(self.r.normal(size=(76,76)))
        h = u.T @ u
        initial = encode(np.linalg.eigh(h)[1].T,self.edges,7)
        before = np.linalg.norm(match(h,decode(initial,self.edges,7))[1])
        _, v = coordinate(h,self.edges,7,initial,sweeps=1)
        self.assertLess(np.linalg.norm(match(h,v)[1]),before)

    def test_rotations_with_tiny_coefficients(self):
        w = self.r.normal(size=(5, 37, 8))
        w[:,7,:] *= 1.e-90
        w[:,10,:] = 0.
        off = self.r.normal(size=(5, 8))
        def cost(v,o):
            return np.sum((abs(v).sum(1)+abs(o+v.sum(1)))**2)
        t,p = jacobi(w, off, 2)
        np.testing.assert_allclose(w@w.swapaxes(-1,-2), t@t.swapaxes(-1,-2), atol=1e-12)
        np.testing.assert_allclose((w*off[:,None]).sum(2), (t*p[:,None]).sum(2), atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(off),np.linalg.norm(p),places=11)
        self.assertLessEqual(cost(t,p),cost(w,off))

    def test_partial_boolean_table(self):
        for size in (64,92,101,140):
            x = self.r.integers(0,64,(size,4))
            active = self.r.random(size) < .24
            for f in (0,1,2):
                extension,basis = fill_inactive(x, active, f, include_tail=True)
                coeff = split(extension,f,7)
                self.assertFalse(np.any(coeff[~basis[:len(coeff)]]))
                np.testing.assert_array_equal(extension[:size][active],x[active])
                for i in np.flatnonzero(basis):
                    for j in range(int(i).bit_length()):
                        self.assertTrue(basis[i & ~(1 << j)])
        np.testing.assert_array_equal(mobius(mobius(x)),x)


class PhysicalCost(unittest.TestCase):
    def test_k2(self):
        from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
        for r,b,c,bits in [(16,24,21,7),(8,44,42,7),(65,180,31,7),(65,132,31,8)]:
            m = SpinFreeData_V1(r,b,c,76,10,bits)
            self.assertEqual(m.find_qroam_size_to_minimize_global_temp_ancilla(math.ceil(math.log2(b))+11),4)
            self.assertEqual(m.givens_rotations(),150*(2*bits-1))


class Circuits(unittest.TestCase):
    def test_folded_families_dirty_targets(self):
        import kickmix as km
        from dfthcsos.scoreinfra.circuits import register_layout, recover_words_from_circuits
        rng = np.random.default_rng(444)
        for f in (0,1,2):
            words = rng.integers(0,64,(72,11),dtype=np.int64)
            active = rng.random(72) < .32
            words,mask = fill_inactive(words,active,f)
            delta = deltas(words,4)
            family = tuple(make_circuit(block,7,f,mask) for block in delta)
            for circuit in family:
                self.assertLessEqual(circuit.num_qubits,128)
                self.assertNotIn("Z_POW",str(circuit))
            observed, layout, cost = recover_words_from_circuits(family,num_vectors=len(words),num_angles=11,
                                                                  shots_per_address=13,seed=91)
            np.testing.assert_array_equal(observed,words)
            self.assertEqual(cost,2*sum(c.operation_statistics().num_toffoli_like for c in family))
            shots = 72*8
            sel = np.tile(np.arange(72),8)
            addresses = ((sel[None,:] >> np.arange(7)[:,None]) & 1).astype(bool)
            for table, c in zip(delta,family):
                simulator = km.Simulator(batch_size=shots,debug_print=False,seed=116,counting_operations=True)
                simulator.use_same_registers_as(c)
                simulator.write_across_shots(layout.selection,addresses)
                dirty = rng.integers(0,2,(4,7,shots)).astype(bool)
                for j,word in enumerate(layout.words):
                    simulator.write_across_shots(word,dirty[j])
                simulator.do(c)
                self.assertFalse(np.any(simulator.read_phase_flipped_across_shots()))
                np.testing.assert_array_equal(simulator.read_across_shots(layout.selection),addresses)
                for j,word in enumerate(layout.words):
                    ref = (table[sel,j][None,:] >> np.arange(7)[:,None]) & 1
                    np.testing.assert_array_equal(simulator.read_across_shots(word),dirty[j]^ref)
                anc = [km.q(i) for i in range(c.num_qubits) if i not in layout.public_qubits]
                self.assertFalse(np.any(simulator.read_across_shots(km.array(anc))))


if __name__ == "__main__":
    unittest.main()
