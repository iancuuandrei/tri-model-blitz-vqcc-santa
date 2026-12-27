# SPDX-License-Identifier: Apache-2.0
"""Deterministic tests of the numerical objective, address map, bit operations and phase erasure."""

import unittest

import numpy as np

import fit
import paired
import race
import route
from audit import inspect

try:
    import kickmix as km
except ImportError:
    km = None


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8149)
        self.edges = np.array(
            [(p, k) for k, p in enumerate([(k - 1) // 2 for k in range(1, 76)], 1)]
        )

    def test_near_zero_jacobi_crossings_preserve_gram(self):
        from finish import rotate

        w = np.array([[[1.0, 0.0], [0.0, 1.0], [9.98e-31, 0.0]]])
        off = -w.sum(axis=1)
        rotated, offset = rotate(w, off, 2)
        before = np.concatenate((w, off[:, None]), axis=1)
        after = np.concatenate((rotated, offset[:, None]), axis=1)
        np.testing.assert_allclose(before @ fit.T(before), after @ fit.T(after), atol=1e-14)

    def test_packed_isometry(self):
        v = self.rng.normal(size=(1, 3, 76))
        a = v[..., None] * v[..., None, :]
        p = fit.pack(v)
        np.testing.assert_allclose(fit.matrices(p), a, atol=1.0e-13)
        np.testing.assert_allclose(np.linalg.norm(a), np.linalg.norm(p), rtol=1.0e-13)

    def test_joint_gradient_and_rank2(self):
        t = self.rng.normal(size=(1, 3, 75))
        w = self.rng.normal(size=(1, 3, 2)) * 0.2
        u, tape = fit.decode(t, self.edges, True)
        p = fit.pack(u)
        target = fit.gram(fit.pack(self.rng.normal(size=(1, 2, 76)) * 0.085))
        f, x, g, gw = fit.differential(p, w, target)
        gt = fit.grad_angle(u, tape, w, g, self.edges)
        k = 64
        penalty = 0.000003
        gt += penalty * k * np.sin(2 * k * t)

        def value(t, w):
            residual = fit.gram(fit.T(w) @ fit.pack(fit.decode(t, self.edges))) - target
            return 0.25 * np.vdot(residual, residual) + penalty * np.sum(np.sin(k * t) ** 2)

        dt = self.rng.normal(size=t.shape)
        dw = self.rng.normal(size=w.shape)
        eps = 1.0e-6
        numeric = (value(t + eps * dt, w + eps * dw) - value(t - eps * dt, w - eps * dw)) / (
            2 * eps
        )
        self.assertAlmostEqual(numeric, float(np.vdot(gt, dt) + np.vdot(gw, dw)), places=7)
        t[0, 1, 1] += np.pi / 64
        p2 = fit.pack(fit.decode(t, self.edges))
        d = (p2 - p)[0, 1]
        a = w[0, 1]
        z = a @ x[0] + 0.5 * (a @ a) * d
        pred = 4 * d @ f @ z + 2 * ((d @ d) * (z @ z) + (d @ z) ** 2)
        nf = fit.gram(fit.T(w) @ p2) - target
        self.assertAlmostEqual(float(np.vdot(nf, nf) - np.vdot(f, f)), float(pred), places=11)

    def test_gauge_and_free_branches(self):
        z = self.rng.integers(0, 256, (50, 75))
        z[:24, 0] = 0
        out = route.carry(route.gauge(z, self.edges, 8), self.edges, 8, 3)
        a = route.decode(z, self.edges, 8)
        b = route.decode(out, self.edges, 8)
        np.testing.assert_allclose(abs((a * b).sum(1)), 1.0, atol=1.0e-13)
        self.assertLess(out.max(), 128)
        d = route.delta(out, 7)
        restored = np.bitwise_xor.accumulate(d, axis=0).swapaxes(0, 1).reshape(len(out), -1)
        np.testing.assert_array_equal(restored[:, :75], out)
        self.assertFalse(restored[:, 75:].any())


class CompilerTests(unittest.TestCase):
    def test_selectcopy_factorization(self):
        from selectcopy import gf2

        rng = np.random.default_rng(59)
        a = rng.integers(0, 2, (32, 14), dtype=np.uint8)
        a[:, 10:] = a[:, :4] ^ a[:, 4:8]
        x, y = gf2(a)
        self.assertEqual(len(y), 10)
        np.testing.assert_array_equal((x @ y) & 1, a)

    @unittest.skipUnless(km, "Requires WSL kickmix")
    def test_split_selectcopy(self):
        from selectcopy import compile_select

        rng = np.random.default_rng(341)
        data = rng.integers(0, 128, (377, 3))
        keep = rng.random(377) > 0.4
        keep[32:64] = False
        for plan in [[(1, 21)], [(2, 21)], [(3, 12), (4, 6), (4, 3)], [(0, 21)]]:
            c, expected = compile_select(data, keep, 8, plan)
            inspected = inspect(c, expected, 8)
            self.assertLessEqual(inspected["qubits"], 128)
            np.testing.assert_array_equal(expected[: len(data)][keep], data[keep])

    def test_disjoint_truth(self):
        for f in (0, 1):
            for g in (0, 1):
                for a, b in [(0, 0), (0, 1), (1, 0)]:
                    self.assertEqual(paired.paired_truth(f, g, a, b), (a & f) ^ (b & g))

    def test_column_rank(self):
        rng = np.random.default_rng(99)
        a = rng.integers(0, 2, (70, 17), dtype=np.uint8)
        self.assertEqual(race.rank(a), 17)
        self.assertEqual(race.rank(np.c_[a, a[:, 4] ^ a[:, 0]]), 17)
        self.assertEqual(race.rank(np.zeros_like(a)), 0)

    def test_address_basis(self):
        rng = np.random.default_rng(92)
        for size in (64, 87, 92):
            f = rng.integers(0, 2, (23, size), dtype=np.uint8)
            coeff = paired.coefficients(f)
            basis = np.eye(size, dtype=np.uint8)
            basis[:, 0] = 1
            for i in range(64, size):
                basis[i, i - 63] = 1
            np.testing.assert_array_equal((coeff @ basis.T) % 2, f)

    def test_flow_fixture(self):
        a = np.arange(76 + 65 * 132)
        sizes = np.full(65, 80)
        slots = route.address(a, 92, [[3, 57, 42, 1], [5, 57, 49, 0]], 60)
        gap, taken = route.fill(sizes, 132, slots, 60 * 92)
        self.assertEqual(gap, 0)
        self.assertEqual(len(set(slots[taken])), 76 + 65 * 80)
        self.assertTrue(taken[:76].all())

    @unittest.skipUnless(km, "Requires WSL kickmix")
    def test_real_wire_count_and_negative_phase_control(self):
        params = np.array([[3, 57, 42, 1], [5, 57, 49, 0]])
        data = np.random.default_rng(59).integers(0, 128, (60 * 92, 3))
        circuit = paired.build(data, 8, params, 14, 60)
        table = data[route.address(np.arange(1 << 14), 92, params, 60)]
        meta = inspect(circuit, table, 8)
        self.assertEqual(meta["qubits"], 128)
        self.assertEqual(meta["toffoli"], 785)
        # Negative control on synthetic data only. Dropping one fixup must fail.
        lines = str(circuit).splitlines()
        idx = next(i for i, s in enumerate(lines) if s.startswith("CZ "))
        with self.assertRaises(AssertionError):
            inspect(km.Circuit("\n".join(lines[:idx] + lines[idx + 1 :])), table, 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
