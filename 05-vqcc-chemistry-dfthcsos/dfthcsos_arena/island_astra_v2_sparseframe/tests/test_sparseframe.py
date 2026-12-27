import unittest
import hashlib
import zipfile
import json
from pathlib import Path
import numpy as np
from mathframe import (N,P,Q,D,HERE,project,unit,hard,sample,reference,encode,decode,
                       gram_error,metric,one_error,adjoint,pack,CACHE)
from synth import mobius,coefficients,synthesize,deltas
from audit import check
from tradeoffs import folded
from refinal import price
from bounds import analytic_floors
from enumerate_small import enumerate_shapes

class TestMath(unittest.TestCase):
    def test_bounds_and_boxes(self):
        bounds=analytic_floors(46.78617)
        self.assertGreater(bounds['any_shape_brot_ge_7'],3355599588.4/80)
        self.assertGreater(bounds['pure_thc_box'],3355599588.4/25)
        for r,b,c in enumerate_shapes():
            self.assertGreaterEqual(r*min(b,c),290)
            self.assertLessEqual(r*b*c,8192)
            self.assertGreaterEqual(b,10)
    def test_isometry(self):
        rng=np.random.default_rng(42)
        v=unit(rng.normal(size=(8,N)))
        np.testing.assert_allclose(project(v)@project(v).T,(v@v.T)**2,atol=2.e-15)
        u=hard(v,12)
        self.assertTrue(np.all(np.count_nonzero(u,axis=1)==12))
        np.testing.assert_allclose(np.linalg.norm(u,axis=1),1.)

    def test_sign_gauge(self):
        _,_,_,tree=sample()
        rng=np.random.default_rng(17)
        for bits in range(7,11):
            a=rng.integers(1<<bits,size=(32,N-1))
            v=decode(a,tree,bits)
            z=encode(v,tree,bits)
            self.assertTrue(np.all(z>=0) and np.all(z<(1<<(bits-1))))
            np.testing.assert_allclose(project(v),project(decode(z,tree,bits)),atol=5.e-15)

    def test_free_angular_entries(self):
        u,_,_,tree=sample()
        a=encode(hard(u[0],12),tree,10)
        before,care=decode(a,tree,10,True)
        a[~care]=217
        after=decode(a,tree,10)
        self.assertGreater((~care).sum(),0)
        np.testing.assert_allclose(before,after,atol=1.e-14)

    def test_integer_gradient(self):
        _,_,_,tree=sample()
        rng=np.random.default_rng(20)
        a=rng.integers(512,size=(7,N-1)).astype(float)
        v=decode(a,tree,10)
        g=rng.normal(size=v.shape)
        jac,d=adjoint(a,tree,10,v,g)
        for k in [0,7,30,74]:
            m=np.zeros_like(a);m[:,k]=1.e-4
            delta=(decode(a+m,tree,10)-decode(a-m,tree,10))/2.e-4
            np.testing.assert_allclose(jac[:,k],(delta*g).sum(1),atol=1.e-10)
            np.testing.assert_allclose(d[:,k],(delta*delta).sum(1),atol=1.e-11)

    def test_ranks_and_constants(self):
        e=np.load(CACHE/'femoco_h2s_eigs.npz')['all_eigs']
        n=np.sum(e[e<0]**2)
        tail=np.sqrt(np.cumsum(np.sort(e[e>0])**2)[::-1]+n)
        self.assertEqual(int(np.flatnonzero(tail<=.02)[0]),290)
        self.assertEqual(int(np.flatnonzero(tail<=.0185)[0]),295)
        self.assertAlmostEqual(tail[280],.0233340232217358,places=12)
        t,_,g=reference()
        v=pack(np.eye(N))
        self.assertGreater((v@t@v-9*np.trace(t))/np.sqrt(76**2-18*76+81*D),.08)
        self.assertAlmostEqual(np.sqrt(-g*3.914898),46.78617959,places=7)
        a=np.load(HERE/'realigned.npz')
        self.assertAlmostEqual(float(np.sum(t*t)),float(a['plus'][0]+a['minus'][0]),places=9)

class TestCircuit(unittest.TestCase):
    def test_mobius_prefix(self):
        for size in (1,9,47,994):
            a=list(range(size))
            self.assertEqual(mobius(mobius(a)),a)

    def test_synthetic_dirty_target(self):
        x=np.random.default_rng(3).integers(512,size=(3976,3),dtype=np.int64)
        d=(x[:,0]+(x[:,1]<<10)+(x[:,2]<<20)).tolist()
        c=synthesize(d,10)
        self.assertEqual(c.count['CCX'],1117)
        self.assertEqual(0,c.count['Z_POW'])
        self.assertEqual(128,c.peak)
        self.assertGreater(check(c.lines,d,10),0)
        self.assertEqual(folded(10,3,2)['T_angles'],2*25*c.count['CCX'])
        # Falsification control. Remove a known live HMR phase correction.
        i=next(i for i,s in enumerate(c.lines) if s.startswith('CZ ') and s.endswith(' if b0'))
        with self.assertRaises(AssertionError):
            check(c.lines[:i]+c.lines[i+1:],d,10)

    def test_true_banks(self):
        z=np.load(HERE/'submission_sparseframe/submission.npz')['angle_words']
        for d in deltas(z,10):
            data,taps=coefficients(d,10)
            self.assertEqual(len(taps),81)
            for i,a in enumerate(mobius(data)):
                lanes=[a&((1<<30)-1),0,0,0]
                for j,(b,k) in enumerate(taps):
                    lanes[b+1]|=((a>>(j+30))&1)<<k
                x,y,w,r=lanes
                self.assertEqual([x,x^y,x^w,x^y^w^r],d[i*4:i*4+4])

    def test_verified_files(self):
        self.validate_entry(HERE/'submission_sparseframe',HERE/'verified.json',.0185)
        self.validate_entry(HERE/'submission_best_score',HERE/'best_score_verified.json',.02)
        self.validate_entry(HERE/'submission_9bit',HERE/'verified_9bit.json',.0185)

    def validate_entry(self,folder,receipt,threshold):
        summary=json.loads(receipt.read_text())
        self.assertEqual(summary['status'],'PASS')
        bits=summary['brot']
        self.assertEqual(summary['resources']['angles_qubits'],{9:118,10:128}[bits])
        self.assertEqual(len(list(folder.iterdir())),26)
        digest=hashlib.sha256()
        for i in range(25):
            digest.update((folder/f'angle_k_{i}.kmb').read_bytes())
        with zipfile.ZipFile(folder/'submission.npz') as z:
            for name in ('U','W','H2_I','H1_I','Hsym_lower','tree_edges'):
                digest.update(z.read(name+'.npy'))
        self.assertEqual(digest.hexdigest(),summary['submission_sha256'])
        u,w,o,tr=sample(folder/'submission.npz')
        z=np.load(folder/'submission.npz')['angle_words']
        self.assertEqual(summary['verified_shots'],len(z)*64)
        self.assertLess(z.max(),1<<(bits-1))
        v=decode(z[76:],tr,bits).reshape(u.shape)
        np.testing.assert_allclose(v,u,atol=4.e-15)
        if bits==10:self.assertEqual(len(np.unique(z[76:],axis=0)),3896)
        t,h,g=reference()
        m,mat,e,q=metric(h,g,v,w,o)
        m.update(error_1=one_error(z[:76],tr,bits,mat,e,q),error_2=gram_error(t,v,w))
        for k,val in m.items():
            self.assertAlmostEqual(summary['metrics'][k],val,places=8)
        self.assertLessEqual(m['error_2'],threshold)
        self.assertLessEqual(m['error_1'],.02)
        self.assertGreater(m['Lambda'],49.)
        self.assertGreater(m['E_gap'],3.914898)
        cost=price(w.shape,m['lambda_eff'],bits,3,summary['resources']['angles_toffoli'])
        self.assertAlmostEqual(summary['score']/cost['predicted_score'],1.,places=9)

    def test_interpolation(self):
        x=np.load(HERE/'submission_sparseframe/submission.npz')
        w=x['W']
        offset=x['H2_I']-w.sum(1)
        for bits in (8,9):
            name='lift8_0.npz' if bits==8 else 'submission_9bit/submission.npz'
            y=np.load(HERE/name)
            n=1<<(10-bits)
            np.testing.assert_allclose(y['W'],np.repeat(w/n,n,axis=1),rtol=0,atol=1.e-16)
            np.testing.assert_allclose(y['H2_I']-y['W'].sum(1),offset,rtol=0,atol=1.e-14)
            self.assertEqual(y['angle_words'].shape,(76+n*3900,75))
            c=json.loads((HERE/'lift.json').read_text())[f'lift{bits}_0']
            self.assertTrue(c['numeric_gates'])
            self.assertLess(c['error_1'],.020)
            self.assertLess(c['error_2'],.020)

if __name__=="__main__":unittest.main()
