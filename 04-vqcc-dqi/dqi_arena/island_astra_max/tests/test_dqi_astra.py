"""Run with python -m pytest -q -p no:cacheprovider from this directory."""
from pathlib import Path
import math
import unittest
import numpy as np
import kickmix as km
from decoder import Decoder
from field import Field, basis, lin, xor, weight_law
from filters import factors
from gates import Gates
from slim import Slim
from verify import confidence, score, exhaustive, simulate, sample, syndromes


def scaled_inputs():
    pos,val=exhaustive(3,2)
    masks=np.column_stack([np.zeros(21,bool),np.eye(21,dtype=bool)])
    return np.repeat(pos,22,axis=1),np.repeat(val,22,axis=1),np.tile(masks,pos.shape[1])


def compile_here(cls,m,t):
    s=[]
    b=cls(m,t,s.append)
    b.run()
    c=km.Circuit(''.join(s))
    assert c.num_qubits==b.peak
    assert c.operation_statistics().num_toffoli_like==sum(b.cost.values())
    return c


class DecoderTests(unittest.TestCase):
    def test_exact_factors(self):
        f=Field()
        self.assertEqual(len(f.tensor[12]),45)
        for i in basis(12):
            for j in basis(12):
                self.assertEqual(f.mul(i,j),xor(z for x,y,z in f.tensor[12] if x&i and y&j))
        for n in (1,2,7,18,34,35):
            for k in (3,5):
                terms=factors(f,n,k)
                self.assertEqual(len(terms),n+k-1)
                for i in range(n):
                    for j in range(k):
                        out=[0]*(n+k-1)
                        for a,b,c in terms:
                            w=f.mul(a[i],b[j])
                            for h,v in enumerate(c):
                                out[h]^=f.mul(w,v)
                        self.assertEqual(out,[int(h==i+j) for h in range(n+k-1)])

    def test_all_reciprocals_and_phases(self):
        f=Field()
        gf=km.GF2Field(12,modulus=0x1053,primitive_element=2)
        s=[]
        g=Gates(f,s.append,12)
        a,b=g.alloc(),g.alloc()
        with g.reciprocal(a) as r:
            g.add(r,b)
        root,=g.alloc(1)
        g.x(root)
        g.residue_sign(a,root,list(range(12)))
        g.x(root)
        c=km.Circuit(''.join(s))
        self.assertEqual(c.operation_statistics().num_toffoli_like,66+39)
        sim=km.Simulator(4096,seed=109)
        inputs=np.arange(4096)
        inverses=np.array([gf.invert(lin(f.to_public,k)) if k else 0 for k in range(4096)])
        internal=np.array([lin(f.to_internal,int(k)) for k in inverses])
        for i in range(12):
            for wire in (km.q(i),km.b(i)):
                sim.write_across_shots(wire,((inputs>>i)&1).astype(bool))
        sim.do(c)
        actual=sum(sim.read_across_shots(km.q(i+12)).astype(int)<<i for i in range(12))
        np.testing.assert_array_equal(actual,internal)
        np.testing.assert_array_equal(sim.read_phase_flipped_across_shots(),np.bitwise_count(inverses&inputs)%2)
        for i in range(24,c.num_qubits):
            self.assertFalse(sim.read_across_shots(km.q(i)).any())

    def test_scaled_all_patterns_and_record_basis(self):
        c=compile_here(Slim,3,2)
        p,v,mask=scaled_inputs()
        self.assertEqual(p.shape,(2,1079*22))
        r=simulate(c,3,p,v,record=mask)
        self.assertEqual(int(r['error'].sum()),0)
        # The mask can only drive sign gates. Thus the basis test covers
        # all 2^21 masks by linearity, irrespective of the syndrome.
        for line in str(c).splitlines():
            if ' if b' in line and int(line.split(' if b')[1])<21:
                self.assertTrue(line.startswith(('Z ','CZ ')))
        self.assertEqual(c,km.Circuit.from_file('scaled.kmb'))
        self.assertEqual(c,km.Circuit.from_file('scaled.kmx'))

    def test_jump_and_pruning(self):
        p,v,mask=scaled_inputs()
        h=syndromes(3,p,v)
        early=(h[0]==0)&(h[1]!=0)
        self.assertTrue(early.any())
        r=simulate(compile_here(Decoder,3,2),3,p,v,record=mask)
        self.assertTrue(r['phase'][early].any())
        self.assertFalse(r['error'][~early].any())
        self.assertFalse((r['syndrome']|r['scratch']).any())

    def test_scoring(self):
        self.assertAlmostEqual(confidence(0,102400),0.0008660587301657926,places=15)
        self.assertAlmostEqual(score(1,1,0,102400)['R_eps'],1.1912604648115832,places=14)
        w=weight_law(35,12,2016)
        self.assertAlmostEqual(float(np.dot(np.arange(36),w)),31.04673733174661,places=10)
        self.assertTrue(math.isinf(score(1,1,102400,102400)['S_dqi']))

    def test_full_export(self):
        import json
        meta=json.loads(Path('dqi_astra.build.json').read_text())
        c=km.Circuit.from_file('dqi_astra.kmb')
        st=c.operation_statistics()
        self.assertEqual((c.num_qubits,st.num_toffoli_like,st.num_t_like),
                         (meta['Q_peak'],meta['N_Toffoli'],0))
        self.assertEqual(st.num_z_pow(),0)
        self.assertEqual(list(c.register_data['s']),[km.q(i) for i in range(840)])
        self.assertEqual(list(c.register_data['c']),[km.b(i) for i in range(49140)])
        p,v=sample(12,35,256,46283,True)
        v[:,:36]=np.where(np.arange(35)[:,None]<np.arange(36),3,0)
        r=simulate(c,12,p,v,seed=1211)
        self.assertEqual(int(r['error'].sum()),0)


if __name__=='__main__':
    unittest.main()

