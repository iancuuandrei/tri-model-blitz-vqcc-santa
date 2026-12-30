# SPDX-License-Identifier: Apache-2.0
"""Boundary, integer-invariance and input integrity checks. CPU, native Windows."""
from common import *
from gauge import rephase,grid
from coupled import decode
def main():
    e=np.array(json.loads(Path('inputs/tree15_0.tree.json').read_text())['edges'])
    stats=[]
    for stop in [1,5,15,25,35,45,55,65,75]:
        rng=np.random.default_rng(stop)
        x=rng.uniform(-200,200,(1500,75))
        x[::3,:]=rng.choice([-160.,-96.,-32.,0.,32.,96.,160.],size=x[::3].shape)
        x[1::3]=np.rint(x[1::3])
        y,info=rephase(x,e,stop)
        z,_=rephase(y,e,stop)
        assert np.array_equal(y,z)
        assert np.array_equal(y[1::3],np.rint(y[1::3]))
        q=grid(y[1::3,:stop])
        assert np.all(((q>>6)^(q>>5))&1==0)
        a,b=decode(x,e),decode(y,e)
        d=0.
        for i in range(0,len(x),80):
            v=a[i:i+80];w=b[i:i+80]
            d=max(d,float(abs(v[:,:,None]*v[:,None,:]-w[:,:,None]*w[:,None,:]).max()))
        assert d<1.e-12
        stats.append(dict(stop=stop,rows=len(x),max_projector_abs=d,**info))
    M=ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'M.npy'
    pins={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'inputs').iterdir()}
    pins.update(matrix=sha(M),context=sha('context.npz'))
    assert pins['matrix']=='2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e'
    assert pins['context']=='187b9b05959e58025ad0fe229fcb65898e440381f77fe4f4fa36ed9469054c30'
    assert sha('inputs/15_95_29.npz')=='3601901cfad57e48bffe3df5a102eae04f234277ade972a4ff45d6883040b8d4'
    assert sha('inputs/tree15_0.tree.json')=='3fe7dc9189dad45c134283f8694148ae61c2eabef0525fab96a0f6dfa07466b8'
    pins['matrix_path']=str(M)
    for name in ['stage_lm.py','fine4.py']:
        src=ROOT.parent/'chem_v9_113_brot6_jointgroup_and_colab'/'colab_v9_sub200m'/name
        assert sha(src)==sha(name)
        pins[name]=sha(name)
    src=ROOT.parent/'chem_v10_126_neon_phys_graph_tree_and_h2i_snap'/'handoff_a100'/'h2i_manifold_snap.py'
    assert sha(src)==sha(src.name)
    pins[src.name]=sha(src)
    save('receipts/invariants.json',dict(inputs=pins,gauge=stats,rss=peak()))
    print('Checks passed',max(r['max_projector_abs'] for r in stats),peak())
if __name__=='__main__':main()

