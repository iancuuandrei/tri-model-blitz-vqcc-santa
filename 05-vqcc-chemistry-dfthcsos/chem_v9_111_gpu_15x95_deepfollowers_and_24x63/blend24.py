# SPDX-License-Identifier: Apache-2.0
"""Search a narrow continuous segment, with the two checkpoint gauges aligned."""
from chemistry import *
def main():
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    chem=Chemistry()
    mat=np.load('M.npy',mmap_mode='r')
    records=[json.loads(line) for line in Path('events.jsonl').read_text().splitlines()]
    refs={v['stage']:v for v in records if v['kind']=='phase24'}
    def read(j):
        path=ROOT/'runs'/refs[j]['file']
        assert sha(path)==refs[j]['sha']
        with np.load(path) as a:return a['U'],a['W'],a['H2_I']
    a,b,c=read(4)
    d,e,f=read(5)
    d=d*np.where((a*d).sum(-1,keepdims=True)<0,-1.,1.)
    # Align in the factor tensor metric before interpolating near the first endpoint.
    y=tensor(a,b).reshape(24,24,D)
    z=tensor(d,e).reshape(24,24,D)
    l,_,rt=np.linalg.svd(z@tr(y))
    rot=l@rt
    e=e@rot;f=(f[:,None]@rot)[:,0]
    del y,z
    best=refs[5]['e_c_mHa']
    for i,frac in enumerate((.15,.22,.28,.35,.45,.6,.75,.9)):
        u=normalized(a+frac*(d-a))
        w=b+frac*(e-b)
        wc,o,m=chem.correct(u,w,iterations=1100,spin=230)
        Y=tensor(u,wc)
        ec=float(np.linalg.norm(Y.T@Y-mat)*1000)
        accepted=m['lambda_eff']<=46.97 and ec<best
        log('interpolate',frac=frac,e_c_mHa=ec,accepted=accepted,**m)
        if accepted:
            best=ec;path=ROOT/'runs'/f'blend24_{i}.npz'
            np.savez(path,U=u,W=wc,H2_I=o,H1_I=chem.fixed['H1_I'],Hsym_lower=chem.fixed['Hsym_lower'])
            log('phase24',stage=i+6,file=path.name,e_c_mHa=ec,**m,sha=sha(path),frac=frac)
            dst=ROOT/'checkpoints'/'24_63_24.npz'
            dst.write_bytes(path.read_bytes())
            save(dst.with_suffix('.json'),dict(sha256=sha(dst),e_c_mHa=ec,**m))
        assert peak()<850000000
if __name__=='__main__':main()

