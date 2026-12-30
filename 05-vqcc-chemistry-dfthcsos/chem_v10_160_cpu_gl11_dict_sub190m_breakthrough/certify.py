# SPDX-License-Identifier: Apache-2.0
from start import *
from dfthcsos.verify import verify
import shutil
name='opt_opt_next_37_0_1'
def certify():
    p=Path('chem/'+name+'.npz');r=json.loads(p.with_suffix('.raw.json').read_text())
    assert r['sha256']==g.sha256_file(p) and r['chemistry_pass']
    out=Path('passing_C');out.mkdir(exist_ok=True)
    shutil.copyfile(p,out/'submission.npz')
    np.save(out/'tree_edges.npy',np.load(p)['tree_edges'])
    for j in range(15):
        src=Path('kmb')/f'real_{name}_{j}.kmb'
        shutil.copyfile(src,out/f'angle_k_{j}.kmb')
        assert np.array_equal(np.load('fixtures/'+src.stem+'.npz')['nxt'],np.load(p)['angle_words'][:,5*j:5*j+5])
    print('start',cap(),flush=True)
    info=verify(out,factorization=out/'submission.npz',tree_edges=out/'tree_edges.npy',format='kmb',shots_per_address=64)
    assert info['status']=='PASS' and info['verified_shots']==64*1473
    for k in ('lambda_eff','error_1','error_2'):
        assert abs(info['metrics'][k]-r['metrics'][k])<1e-10
    print(info,cap(),flush=True)
    g.safe_dump_json('official_C.json',info)
if __name__=='__main__':certify()

