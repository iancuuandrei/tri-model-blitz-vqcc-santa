# Modified by Astra #144 for dynamic shapes and bounded RTX search.
# Astra 98. See adapt98.py and NOTICE for changes.
# SPDX-License-Identifier: Apache-2.0
"""Transfer only the low-normalization coefficients of an identical physical base."""
from polish96 import *
def anchor(path):
    cfg=json.loads((path/'config.json').read_text())
    assert cfg['source_run'] in ('anchor96','endgame')
    src=HERE/'runs'/cfg['source_run']
    fitpath=src/'joint0_0.npz'
    if cfg['source_run']=='endgame':
        selected=json.loads((src/'warm_start.json').read_text())
        fitpath=src/(selected['selected']+'.npz')
        assert digest(fitpath)==selected['anchor']
    base=src/'base.npz'
    assert cfg['source']==digest(base) and digest(fitpath)==json.loads(fitpath.with_suffix('.cpu.json').read_text())['sha256']
    z=dict(np.load(fitpath))
    assert all(np.array_equal(z[k],np.load(base)[k]) for k in ('angle_words','tree_edges'))
    order=np.array(cfg['order'])
    idx=order[76:]-76
    assert np.array_equal(idx//B144,np.arange(A144-76)//B144)
    w=z['W'];o=z['H2_I']-w.sum(1)
    w=w.reshape(-1,C144)[idx].reshape(R144,B144,C144)
    info('same-grid coefficient warm start',digest(fitpath))
    savejson(path/'anchor.json',dict(sha256=digest(fitpath),base=digest(base),same_words=True,same_tree=True,stage='before discrete polishing'))
    return w,o
def rerun(name,steps,short):
    checkenv()
    source=HERE/'arms'/name
    path=HERE/'arms'/(name+'w')
    path.mkdir()
    assert not (source/'anchor.json').exists()
    for f in ('projected.npz','config.json'):shutil.copyfile(source/f,path/f)
    raw=Raw();raw.dual()
    solve_arm(raw,path,load(),steps,not short)
if __name__=='__main__':rerun(sys.argv[1],int(sys.argv[2]),'--screen' in sys.argv)


