# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# Astra 98. See adapt98.py and NOTICE for changes.
# SPDX-License-Identifier: Apache-2.0
"""Transfer only the low-normalization coefficients of an identical physical base."""
from polish96 import *
def anchor(path):
    cfg=json.loads((path/'config.json').read_text())
    assert cfg['source_run'] in ('end9','end10','end41')
    src=HERE/'runs'/cfg['source_run']
    fitpath=src/'joint0_0.npz'
    if (src/'warm_start.json').exists():
        selected=json.loads((src/'warm_start.json').read_text())
        fitpath=src/(selected['selected']+'.npz')
        assert digest(fitpath)==selected['anchor']
    base=src/'base.npz'
    assert cfg['source']==digest(base) and digest(fitpath)==json.loads(fitpath.with_suffix('.cpu.json').read_text())['sha256']
    z=dict(np.load(fitpath))
    assert all(np.array_equal(z[k],np.load(base)[k]) for k in ('angle_words','tree_edges'))
    order=np.array(cfg['order'])
    idx=order[76:]-76
    assert np.array_equal(idx//127,np.arange(len(idx))//127)
    w=z['W'];o=z['H2_I']-w.sum(1)
    w=w.reshape(-1,w.shape[-1])[idx].reshape(w.shape)
    info('same-grid coefficient warm start',digest(fitpath))
    savejson(path/'anchor.json',dict(sha256=digest(fitpath),base=digest(base),same_words=True,same_tree=True,stage='before discrete polishing'))
    return w,o
