# SPDX-License-Identifier: Apache-2.0
"""Isolate the effect of gap retraction at fixed directions with a zero-tax W solve."""
from working_set import limit_rss,peak_rss
limit_rss(202)
import coupled as co
from chemistry import *
from table import export
import subprocess
M=np.load('M.npy',mmap_mode='r')
raw=Chemistry()
def measure(tag,q,e,w,o):
    path=export(tag,q,e,w,o,'exports')
    subprocess.run([sys.executable,'-u','-B','replay164.py',str(path)],check=True)
    return json.loads((ROOT/'receipts'/(tag+'.raw.json')).read_text())
for seed in ('old48','old45'):
    with np.load(ROOT/'inputs'/(seed+'.npz'),allow_pickle=False) as z:
        q,e,w,o=z['angle_words'],z['tree_edges'],z['W'],z['H2_I']-z['W'].sum(1)
    u=co.decode(q[76:],e)
    w=co.exact_refit(u,w,M,24)
    y=tensor(u.reshape(*w.shape[:2],N),w)
    rows=co.decode(q[:N],e)
    o=co.absorb_one(raw,y,w,o,rows,cut=.01945)
    tag='bcd_'+seed
    before=measure(tag+'_before',q,e,w,o)
    wh,oh=co.gap_retract(raw,y,w,o)
    after=measure(tag+'_retract',q,e,wh,oh)
    save('receipts/'+tag+'.json',dict(unretracted=before['name'],retracted=after['name'],
        delta=after['e2_mHa']-before['e2_mHa'],peak=peak_rss()))
    print('rss',peak_rss(),flush=True)

