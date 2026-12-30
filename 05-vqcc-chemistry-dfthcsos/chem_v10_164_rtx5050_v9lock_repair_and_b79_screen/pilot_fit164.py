# SPDX-License-Identifier: Apache-2.0
"""Fixed-word W-only controls. These are independent of co-training."""
from working_set import limit_rss,peak_rss
limit_rss(202)
import coupled as co
from chemistry import *
from table import export
from gentle164 import validate
import subprocess
M=np.load('M.npy',mmap_mode='r')
raw=Chemistry()
paths=[]
for m in (23,24):
    with np.load(ROOT/'inputs/old48.npz',allow_pickle=False) as z:
        e,w,o=z['tree_edges'],z['W'],z['H2_I']-z['W'].sum(1)
    q=np.load(ROOT/'runs'/f'pilot{m}.npy',allow_pickle=False)
    assert validate(q,m)==[m]*10
    u=co.decode(q[76:],e)
    w=co.exact_refit(u,w,M,24)
    y=tensor(u.reshape(*w.shape[:2],N),w)
    rows=co.decode(q[:N],e)
    o=co.absorb_one(raw,y,w,o,rows,cut=.01945)
    paths.append(export('pilot'+str(m),q,e,w,o,'exports'))
    print('rss',peak_rss(),flush=True)
subprocess.run([sys.executable,'-u','-B','replay164.py',*map(str,paths)],check=True)

