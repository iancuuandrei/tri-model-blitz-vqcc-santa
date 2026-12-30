# SPDX-License-Identifier: Apache-2.0
"""Isolated structural test on #146. Do not treat projected words as chemistry passes."""
from working_set import limit_rss,peak_rss
limit_rss(202)
import gentle164 as gentle
from table import *
from coupled import chart_gradient
from v10_hybrid_compile_v159 import inspect_batch_v159
data={}
with np.load(ROOT/'inputs/old48.npz',allow_pickle=False) as z:
    q=gauge(z['angle_words'],z['tree_edges'])
    _,amp=chart_gradient(q,z['tree_edges'],np.zeros((len(q),76)))
    h=amp**2
    for m in (24,23):
        y=gentle.project(q,np.zeros_like(h),h,m)
        ranks=gentle.validate(y,m)
        info=[inspect_batch_v159(y[:,5*(i-1):5*i],y[:,5*i:5*i+5]) for i in range(5,15)]
        actual=[i['m'] for i in info]
        assert ranks==actual
        data[str(m)]=dict(m=actual,L=[i['L'] for i in info],changed=int((y!=q).sum()),
            low_bits=[i['active_masks'] for i in info],peak_rss=peak_rss())
        np.save(ROOT/'runs'/f'pilot{m}.npy',y)
        print(m,actual,data[str(m)]['L'],peak_rss(),flush=True)
save(ROOT/'receipts/pilot.json',data)

