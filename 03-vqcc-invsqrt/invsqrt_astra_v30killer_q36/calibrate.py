# SPDX-License-Identifier: Apache-2.0
"""Full-domain maximin fit using integer separation and one-thread simplex."""
from screen import Chart,brief
from core import *
from router import observable
from hsearch import spec
from scale import CODE
import json
def fit():
    chart=Chart('root')
    chart.prepare(spec(8,13,4,-4,0),CODE,4)
    assert chart.wrap==0
    k=chart.k
    end=1<<20
    chart.w[:end]=observable(chart.w[:end]>>k[:end],k[:end])
    chart.error=((chart.w.astype(np.uint64)<<28)-chart.tar).view(np.int64)
    r=chart.fit()
    print(brief(r),flush=True)
    assert r['margin']>0 and not r['free']
    (ROOT/'analysis'/'fit.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':fit()

