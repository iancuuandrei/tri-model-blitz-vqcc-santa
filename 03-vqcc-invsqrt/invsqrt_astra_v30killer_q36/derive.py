# SPDX-License-Identifier: Apache-2.0
"""Generate classifiers directly from integer recurrences, with no imported witnesses."""
from digit_search import patterns,work,synth,CP
from cofactor import cut,problem
from carry_search import liftgen
from synthesis import tree,chart
from core import *
import json
def derive(dev=False):
    s=patterns()
    out={}
    if dev:
        out=json.loads((ROOT/'tmp'/'best.json').read_text())
    for name,ns,target,budget,zero,start in work():
        if name in out:continue
        if name in ['16','15','14']:
            p=synth([s[n] for n in ns],target,3,limit=250000,internal=2)
            assert p;out[name]=dict(inputs=ns,**p)
        if name=='y5':
            p=synth([s[n] for n in ns],target,4,limit=200000,internal=2,seed='glucose4')
            assert p;out[name]=dict(inputs=ns,**p)
    cols=[s[n] for n in ['v6','v5','v4','v3','v2','y6']]
    out['nested']=tree(chart(cols,s['y5']),2)
    out['y4']=synth(cols[:4]+[s['y5']],s['y4'],2,limit=17000,internal=1)
    out['lift']=liftgen()
    for name in ['c1','y6']:
        vals=cut(problem(name))
        assert vals
        out[name]=dict(cuts=vals)
    print('synthesized',list(out),flush=True)
    (ROOT/'analysis'/'networks.json').write_text(json.dumps(out,indent=2))
    return out
if __name__=='__main__':derive('--dev' in sys.argv)

