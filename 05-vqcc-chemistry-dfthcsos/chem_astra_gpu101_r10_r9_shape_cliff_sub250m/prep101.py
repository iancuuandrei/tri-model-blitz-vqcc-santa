# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
"""Decide the low-normalization start on identical words without changing the saved endgame."""
from receipt92 import *
def check():
    checkenv()
    p=HERE/'runs'/sys.argv[1]
    report=json.loads((p/'report.json').read_text())
    base=p/'base.npz'
    q=np.load(base)
    assert digest(base)==report['base']
    candidates=[]
    for r in report['trials']:
        f=p/(r['name']+'.npz')
        assert digest(f)==r['sha256']
        a=np.load(f)
        if r['passes'] and all(np.array_equal(a[k],q[k]) for k in ('angle_words','tree_edges')):
            candidates.append(r)
    anchor=min(candidates,key=lambda v:(not v['name'].endswith('_0'),v['official']['lambda_eff']))
    v=anchor['official']
    print(report['winner'],report['before'],anchor['name'],v,flush=True)
    savejson(p/'warm_start.json',dict(selected=anchor['name'],base=report['base'],anchor=anchor['sha256'],same_grid=True,metrics=v))
if __name__=='__main__':check()
