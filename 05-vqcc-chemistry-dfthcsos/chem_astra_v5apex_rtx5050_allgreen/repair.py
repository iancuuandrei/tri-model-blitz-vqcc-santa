# SPDX-License-Identifier: Apache-2.0
"""Run the one-body recovery after the book-preserving GPU continuation."""
import sys
from transition import (np,HERE,json,Raw,Checks,LogCPU,SimpleNamespace,digest,
                        check,recover,refine,finish,limit_rss)
def repair(name,stage):
    assert name.isalnum() and stage.isalnum()
    prev=HERE/'runs'/name/stage
    report=json.loads((prev/'report.json').read_text())
    path=HERE/report['path']
    assert path.resolve().is_relative_to(prev.resolve())
    meta=json.loads(path.with_suffix('.constraints.json').read_text())
    assert digest(path)==meta['sha256']==report['best']['archive_sha256']
    z=dict(np.load(path,allow_pickle=False))
    w=z['W'];q=z['angle_words'];tree=z['tree_edges']
    plans=meta['plans']
    check(q,plans,0)
    log=LogCPU(prev.parent/('repair'+stage))
    raw=Raw();raw.dual()
    tie=np.arange(w.shape[0]*w.shape[1]).reshape(w.shape[:2])
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=tree,log=log,checks=reader,keep_words=True)
        qp=refine(raw,q[76:],w,tree,plans,log,rounds=22)
        best=recover(eng,qp,w,plans,'repair')
        finish(eng,name,meta,best)
    assert 'torch' not in sys.modules
if __name__=='__main__':
    limit_rss(1480)
    repair(*sys.argv[1:])
