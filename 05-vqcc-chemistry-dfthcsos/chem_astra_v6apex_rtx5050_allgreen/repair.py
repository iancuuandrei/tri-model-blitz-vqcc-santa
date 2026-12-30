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
        from book_recover import incumbent
        from endgame import rank,constrained,read_candidate
        from sharp import sharpen
        from physics import decode
        from grouped import y_of
        y=y_of(decode(qp,tree),w)
        origin=next(x for x in (prev.parent).glob('f*r*/report.json')
                    if json.loads(x.read_text())['best']['archive_sha256']==report['parent_sha256'])
        source=HERE/json.loads(origin.read_text())['path']
        assert digest(source)==report['parent_sha256']
        parent=dict(np.load(source,allow_pickle=False))
        assert np.array_equal(parent['tree_edges'],tree)
        wp=parent['W'];op=parent['H2_I']-wp.sum(1)
        o,_=raw.offsets(y,w)
        rec=incumbent(eng,qp,w,q[:76],o,plans,'original')
        anchor=incumbent(eng,qp,wp,q[:76],op,plans,'parentweights')
        results=[rec,anchor]
        if anchor['official']['lambda_eff']<46.93497 and anchor['official']['error_2']<.02045:
            results+=constrained(eng,anchor,cap=46.93498,tag='parentnull')
        if rec['official']['lambda_eff']<46.9348 and rec['official']['error_2']<.02045:
            results+=constrained(eng,rec,cap=46.93485,tag='weight')
        best=min(results,key=rank)
        if not best['gate']:
            results.append(recover(eng,qp,w,plans,'repair'))
            best=min(results,key=rank)
        if best['official']['lambda_eff']<46.93497 and best['official']['error_2']<.02030:
            results+=sharpen(eng,read_candidate(eng,best),cap=46.93498)
            best=min(results,key=rank)
        finish(eng,name,meta,best)
    assert 'torch' not in sys.modules
if __name__=='__main__':
    limit_rss(1480)
    repair(*sys.argv[1:])
