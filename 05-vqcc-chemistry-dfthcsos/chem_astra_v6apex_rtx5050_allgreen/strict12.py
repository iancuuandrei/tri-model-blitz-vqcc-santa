# SPDX-License-Identifier: Apache-2.0
"""Move along the fixed-grid Pareto front with simultaneous gap control."""
from coupled import *
from trim import trim
def tune(raw,name,source,candidate,label):
    root=HERE/'runs'/name
    prev=root/source
    info=json.loads((prev/'report.json').read_text())
    path=prev/'candidates'/candidate/'candidate.npz'
    assert digest(path)==json.loads((path.parent/'dfthc_math.json').read_text())['archive_sha256']
    meta=rederive(path,json.loads((root/info['source']/'plans.json').read_text()))
    state=dict(np.load(path,allow_pickle=False))
    tie=layout(*state['W'].shape[:2])
    log=LogCPU(root/label)
    log('start',source=source,candidate=candidate,input_hash=digest(path))
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=state['tree_edges'],log=log,checks=reader,keep_words=True)
        recs=Coupled(raw,state).optimize(eng,'refit',[(2.4,.01974,1.91e-6,2.e-6,350),
              (3.,.01980,2.1e-6,1.e-6,400),(2.7,.01980,1.85e-6,8.e-7,420)])
        for i,r in enumerate(recs.copy()):
            a=r['official']
            if a['error_1']<.01995 and a['error_2']<.01995 and 46.935<a['lambda_eff']<46.936:
                recs.append(trim(eng,read_candidate(eng,r),'trim'+str(i),46.934985))
        best=min(recs,key=priority)
        fn=release(eng,name,meta,best) if admissible(best) else None
        savejson(log.path/'plans.json',meta)
        savejson(log.path/'report.json',dict(best=best,source=info['source'],archive=fn,followers=len(meta['plans'])))
        log('done',published=fn,metrics=best['official'])
if __name__=='__main__':
    raw=Raw();raw.dual()
    tune(raw,*sys.argv[1:])
