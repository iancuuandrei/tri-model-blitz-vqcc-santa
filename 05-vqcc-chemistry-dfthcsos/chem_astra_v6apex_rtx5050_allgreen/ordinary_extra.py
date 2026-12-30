# SPDX-License-Identifier: Apache-2.0
"""Bounded independent second ordering per ordinary batch."""
from compact import *
def extra(path):
    report=json.loads(path.with_suffix('.ordinary.json').read_text())
    assert report['sha256']==digest(path) and report['trials']==1
    with np.load(path,allow_pickle=False) as z:
        q=z['angle_words'];tree=z['tree_edges']
    g=controls(len(q))
    assert g==report['gauge']
    a=plant_sign_gauge(q,tree,5,g)[0]
    rows=[];alternatives=[]
    for base in report['batches']:
        k=base['k']
        x=a[:,k*5:k*5+5].copy()
        if k:x^=a[:,k*5-5:k*5]
        d=((x[:,:,None]>>np.arange(6))&1).astype('u1').reshape(len(a),30)
        seed=SEED+409
        data=fixed(d,seed+7919*k)
        result=compile_batch_61(a,k,g,[],seed=seed,n_threads=1,pairs_cached=data)
        assert result['peak_width']<=128 and result['truth_replayed'] and result['phase_witnesses_replayed']
        trial=dict(result,attempt=1,seed=seed)
        alternatives.append([base,trial])
        rows.append(min([base,trial],key=lambda item:item['ccx']))
        print(k,base['ccx'],trial['ccx'],flush=True)
    savejson(path.with_suffix('.alternatives.json'),alternatives)
    savejson(path.with_suffix('.ordinary.json'),dict(report,peak_rss=peak_rss(),trials=2,batches=rows,total=sum(x['ccx'] for x in rows)))
if __name__=='__main__':extra(HERE/sys.argv[1])
