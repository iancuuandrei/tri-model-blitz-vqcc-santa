# SPDX-License-Identifier: Apache-2.0
from orientation import planted_shift,canonical,controls
from schedule import plant_sign_gauge
from verify_tables import ranks
from resources import HERE,csv_file,digest,np,json
import states,chain
results=[]
for desc in sorted((HERE/'runs').glob('*/*/grid/state.json')):
    folder=desc.parent.parent
    info=json.loads((folder/'report.json').read_text())
    if not 'followers' in info:continue
    assert info['state']==digest(desc)
    meta=json.loads((folder/'plans.json').read_text())
    assert info['plan_sha256']==digest(folder/'plans.json')
    z=states.read(desc.parent);x=z['x'];tree=z['tree']
    off=planted_shift(len(x))
    q=canonical(x,tree,off)
    post,_=plant_sign_gauge(q,tree,5,controls(len(x)))
    assert np.array_equal(post,x^off)
    chain.check(post,meta['plans'])
    w=ranks(post,16)
    assert [i for i in range(1,15) if w[i]<=24]==[p['batch'] for p in meta['plans']]
    results.append(dict(name=folder.parent.name,stage=folder.name,followers=info['followers'],widths=' '.join(map(str,w)),
                        e2_mHa=info['e2_mHa'],provisional_one_body=True,state=digest(desc)))
csv_file(HERE/'diagnostic_widths.csv',results)
print('provisional grids',len(results))
