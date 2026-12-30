# SPDX-License-Identifier: Apache-2.0
from common150 import *
from grid156 import *
from measure import src150
out={}
for name in ['11_127_37','11_127_35','12_111_35']:
    item=out[name]={}
    z=np.load('chem/diag_'+name+'_continuous.npz')
    meta=json.loads(Path('chem/stats_'+name+'_continuous.json').read_text())
    inv=np.argsort(meta['order'])
    h=z['h'][:,inv];ed=z['ed'][inv]
    assert np.array_equal(ed,np.load(c/name/'tree.npy'))
    s=h.sum(0)
    orders=dict(original=np.arange(75),measured=np.array(meta['order']),schur20=pack_order(ed,s,20))
    if name.startswith('11'):
        t=np.array(json.loads((src150/f'stiff_{name[-2:]}.json').read_text())['values'])[:,1]
        orders['e2_20']=pack_order(ed,t,20)
        assert np.array_equal(pack_order(ed,t,25),orders['measured'])
    for title,ms in list(LAYOUTS.items())[:3]:
        item[title]={}
        for tag,order in orders.items():
            raw=(s[order]*(1<<widths(ms))**2).sum()/s.sum()
            if tag=='measured':assert abs(raw-meta['layouts'][title]['independent']['fixed_ratio'])<1e-10
            item[title][tag]=raw
        print(name,title,{k:round(z,3) for k,z in item[title].items()})
g.safe_dump_json("compare_order.json",out)

