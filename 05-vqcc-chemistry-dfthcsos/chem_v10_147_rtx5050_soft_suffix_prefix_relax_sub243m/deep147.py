# SPDX-License-Identifier: Apache-2.0
import guard140
from common import *
from table import audit,export
import coupled as co,recover as re
from shared_residue import parity
def solve(tag,mode):
    src=ROOT/'exports'/(tag+'.npz')
    z=dict(np.load(src));q=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e)
    r=audit(q)
    parent=json.loads((ROOT/'receipts'/(tag+'.wave.json')).read_text())
    assert sha(src)==parent['sha256']
    locked=np.repeat(np.isin(np.arange(15),[b for j in parent['layout'] for b in (int(j)-1,int(j))]),5)
    fixed=q[:,locked].copy()
    old=q.copy()
    best=(np.inf,np.inf);rows=[];key='deep'+tag+mode
    for i,alpha in enumerate([8.,18.,32.,60.]):
        if mode=='one':
            y=co.tensor(co.decode(q[76:],e),w)
            H=raw.base-co.unpack(o.ravel()@y)
            q[:76],_,_=co.polish_one(H,q[:76],e,rounds=10,protected=locked)
            assert np.array_equal(q[:,locked],fixed)
        w,o,st=co.fit(raw,q,w,o,280,alpha,1.e-7 if i<2 else 3.e-8,.01977)
        assert np.array_equal(q[:,locked],fixed) and np.array_equal(parity(q),parity(old))
        assert all(audit(q)['M16'][j]==r['M16'][j] for j in map(int,parent['layout']))
        m=re.screen(raw,q,e,w,o)
        merit=(max(20,m['e1_mHa'],m['e2_mHa']),m['e2_mHa'])
        print(key,i,m,guard140.peak_rss_bytes(),flush=True)
        rows.append(dict(metrics=m,iters=st))
        if merit<best:
            best=merit
            path=export(key,q,e,w,o,'exports')
            save(ROOT/'receipts'/(key+'.wave.json'),dict(source=str(src),source_sha=sha(src),sha256=sha(path),tag=key,layout=parent['layout'],rank=audit(q)['M16'],best=dict(metrics=m,passed=best[0]==20),steps=rows,trial=dict(mode='deep'),projection=parent['projection']))
        if best[0]==20:break
if __name__=='__main__':solve(*sys.argv[1:])
