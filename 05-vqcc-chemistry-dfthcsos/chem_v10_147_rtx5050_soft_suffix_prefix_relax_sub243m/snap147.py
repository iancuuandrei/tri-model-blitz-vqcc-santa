# SPDX-License-Identifier: Apache-2.0
from deep147 import *
from snap132 import snap_h2i_manifold
def snap(tag):
    src=ROOT/'exports'/(tag+'.npz'); z=dict(np.load(src));q=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e);old=q.copy()
    rows=co.decode(q[:76],e);u=z['U']
    for i,alpha in enumerate([0,72.,110.,180.]):
        if alpha:w,o,st=co.fit(raw,q,w,o,280,alpha,1.e-7,.019845)
        m1=re.screen(raw,q,e,w,o)
        alt,st=snap_h2i_manifold(rows,u,w,o,raw.base,raw.g0,gap_target=3.9149015,max_iter=55,delta_lambda_budget=.04)
        m=re.screen(raw,q,e,w,alt)
        if m['e1_mHa']<m1['e1_mHa'] and m['E_gap']>3.914898:o=alt
        else:m=m1
        print(tag,i,m,guard140.peak_rss_bytes(),flush=True)
        assert np.array_equal(q,old)
        if max(m['e1_mHa'],m['e2_mHa'])<=20.0:
            dst=export('snap'+tag,q,e,w,o,'exports')
            parent=json.loads((ROOT/'receipts'/(tag+'.wave.json')).read_text())
            proj=parent['projection'];proj['score']=405*((6245 if w.shape[-1]==35 else 6439)+2*proj['total'])*m['lambda_eff']
            save(ROOT/'receipts'/(dst.stem+'.wave.json'),dict(source=str(src),source_sha=sha(src),sha256=sha(dst),tag=dst.stem,layout=parent['layout'],rank=audit(q)['M16'],best=dict(metrics=m,passed=True),trial=dict(mode='snap'),projection=proj))
            break
        if m['e2_mHa']>20.2:break
if __name__=='__main__':snap(sys.argv[1])
