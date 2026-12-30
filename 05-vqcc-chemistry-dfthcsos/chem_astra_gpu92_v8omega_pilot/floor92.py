# SPDX-License-Identifier: Apache-2.0
"""Optimistic full-span relaxation of the exact archived projectors."""
from working_set import limit_rss,peak_rss
limit_rss(1040)
from weights92 import *
from receipt92 import cpu_info,load
import gc
def measure(raw,f):
    ref=json.loads((f.parent/'table.cpu.json').read_text())
    assert ref['sha256']==digest(f)
    with np.load(f) as z:
        u=decode(z['angle_words'][N:],z['tree_edges'])
        w=z['W']
    # Keep the entire economy Q, including any null-space completion. This cannot
    # make the relaxation less optimistic. No thresholded directions are removed.
    p=proj(u)
    q,r=la.qr(p.T,mode='economic',check_finite=False)
    recon=np.linalg.norm(q@r-p.T)
    orth=np.linalg.norm(q.T@q-np.eye(len(u)))
    assert max(recon,orth)<1.e-9
    core=q.T@raw.M@q
    residual=raw.M-q@core@q.T
    relaxed=1000*np.linalg.norm(residual)
    y=tensor(u,w)
    e=1000*np.linalg.norm(raw.M-y.T@y)
    assert abs(e-1000*ref['official']['error_2'])<1.e-7 and relaxed<e+1.e-8
    return dict(archive_sha256=ref['sha256'],table=ref['path'],shape=list(w.shape),error2_mHa=e,span_mHa=relaxed,
        excludes_weight_only_numerically=bool(relaxed>20.000001),orthogonality=orth,reconstruction=recon,
        min_R_diagonal=float(abs(r.diagonal()).min()))
def main():
    raw=Raw()
    out=[]
    for f in sorted(HERE.glob('runs/*/*/table.npz')):
        if f.parent.name not in ('primary','deep') or not (f.parent/'table.cpu.json').exists():continue
        row=measure(raw,f)
        out.append(row)
        print(row['table'],row['span_mHa'],peak_rss(),flush=True)
        gc.collect()
    savejson(HERE/'span.json',dict(records=out,process=cpu_info()))
if __name__=='__main__':main()
