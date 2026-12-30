# SPDX-License-Identifier: Apache-2.0
from exp3b_exact_manifold_h2i import *
from guard126 import DIR_106
import sys
def apply(src,dest,steps,slack):
    with np.load(DIR_106/'context.npz') as z: ctx={k:z[k] for k in ['base','g0']}
    p=H2ISnapProblem(src,ctx)
    s=p.eval_exact(p.o0.ravel())
    o,w,info=optimize_on_gap_manifold(p,s['lambda_eff']+slack,3.91491205,steps,False)
    with np.load(src,allow_pickle=False) as z: payload=dict(z)
    payload.update(W=w,H2_I=w.sum(1)+o)
    np.savez(dest,**payload)
    info.update(e1_before=s['e1_mHa'],lambda_before=s['lambda_eff'],sha256=sha256_file(dest))
    return info
if __name__=='__main__':
    dest=ROOT/'exports/start.npz'
    info=apply(DIR_100/'release/submission.npz',dest,28,.000003)
    print(info,flush=True)
    save_json(ROOT/'receipts/start_snap.json',info)
