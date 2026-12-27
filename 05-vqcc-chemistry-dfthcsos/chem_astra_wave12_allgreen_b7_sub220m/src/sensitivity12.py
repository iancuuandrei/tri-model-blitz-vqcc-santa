# SPDX-License-Identifier: Apache-2.0
"""Exact independent column perturbations. No training assets beyond the named fit."""
from packing12 import prepare
from topology import decode_on
from dual import makeY
from raw import *
import json
def audit(tag):
    z=dict(np.load(tag+'.npz',allow_pickle=False))
    ev,U,Y,O,mu1,mu2,amp=prepare(z)
    E=z['tree_edges'];q=z['angle_words'].astype(np.int64)
    base=np.linalg.norm(Y.T@Y-ev.v)
    s=np.linalg.norm(mu2[:,None]*amp,axis=0)
    rms=np.sqrt((amp[76:]**2).mean(axis=0))
    rows=[]
    for j in range(75):
        v=q[76:].copy();v[:,j]&=126
        u=decode_on(v,E)
        y=makeY(u.reshape(z['U'].shape),z['W'])
        e=float(1000*np.linalg.norm(y.T@y-ev.v))
        rows.append(dict(column=j,rms=float(rms[j]),weighted=float(s[j]),clear_e2_mHa=e,change_mHa=e-base*1000))
    top=sorted(rows,key=lambda x:x['change_mHa'])
    summary=dict(baseline_mHa=base*1000,amplitude_ratio=float(rms.max()/rms.min()),
        slope_ratio=top[-1]['change_mHa']/top[0]['change_mHa'] if top[0]['change_mHa']>0 else None,
        by_perturbation=[r['column'] for r in top],by_weighted_norm=np.argsort(s).tolist(),columns=rows)
    print(tag,summary['amplitude_ratio'],summary['slope_ratio'],top[:2],top[-2:],flush=True)
    Path(tag+'.sensitivity.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    for name in sys.argv[1:]:audit(name)
