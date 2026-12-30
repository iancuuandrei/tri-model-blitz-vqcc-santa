# SPDX-License-Identifier: Apache-2.0
"""Raw nearest-angle controls for the same cold phase, with two evaluator calls each."""
from endgame import *
from orientation import protected_tree,sign_certificate,plant,frame,shift
import states
def audit(name,stage):
    root=HERE/'runs'/name/'continuous'
    z=states.read(root/stage)
    u,w,e,tie=(z[k] for k in ['u','w','edges','tie'])
    raw=Raw();raw.dual()
    path=root/('rounding_'+stage)
    log=LogCPU(path)
    y=tensor(u,w,tie)
    ec=1000*np.linalg.norm(y.T@y-raw.M)
    o,_=raw.offsets(y,w,steps=1100)
    log('source',hash=digest(root/stage/'state.json'),e_c_mHa=ec)
    rows=[]
    with Checks(log) as checks:
        for label,edges in [('native',e),('protected',protected_tree())]:
            q=words(angles(u,edges))
            q=frame(q,edges,0)[0]
            eng=SimpleNamespace(raw=raw,tie=tie,edges=edges,log=log,checks=checks)
            rec=checks.trial(eng,label,q,w,None,o)
            safe=sign_certificate(edges);safe5=safe.reshape(15,5).all(1)
            err=0.;moves=0
            src=decode(q,edges)
            for color in range(32):
                temp,d,s=frame(q,edges,shift([color]))
                err=max(err,float(np.max(abs(src*s[:,None]-decode(temp,edges)))))
                moves+=int(np.sum((q&63)!=(temp&63)))
            assert err<1.e-13
            if label=='protected':assert moves==0 and safe.all()
            rows.append(dict(tree=label,continuous=ec,e2_mHa=rec['official']['error_2']*1000,safe_edges=int(safe.sum()),safe_pairs=int((safe5[1:]&safe5[:-1]).sum()),all32_max_vec_err=err,all32_payload_edits=moves,mixed=rec['mixed_at_M16']))
    savejson(path/'report.json',rows)
    print(rows)
    assert 'torch' not in sys.modules
if __name__=='__main__':audit(*sys.argv[1:])
