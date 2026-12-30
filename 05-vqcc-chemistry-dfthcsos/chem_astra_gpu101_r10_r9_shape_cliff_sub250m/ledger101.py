# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# Astra 98. Two shapes, same physical schedule. Changes in locks98.py.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unshifted error and like-for-like shifted target at each saved lock."""
from receipt92 import *
from orientation import frame,planted_shift,pure
from physics import words
def eval_run(folder,x,raw):
    report=json.loads((folder/'report.json').read_text())
    rows=[];prev=None
    for key,h in report['hashes'].items():
        path=folder/key
        assert digest(path/'state.json')==h
        z=states.read(path);th,w,e,mask=[z[k] for k in ('theta','w','edges','locked')]
        parent=HERE/'runs'/report['source']
        assert digest(parent/'state.json')==report['source_state']
        assert digest(path/'edges.npy')==digest(parent/'edges.npy')
        if prev is not None:
            pm,pt=prev
            assert np.all(mask[pm]) and np.array_equal(pt[pm],th[pm])
        prev=mask,th
        u=dm.reconstruct_u_vectors(th/np.pi,e)
        if key=='final':
            assert mask.all()
            q=np.vstack((np.zeros((76,75),'u1'),words(th)))
            chart,_,sg=frame(q,e,planted_shift(len(q)));pure(chart)
            err=np.max(abs(decode(chart[76:],e)-u*sg[76:,None]))
            assert err<1.e-12
            from tree101 import verify_signs
            rewrite=verify_signs(q,e)
            np.savez(folder/'grid.npz',q=chart[76:],w=w,e=e)
        tie=np.arange(len(u)).reshape(*w.shape[:2])
        y=tensor(u,w,tie)
        target=1000*np.linalg.norm(y.T@y-x.target)
        o,_=x.offsets(y,w)
        one=np.linalg.eigh(x.base-unpack(o.ravel()@y))[1].T
        v=dm.evaluate_dfthc_vectors(np.vstack([one,u]),w,o,x.S,x.beta,raw,energy_upper=ref.UPPER_ENERGY)
        exact=1000*v['error_2']
        assert abs(exact-1000*np.linalg.norm(y.T@y-x.M))<1e-7
        wave=report['states_at'][key]
        gpu=report['ledger'][wave-1]
        assert abs(gpu['fit_mHa']-target)<1.e-7 and gpu['locked']==mask.sum()
        rec=dict(state=key,sha256=h,wave=wave,locked=int(mask.sum()),steps=gpu['steps'],fit_mHa=target,e2_mHa=exact,
              headroom=400-exact*exact,vectors=v,status='VERIFIED',process=cpu_info())
        if key=='final':rec.update(rewrite=rewrite,sign_max_error=err,grid_sha256=digest(folder/'grid.npz'))
        print(folder.name,wave,rec['locked'],target,exact,rec['headroom'],flush=True)
        rows.append(rec)
    savejson(folder/'cpu.json',dict(inputs=PINS,source=report['source'],source_state=report['source_state'],report=digest(folder/'report.json'),rows=rows))
if __name__=='__main__':
    checkenv()
    x=Raw();x.dual();raw=load()[0]
    for name in sys.argv[1:]:eval_run(HERE/'runs'/name,x,raw)
