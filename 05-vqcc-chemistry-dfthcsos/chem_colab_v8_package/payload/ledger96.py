# Colab V8 adaptation, Apache-2.0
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
        if w.shape[0]==11:assert digest(path/'edges.npy')=='51e0d20210d29365cf54f0c53af15bee0e3126d374e6dcf6e32fe310d4c40999'
        if prev is not None:
            pm,pt=prev
            assert np.all(mask[pm]) and np.array_equal(pt[pm],th[pm])
        prev=mask,th
        u=dm.reconstruct_u_vectors(th/np.pi,e)
        if key=='final':
            assert mask.all()
            q=np.vstack((np.zeros((76,75),'u1'),words(th)))
            chart,_,sg=frame(q,e,(planted_shift(1473) if w.shape[0]==11 else np.zeros((76+127*w.shape[0],75),dtype="u1")));pure(chart)
            err=np.max(abs(decode(chart[76:],e)-u*sg[76:,None]))
            assert err<1.e-12
            np.savez(folder/'grid.npz',q=chart[76:],w=w,e=e)
        tie=np.arange(w.shape[0]*127).reshape(-1,127)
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
        if key=='final':rec.update(sign_max_error=err,grid_sha256=digest(folder/'grid.npz'))
        print(folder.name,wave,rec['locked'],target,exact,rec['headroom'],flush=True)
        rows.append(rec)
    savejson(folder/'cpu.json',dict(inputs=PINS,source=report['source'],source_state=report['source_state'],report=digest(folder/'report.json'),rows=rows))
def choose(stage):
    names={'probe':['probe_k137','probe_k137reset','probe_k137flat','probe_k147flat'],
          'free':['SHL320_deep','SHL1280_early'],'end':['SHL320_deep','SHL1280_early','relock2','focus']}[stage]
    info={n:json.loads((HERE/'runs'/n/'cpu.json').read_text()) for n in names}
    if stage=='free': assert len(set(m['source_state'] for m in info.values()))==1
    errors={n:m['rows'][-1]['e2_mHa'] for n,m in info.items()}
    win=min(errors,key=errors.get)
    selection=dict(stage=stage,winner=win,source=info[win]['source'],errors=errors,criterion='minimum unshifted CPU error_2 at full lock')
    if stage=='free':
        m=info[names[-1]]['rows'][3]
        assert m['locked']==11182
        selection['early_fit_pass']=m['fit_mHa']<17.6
    savejson(HERE/(stage+'_selection.json'),selection)
    print(json.dumps(selection))
if __name__=='__main__':
    checkenv()
    if sys.argv[1]=='choose':choose(sys.argv[2])
    else:
        x=Raw();x.dual();raw=load()[0]
        for name in sys.argv[1:]:eval_run(HERE/'runs'/name,x,raw)

