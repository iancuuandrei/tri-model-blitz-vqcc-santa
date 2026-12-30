# SPDX-License-Identifier: Apache-2.0
"""Direct signed factor initialization. No positive cone or fitted table."""
from receipt92 import *
from physics import proj,la
def build():
    checkenv()
    raw=Raw(); raw.dual()
    evals,vec=la.eigh(raw.M,subset_by_index=(2926-528,2925),driver='evr')
    modes=vec[:,::-1].T * np.sqrt(np.maximum(0.,evals[::-1]))[:,None]
    ref=HERE.parent/'chem_astra_v7apex_rtx5050_allgreen/runs/D/probe/refined'
    assert digest(ref/'state.json')=='9ca77d979d41050450ddfac165c171f584a37fb060d24f16ae5afcc7e5dc9ad4'
    edges=states.read(ref)['edges']
    print('top eigenvalues',evals[::-1][:24],flush=True)
    for r,b,c in [(9,127,45),(22,63,24)]:
        rng=np.random.default_rng(42)
        # Interleave energy bands, preserving the full RC-dimensional Gram.
        indices=np.vstack([rng.permutation(r)+i*r for i in range(c)]).T
        us=[];ws=[]
        for ix in indices:
            v=modes[ix]
            eig,q=np.linalg.eigh(unpack(v))
            cand=q.transpose(0,2,1).reshape(-1,76)
            # Pivoted rank-one projection on the largest eigencomponents.
            scores=(eig**2).ravel()
            ids=np.argsort(-scores)[:5*b]
            a=cand[ids]
            gram=(a@a.T)**2
            resid=np.ones(len(a)); F=np.zeros((len(a),b))
            selected=[]
            for j in range(b):
                i=int(np.argmax(scores[ids]*resid));selected.append(i)
                F[:,j]=(gram[:,i]-F[:,:j]@F[i,:j])/np.sqrt(resid[i])
                resid=np.maximum(resid-F[:,j]**2,0.)
                resid[selected]=0
            u=a[selected]
            p=proj(u)
            w=np.linalg.solve(p@p.T+.001*np.eye(b),p@v.T)
            us.append(u);ws.append(w)
        u=np.vstack(us);w=np.array(ws)
        tie=np.arange(r*b).reshape(r,b)
        y=tensor(u,w,tie)
        target=HERE/'init'/str(r)
        target.parent.mkdir(exist_ok=True)
        initial=1000*np.linalg.norm(y.T@y-raw.M)
        h=states.save(target,u=u,w=w,tie=tie,edges=edges)
        savejson(target/'source.json',dict(inputs=PINS,shape=list(w.shape),mode_ids=indices,seed=42,initial_mHa=initial,sha256=h,process=cpu_info()))
        print(r,initial,h,cpu_info(),flush=True)
if __name__=='__main__':build()
