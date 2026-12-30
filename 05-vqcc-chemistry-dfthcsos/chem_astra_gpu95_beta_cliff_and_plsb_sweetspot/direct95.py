# SPDX-License-Identifier: Apache-2.0
"""Single-pass constrained rounding negative control. No SHL or GPU training."""
from recovery95 import *
from lattice95 import envelope
def direct(name):
    checkenv()
    assert states.digest(SOURCE/'state.json')==PIN
    z=states.read(SOURCE);u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    cfg=json.loads((HERE/'layouts95.json').read_text())[name]
    e=e[cfg['perm']];th=chart(angles(u,e),e,76)[0]
    C=chosen(max(cfg['widths']));lock=Lock(cfg['widths'],cfg['plant'],2041,C)
    v=u[tie]
    g=w.transpose(0,2,1)@((v@v.transpose(0,2,1))**2)@w
    mass=np.maximum(0,(w@g*w).sum(-1)).ravel()
    h=mass[:,None]*(u*u@splitmass(e).T)
    for idx in np.argsort(-h.ravel()):
        i,j=divmod(int(idx),75);th[i,j]=choose(lock,76+i,j,th[i],h[i])*STEP
    q=words(th);lock.check(q,76)
    label='direct_'+name
    folder=HERE/'runs'/label;folder.mkdir(parents=True,exist_ok=False)
    np.savez(folder/'grid.npz',q=q,e=e,w=w)
    savejson(folder/'report.json',dict(cfg,run=label,source=PIN,nf=sum(v>0 for v in cfg['widths']),checks=C,seed=2041,waves=0,grid_sha256=digest(folder/'grid.npz')))
    return label
if __name__=='__main__':run(direct(sys.argv[1]),[15,2],True)
