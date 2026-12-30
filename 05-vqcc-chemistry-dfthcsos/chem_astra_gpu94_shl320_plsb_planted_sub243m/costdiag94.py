# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss
limit_rss(1040)
from physics import *
from locks94 import Lock,chart
from orientation import planted_shift
def project(th,w,e,mask,widths,plant,seed):
    u=dm.reconstruct_u_vectors(th/np.pi,e)
    v=u.reshape(*w.shape[:2],N)
    k=(v@v.transpose(0,2,1))**2
    gram=w.transpose(0,2,1)@k@w
    mass=np.einsum("ijk,ijk->ij",w@gram,w).reshape(-1,1)
    h=np.maximum(mass,0)*(u*u@splitmass(e).T)
    lock=Lock(widths,plant,seed)
    t0=th/STEP;g=planted_shift(1473)[76:].astype(float)
    ref=np.rint(t0-g).clip(-32,31)+g
    base=(ref-t0)**2*h
    d=t0-g
    viol=(d<-32.5)|(d>31.5)
    print('one-shot curvature at clip / interior',int(viol.sum()),base[viol].sum(),base[~viol].sum())
    a=ref.copy()
    for ix in np.argsort(-h.ravel()):
        i,j=divmod(int(ix),75)
        a[i,j]=lock.add(i+76,j,t0[i,j])
    penalty=h*((a-t0)**2-(ref-t0)**2)
    print('one-shot extra for code',float(penalty.sum()),'frozen',float(penalty[mask].sum()),'changed',int((a[mask]!=ref[mask]).sum()),'clips',lock.clips)
if __name__=='__main__':
    folder=HERE/'runs'/sys.argv[1]
    m=json.loads((folder/'report.json').read_text())
    z=np.load(folder/'wave240.npz');e=z['e'];w=z['w'];mask=z['mask']
    th=z['theta']
    for v in [th,chart(th,e,76)[0]]:project(v,w,e,mask,m['widths'],m['plant'],m['seed'])

