# SPDX-License-Identifier: Apache-2.0
"""Continue the closest compact probe without changing any two-body words."""
from two88 import *
def main():
    source='probe_11_127_36_frozen.npz'
    t,q,w,o=from_archive(source);u=decode(q[N:],t)
    w,tr=refit(u,w,sweeps=110)
    o,g=newoffsets(u,w,o)
    before=dm.lambda_h2(w,o)
    w,o,bill=spin(w,o,550)
    model=One(hprime(u,w,o),t,7)
    a,_=model.shl(23,18,.24);q[:N],seq=model.polish(a,10)
    path='probe_11_127_36_extended.npz'
    np.savez(path,angle_words=q,tree_edges=t,U=u.reshape(*w.shape[:2],N),W=w,H2_I=o+w.sum(1),**fixed)
    m=metric(*from_archive(path))
    assert abs(m['error_2']*1000-tr[-1][1])<1e-6
    r=dict(source=source,sweeps=110,refit=tr,gap=g,initial_lambda2=before,rotation_drop=bill,one=seq,metrics=m,archive=path,sha=sha(path),peak=peak())
    dump('extended36.json',r)
    print(r,flush=True)
if __name__=='__main__':main()
