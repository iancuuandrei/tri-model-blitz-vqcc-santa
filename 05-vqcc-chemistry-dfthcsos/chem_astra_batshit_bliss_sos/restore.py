# SPDX-License-Identifier: Apache-2.0
"""Restore the strict gap gate using a one-dimensional convex search."""
from metrics import *
def repair(name,goal=3.914906):
    f=np.load('reference.npz')
    z=dict(np.load(name+'.npz'))
    v,u=unpack_words(z,7)
    w=z['W'];x=buildX(u,w);off=z['H2_I']-w.sum(1)
    h=f['a'];g0=float(f['g0'])
    o=off.ravel()
    hp=h-unpack(o@x)
    d,Q=assign(v,hp)
    dg=o+x@pack((Q*(1-np.sign(d)))@Q.T)
    dg/=np.linalg.norm(dg)
    def gap(t):
        p=o+t*dg
        e=np.linalg.eigvalsh(h-unpack(p@x))
        return g0+np.sum(abs(e)-e)+.5*p@p
    lo,hi=0.,1.e-7
    while gap(hi)<goal:hi*=2
    for _ in range(34):
        mid=.5*(lo+hi)
        if gap(mid)<goal:lo=mid
        else:hi=mid
    z.update(H2_I=(o+hi*dg).reshape(off.shape)+w.sum(1))
    out=diagnose(z)
    print(out)
    assert max(out['error_1'],out['error_2'])<.01995 and out['passed_screen']
    np.savez('refit.npz',**z)
    write('refit.json',out)
if __name__=='__main__':repair('interior-gauge')
