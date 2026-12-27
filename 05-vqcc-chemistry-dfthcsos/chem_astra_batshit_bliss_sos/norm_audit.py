# SPDX-License-Identifier: Apache-2.0
"""Evaluate true per-factor nuclear and spectral norms on the decoded words."""
from metrics import *
def detail(path,bro):
    data=dict(np.load(path))
    v,u=unpack_words(data,bro)
    w=data['W'];wb=data['H2_I']
    off=wb-w.sum(1)
    f=np.load('reference.npz')
    x=buildX(u,w)
    report=cost(f['a'],x,w,off,float(f['g0']),v)
    eig=np.linalg.eigvalsh(unpack(x))
    nuclear=abs(eig).sum(1)
    spectral=abs(eig).max(1)
    trace=abs(eig.sum(1))
    coef=abs(w).sum(1).ravel()
    assert np.max(nuclear-coef)<1.e-10
    assert np.max(trace-nuclear)<1.e-10
    def charge(y):return float(.25*np.sum((y+abs(wb.ravel()))**2))
    assert abs(report['Lambda2']-charge(coef))<1.e-9
    d=dict(lcu_2=charge(coef),nuclear_relaxation=charge(nuclear),spectral_relaxation=charge(spectral),
           trace_relaxation=charge(trace),min_by_offset=.25*float((off*off).sum()),
           exact_triangle_slack=float(report['slack']),positive_part=float(report['positive']),
           eig_l1_squared_sum=float(nuclear@nuclear),coef_l1_squared_sum=float(coef@coef))
    print(path,d,flush=True)
    return d
if __name__=='__main__':
    pairs=[('strict/inherited/guarded.npz',7),('refit.npz',7),('r3-b13.npz',13),('r3-b13-gauge.npz',13),('clean.npz',10)]
    if sys.argv[1:]:
        pairs=[(s.rsplit(':',1)[0],int(s.rsplit(':',1)[1])) for s in sys.argv[1:]]
    out={name:detail(name,b) for name,b in pairs if Path(name).is_file()}
    assert out
    write('norms.json',out)
