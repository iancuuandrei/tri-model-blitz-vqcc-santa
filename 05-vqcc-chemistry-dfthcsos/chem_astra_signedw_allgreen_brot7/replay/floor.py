# SPDX-License-Identifier: Apache-2.0
"""Independent enlarged-span check and a sign-gauge control, no numerical data read outside the run."""
from bound import lower_bound
from dead import analyze
from metrics import weight_diagnostics
from evaluate import *
def floor(name):
    z=np.load(name+'.npz',allow_pickle=False)
    refv=np.load('reference.npz')
    M=refv['v'];A=refv['a'];G=float(refv['g0'])
    W=z['W'];O=z['H2_I']-W.sum(1)
    edges[:]=z['tree_edges']
    rows=from_words(z['angle_words'],7)
    U=rows[n:].reshape(W.shape[:2]+(n,))
    U=U/np.linalg.norm(U,axis=-1,keepdims=True)
    lo=lower_bound(U,W,M)
    print('two-block intercept',lo,flush=True)
    data={'two_group_relaxation':lo,'gauges':[]}
    base=W.sum(1)
    for label,sign in [('original',np.ones_like(O)),('traces_positive',np.where(base<0,-1.,1.)),('traces_negative',np.where(base>0,-1.,1.))]:
        w=W*sign[:,None,:];o=O*sign
        y=makeY(U,w)
        H=A-unpack(o.ravel()@y)
        r=metrics(H,G,w,o,rows[:n],np.linalg.norm(y.T@y-M))
        r.update(gauge=label,**weight_diagnostics(U,w,o,H,G,r))
        if data['gauges']:
            for key in ('error_1','error_2','E_gap','lambda_eff','Lambda'):
                assert abs(r[key]-data['gauges'][0][key])<1.e-10
        print(label,r,flush=True)
        data['gauges'].append(r)
    Path(name+'-floor.json').write_text(json.dumps(data,indent=2))
    analyze(name+'.npz')
    Path('live-rectangles.json').replace(name+'-rectangles.json')
if __name__=='__main__':floor(sys.argv[1])
