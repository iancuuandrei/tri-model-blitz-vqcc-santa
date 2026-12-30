# SPDX-License-Identifier: Apache-2.0
"""Exact gap-retracted interpolation on fixed integer grids, no GPU context."""
from common import *
from table import audit,export
import coupled as co
import recover as re
from audit111 import proof
def read(name):
    with np.load(Path('checks')/(name+'.npz')) as z:
        w=z['W']
        return z['angle_words'],z['tree_edges'],w,z['H2_I']-w.sum(1)
def mix(name,left,right):
    q,e,w,o=read(left)
    v,E,W,O=read(right)
    assert np.array_equal(q,v) and np.array_equal(e,E)
    raw=re.rawmodel(e)
    u=co.decode(q[N:],e)
    rows=co.decode(q[:N],e)
    y0,y1=co.tensor(u,w),co.tensor(u,W)
    series=[]
    for a in [.005,.01,.025,.05,.10,.20,.30,.40,.50,.60,.70,.80,.90,.97]:
        z,b=co.gap_retract(raw,(1-a)*y0+a*y1,(1-a)*w+a*W,(1-a)*o+a*O)
        z,b=co.rotate(z,b,iters=110)
        y=co.tensor(u,z)
        m,_=co.summary(raw,y,z,b,rows)
        e2=1000*np.linalg.norm(y.T@y-raw.M)
        passed=bool(max(e2,m['e1_mHa'])<=19.96 and m['lambda_eff']<=46.945)
        series.append(dict(t=a,e2_mHa=e2,**m,passed=passed))
        key=max(e2-19.96,m['e1_mHa']-19.96,m['lambda_eff']-46.945)
        if len(series)==1 or key<best:
            best=key
            chosen=a,z,b
    a,z,b=chosen
    m=re.screen(raw,q,e,z,b)
    path=Path('checks')/(name+'.npz')
    if path.exists():
        qo,eo,wo,oo=read(name)
        assert np.array_equal(qo,q) and np.array_equal(eo,e) and np.array_equal(wo,z) and np.max(abs(oo-b))<1e-12
    else:path=export(name,q,e,z,b)
    ranks=audit(q)['M16']
    term=[s['batch'] for s in proof(q) if s['all_raw_zero'] and ranks[s['batch']]==16]
    data=dict(name=name,ranks=ranks,terminals=term,passed=bool(best<=0),sha256=sha(path),words_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
              selected=a,inputs=[left,right],**m,trace=series,peak_bytes=peak())
    save(path.with_suffix('.json'),data)
    log('blend119',name=name,passed=bool(best<=0),selected=a,**m)
    assert peak()<=850000000
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    if not Path('checks/balanced119.json').exists():mix('balanced119','margin_1','margin_0')
    if not Path('checks/unchanged119.json').exists():mix('unchanged119','fixed100_0','trade100_1')


