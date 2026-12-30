# SPDX-License-Identifier: Apache-2.0
"""One-body conditional recovery after the common evaluation budget."""
from recover92 import *
def polish(name,mode):
    x=Raw()
    root=HERE/'runs'/name
    m=json.loads((HERE/'prep'/name/'meta.json').read_text())
    src=root/mode/'table.npz'
    with np.load(src) as z:q,w,x.e=z['angle_words'],z['W'],z['tree_edges'];o=z['H2_I']-w.sum(1)
    orig=q.copy()
    h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
    dest=root/(mode+'_one')
    dest.mkdir()
    t0=clock()
    trace=[]
    for i in range(6):
        prior=q.copy()
        q[:N],_=free_one(h,q[:N],x.e,70-5*m['depth'],9)
        if m['kind']!='plant':q=polish_one_shared(x,q,w,o,14-m['depth'])
        trace.append(diagnostics(x,q,w,o))
        if np.array_equal(prior,q):break
    assert np.array_equal(orig[N:],q[N:])
    f=dest/'table.npz'
    store(x,q,w,o,f)
    proof=prove(q,m,dest)
    info=dict(name=name,mode=dest.name,trace=trace,proof=proof,source_sha256=digest(src),table_sha256=digest(f),
              stage_wall_s=clock()-t0,process=cpu_info())
    savejson(dest/'recovery.json',info)
    print(info['name'],trace[-1],flush=True)
    subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),str(f)],check=True)
if __name__=='__main__':polish(*sys.argv[1:])
