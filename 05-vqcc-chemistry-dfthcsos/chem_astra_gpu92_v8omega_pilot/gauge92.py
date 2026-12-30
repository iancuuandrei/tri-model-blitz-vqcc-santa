# SPDX-License-Identifier: Apache-2.0
"""Canonical high gauge, with full physical and gate-level replay before selection."""
from recover92 import *
from codes92 import om,gauge
from full92 import make
def close(name,mode):
    root=HERE/'runs'/name
    m=json.loads((HERE/'prep'/name/'meta.json').read_text())
    src=root/mode/'table.npz'
    source=json.loads(src.with_suffix('.cpu.json').read_text())
    assert source['sha256']==digest(src) and source['passes']
    dest=root/(mode+'_gauge')
    dest.mkdir()
    x=Raw()
    with np.load(src) as z:q,w,x.e=z['angle_words'],z['W'],z['tree_edges'];o=z['H2_I']-w.sum(1)
    original=decode(q,x.e)
    q2=om.replant(q,x.e,gauge(len(q)))
    new=decode(q2,x.e)
    diff=np.max(abs(original-new*np.sign((new*original).sum(1,keepdims=True))))
    assert diff<1e-12 and np.array_equal(q2[:,70-5*m['depth']:],q[:,70-5*m['depth']:])
    f=dest/'table.npz'
    store(x,q2,w,o,f)
    proof=prove(q2,m,dest)
    info=dict(name=name,mode=dest.name,proof=proof,source_sha256=digest(src),table_sha256=digest(f),
        changed_words=int(np.sum(q!=q2)),max_signed_error=diff,locked_unchanged=True,process=cpu_info())
    savejson(dest/'recovery.json',info)
    subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),str(f)],check=True)
    check=json.loads(f.with_suffix('.cpu.json').read_text())
    assert check['passes'] and all(abs(v-check['official'][k])<1e-8 for k,v in source['official'].items())
    return f
if __name__=='__main__':
    for name in sys.argv[1:]:
        f=close(*name.split('/'))
        make(f,0,True)
