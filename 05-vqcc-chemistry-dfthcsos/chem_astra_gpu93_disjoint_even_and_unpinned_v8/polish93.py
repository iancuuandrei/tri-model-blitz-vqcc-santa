# SPDX-License-Identifier: Apache-2.0
"""Cost-neutral fixed-word continuation for nearly feasible hybrid tables."""
from hybrid93 import *
def polish(src,out,eta,steps,cut,weight,edit=False):
    path=(HERE/src/'table.npz').resolve()
    assert path.is_relative_to(HERE)
    info=json.loads((path.parent/'hybrid.json').read_text())
    assert info['table_sha256']==digest(path)
    x=Raw()
    with np.load(path) as a:
        q,w,x.e=a['angle_words'],a['W'],a['tree_edges'];o=a['H2_I']-w.sum(1)
    orig=q.copy()
    locks=info['base']['locks']+[l['k'] for l in info['labels']]
    parts=components(locks);start=min(locks)-1
    assert start>=1
    roots([len(cc) for cc in parts if cc[0]>=start])
    meta=dict(kind='omega',depth=14-start)
    dest=path.parent/out;dest.mkdir()
    trace=[]
    if edit:
        q,ev=refine(x,q,w,o,meta,14,.014)
        w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
        trace.append(dict(accepted=ev))
    w,o,rec=fit(x,q,w,o,steps,weight,eta,cut)
    trace.append(rec)
    w,o=rotate(w,o,iters=350)
    h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
    q[:N],_=free_one(h,q[:N],x.e,start*5,12)
    q=polish_one_shared(x,q,w,o,start)
    q[:N],_,_=pairs(h,q[:N],x.e,start*5,4)
    q=om.replant(q,x.e,gauge(len(q)))
    o=offsets(x,q,w,o)
    for k in locks:assert np.array_equal(np.bitwise_xor(*col.ends(orig,k)),np.bitwise_xor(*col.ends(q,k)))
    f=dest/'table.npz';store(x,q,w,o,f)
    info.update(source=src,source_sha256=digest(path),table_sha256=digest(f),trace=trace,process=cpu_info())
    savejson(dest/'hybrid.json',info)
    subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),str(f)],check=True)
    return json.loads(f.with_suffix('.cpu.json').read_text())
if __name__=='__main__':
    for src in sys.argv[1:]:
        r=polish(src,'trade',6.e-7,112,.01968,.13)
        if not r['passes'] and r['official']['error_2']<.02065:
            r=polish(src+'/trade','edit',8.e-7,155,.01942,.35,True)
