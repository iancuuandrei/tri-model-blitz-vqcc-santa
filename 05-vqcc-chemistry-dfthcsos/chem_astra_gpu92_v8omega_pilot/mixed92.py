# SPDX-License-Identifier: Apache-2.0
"""Diagnostic mixed adjacency. Continue the existing 42-copy warm d80 chain with frozen D14."""
from recover92 import *
from codes92 import bank,om,gauge,hashlib,gzip
from receipt92 import load,table
def main():
    x=Raw()
    base=HERE/'runs/local_42_80_8_1_swap/reopen5_pairs_gauge'
    ref=json.loads((base/'table.cpu.json').read_text())
    assert ref['passes'] and digest(base/'table.npz')==ref['sha256']
    m=json.loads((HERE/'prep/local_42_80_8_1_swap/meta.json').read_text())
    with np.load(base/'table.npz') as z:q,w,x.e=z['angle_words'],z['W'],z['tree_edges'];o=z['H2_I']-w.sum(1)
    orig=q.copy()
    folder=HERE/'mixed'
    folder.mkdir()
    t0=clock()
    g=gauge(len(q))
    u=decode(q,x.e)
    y=tensor(u[N:],w)
    h=x.base-unpack(o.ravel()@y)
    vals=matched(h,u[:N])[3]
    H=bank.curvature(q,x.e,w,vals)
    s=(w@o[:,:,None]).reshape(-1)
    H[N:]+=.035*2*step**2*(s[:,None]**2)*((u[N:]**2)@support(x.e).T)
    H[:N]*=.28
    p=bank.output_basis(16,87)
    tail=q[:,65:].reshape(len(q),2,5)
    result=bank.extend(q[:,60:65],tail,H[:,60:65],H[:,65:].reshape(len(q),2,5),p,12,seed=85)
    q[:,60:65]=result['prev']
    q[:,65:]=result['tail'].reshape(len(q),10)
    frozen=orig[:,65:70]^orig[:,70:]
    trace=[]
    def record(tag):
        assert np.array_equal(q[:,65:70]^q[:,70:],frozen)
        v=diagnostics(x,q,w,o)
        print(tag,v,flush=True)
        trace.append(dict(stage=tag,**v))
    record('extension')
    h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
    q[:N],_=free_one(h,q[:N],x.e,60,12)
    w,o,_=fit(x,q,w,o,94,.15,2.e-6,.01922)
    record('refit1')
    q,edits=refine(x,q,w,o,dict(kind='omega',depth=2),9,.06)
    record('coordinates')
    w,o,_=fit(x,q,w,o,104,.34,2.e-6,.01948)
    w,o=rotate(w,o,iters=380)
    q=om.replant(q,x.e,g)
    record('final')
    s=folder/'table.npz'
    store(x,q,w,o,s)
    basis,_=la.qr(proj(decode(q[N:],x.e)).T,mode='economic',check_finite=False)
    span=float(1e3*np.linalg.norm(x.M-basis@(basis.T@x.M@basis)@basis.T))
    del basis
    r14=prove(q,m,folder)[0]
    q13=q[:,:70]
    a,b=q13[:,-10:-5],q13[:,-5:]
    bank.materialize(bank.pack5(a^b),p,12)
    import sym85 as sym
    ops,z=sym.compile80(a,b,beam=96)
    r13=sym.verify_trace(ops,a,b)
    fp=folder/'B13.json.gz'
    fp.write_bytes(gzip.compress(json.dumps(dict(k=13,ops=ops),separators=(',',':'),default=lambda z:z.item()).encode(),mtime=0))
    r13.update(k=13,proof=fp.name,trace_sha256=digest(fp),m=z['m'],L=z['L'])
    from audit92 import trace as replay
    witness=replay(folder,q,[r13,r14])
    assert witness['ccx']==r13['ccx']+132 and r13['m']==16 and r13['L']==12
    data=dict(role='mixed frozen extension, CPU only',source_sha256=ref['sha256'],table_sha256=digest(s),
        depth=2,variant='frozen local B14, #85 B13',trace=trace,proof=[r13,r14],replay=witness,span_mHa=span,
        frozen_D14_equal=True,edits=edits,bank_patch=0,wall_s=clock()-t0,process=cpu_info())
    savejson(folder/'recovery.json',data)
    subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),str(s)],check=True)
    print(span,witness,flush=True)
if __name__=='__main__':main()
