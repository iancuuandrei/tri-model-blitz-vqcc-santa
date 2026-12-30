# SPDX-License-Identifier: Apache-2.0
"""Fixed two-body dictionary rescue. Adapted from Apache #85 offset85, with lambda gate."""
from recover92 import *
def offsets(x,q,w,o):
    y=tensor(decode(q[N:],x.e),w)
    rows=decode(q[:N],x.e)
    yr=proj(rows)
    def state(z):
        er,ev,U,vals,pr=matched(x.base-unpack(z@y),rows)
        a=proj(U.T[pr])
        dg=z-(y@a.T)@(np.sign(vals)-1.)
        gap=x.g0+abs(ev).sum()-ev.sum()+.5*(z@z)
        lam=math.sqrt(gap*(2*(abs(ev).sum()+dm.lambda_h2(w,z.reshape(o.shape)))-gap))
        return pack(er),a,dg,gap,lam
    z=o.ravel().copy()
    for _ in range(12):
        e,a,dg,gap,lam=state(z)
        J=y-(y@a.T)@yr
        K=J@J.T
        K.flat[::len(z)+1]+=.00008
        inv=np.linalg.solve(K,np.stack([J@e,dg],1))
        v,normal=inv.T
        d=-v+normal*((AIM-gap+dg@v)/(dg@normal))
        for eta in (1.,.5,.25,.125,.0625,.03125,.015625):
            nextz=z+eta*d
            for _ in range(5):
                e2,a2,g2,gap2,lam2=state(nextz)
                if abs(gap2-AIM)<1.e-10:break
                nextz+=(AIM-gap2)*g2/(g2@g2)
            if np.vdot(e2,e2)<np.vdot(e,e) and abs(gap2-AIM)<2.e-8 and lam2<46.934985:
                z=nextz;break
        else:break
    return z.reshape(o.shape)
def run(name,stage):
    x=Raw()
    root=HERE/'runs'/name
    m=json.loads((HERE/'prep'/name/'meta.json').read_text())
    path=root/stage/'table.npz'
    with np.load(path) as z:q,w,x.e=z['angle_words'],z['W'],z['tree_edges'];o=z['H2_I']-w.sum(1)
    orig=q.copy()
    t0=clock()
    trace=[]
    dest=root/(stage+'_pairs')
    dest.mkdir()
    best=(np.inf,None,None)
    from prefix92 import polish_one
    from codes92 import om,gauge
    for i in range(4):
        h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
        q[:N],_=free_one(h,q[:N],x.e,70-5*m['depth'],20)
        if m['kind']!='plant':q=polish_one_shared(x,q,w,o,14-m['depth'])
        q[:N],_,_=polish_one(h,q[:N],x.e,70-5*m["depth"],4)
        q[:N]=om.replant(q[:N],x.e,gauge(len(q))[:N])
        o=offsets(x,q,w,o)
        row=diagnostics(x,q,w,o)
        print(name,i,row,flush=True)
        trace.append(row)
        if row['lambda_eff']<=46.935 and row['e1_mHa']<best[0]:best=row['e1_mHa'],q.copy(),o.copy()
        if row['e1_mHa']<19.7:break
    _,q,o=best
    assert np.array_equal(q[N:],orig[N:])
    f=dest/'table.npz'
    store(x,q,w,o,f)
    info=dict(name=name,mode=dest.name,trace=trace,proof=prove(q,m,dest),source_sha256=digest(path),
              table_sha256=digest(f),stage_wall_s=clock()-t0,process=cpu_info())
    savejson(dest/'recovery.json',info)
    subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),str(f)],check=True)
if __name__=='__main__':run(*sys.argv[1:])

