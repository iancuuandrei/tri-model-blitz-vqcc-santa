# SPDX-License-Identifier: Apache-2.0
"""Last-mile one-body optimization with exact gap retraction in offset space.
Fixed W and all two-body angles. The two-body matrix is invariant.
"""
from train85 import *
from refit82 import AIM
from emit85 import make


def one_solve(x,q,w,o):
    y=tensor(decode(q[N:],x.e),w)
    rows=decode(q[:N],x.e)
    yr=proj(rows)
    def state(z):
        er,ev,U,vals,pr=matched(x.base-unpack(z@y),rows)
        a=proj(U.T[pr])
        dg=z-(y@a.T)@(np.sign(vals)-1.)
        gap=x.g0+abs(ev).sum()-ev.sum()+.5*(z@z)
        return pack(er),a,dg,gap
    z=o.ravel().copy()
    for _ in range(6):
        e,a,dg,gap=state(z)
        J=y-(y@a.T)@yr
        K=J@J.T
        K.flat[::len(z)+1]+=.00008
        inv=np.linalg.solve(K,np.stack([J@e,dg],1))
        v,normal=inv.T
        d=-v+normal*((AIM-gap+dg@v)/(dg@normal))
        for eta in (1.,.5,.25,.125,.0625,.03125):
            nextz=z+eta*d
            for _ in range(4):
                e2,a2,g2,gap2=state(nextz)
                if abs(gap2-AIM)<1.e-10:break
                nextz+=(AIM-gap2)*g2/(g2@g2)
            if np.vdot(e2,e2)<np.vdot(e,e) and abs(gap2-AIM)<2.e-8:
                z=nextz;break
        else:break
    return z.reshape(o.shape)

def run(tag,source):
    x=load()
    name=tag+'_42_2_16_12';source=source+'_42_2_16_12'
    z=np.load('tables/'+source+'.npz');x.e=z['tree_edges']
    meta=json.loads(Path('results/'+source+'.json').read_text())
    q=z['angle_words'];w=z['W'];o=z['H2_I']-w.sum(1)
    orig=q.copy();trace=[]
    for i in range(4):
        h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
        q[:N],k=free_one(h,q[:N],x.e,60,35)
        q=polish_one_shared(x,q,w,o,12)
        before=o.copy()
        o=one_solve(x,q,w,o)
        trace.append((k,float(np.linalg.norm(o-before))))
    assert np.array_equal(q[N:],orig[N:]) and np.array_equal(w,z['W'])
    verify(x,q,bank.output_basis(16,meta['rankseed']),12,2)
    path='tables/'+name+'.npz'
    store_table(path,q,x.e,w,o)
    meta.update(source=source,mode=tag,trace=trace,angle_edits=int((orig!=q).sum()),peak=check(),pid=os.getpid())
    save('results/'+name+'.json',meta)
    readback([path])
    make(name,'beam')
    if json.loads(Path('receipts/'+name+'.json').read_text())['passed']:make(name,'full')
if __name__=='__main__':run(*sys.argv[1:])
