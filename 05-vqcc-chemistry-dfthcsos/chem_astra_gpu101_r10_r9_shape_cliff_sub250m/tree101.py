# SPDX-License-Identifier: Apache-2.0
"""Use exactly the same U/W/tie for every tree on one continuous endpoint."""
from receipt92 import *
from orientation import frame,planted_shift,pure,plant,shift,sign_certificate
from physics import angles,words
from tree90 import hierarchy,skew_tree,improved
def verify_signs(q,e):
    static=sign_certificate(e)
    u=decode(q,e)
    z,_,sg=frame(q,e,planted_shift(len(q)))
    # Independent #77 recurrence, then the official vector decoder on all legal rows.
    post,v=plant(q,e)
    assert np.array_equal(post,z) and np.max(abs(v-decode(z,e)))<1.e-13
    err=float(np.max(abs(decode(z,e)-sg[:,None]*u)))
    assert err<1.e-13
    pure(z)
    transitions=0
    for j in range(1,15):
        a,b=z[:,5*(j-1):5*j],z[:,5*j:5*(j+1)]
        assert not np.any((((a^b)>>5)^((a^b)>>6))&1)
        transitions+=1
    # Probe every combination of the five formal gauge bits, twice with different input rows.
    ix=np.linspace(0,len(q)-1,64).astype(int)
    t,_,sign=frame(q[ix],e,shift(np.arange(64)%32))
    test=np.max(abs(decode(t,e)-sign[:,None]*u[ix]),axis=1)
    assert np.all(test<1e-13)
    return dict(rows=len(q),transitions=transitions,row_transitions=transitions*len(q),rewrite_passes=int(sum(test<1e-13)),rewrite_tests=64,max_error=err,max_test_error=float(test.max()),static_equal_child_signs=int(static.sum()))
def prepare(source,tag):
    checkenv()
    root=HERE/'runs'
    p=root/source
    z=states.read(p)
    r=json.loads((p/'cpu.json').read_text())
    assert r['state_sha256']==digest(p/'state.json')
    u,w,e,tie=[z[k] for k in ('u','w','edges','tie')]
    cluster=hierarchy(u,w,tie)[1]
    skew=skew_tree(u,w,cluster)
    fresh,stats=improved(u,w,[e,skew,cluster])
    options=dict(native=e,refined=fresh)
    if len(w)==10:
        path=root/'archived10.npy'
        assert digest(path)==json.loads((HERE/'preflight.json').read_text())['tree_edges']
        options['archived']=np.load(path,allow_pickle=False)
    for name,edges in options.items():
        edges=np.ascontiguousarray(edges,dtype='<i8')
        th=angles(u,edges)
        assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,edges)-u))<1e-12
        qr=np.vstack([np.zeros((76,75),'u1'),words(th)])
        proof=verify_signs(qr,edges)
        dest=root/(tag+'_'+name)
        h=states.save(dest,u=u,w=w,tie=tie,edges=edges)
        assert all(digest(dest/(k+'.npy'))==digest(p/(k+'.npy')) for k in ('u','w','tie'))
        meta=dict(parent=source,parent_sha256=r['state_sha256'],shape=list(w.shape),tree=name,state_sha256=h,edge_sha256=digest(dest/'edges.npy'),rewrite=proof,proxy=stats if name=='refined' else None,process=cpu_info())
        savejson(dest/'run.json',meta)
        print(dest.name,meta,flush=True)
if __name__=='__main__':prepare(*sys.argv[1:])
