# SPDX-License-Identifier: Apache-2.0
"""Price alternative disjoint books against the same strict V5 control on CPU.

Evaluate changed Y in blocks to bound memory. This diagnostic leaves the
offsets and weights fixed and never emits a candidate table. The official
reader later evaluates the promoted, refitted grids.
"""
from working_set import limit_rss,peak_rss
limit_rss(358)
from transition import (sys,np,HERE,json,Raw,STEMS,digest,decode,ordered,N,unpack,
                        prices1,chart_gradient,y_of,design,STEP)
from scoreboard import csv_file
from geometry import row_mass,splitmass

def exact(y,mat):
    val=0.
    for i in range(0,len(mat),256):
        a=y[:,i:i+256].T@y-mat[i:i+256]
        val+=np.vdot(a,a)
    return 1000*np.sqrt(val)

def run(name,seeds):
    path=HERE/('submission_'+STEMS[name]+'.npz')
    receipt=json.loads(path.with_suffix('.json').read_text())
    assert receipt['gate'] and receipt['archive_sha256']==digest(path)
    raw=Raw();raw.dual()
    z=dict(np.load(path,allow_pickle=False));w=z['W'];o=z['H2_I']-w.sum(1)
    edges=z['tree_edges'];q=z['angle_words']
    u=decode(q[N:],edges)
    tree=edges
    y=y_of(u,w)
    e0=exact(y,raw.M)
    assert abs(e0-1000*receipt['official']['error_2'])<1e-8
    H=raw.base-unpack(o.ravel()@y)
    g1,h1=prices1(q[:N],H,tree)
    h=row_mass(u,w)[:,None]*(u*u@splitmass(tree).T)
    r,b,c=w.shape
    gy=y@(y.T@y)-y@raw.target
    grad=np.empty((len(u),N))
    for j in range(r):
        loc=slice(j*b,j*b+b)
        grad[loc]=2*(unpack(w[j]@gy[j*c:(j+1)*c])@u[loc,:,None])[:,:,0]
    g=chart_gradient(q[N:],tree,grad)[0]/STEP
    rows=[]
    for seed in seeds:
        for num in (4,2,1,3):
            order,stiff=ordered(u,w,edges,num,seed)
            tree=edges[order]
            packed=q[:,order].copy()
            new,ww,meta=design(packed,np.vstack((g1,g))[:,order],np.vstack((h1,h))[:,order],w,num,seed,6)
            yn=y_of(decode(new[N:],tree),ww)
            err=exact(yn,raw.M)
            row=dict(seed=seed,n=num,batches=','.join(str(p['batch']) for p in meta['plans']),
                edits=int((new!=packed[meta['order']]).sum()),e2_mHa=err,delta_mHa=err-e0,
                forecast_mHa2=meta['trace'][-1][-1],peak_bytes=peak_rss())
            rows.append(row);print(row,flush=True)
            csv_file(HERE/f'{name}_book_screen_{seeds[0]}.csv',rows)
    assert 'torch' not in sys.modules
if __name__=='__main__': run(sys.argv[1],list(map(int,sys.argv[2:])))
