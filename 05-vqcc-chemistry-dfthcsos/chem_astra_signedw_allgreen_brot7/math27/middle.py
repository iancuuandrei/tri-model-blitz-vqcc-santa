# SPDX-License-Identifier: Apache-2.0
"""Check the intermediate copy counts without bringing in any additional numerical input."""
from progressive import *
from continuous import cone_step,relax,LocalCone
from refine import tilted_offset,correct,metrics
from topology import greedy,as_edges
from relaxed_batch import solver as tolerant
def refine45(M,D):
    # Near the precision floor a strict single-precision Armijo check can
    # repeat an unchanged step. Allow a small absolute slack, but record
    # the independently recomputed float64 physical objective.
    z=np.load('reference.npz')
    U,W=loadvw('long45')
    target=M+.00232*np.outer(D,D)
    F=LocalCone(target,W.shape)
    x=asvec(gpu(U),gpu(np.sqrt(W)))
    restart=tolerant(F,x,hist=15,eps=.0028,slack=2.e-10)
    results=[];best=None
    den=pack(np.load('density.npy'))
    for k in range(5):
        x=restart(x,3200)
        a,q=F.split(x)
        U=cpu(norm(a)).astype(float);U/=np.linalg.norm(U,axis=-1,keepdims=True)
        W=cpu(q.square()).astype(float)
        y=makeY(U,W)
        o=tilted_offset(z['a'],y,den,.31,90)
        R,O,H=correct(W,o,z['a'],y,float(z['g0']))
        actual=makeY_gpu(U,R)
        row=metrics(H,float(z['g0']),R,O,np.linalg.eigh(H)[1].T,float((actual.T@actual-gpu(M,F64)).norm()))
        row.update(stage=k+1,steps=(k+1)*3200)
        results.append(row)
        print('tolerant rank fit',row,flush=True)
        key=(row['lambda_eff']>46.9,row['error_2'])
        if best is None or key<best[0]:best=(key,U.copy(),R.copy(),O.copy())
        if row['lambda_eff']<=46.9 and row['error_2']<.01446:break
        if k==1 and results[0]['error_2']-row['error_2']<.00001:
            a,q=F.split(x)
            a.add_(.00017*t.randn_like(a))
    _,U,R,O=best
    Path('tolerant.json').write_text(json.dumps(results,indent=2)+'\n')
    np.savez('tolerant.npz',V=U,W=R,O=O)
    return U,R
def probe():
    t.manual_seed(6841);t.use_deterministic_algorithms(True)
    M=np.load('reference.npz')['v']
    D=pack(np.load('density.npy'));D/=np.linalg.norm(D)
    meta=json.loads(Path('long45-trees.json').read_text())
    U,R=refine45(M,D)
    gc.collect();t.cuda.empty_cache()
    Y=makeY(U,R).reshape(9,45,-1)
    weights=np.linalg.norm(R@Y,axis=-1).ravel()
    E=as_edges(greedy(U.reshape(-1,n),weights**2,'relative'))
    schedule(U,R,M,D,E,'strong45','price',1.15,'full',.00015,1.4e-5)
    gc.collect();t.cuda.empty_cache()
    from polish import optimize
    optimize('strong45','strongedit',5,1.4e-5)
    gc.collect();t.cuda.empty_cache()
    for c in (46,47):
        U,W=loadvw('long48')
        U,W=cone_step(M,U,W,800,'cut'+str(c),127,c)
        U,W=relax(M,U,W,3200,'midfit'+str(c),.0025)
        for tree in ('two_only','relative'):
            E=np.array(meta['records'][tree]['edges'])
            schedule(U,W,M,D,E,'trial'+str(c)+tree,'price',1.15,'screen',.00055,6.6e-6)
        gc.collect()
        t.cuda.empty_cache()
F64=t.float64
if __name__=='__main__':probe()
