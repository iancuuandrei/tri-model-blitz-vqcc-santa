# SPDX-License-Identifier: Apache-2.0
"""Exact offset projection and constrained one-body coordinate refinement."""
from hamming import allowed,check,active_strides
from refine import *
from offset import signed_offsets
from codes import assign,valid
from pathlib import Path
import json
def one(A,Y,o0,b,stride,chain,rounds,counts):
    H=A-unpack(o0@Y)
    d,V=np.linalg.eigh(H)
    a=encode(V.T)
    dz=2*np.pi/(1<<b)
    active=np.zeros((n,n));active[:,0]=1.
    amp=np.empty_like(a)
    for k,(p,q) in enumerate(edges):
        amp[:,k]=active[:,p]
        active[:,q]=active[:,p]*np.sin(a[:,k])
        active[:,p]*=np.cos(a[:,k])
    origin=allowed(a/dz,amp,counts) if counts else assign(a/dz,amp,stride,chain)
    if counts:stride=active_strides(counts)
    q=(np.rint((a/dz-origin)/stride).astype(np.int64)*stride+origin)%(1<<b)
    first=assignment(H,from_words(q,b))
    q,e=polish(H,q,b,steps=49,seed=192,stride=stride)
    trace=[float(first),float(e)]
    print('one',trace,flush=True)
    o=o0.copy()
    for k in range(rounds):
        if e<.01895:break
        row=from_words(q,b)
        _,o=offsets(A,Y,o,row,o0,ridge=.0004 if k<5 else .00008)
        H=A-unpack(o@Y)
        q,e=polish(H,q,b,steps=13,seed=193+k,stride=stride)
        trace.append(float(e))
    if counts:check(q,counts)
    else:valid(q,stride,chain)
    return o,q,trace

def simplify(w,b,stride,chain,scheme,counts):
    # Dead entries have an exactly zero parent on the integer chart.
    active=np.zeros((len(w),n),bool)
    active[:,0]=True
    dead=np.empty_like(w,dtype=bool)
    scale=1<<(b-1)
    z=w.copy()
    if counts:stride=active_strides(counts)
    for k,(p,r) in enumerate(edges):
        dead[:,k]=~active[:,p]
        active[:,r]=active[:,p]&(z[:,k]%scale!=0)
        active[:,p]&=z[:,k]%scale!=scale//2
        prev=w[:,k-6] if k>=6 else np.zeros(len(w),np.int64)
        val=(prev&(-int(stride[k])))|(z[:,k]&(int(stride[k])-1))
        z[dead[:,k],k]=val[dead[:,k]]
    if counts:check(z,counts)
    else:valid(z,stride,chain)
    assert np.all((w==z)|dead)
    return z,dict(dead=int(dead.sum()),changed=int((w!=z).sum()),changed_live=0)

def finish(name,price=.31,rounds=10):
    data=np.load(name+'.npz',allow_pickle=False)
    counts=list(data["counts"]) if "counts" in data else []
    b=int(data['bits'])
    W=data['w']
    stride,chain=data['stride'],data['chain']
    edges[:]=data['tree_edges']
    rawq=data['angle_words'].astype(np.int64)
    U=from_words(rawq,b)
    f=np.load('reference.npz')
    M=f['v'];A=f['a'];G=float(f['g0']);D=pack(np.load('density.npy'))
    Y=makeY(U,W)
    o0=signed_offsets(A,Y,D,W,price)
    o,oq,rec=one(A,Y,o0,b,stride,chain,rounds,counts)
    R,O,H=correct(W,o,A,Y,G)
    S,T,_=projected(A,G,M,Y,W,o)
    allq=np.concatenate((oq,rawq.reshape(-1,n-1)))
    gauge=canonical(allq,b)
    valid(gauge,stride,chain)
    z,deads=simplify(gauge,b,stride,chain,name,counts)
    assert z.max()<(1<<(b-1))
    v=from_words(z,b)
    w=from_words(allq,b)
    dev=float(np.max(abs(v-w*np.sign((v*w).sum(-1,keepdims=True)))))
    assert dev<1.e-13
    U=v[n:].reshape(U.shape)
    def score(w,o):
        y=makeY(U,w)
        return metrics(A-unpack(o.ravel()@y),G,w,o,v[:n],np.linalg.norm(y.T@y-M))
    rr=score(R,O);ss=score(S,T)
    key=lambda x:(max(0.,x['error_2']-.01993),x['lambda_eff'])
    if key(ss)<key(rr):R,O=S,T
    result=score(R,O)
    costs=SpinFreeData_V1(*R.shape,n,10,b)
    a,c=costs.outer_state_prep_qubit_cost(),costs.inner_state_prep_qubit_cost()
    Q=a['persistent']+c['persistent']+6*b+max(a['temporary'],c['temporary'],128-(len(z)-1).bit_length()-6*b)
    T=costs.outer_state_prep()+costs.inner_state_prep()+costs.givens_rotations()
    rks=ranks(z,b)
    result.update(name=name,shape=R.shape,brot=b,ranks=rks,sum_r=sum(rks),Q=int(Q),T_heur=int(T),positive_price=price,
        rank_one=rr,scales=ss,gauge_error=dev,onebody=rec,addresses=len(z),**deads)
    path=Path(name+'-measured.npz')
    np.savez(path,U=U,W=R,H2_I=O+R.sum(1),**ref.load_fixed_shifts(),tree_edges=edges,angle_words=z,brot=b)
    result['npz_sha256']=sha256(path.read_bytes()).hexdigest()
    print('MEASURE',name,{k:result[k] for k in ('error_1','error_2','lambda_eff','E_gap','sum_r','ranks','pass_metrics')},flush=True)
    Path(name+'-measured.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
if __name__=='__main__':
    for job in sys.argv[1:]:
        data=job.split(':')
        finish(data[0],float(data[1]) if len(data)>1 else .31)


