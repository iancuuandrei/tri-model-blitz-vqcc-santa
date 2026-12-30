# SPDX-License-Identifier: Apache-2.0
"""Auditable comparison of actual official metrics with the packed numerical kernels."""
from raw import *
import json,hashlib,time
from dual import makeY
from refine import correct,tilted_offset
from topology import discrete,decode_on
from evaluate import metrics

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def screen(base):
    out={}
    for line in (Path(__file__).parent/'compiler/official.sha256').read_text().splitlines():
        h,path=line.split()
        actual=sha(base/path)
        assert h==actual,(path,h,actual)
        out[path]=actual
    return out
def weight_diagnostics(U,W,O,H,g0,res):
    vals=np.linalg.eigvalsh(H)
    s=W.sum(1)
    a=np.abs(W).sum(1)
    base=abs(O)
    m=np.maximum(0,(a-abs(s))*.5)
    excess=.25*np.sum((a+np.abs(O+s))**2-base**2)
    assert excess>=np.sum(m*(m+base))-1e-10
    assert abs(res['Lambda']-(.5*(res['E_gap']-g0)+np.maximum(0,vals).sum()+excess))<1.e-8
    Y=makeY(U,W)
    lam=np.linalg.eigvalsh(unpack(Y))
    indefinite=(lam[:,0]<-1.e-9)&(lam[:,-1]>1.e-9)
    return dict(shape=list(W.shape),norm=float(np.linalg.norm(W)),negative_percent=100*float(np.mean(W<0)),
        W_l1=float(a.sum()),W_min=float(W.min()),W_max=float(W.max()),minority_l1=float(m.sum()),
        positive_eigenvalue_sum=float(np.maximum(0,vals).sum()),lambda_excess=float(excess),
        indefinite_X=int(indefinite.sum()),negative_trace_columns=int((s<0).sum()),
        sparse_1e6=float(np.mean(abs(U)<1e-6)),sparse_1e3=float(np.mean(abs(U)<1e-3)))
def evaluate(destination,items):
    source_hashes=screen(OFF.parents[1])
    fixed=ref.load_fixed_shifts()
    S=math.symmetric_from_lower(fixed['Hsym_lower'],n).astype(float)
    beta=float(fixed['H1_I'].item())-.5*np.trace(S)
    source=ref.load_reference(ref.check_fcidump())
    data=np.load('reference.npz')
    M=data['v'];A=data['a'];G=float(data['g0'])
    D=pack(np.load('density.npy'))
    out=dict(official=source_hashes,metrics={})
    def add(key,U,W,O,E=None,q=None):
        H=A-unpack(O.ravel()@makeY(U,W))
        if E is None:
            rows=np.linalg.eigh(H)[1].T
            vec=np.vstack([rows,U.reshape(-1,n)])
            r=math.evaluate_dfthc_vectors(vec,W,O,S,beta,source,energy_upper=ref.UPPER_ENERGY)
        else:
            rows=decode_on(q[:n],E)
            assert np.max(abs(decode_on(q[n:],E).reshape(U.shape)-U))<1e-13
            r=math.evaluate_dfthc_angle_words(q,W,O,S,beta,source,brot=7,tree_edges=E,energy_upper=ref.UPPER_ENERGY)
        y=makeY(U,W)
        packed=metrics(H,G,W,O,rows,np.linalg.norm(y.T@y-M))
        diff=max(abs(r[k]-packed[k])for k in ('error_1','error_2','Lambda','E_gap','lambda_eff'))
        assert diff<1e-8,diff
        pass_gate=r['error_1']<.02 and r['error_2']<.02 and r['E_gap']>3.914898 and r['Lambda']>49 and r['gap_in_domain']
        out['metrics'][key]={**r,**weight_diagnostics(U,W,O,H,G,r), 'max_abs_packed_difference':diff,'strict_chemistry':bool(pass_gate),
            'meets_normalization':bool(r['lambda_eff']<=46.9),'brot':7 if E is not None else None}
        print(key,out['metrics'][key],flush=True)
        Path(destination+'.json').write_text(json.dumps(out,indent=2)+'\n')
    for it in items:
        if it.startswith('direct='):
            _,tag,tree=it.split('=')
            f=np.load(tag+'.npz');U,W=f['V'],f['W']
            E=np.array(json.loads(Path(tag+'-trees.json').read_text())['records'][tree]['edges'])
            q=discrete(U,E);U=decode_on(q,E)
            Y=makeY(U,W);o=-Y@D
            R,O,H=correct(W,o,A,Y,G)
            one=discrete(np.linalg.eigh(H)[1].T,E)
            add(it,U,R,O,E,np.vstack([one,q.reshape(-1,n-1)]))
        elif it.startswith('grid='):
            _,tag,tilt=it.split('=');f=np.load(tag+'.npz')
            E=f['tree_edges'];q=f['angle_words'];U=decode_on(q,E);W=f['w']
            Y=makeY(U,W)
            o=tilted_offset(A,Y,D,float(tilt),100)
            R,O,H=correct(W,o,A,Y,G)
            one=discrete(np.linalg.eigh(H)[1].T,E)
            add(it,U,R,O,E,np.vstack([one,q.reshape(-1,n-1)]))
        else:
            path=Path(it+'.npz')
            f=np.load(path,allow_pickle=False)
            if 'H2_I' in f:
                W=f['W']
                add(it,f['U'],W,f['H2_I']-W.sum(1),f['tree_edges'],f['angle_words'])
            else:add(it,f['V'],f['W'],f['O'])
            out['metrics'][it]['sha256']=sha(path)
    assert source_hashes==screen(OFF.parents[1])
    Path(destination+'.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':evaluate(sys.argv[1],sys.argv[2:])
