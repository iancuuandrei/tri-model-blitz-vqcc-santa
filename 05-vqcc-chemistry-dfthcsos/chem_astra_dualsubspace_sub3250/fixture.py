# SPDX-License-Identifier: Apache-2.0
"""A raw molecular checkpoint is not a quantized submission. Build an independent compiler fixture."""
from pathlib import Path
import numpy as np,sys,json,importlib.util,hashlib
from chem import tree,step,decode,exact,scale,i,j
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fixture(official,path,out):
    base=Path(official)
    spec=importlib.util.spec_from_file_location('reference',base/'scoreinfra/reference.py')
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    ref=r.load_reference(r.check_fcidump())
    shifts=r.load_fixed_shifts()
    S=np.zeros((76,76))
    S[i,j]=S[j,i]=shifts['Hsym_lower']
    Z=np.load(path,allow_pickle=False)
    V,W=Z['V'],Z['W']
    assert V.shape==(9,127,76) and W.shape[:2]==V.shape[:2]
    V=V/np.linalg.norm(V,axis=-1,keepdims=True)
    G=ref['tei'][i[:,None],j[:,None],i[None,:],j[None,:]]
    G+=.5*((i==j)[:,None]*S[i,j][None,:]+S[i,j][:,None]*(i==j)[None,:])
    G*=scale[:,None]*scale[None,:]
    e0=exact(V,W,G)
    # Choose the net offset to be zero for this measurement, not a shift fit.
    one=np.linalg.eigh(ref['h1_thc']-0.5*ref['electrons']*S)[1].T
    t=np.concatenate([one,V.reshape(-1,76)])
    edges=tree()
    words=np.empty((len(t),75),np.int64)
    for k in reversed(range(75)):
        a,b=edges[k]
        v=np.rint(np.arctan2(t[:,b],t[:,a])/step).astype(np.int64)
        v=(v%64)^(((v>>5)&1)<<6)
        t[:,a]=t[:,a]*np.cos(step*v)+t[:,b]*np.sin(step*v)
        words[:,k]=v
    U=decode(words[76:]*step,edges).reshape(V.shape)
    e1=exact(U,W,G)
    np.savez(out,angle_words=words,tree_edges=edges,U=U,W=W,H2_I=W.sum(axis=1),**dict(shifts))
    meta=dict(input=str(path),sha256=digest(path),official_fcidump=r.FCIDUMP_SHA256,
              fixture=digest(out),input_W=list(W.shape),word_shape=list(words.shape),
              rows=len(np.unique(words,axis=0)),stored_error2=float(Z['err2']),
              computed_error2=e0,rounded_error2=e1,
              use='compiler test only; zero net offset, no post-quantization chemistry fit')
    Path(str(out)+'.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
if __name__=='__main__':fixture(*sys.argv[1:])
