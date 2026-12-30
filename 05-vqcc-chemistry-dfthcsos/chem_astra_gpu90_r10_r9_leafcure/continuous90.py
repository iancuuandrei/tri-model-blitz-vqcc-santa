# SPDX-License-Identifier: Apache-2.0
"""Fresh CPU-only diagnostic of a continuous wave via the official words evaluator at 52 bits.
Only e2 is used. This is not a candidate or a 7-bit pass.
"""
from pathlib import Path
import os,sys,json
if __name__=="__main__": __import__("cpu_slot90").acquire()
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and 'torch' not in sys.modules
__import__("headroom90").wait(670,1400)
import states
from readback import np,dm,ref,load,PINS,digest,peak_rss,N,HERE

def evaluate(folder):
    folder=Path(folder)
    state=states.read(folder)
    edges,w=state['edges'],state['w']
    if 'theta' in state:
        theta=state['theta']
        u=dm.reconstruct_u_vectors(theta/np.pi,edges)
    else:
        u=state['u']
        x=u.copy()
        theta=np.empty((len(x),N-1))
        for k in range(N-2,-1,-1):
            a,b=edges[k]
            theta[:,k]=np.arctan2(x[:,b],x[:,a])
            x[:,a]=np.hypot(x[:,b],x[:,a])
    assert len(u)==w.shape[0]*w.shape[1]
    bits=52
    words=np.zeros((N+len(u),N-1),np.int64)
    words[N:]=np.rint(theta/np.pi*(1<<(bits-1))).astype('i8')%(1<<bits)
    dec=dm.reconstruct_u_vectors(words[N:]/(1<<(bits-1)),edges)
    diff=float(np.max(abs(u-dec)))
    assert diff<1e-12
    raw,fixed=load()
    s=dm.symmetric_from_lower(fixed['Hsym_lower'],N).astype('f8')
    beta=float(fixed['H1_I'].item())-np.trace(s)/2
    o=state.get('o',np.zeros((w.shape[0],w.shape[2])))
    result=dm.evaluate_dfthc_angle_words(words,w,o,s,beta,raw,brot=bits,tree_edges=edges,energy_upper=ref.UPPER_ENERGY)
    err=1000*result['error_2']
    assert np.isfinite(err) and 'torch' not in sys.modules
    return dict(kind='continuous_diagnostic_only',shape=list(w.shape),e2_mHa=err,source=folder.relative_to(HERE).as_posix(),input_sha256=PINS,
                sha256=digest(folder/'state.json'),max_vector_drift=diff,brot=bits,checker='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words',
                process=dict(pid=os.getpid(),CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],torch_imported=False,peak_host_bytes=peak_rss(),script_sha256=digest(__file__)))
if __name__=='__main__':
    assert len(sys.argv)==2
    rec=evaluate(Path(sys.argv[1]).resolve())
    path=HERE/'results'/('diag_'+rec['source'].replace('/','_')+'.json')
    path.write_text(json.dumps(rec,indent=2)+'\n')
    print(rec['source'],rec['e2_mHa'],rec['max_vector_drift'],flush=True)
