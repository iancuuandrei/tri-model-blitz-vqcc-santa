# SPDX-License-Identifier: Apache-2.0
"""Portable NumPy interface for the next trainer. No working-directory or device changes on import.
Use compile_transition() for the local native Windows CPU verifier in a separate process.
"""
from pathlib import Path
import numpy as np

def parameter_ids(rows,mask):
    """Two-body shared variables, indexed by absolute address cleared of selected low bits."""
    return np.unique(np.arange(76,76+rows)&~mask,return_inverse=True)[1]

def low_features():
    """Six independent columns for the L=6 circuit. Every 4-bit low value is distinct."""
    return np.asarray([[(l&k)==k for k in (1,2,4,8,3,12)] for l in range(16)],dtype=np.uint8)

def quad_indices(A):
    """Three disjoint XOR checks per full bank. Tail cells are handled by the compiler."""
    base=np.array([[0,1,8,9],[2,3,10,11],[4,5,12,13]])
    return base[None]+16*np.arange(A//16)[:,None,None]

def gf_rank(bits):
    a=np.packbits(np.asarray(bits,np.uint8),axis=1,bitorder='little')
    b={}
    for v in a:
        x=int.from_bytes(v.tobytes(),'little')
        while x:
            k=x.bit_length()-1
            if k not in b:b[k]=x;break
            x^=b[k]
    return len(b)

def modes(prev,post,M=16,physical=False):
    """Rank on all legal cells with additive completion. Physical rank includes the gauge."""
    d=np.bitwise_xor(prev,post)
    n,j=d.shape
    x=((d[:,:,None]>>np.arange(7 if physical else 6))&1).reshape(n,-1)
    l=np.arange(n)%M;h=np.arange(n)//M
    g=np.zeros((h[-1]+1,M,x.shape[-1]),np.uint8)
    g[h,l]=x^x[0]^x[l]^x[M*h]
    return gf_rank(g.reshape(-1,x.shape[-1]).T),gf_rank(g.transpose(1,0,2).reshape(M,-1))

def check_syndromes(prev,post):
    """Count failed low checks before and after a gauge rewrite by calling on each table."""
    a=(prev^post)&63
    return np.bitwise_xor.reduce(a[quad_indices(len(a))],axis=2)

def signed_bin_limits(center,bt):
    """Inclusive endpoints in pi/64 units. Center must already be a canonical 7-bit word."""
    a=np.asarray(center,dtype=np.int64)
    if not (3<=bt<=6):raise ValueError('Expected 3..6 tied payload bits')
    width=1<<(6-bt);start=(((a+32)%64)-32)//width*width
    return start,start+width-1

def tree(case='R11B',clustered=False):
    base=Path(__file__).resolve().parent
    if case not in ('R11B','B28'):raise ValueError(case)
    if clustered:
        with np.load(base/'chem'/f'{case}_T5_T1_6.npz',allow_pickle=False) as z:return z['tree']
    return np.load(base/'inputs'/f'{case}_tree.npy',allow_pickle=False)

def compile_transition(prev,post,t=0,bt=6,exempt=True,use_gauge=True,beam=0,narrow=False):
    """Return exact count, phase and mutation results from a CPU-only child. No temporary file.
    t=0 selects 4+7. t=1..3 ignores that many LSBs. Use bt=3..5 for partial invariance.
    Use narrow=True for the six-feature circuit. Supply the actual reachable words. For mixed gauges use
    use_gauge=False. This handles interior transitions with unchanged gauge lanes.
    """
    import io,os,subprocess,sys,json
    x,y=np.asarray(prev),np.asarray(post)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1] not in (5,6):raise ValueError('Bad word shape')
    if not all(q.dtype.kind in 'ui' and q.min()>=0 and q.max()<=127 for q in (x,y)):raise ValueError('7-bit integers required')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    root=Path(__file__).resolve().parent
    env.update(TEMP=str(root),TMP=str(root))
    buf=io.BytesIO()
    np.savez(buf,x=x.astype('u1'),y=y.astype('u1'),opt=[t,bt,int(exempt),int(use_gauge),beam,int(narrow)])
    raw=subprocess.check_output([sys.executable,'-B',str(root/'price_transition.py')],input=buf.getvalue(),cwd=root,env=env)
    return json.loads(raw)


