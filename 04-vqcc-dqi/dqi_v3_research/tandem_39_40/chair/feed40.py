# SPDX-License-Identifier: Apache-2.0
"""Feed the actual #76 S1, terminal and synthesis words to both levels of the S3 deflation.
Store no serialized circuit. Only inputs and reference remainders for the isolated replay."""
from pathlib import Path
import numpy as np
import sys,os,hashlib,json,psutil
root=Path(__file__).resolve().parents[1]
lab=root.parent
sys.path.insert(0,str(lab/'binary_divsteps_01'/'chair'))
import routes36 as rt
P=rt.P
def sha(f):
    with f.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    tape=lab/'free_width_arch_06/tmp/tape.npy'
    assert sha(tape)=='70082bc1642a7616e25172628a15b395afe34f3e8c20c435c3ced7b657352799'
    data=np.load(tape,mmap_mode='r',allow_pickle=False)
    assert data.shape==(103078,141)
    dest=root/'tmp/operands40.bin'
    assert not dest.exists()
    dlist=rt.chart.places()
    total=102400;batch=2048
    stride=sum(2*(17-2*i)+11 for i in range(8))
    # n base words + n-1 deflated words + 8 unit words + four residues.
    out=np.memmap(dest,dtype='<u2',mode='w+',shape=(stride,total))
    alert=np.zeros(total,dtype=np.bool_)
    for start in range(0,total,batch):
        stop=start+batch
        def put(*vals):
            nonlocal k
            for v in vals:
                v=np.asarray(v,np.int32)
                if v.ndim==1:v=v[None]
                assert v.shape[1]==batch and np.all(v>=0) and np.all(v<4096)
                out[k:k+len(v),start:stop]=v;k+=len(v)
        k=0
        fail,D,N,_,_=P.run_76_batch(data[start:stop,:70].T.astype(np.int32))
        assert not any(fail)
        a=P.SQRT[D[1::2]].astype(np.int32);b=P.SQRT[D[::2]].astype(np.int32)
        U=P.SQRT[N[::2]].astype(np.int32);W=P.SQRT[N[1::2]].astype(np.int32)
        f=P.INV[a[-1]]
        b=(b^P.mul(a,P.mul(b[-1],f)))[:-1]
        U=(U^P.mul(a,P.mul(U[-1],f)))[:-1]
        for i,d in enumerate(dlist):
            c,r,z=rt.reduce_step(a,b,d)
            e,q,zz=rt.reduce_step(b,c,d)
            u,h0,z0=rt.reduce_step(U,c,d)
            w,h1,z1=rt.reduce_step(W,c,d)
            assert np.array_equal(zz,z0) and np.array_equal(zz,z1)
            alert[start:stop]|=(z==0)|(zz==0)
            ar,_=rt.divmod2(a,d);br,_=rt.divmod2(b,d)
            put(b,c,r,q,h0,h1,ar,br)
            a,b,U,W=c,e,u,w
        assert k==stride and len(b)==1
        alert[start:stop]|=b[0]==0
        if not stop%20480:print('inputs',stop,'alerts',int(alert.sum()),flush=True)
    out.flush();del out
    report=dict(rows=total,stride=stride,places=dlist,exceptional=int(alert.sum()),tape_sha=sha(tape),operands_sha=sha(dest),model_sha=sha(Path(P.__file__)),routing_sha=sha(Path(rt.__file__)))
    print(report)
    (root/'results/inputs40.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
