# SPDX-License-Identifier: Apache-2.0
"""Canonical signed gauge on INTEGER Givens words, even in zero-amplitude subtrees."""
from pathlib import Path
import numpy as np,sys,json,hashlib
from chem import N,step,decode,pack

def to_signed(words,e):
    y=np.zeros_like(words,dtype=np.int64)
    neg=np.zeros((len(y),N),dtype=bool)
    for k in reversed(range(N-1)):
        a,b=e[k]
        g=np.where(neg[:,a]^neg[:,b],-words[:,k],words[:,k])+64*neg[:,a]
        v=(g+32)%64-32
        neg[:,a]=((g-v)//64)&1
        y[:,k]=v%128
    assert np.all((y>>6)==((y>>5)&1)) and not ((y^words)&1).any()
    return y
def ranks(words):
    d=words.reshape(-1,15,5).copy()
    d[:,1:]^=d[:,:-1]
    out=[]
    for k in range(15):
        # Quotient by functions separable in the high and low address.
        s=d[:,k]
        a=np.arange(len(s))
        z=s^s[a&15]^s[a&~15]^s[0]
        spans={}
        for slot in range(5):
            for bit in range(7):
                x=int.from_bytes(np.packbits((z[:,slot]>>bit)&1).tobytes(),'little')
                while x:
                    pivot=x.bit_length()-1
                    if pivot not in spans:
                        spans[pivot]=x
                        break
                    x^=spans[pivot]
        out.append(len(spans))
    return out
def make(path,out):
    d=dict(np.load(path))
    x=d['angle_words'].astype(np.int64)
    e=d['tree_edges']
    y=to_signed(x,e)
    v=decode(y*step,e)
    err=float(np.max(abs(pack(v)-pack(decode(x*step,e)))))
    assert err<1.e-13
    d['angle_words']=y
    d['U']=v[N:].reshape(d['U'].shape)
    np.savez(out+'.npz',**d)
    np.save(out+'.npy',np.ascontiguousarray(y))
    result=dict(source=str(path),source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
      before=ranks(x),after=ranks(y),max_pair_change=err,changed_words=int((x!=y).sum()))
    Path(out+'.gauge.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)
if __name__=='__main__':make(sys.argv[1],sys.argv[2])
