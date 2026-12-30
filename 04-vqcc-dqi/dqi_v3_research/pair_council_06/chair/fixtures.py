# SPDX-License-Identifier: Apache-2.0
"""Fixed local cohorts, R5 input and local-coordinate references. No gate costs here."""
import sys,ctypes as C,json,hashlib,psutil
from pathlib import Path
import numpy as np
HOME=Path(__file__).resolve().parents[1]
R5=HOME.parent/'pair_council_05'
R3=HOME.parent/'pair_council_03'
R2=HOME.parent/'pair_council_02'
sys.path.insert(0,str(R3/'chair'))
from dual import sha,inputs,directed
from check import exp,vmul,pack,prior
from boolean import mul,matrix_ops
from pack16 import markers16,Online16
from phase16 import phase,neon,scale
def load(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))["VERIFIED"]
def save(name,v):
    (HOME/'receipts'/name).write_text(json.dumps({"VERIFIED":v},indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def unpack(block,n):
    cols=np.zeros((n,len(block)),dtype=np.uint16)
    for i,w in enumerate(block):
        assert len(w)==12
        z=cols[:,i]
        for j in range(12):
            b=np.frombuffer(w[j].to_bytes((n+7)//8,"little"),dtype=np.uint8)
            z|=np.unpackbits(b,bitorder="little")[:n].astype(np.uint16)<<j
    return cols
def extra():
    out=[]
    def record(values,seeds=None):
        values=sorted(values)
        assert len(values)==len(set(values))<=35 and all(0<x<4096 for x in values)
        if seeds is None:seeds=[1+(j*131+x*13)%4095 for j,x in enumerate(values)]
        assert len(values)==len(seeds)
        out.append([0]*(35-len(values))+values+[0]*(35-len(values))+seeds)
    # Every nonempty subset of four labels in low, middle, high bins, both isolated and at varying offsets.
    for b in (4,1024,4092):
        for m in range(1,16):
            vals=[b+j for j in range(4) if (m>>j)&1]
            record(vals)
            for i in range(12):record(vals,[1<<i]*len(vals))
            for j in range(len(vals)):
                for i in range(12):
                    g=[1]*len(vals);g[j]^=1<<i if i else 3
                    record(vals,g)
    for m in range(8):
        v=[j for j in (1,2,3) if (m>>(j-1))&1]
        for k in range(36-len(v)):record(v+list(range(8,8+k)))
    for i in range(32):
        record(list(range(1,1+i))+list(range(2048,2052))+list(range(4000,4000+31-i)))
    # Long zero run and words near power-of-two boundaries.
    for j in range(6,12):record(list(range((1<<j)-15,(1<<j)+20)))
    return np.asarray(out,dtype=np.uint16)
def cohort(fast):
    edge=extra()
    return np.vstack([directed(),edge]) if fast else np.vstack([inputs(),edge])
def source(data):
    lib=C.CDLL(str(HOME/'tmp'/'frontier.dll'))
    I=C.c_int;P=C.c_void_p
    lib.startS.argtypes=lib.startD.argtypes=[I,P,P]
    lib.nodes.argtypes=[I]+[P]*5
    n=len(data);a=np.empty_like(data);b=np.empty_like(data)
    pop=np.zeros((2,36),np.int64)
    for j in range(0,n,12800):
        x=data[j:j+12800]
        s=np.empty_like(x);d=np.empty((len(x),35),np.uint16)
        assert not lib.startS(len(x),x.ctypes.data,s.ctypes.data)
        assert not lib.startD(len(x),s.ctypes.data,d.ctypes.data)
        rc=lib.nodes(len(x),*(v.ctypes.data for v in (s,d,a[j:],b[j:],pop)))
        assert rc==0,(rc,j)
        print("VERIFIED R5 nodes",min(n,j+12800),flush=True)
    for row in pop:assert sum(i*int(z) for i,z in enumerate(row))==n*35
    return a,b,pop
def main():
    fast="--fast" in sys.argv
    data=cohort(fast)
    a,b,pop=source(data)
    print("VERIFIED inputs",len(data),sha(data),flush=True)
    if fast:return
    t=load(R5/'receipts'/'tree.json')
    assert sha(data[:102400])==t['samples'][0]['pair_sha256']
    assert sha(data[102400:102554])==t['samples'][1]['pair_sha256']
    assert sha(data[:102440])==load(R5/'receipts'/'compatible_chain.json')['pair_sha256']
    # Files in tmp are disposable input caches, all hashes verified by consumers.
    np.save(HOME/'tmp'/'h10.npy',a,allow_pickle=False)
    np.save(HOME/'tmp'/'h11.npy',b,allow_pickle=False)
    save('fixtures.json',dict(scope="Generated from S through R5 D and all R5 splits down to the requested nodes. Value model only.",
        weighted=102400,directed_shared=154,directed_extra=len(data)-102554,sha_pairs=sha(data),
        sha_common=sha(data[:102440]),sha_h10=sha(a),sha_h11=sha(b),bins=pop.tolist(),
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":main()
