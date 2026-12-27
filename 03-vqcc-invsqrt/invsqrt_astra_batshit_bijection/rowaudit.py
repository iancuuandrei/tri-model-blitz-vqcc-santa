# SPDX-License-Identifier: Apache-2.0
"""Bind the 17-variable lower-bound witnesses to the actual emitted BM data."""
import os,sys,hashlib
import numpy as np
from build import make, selected, ROOT, json, K, sha
import bm
from radix4 import fused, inverse
sys.path.insert(0,str(os.environ.get("QHDL_SCRIPTS",ROOT.parents[2]/"00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts")))
import qhdl_bitsim as B

def run():
    marks=[]
    orig=bm.row
    def mark(c,sign,source,target,cin=None,extra=()):
        marks.append((len(c.ops),sign,list(source),list(target)))
        return orig(c,sign,source,target,cin,extra)
    bm.row=mark
    try:
        c,_=make(json.loads((ROOT/"analysis/oriented135.json").read_text()),**selected())
    finally:
        bm.row=orig
    assert len(marks)==14
    tx=K.kmx_text(c,list(range(22))).encode("ascii")
    assert hashlib.sha256(tx).hexdigest()==sha(ROOT/"output/parent.kmx")
    assert json.loads((ROOT/"output/alloutcome.json").read_text())["parent"]==hashlib.sha256(tx).hexdigest()[:12]
    j=13-8
    pre,s,src,tgt=marks[j]
    post=marks[j+2][0]
    v=src[1:-1]
    a=marks[j+1][3]+[tgt[-1]]
    assert a[1:]==tgt
    ops=c.ops
    def length(k):
        c.ops=ops[:k]
        return len(K.kmx_text(c,list(range(22))).splitlines())-23
    i0,i1=length(pre),length(post)
    raw,header,xq=B.parse_kmx(ROOT/"output/parent.kmx")
    prefix=raw[:i1]
    seen=np.zeros(1<<19,bool)
    for start in range(1,B.MAX_X+1,1<<19):
        x=np.arange(start,min(start+(1<<19),B.MAX_X+1),dtype=np.int64)
        sim=B.BitSim(prefix,rows=x,num_qubits=c.cap,x_qubits=xq,outcome="zero")
        def word(ls):
            return sum(B.unpack_bits(sim.q[q],sim.n).astype(np.int32)<<k for k,q in enumerate(ls))
        sim.run(stop=i0)
        A,S,V=word(a),word([s]),word(v)
        seen[A|(S<<11)|(V<<12)]=True
        sim.run(stop=i1)
        out=word(a)
        assert np.array_equal(fused(A,S,257+2*V),out)
        assert np.array_equal(inverse(out,S,257+2*V),A)
        assert np.array_equal(S,word([s])) and np.array_equal(V,word(v))
    u=np.arange(0,1<<18,2,dtype=np.int32)
    sign=(u>>10)&1
    d=257+2*(u>>11)
    before=((u&1023)-(sign<<10))&2047
    after=(((u>>9)&1)<<10)|(((u&511)-256)&1023)
    backward=inverse(after,sign,d)
    assert np.all(seen[((u>>10)<<11)|before])
    assert np.all(seen[((u>>10)<<11)|backward])
    assert int(np.bitwise_xor.reduce(fused(before,sign,d)))==512
    assert int(np.bitwise_xor.reduce(backward))==1024
    stats=dict(parent_sha256=sha(ROOT/"output/parent.kmx"),start=i0,stop=i1,
               local_state_count=int(seen.sum()),inputs=B.MAX_X,forward_cube=len(u),
               reverse_cube=len(u),forward_xor=512,reverse_xor=1024,local_lower_bound=16)
    assert stats['local_state_count']==393216
    print(stats,flush=True)
    (ROOT/"analysis/rowaudit.json").write_text(json.dumps(stats,indent=2)+"\n")

if __name__=="__main__":
    run()
