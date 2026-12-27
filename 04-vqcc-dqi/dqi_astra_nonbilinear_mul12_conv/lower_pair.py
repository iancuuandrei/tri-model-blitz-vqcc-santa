# SPDX-License-Identifier: Apache-2.0
"""Native exact macro lowering. Only accepts the reproducible Apache-2.0 build."""
import hashlib,sys,types,json,struct
from pathlib import Path
import numpy as np
import post
from tensor import mul,gauss,rows,red
from test_pair67 import Emit,pair67,km
from gen_inputs import GF2Field
BASE='40d85f50b6e698d89e53ce8e4f9f5f16c10e8b88fa5b1d75995bdf4c0d31ad47'
def stub():
    km.array=list
    km.GF2Field=lambda k:GF2Field(k) if k==12 else None
    def inverse(c):
        m=gauss((v,1<<i) for i,v in enumerate(c))
        return rows([red(m,1<<i) for i in range(len(c))],len(c))
    def linear(b,s,t,w):
        for i,col in enumerate(w):
            for j,q in enumerate(t):
                if col>>j&1:b.cx(s[i],q)
    sys.modules['field_tensor']=types.SimpleNamespace(invert_binary_columns=inverse,apply_linear=lambda a,v:sum(((c&v).bit_count()%2)<<j for j,c in enumerate(a)))
    sys.modules['tower_inverse']=types.SimpleNamespace(rows_from_columns=lambda cols:rows(cols,len(cols)))
    sys.modules['quantum_reciprocal']=types.SimpleNamespace(xor_linear=linear)
def plans():
    stub()
    import neon_kernels as legacy
    N=17
    words=[list(range(i*12,(i+1)*12)) for i in range(2+3*N)]
    xs,ys=words[:2],words[2:N+2]
    targets=[words[2+N:2+2*N],words[2+2*N:]]
    before=Emit();after=Emit()
    legacy.pair70_multi_scalar(before,*xs,list(zip(ys,*targets)))
    pair67.accumulate(after,xs,ys,targets)
    return before.ops,after.ops
def arrays(ops):
    return [bytes(16*len(o)+1 for o in ops)]+[np.array([o[i] for o in ops if len(o)==n],dtype='<u4') for n in (3,2) for i in range(n)]
def rewrite(path,dst,mods):
    # Rebuild the six affected packets and lengths without loading the complete tape.
    k=post.K.read(str(path))
    t=k.op_types; raw=t.tobytes()
    edits=[];bindings=[]
    for name,before,after,expected in mods:
        a=arrays(before);b=arrays(after)
        print(name,len(before),len(after),len(a[1]),len(b[1]),flush=True)
        pos=0;found=0
        while (st:=raw.find(a[0],pos))>=0:
            end=st+len(a[0]);pos=end
            q3=int(np.count_nonzero(t[:st]&48==48));q2=int(np.count_nonzero(t[:st]&48==32))
            bounds=[st,q3,q3,q3,q2,q2]
            m={}
            for key,nums,ix in zip(('qqq0','qqq1','qqq2','qq0','qq1'),a[1:],bounds[1:]):
                actual=k.stream(key)[ix:ix+len(nums)]
                for r,z in zip(nums.tolist(),actual.tolist(),strict=True):
                    assert m.setdefault(r,z)==z,(name,st,key,r,z,m[r])
            assert len(set(m.values()))==len(m)
            payload=[b[0]]+[np.array([m[x] for x in row.tolist()],dtype='<u4').tobytes() for row in b[1:]]
            edits.append((bounds,list(map(len,a)),payload))
            bindings.append(dict(macro=name,start=st,stop=end,wire_count=len(m),delta_T=len(b[1])-len(a[1])))
            found+=1
        assert found==expected,(name,found)
    edits.sort()
    size=path.stat().st_size
    with path.open('rb') as src,dst.open('wb') as out:
        head=bytearray(src.read(104))
        nr=struct.unpack_from('<I',head,28)[0]
        for j,h in enumerate((0,1,4)):
            num=struct.unpack_from('<Q',head,32+8*j)[0]+sum(len(z[h])//(1 if j==0 else 4)-ns[h] for _,ns,z in edits)
            struct.pack_into('<Q',head,32+8*j,num)
        out.write(head)
        def transfer(n):
            while n:
                frag=src.read(min(n,4<<20));assert frag
                out.write(frag);n-=len(frag)
        for _ in range(nr):
            reg=src.read(16);out.write(reg);transfer(struct.unpack_from('<Q',reg,8)[0])
        for h in range(6):
            typ,s=struct.unpack('<QQ',src.read(16));assert typ==h+1
            q=1 if h==0 else 4
            z=s+sum(len(v[h])-ns[h]*q for p,ns,v in edits)
            out.write(struct.pack('<QQ',typ,z))
            lim=src.tell()+s;orig=src.tell()
            for p,ns,v in edits:
                n=orig+p[h]*q-src.tell();assert n>=0
                transfer(n);src.seek(ns[h]*q,1);out.write(v[h])
            transfer(lim-src.tell())
        transfer(size-src.tell())
    return bindings
def main():
    src=Path(sys.argv[1]).resolve()
    dst=Path(sys.argv[2]).resolve()
    assert dst.is_relative_to(Path(__file__).resolve().parent) and src!=dst
    assert post.digest(src)==BASE
    before,after=plans()
    assert sum(len(u)==3 for u in before)==1218 and sum(len(u)==3 for u in after)==1173
    bindings=rewrite(src,dst,[('pair67',before,after,2)])
    print(bindings)
    a=post.ledger(dst,src.parent.parent)
    assert sum(u['static_T'] for u in a)==330475
    dst.with_suffix('.bindings.json').write_text(json.dumps(bindings,indent=2))
if __name__=='__main__':main()
