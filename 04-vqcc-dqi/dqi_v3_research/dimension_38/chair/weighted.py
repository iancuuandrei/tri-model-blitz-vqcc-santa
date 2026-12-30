# SPDX-License-Identifier: Apache-2.0
"""Isolated S1 replacement on a pinned arithmetic tape with a full pivot replay."""
from helpers import *
import inspect,collections
sys.path.insert(0,str(old/'chair'))
import bit_proof as bp
import routes36 as rt
P=rt.P
np=rt.np
kernels=json.loads((res/'chosen.json').read_bytes())
counts=collections.Counter()
def pack(u,n):
    return [int.from_bytes(np.packbits((u>>j)&1,bitorder='little').tobytes(),'little')for j in range(n)]
def unpack(s,n):
    out=np.zeros(n,dtype=np.int32)
    for j,w in enumerate(s):
        bs=np.frombuffer(w.to_bytes((n+7)//8,'little'),np.uint8)
        out ^= np.unpackbits(bs,bitorder='little')[:n].astype(np.int32)<<j
    return out
def block(t,u,v):
    d=24 if t=='mul24' else 12
    z=12 if t=='mul12' else 24
    n=len(u);assert len(v)==n
    x,y,a=list(range(d)),list(range(d,2*d)),list(range(2*d,2*d+z))
    original=pack(u,d)+pack(v,d)+[bp.rng.getrandbits(n)for _ in range(z)]
    b=bp.B(original.copy());body=kernels[t]['scheme']
    bp.emit(b,x,y,a,body)
    assert b.line[:2*d]==original[:2*d] and b.t==len(body)
    result=unpack([b.line[i]^original[i]for i in a],n)
    bp.emit(b,x,y,a,body[::-1])
    assert b.line==original and b.t==len(body)*2
    counts[t]+=n
    return result
def alt(x,y):
    # Compare one 24-bit path with the decomposition into 12-bit products.
    a,b=x;c,d=y
    p=block('mul24',a^(b<<12),c^(d<<12))
    q=block('wr12',a,c)
    v=block('mul12',b,d)
    assert np.array_equal(q>>12,P.mul(a,P.SQ[c]))
    w=q&4095
    split=(w^P.KAP_MUL[v],P.mul(a^b,c^d)^w)
    prod=(p&4095,p>>12);oracle=P.kmul(x,y)
    assert all(np.array_equal(s,t)and np.array_equal(t,u)for s,t,u in zip(split,prod,oracle))
    return prod
def make():
    s=inspect.getsource(P.run_76_batch)
    needle='        pb_val = ksq(kinv0(x))'
    target='kmul(p0_a, n)'
    assert s.count(needle)==s.count(target)==1
    s=s.replace(needle,'        slots[a]=(n,x)\n'+needle)
    s=s.replace(target,'(alt(p0_a,n) if a==7 else kmul(p0_a,n))')
    slots={};env=dict(vars(P),slots=slots,alt=alt)
    exec(compile(s,'<R38 pivot 7>','exec'),env)
    return env['run_76_batch'],slots
def main():
    path=rt.LAB/'free_width_arch_06/tmp/tape.npy'
    tag=sha(path)
    assert tag=='70082bc1642a7616e25172628a15b395afe34f3e8c20c435c3ced7b657352799'
    tape=np.load(path,mmap_mode='r',allow_pickle=False)
    assert tape.shape==(103078,141)
    fn,slots=make()
    st=collections.Counter()
    for i in range(0,102400,2048):
        s=tape[i:i+2048,:70].T.astype(np.int32)
        rr,sz,alerts=rt.routes(fn,slots,s,inspect_step=True)
        assert len(rr)==147
        st['seen']+=s.shape[1];st['admitted']+=sz;st['exceptional_converter']+=alerts
        st['unmatched']+=sum(int(np.count_nonzero(r.source!=r.restore))for r in rr)
        st['endpoint_visits']+=len(rr)*sz
        if not (i+2048)%20480:print(dict(st),flush=True)
    assert st['seen']==st['admitted']==102400 and st['unmatched']==st['exceptional_converter']==0
    assert len(counts)==3 and set(counts.values())=={102400}
    out=dict(VERIFIED=st,isolated_calls=counts,slots=147,tape=tag,chosen=sha(res/'chosen.json'),routes=sha(Path(rt.__file__)),field_tensor=bp.digest,
        scope='Representative witnesses, one substitution into the S1 word model at pivot 7. Check D,N against the reference each batch and compare the two 12-bit kernels to the 24-bit path. No new denominator. No official samples or whole-circuit certification.')
    print('VERIFIED',out)
    save(res/'weighted.json',out)
if __name__=='__main__':main()
