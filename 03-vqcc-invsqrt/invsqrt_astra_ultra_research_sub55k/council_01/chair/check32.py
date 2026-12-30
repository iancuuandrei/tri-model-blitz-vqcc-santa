# SPDX-License-Identifier: Apache-2.0
"""Independent all-input verifier and exact rational dual identity for signed phase synthesis."""
from rotation import *
from common import native
from angles import solve
def test(tag='c32a'):
    A=load('signed_key12_1')['tests']['inflight']
    table=get('key12',1)
    def data(x):
        a=table[x-1];w=a['W'];m=w>>30&7
        # The three-bit signed table is deliberately independent of the emitter's parity formulas.
        code=np.array([0,1,6,7,10,11,9,14],U)[m]
        code^=np.where(a['k']<5,(w&1)*3+((w>>1)&1)*12,0).astype(U)
        mid=(w>>2)&((1<<28)-1)
        w0=(mid|(code<<28))
        raw=((w&np.uint64((1<<64)-4))|((code>>1)&1)|((code>>2)&2))<<28
        return w0,raw+a['bias']
    def prepare(rows):
        x=np.array([v[0]for v in rows],I);s=np.array([v[1]for v in rows],I)
        w,raw=data(x);T=refs()[x-1];B=(w[:,None]>>np.arange(32,dtype=U)&1).astype(I)
        return np.column_stack([B*s[:,None],np.ones(len(B),I)]),T[:,1].view(I)-(raw-T[:,0]).view(I)*s
    b,r=prepare(A['support']);z=solve(b,r);assert [round(x) for x in z[:-1]]==A['mods']and z[-1]==Fraction(A['bound'])
    b,r=prepare(A['dual']);d=[Fraction(q[2])for q in A['dual']]
    assert all(v>0 for v in d)and sum(d)==1 and [sum(int(u)*v for u,v in zip(row,d))for row in b.T]==[0]*32+[1]
    assert sum(int(u)*v for u,v in zip(r,d))==z[-1]
    lim=math.ceil(z[-1]+sum(abs(v-round(v))for v in z[:-1]));nexact=0
    def phase(x):
        nonlocal nexact
        w,raw=data(x);p=raw+subset_sum(w,A['mods']).astype(U)
        ref=refs()[x-1];E=(p-ref[:,0]).view(I);T=ref[:,1].view(I)
        assert np.all(T>=np.abs(E))
        i=np.flatnonzero(T-np.abs(E)<=lim)
        if len(i):
            b,r=prepare([[x0,sg]for x0 in x[i]for sg in (-1,1)])
            assert all(sum(int(t)*v for t,v in zip(row,z))<=int(y)for row,y in zip(b,r));nexact+=len(i)
        return p
    f=BASE/f'work/{tag}/output';V=read('vqk_'+tag);ledger=json.loads((f/'stages.json').read_text())
    # Verify both alternative sign choices on the full local support before simulating.
    from signed import encode_chunk
    probe=np.arange(1,65537,dtype=I)
    w0,p0=data(probe);w1,e1=encode_chunk(table[:len(probe)],slice(0,len(probe)),'inflight')
    assert np.array_equal(w0,w1)and np.array_equal(p0,e1.astype(U)+refs()[probe-1,0])
    res=native((f/'invsqrt.kmb').read_bytes(),seed=90107,n=12288,expected=phase)
    assert res['sha256']==V['circuit_sha256']==ledger['kmb_sha256']
    assert res['status']=='PASS' and res['min_margin']==V['min_margin_units']==A['min_margin']
    assert res['rotations']==32 and res['direct_T']==2 and res['Q']==36
    print(tag,res['status'],res['score'],res['min_margin'],res['phase_disagreement'],nexact,flush=True)
    dump('replay_'+tag,dict(physical=res,exact_lp=True,near_bound=nexact,optimum=str(z[-1]),integer_gap_upper=int(z[-1])-res['min_margin'],ledger=ledger))
if __name__=='__main__':test(*sys.argv[1:])
