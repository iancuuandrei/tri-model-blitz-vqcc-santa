# SPDX-License-Identifier: Apache-2.0
"""A second way to seed the right child. Read and erase the six supplied bits of
the deficit from D at the opposite end. The intervening merge is word-only."""
from core import *
from bridge import padding,plan_blocks,mark,cases
from chart import pack
from pivot import bitpack,g,zero
from direct import special
from cross import front
from functools import cache

@cache
def table():
    values=[sum(int(x)<<(12*i) for i,x in enumerate(padding(a)[:-1])) for a in range(36)]
    anf=values.copy()
    for j in range(6):
        for a in range(36):
            if a>>j&1:anf[a]^=anf[a^(1<<j)]
    assert not anf[0]
    for a,v in enumerate(values):
        assert v.bit_length()<=12*a
        z=0
        for b,w in enumerate(anf):
            if a&b==b:z^=w
        assert z==v
    return tuple(anf)
def inject(sim):
    # All proper submasks of a valid mask are valid. Recompute no monomial.
    anf=table()
    def descend(a,left):
        for j in g.bits(anf[a]):sim.cx(left,j)
        for k in range(a.bit_length(),6):
            b=a|(1<<k)
            if b>=36:continue
            t=sim.alloc(1)
            sim.ccx(left,840+k,t)
            descend(b,t)
            mid=sim.hmr(t)[0]
            sim.pay_cz(mid,left,840+k)
            sim.settle([mid])
    for i in range(6):descend(1<<i,840+i)
    sim.check_clean()
def erase(sim):
    D=[list(range(i*12,(i+1)*12)) for i in range(35)]
    zero(sim,D[0],840)
    for r,marks,_ in plan_blocks():
        mark(sim,D,marks[0],840+r.bit_length()-1)
    sim.check_clean()
def exercise(z,desired,aux,fn):
    n=z.shape[1];start=pack(z)+bitpack(aux)[:6]
    nc=4 if fn==inject else 22
    sim=g.ExactGateSim(start,n,nc,846)
    fn(sim)
    assert sim.v[:846]==desired
    ops=sim.ops.copy();hold=sim.next_mid
    phase=0
    for bit in range(3,846,13):
        phase^=sim.v[bit]
        sim.z_ext(bit,sim.one)
    after=sim.ops.copy()
    fn(sim)
    assert sim.v[:846]==start and sim.phase==phase and sim.ops-after==ops
    assert sim.t_count()==2*ops['CCX'] and sim.next_mid==2*hold
    assert sim.hmr_checked_lanes==sim.next_mid*n and sim.peak==846+nc
    sim.check_clean()
    return dict(ops_each=dict(ops),peak_Q=sim.peak,T_both=sim.t_count(),
        HMR_both=sim.next_mid,HMR_checks=sim.hmr_checked_lanes,
        value_errors=0,phase_errors=0,dirty_scratch=0)
def check(src):
    z,result,a,_=cases(src)
    # Use the actual leading-zero slots. The remaining 70-a words are spectators.
    # This gate test must not be interpreted as the full algorithm of bridge.py.
    seeded=z.copy()
    for aa in np.unique(a):
        k=int(aa)
        assert not z[:k,a==k].any()
        if k:seeded[:k,a==k]=poly(list(padding(k)[:-1]))
    ins=exercise(z,pack(seeded)+bitpack(a)[:6],a,inject)
    assert ins['T_both']==58
    out=exercise(result,pack(result)+[0]*6,a,erase)
    assert out['T_both']==252
    # Inverse of the padded cofactor product receives the final frame only.
    counts=collections.Counter()
    for i in range(0,len(src),2048):
        y=result[:,i:i+2048].astype(np.int32)
        d=np.vstack((y[:35],np.ones_like(y[:1])))
        got,labels,_=front.inverse(d,y[35:])
        assert np.array_equal(got,src[i:i+2048].T)
        counts.update(map(int,labels))
    print('VERIFIED record margin',len(src),ins['ops_each'],out['ops_each'],dict(counts),flush=True)
    return dict(rows=len(src),raw_DN_sha=sha(z.T),converted_DN_sha=sha(result.T),
        inject=ins,erase=out,cut=dict(counts),inverse_moment_errors=0,
        checked_HMR_coefficients=ins['HMR_checks']+out['HMR_checks'])
def main():
    src=np.load(ROOT/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    gold=read(ROOT/'receipts'/'bridge.json')['VERIFIED']
    assert sha(src)==gold['source_hash']
    fast='--fast' in sys.argv
    if fast:src=np.vstack([src[::137][:700],src[-14:]])
    directed=np.column_stack([s for _,_,s in special()]+[np.zeros((70,1),np.int32)]).T.astype(np.uint16)
    tests=check(directed);full=check(src)
    if fast:return
    for v,w in ((tests,gold['directed']),(full,gold['local'])):
        for name in ('raw_DN_sha','converted_DN_sha','rows'):assert v[name]==w[name]
    assert full['cut']=={18:102376,17:38} and tests['cut'][0]==154
    store('flags',dict(VERIFIED=dict(
        scope='Two isolated circuits. First inject binary-factored pad with supplied six deficit bits. After word-only transfer, the second coherently erases these six bits from the final D alone. Both tested in reverse.',
        weighted=102400,historical=14,source_hash=sha(src),local=full,directed=tests,
        isolated_T_both=310,largest_local_Q=868,
        HMR_checks=tests['checked_HMR_coefficients']+full['checked_HMR_coefficients']),
        PROJECTED=dict(front_T=None,degree_generation_T=None,degree_routing_T=None,
            complete_peak_Q=None,new_score=None,net_saving=None,build=False)))
if __name__=='__main__':main()
