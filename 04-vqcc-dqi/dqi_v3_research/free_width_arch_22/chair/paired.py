# SPDX-License-Identifier: Apache-2.0
"""All 35 individual central projections, conditioned on having F and H.
Each experiment is a clean compute / independently masked phase / HMR
circuit. Access to the two arguments is counted, never inferred from RAM.
"""
from outer import *

def pay(s,left,right,ms,t):
    # Reconstitute each pair of input parities only once. The CZ
    # updates implement all binary mask coefficients, before settling.
    for a,b,w in t:
        x,*lx=[left[i] for i in g.bits(a)]
        y,*ly=[right[i] for i in g.bits(b)]
        for bit in lx:s.cx(bit,x)
        for bit in ly:s.cx(bit,y)
        for k in g.bits(w):s.pay_cz(ms[k],x,y)
        for bit in reversed(ly):s.cx(bit,y)
        for bit in reversed(lx):s.cx(bit,x)

def trial(i,F,H,C,fast):
    n=len(C[0]);r=i+1
    assert F.shape==(r,n) and H.shape==(r,2,n) and C.shape==(2,n)
    # H_i followed by H_(i-1), etc. F is the q grid of the prefix
    # denominator. At odd length its last coefficient is a scalar.
    initial=pack(np.vstack((F,H[::-1].reshape(2*r,n))))
    base=36*r;assert len(initial)==base
    s=g.ExactGateSim(initial,n,24,base)
    dest=s.alloc(24);ops=[]
    for j in range(0,r,2):
        width=min(r-j,2)
        left=list(range(12*j,12*(j+width)))
        right=list(range(12*r+24*j,12*r+24*(j+width)))
        t=schedule(width==2,fast)
        s.emit_bipartite(left,right,dest,t)
        ops.append((left,right,t))
    bits=pack(C)
    assert [s.v[z] for z in dest]==bits,(i,'value')
    assert s.v[:base]==initial
    rng=np.random.default_rng(77403+i);phase=0
    for k,j in enumerate(dest):
        mask=int.from_bytes(rng.bytes((n+7)//8),'little')&s.one
        s.cz(j,k%base,mask)
        phase^=bits[k]&initial[k%base]&mask
    ms=s.hmr(dest)
    for left,right,t in ops:pay(s,left,right,ms,t)
    s.settle(ms)
    assert s.v[:base]==initial and s.phase==phase
    s.check_clean()
    assert s.next_mid==24 and s.hmr_checked_lanes==24*n
    assert s.peak==base+24 and s.t_count()==(r//2)*(161 if fast else 168)+84*(r%2)
    return dict(T=s.t_count(),Q=s.peak,ops=dict(s.ops))

def run(q):
    certificate=verify();results={};tree={};total=signs=0
    for name,src in raw_sources(q):
        bins=Counter();value=hashlib.sha256();tape=hashlib.sha256()
        for start in range(0,len(src),12288):
            raw=src[start:start+12288,:70].T.astype(np.int32)
            x=m.linear(m.inputs()[0],raw).reshape(35,2,-1)
            H=m.linear(m.chart(35,-1)[1],x.reshape(70,-1)).reshape(35,2,-1)
            def capture(i,batch,f,s,c):
                nonlocal signs
                # These inputs are gathered outside the individual circuit.
                # No oracle values are read as controls within a call.
                n=len(batch);r=i+1;w=(r+1)//2
                F=m.linear(m.chart(w,i)[1],f[:w].reshape(2*w,-1))
                if r%2:assert not F[-1].any()
                slots=H[:r,:,batch]
                pair={}
                for fast in (True,False):
                    name_variant='lift' if fast else 'separate'
                    pair[name_variant]=trial(i,F[:r],slots,c,fast)
                    signs+=24*n
                assert tree.setdefault(str(i),pair)==pair
                bins[i]+=n
                value.update(m.j.canonical_bytes(c))
            y,degrees,stats=walk(x,save=capture)
            tape.update(m.j.canonical_bytes(y.reshape(70,-1)))
        if not (q and name=='weighted'):
            want=read(old.R13/'receipts'/'odd.json')['VERIFIED']['cohorts'][name]['hashes']['tape']
            assert tape.hexdigest()==want
        total+=sum(bins.values())
        results[name]=dict(rows=len(src),clocks=m.summary(bins),tests=sum(bins.values()),
                 C_sha=value.hexdigest(),tape_sha=tape.hexdigest(),failed=0)
        print('VERIFIED',name,len(src),sum(bins.values()),flush=True)
    assert signs==48*total
    if q:return
    assert set(tree)==set(str(i) for i in range(35))
    def cost(key):return sum(r[key]['T'] for r in tree.values())
    assert (cost('lift'),cost('separate'))==(50778,52920)
    assert max(r['lift']['Q'] for r in tree.values())==1284
    assert [i for i in range(35) if tree[str(i)]['lift']['Q']<=889]==list(range(24))
    finish22('paired',dict(cohorts=results,library_hash=KERNEL_HASH,kernels=tree,sign_lane_pairs=signs,
        calls_per_variant=total,simulated_rows=sum(r['rows'] for r in results.values()),
        isolated_sum_T=cost('lift'),before_T=cost('separate'),basis=certificate,isolated_reduction_T=2142,
        maximum_local_Q=1284,local_Q_includes='i+1 locator coefficients, i+1 pairs of moments and 24 output qubits',
        scope='Individual lifted and conventional projections. No continuous greedy reuse of slots.'),
        ['joint lifetime of retained prefix, current locator, unused suffix and update','coherent jump controls',
         'additional coefficients for long jumps','complete solve, uncompute, qualification'])
if __name__=='__main__':run('--fast' in sys.argv)
