# SPDX-License-Identifier: Apache-2.0
"""A trace-dual 2 by 2 matrix-vector multiplication from the archived
#76 GF(4) leaf and the 14 evaluation maps of the shared simulator.
"""
from paired import *
ARCHIVE=LAB22/'source76'/'polarized_gf16_kernels.py'
ARCHIVE_HASH='e254d08b6073311f1f0cb9a9c6d7aeb2c58c8ea308ff51bd9b3145face380ab2'
def gf4(a,b):
    return g.M2_4[a][b]
def trace4(a):
    t=a^gf4(a,a);assert t in (0,1)
    return t

@cache
def leaf4():
    assert digest(ARCHIVE)==ARCHIVE_HASH
    doc=ast.parse(ARCHIVE.read_text(encoding='utf-8-sig'))
    (orig,)=[ast.literal_eval(d.value) for d in doc.body if isinstance(d,ast.Assign)
       and getattr(d.targets[0],'id',None)=='OUTER2X2_GF4_11']
    dual={sum(trace4(gf4(w,1<<k))<<k for k in range(2)):w for w in range(4)}
    assert len(dual)==4
    forward={w:m for m,w in dual.items()}
    def lanes(x,n,lut):return sum(lut[(x>>(2*j))&3]<<(2*j) for j in range(n))
    leaf=[(a,lanes(w,4,forward),lanes(b,2,dual)) for a,b,w in orig]
    assert len(leaf)==11
    for i in range(4):
        for j in range(8):
            want=0 if i//2!=j//4 else gf4(1<<(i%2),1<<(j%2))<<(2*(j//2%2))
            assert binary(2,leaf,1<<i,1<<j)==want
    return leaf

@cache
def net4(pair):
    if not pair:return schedule(False,False)
    _,ev,weights=g.tensor_gf4096_42()
    def feed(x):
        w=x&4095;t=(x>>12)&4095
        a=(x>>24)&4095;b=(x>>36)&4095
        return w^(t<<12)^((M.mul(2048,w^t)^a^b)<<24)^((M.mul(2049,t)^w^b)<<36)
    ycol=[feed(1<<j) for j in range(48)]
    sqcol=[M.mul(1<<j,1<<j)<<(12*k) for k in range(2) for j in range(12)]
    out=[]
    for p,(x,y) in enumerate(ev):
        f=[z<<(12*i) for i in range(4) for z in (x,y)]
        w=[z<<(12*i) for i in range(2) for z in weights[2*p:2*p+2]]
        for a,b,c in leaf4():out.append((mask(sqcol,act(f,a)),mask(ycol,act(f,b)),act(w,c)))
    assert len(out)==154 and all(a and b and c for a,b,c in out)
    for i in range(24):
        for j in range(48):
            assert binary(12,out,1<<i,1<<j)==binary(12,schedule(True,False),1<<i,1<<j)
    return out

def validate4():
    assert len(net4(True))==154 and len(net4(False))==84
    print('VERIFIED GF(4) dual lift with 154 gates',flush=True)

def final_trial(i,F,H,C):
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
        t=net4(width==2)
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
    assert s.peak==base+24 and s.t_count()==(r//2)*154+84*(r%2)
    return dict(T=s.t_count(),Q=s.peak,ops=dict(s.ops))

def run(q):
    validate4();results={};tree={};total=signs=0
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
                pair=final_trial(i,F[:r],slots,c)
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
    assert signs==24*total
    if q:return
    assert len(tree)==35 and sum(row['T'] for row in tree.values())==48636
    assert max(r['Q'] for r in tree.values())==1284
    finish22('dual',dict(cohorts=results,library_hash=ARCHIVE_HASH,kernels=tree,sign_lane_pairs=signs,
        calls=total,simulated_rows=sum(r['rows'] for r in results.values()),
        isolated_sum_T=48636,before_T=52920,isolated_reduction_T=4284,
        maximum_local_Q=1284,local_Q_includes='i+1 locator coefficients, i+1 pairs of moments and 24 output qubits',
        scope='Individual GF(4) projections. Separate test at each position.'),
        ['joint lifetime of retained prefix, current locator, unused suffix and update','coherent jump controls',
         'additional coefficients for long jumps','complete solve, uncompute, qualification'])
if __name__=='__main__':run('--fast' in sys.argv)
