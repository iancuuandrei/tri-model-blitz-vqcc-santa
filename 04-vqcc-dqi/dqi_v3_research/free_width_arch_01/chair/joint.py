# SPDX-License-Identifier: Apache-2.0
"""Combine the independent screens in a monic, unscaled interface. Execute all
boundary gates on 840 present bits. The middle solve remains a charged word test."""
from core import *
from chart import triangular,TestSim,equal,pack,sqrt_words,setwords
from pivot import xorprod
from direct import locator,rewind
from euclid17 import visit,encode
from pair67 import plan as border_plan
def coupled(sim,A,H,G,Y,B):
    # #76 pair67.accumulate. Use a single fan-out per shared unary form.
    (cross,lhs,rhs),lin=border_plan()
    assert [len(u) for u in (cross,lhs,rhs)]==[25,17,17]
    for word,dsts in ((H,Y),(G,B)):
        for t in dsts:sim.xor_linear_cols(word,t,lin[:12])
        sim.emit_mixed(word,sum(dsts,[]),[(u,v,sum(w<<(12*i) for i in range(17))) for u,v,w in lhs])
    for a,y,b in zip(A,Y,B,strict=True):
        for t in (y,b):sim.xor_linear_cols(a,t,lin[12:])
        sim.emit_mixed(a,y+b,[(u>>12,v>>12,w^(w<<12)) for u,v,w in rhs])
        for x,t in ((H,y),(G,b)):sim.emit_mixed(x+a,t,cross)
def test_block(d,n):
    # d and n come from raw unweighted moments. Leading 1 of d is implicit.
    a,b0=S[d[1::2]],S[d[::2]]
    g,h=b0[-1],S[n[-1]]
    b=(b0^mul(a,g))[:-1]
    y=np.array([(S[n[::2]]^mul(h,a))[:-1],S[n[1::2]]])
    f=visit(a,b,y,collections.Counter(),np.zeros(d.shape[1],np.int32))
    w=encode(a,b0,h,f)
    test=TestSim(np.vstack([d[:35],n]),0,840)
    q=[list(range(i*12,(i+1)*12)) for i in range(70)]
    A=q[1:35:2];B=q[:34:2];H=q[69];G=q[34]
    Y=q[35:69:2];V=q[36:69:2]
    packed=q[35:69][::-1]
    initial=test.v.copy();parts=collections.Counter()
    def charged(name,fn,*args):
        t=test.t_count();fn(*args);parts[name]+=test.t_count()-t
    def add_gamma():
        for u,v in zip(A,B,strict=True):xorprod(test,u,G,v)
    def constant():
        for k in range(17):xorprod(test,q[2*(k+1)],packed[2*k+1],H)
    sqrt_words(test,q)
    charged("split",coupled,test,A,H,G,Y,B)
    equal(test,B,b);equal(test,Y,y[0]);equal(test,V,y[1])
    # Explicit substitution of the uncompiled moment solver.
    ff=stress.flat(f[1],f[0])
    setwords(test,packed,ff)
    charged("restore_B",add_gamma)
    equal(test,q[:35],S[d[:35]])
    charged("constant",constant)
    charged("pack",triangular,test,q[:35][::-1],packed,1)
    for j in range(69,35,-1):test.swap(q[j],q[j-1])
    equal(test,q[35:],w)
    sqrt_words(test,q,True)
    equal(test,q[:35],d[:35]);equal(test,q[35:],sq(w))
    # Stand-in phase of a fixed linear selector across the entire scan boundary.
    phase=0
    for bit in range(420,840,13):
        test.z_ext(bit,test.one);phase^=test.v[bit]
    sqrt_words(test,q)
    for j in range(36,70):test.swap(q[j],q[j-1])
    charged("unpack",triangular,test,q[:35][::-1],packed,1,True)
    charged("constant_return",constant)
    equal(test,packed,ff);equal(test,[H],[h])
    charged("reduce_B",add_gamma)
    equal(test,B,b)
    restored=visit(a,b,f,collections.Counter(),None,True)
    assert np.array_equal(restored,y)
    setwords(test,Y,restored[0]);setwords(test,V,restored[1])
    charged("unsplit",coupled,test,A,H,G,Y,B)
    sqrt_words(test,q,True);test.check_clean()
    assert test.v==initial and phase==test.phase and test.next_mid==0
    return sq(w),dict(T=parts.total(),peak_Q=test.peak,HMR=test.next_mid,parts=dict(parts),gates=dict(test.ops))
def main():
    s=np.load(ROOT/'tmp'/'S.npy',mmap_mode='r')
    oracle=read(ROOT/'receipts'/'direct.json')['VERIFIED']
    assert sha(s)==oracle['raw_70_moments_sha256']
    fast='--fast' in sys.argv
    if fast:s=np.vstack((s[::101][:1000],s[-14:]))
    hn=hashlib.sha256();hk=hashlib.sha256();oldcost=None
    for i in range(0,len(s),8192):
        u=s[i:i+8192].T.astype(np.int32)
        d=locator(u)[0]
        # The unknown numerator is determined by the low moments; this step belongs to S -> (D,N).
        n=prod(d[::-1],u[:35])[:35][::-1]
        k,ledger=test_block(d,n)
        orig,other=rewind(d,k)
        assert np.array_equal(n,other) and np.array_equal(u,orig)
        hn.update(np.vstack((d[:-1],n)).T.astype(np.uint16).tobytes())
        hk.update(np.vstack((d[:-1],k)).T.astype(np.uint16).tobytes())
        if oldcost is not None:assert ledger==oldcost
        oldcost=ledger
        if not i or len(u[0])<8192:print('VERIFIED joint',i+len(u[0]),ledger,flush=True)
    if fast:return
    assert hn.hexdigest()==oracle['monic_D_N_sha256'] and hk.hexdigest()==oracle['monic_D_K_sha256']
    assert ledger['T']==2*(1173+17*42+17*42+141*42)
    pivot=read(ROOT/'receipts'/'euclid17.json')['PROJECTED']
    screen=list(csv.DictReader((ROOT/'receipts'/'screen.csv').open()))
    rows=[]
    for row in screen:
        q=int(row['Q']);front=int(row['front_T'])
        before=front+pivot['subtotal_T']+COST
        gifted=front+pivot['if_only_regular_transitions_T_without_scales']+ledger['T']+COST
        actual=before+ledger['T']
        rows.append(dict(Q=q,front=front,missing_boundaries_B=score(q,before),after_boundary_same_tariff_B=score(q,actual),
                   all_scale_calls_free_B=score(q,gifted),excess_even_if_free_T=gifted-cap(q)))
    def best(k):return min(rows,key=lambda a:a[k])
    assert min(q['excess_even_if_free_T'] for q in rows)>0
    print('PROJECTED after join',best('all_scale_calls_free_B'))
    store('joint',dict(VERIFIED=dict(scope="Exact gates of entry/exit in both directions. The moment solver and key equation remain algebraic calls.",
        weighted=102400,historical=14,sha_DN=hn.hexdigest(),sha_DK=hk.hexdigest(),ledger=ledger,value_errors=0,phase_errors=0),
        PROJECTED=dict(front_plus_S3=best('missing_boundaries_B'),most_favorable=best('all_scale_calls_free_B'),
          waived_normalization_T=pivot['subtotal_T']-pivot['if_only_regular_transitions_T_without_scales'],
          after_gift_S3_T=pivot['if_only_regular_transitions_T_without_scales']+ledger['T'],
          widths=len(rows),eligible=False,complete_Q=None,new_score=None,net_saving=None,build=False)))
if __name__=='__main__':main()
