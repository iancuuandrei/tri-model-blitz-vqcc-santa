"""Falsify the separate-restoration plan for the low rounding wire.
Only operates on key13 emitted data or on an in-memory copy of its generator.
"""
import os,sys,subprocess,hashlib,math,json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
import numpy as np
from probe_window import classical,load,make,config,core,bm,key,N
from audit_compare import bits_to_int
import tempfile
from collections import Counter

def price():
    # Allow one more clean wire at zero charge in the 12 + 4 returning additions.
    # This is an upper estimate of the gross gain for this fixed planner.
    plus=core.plus; game=core.NW.game_add
    def add(c,src,tgt,*args,**kwargs):
        save=c.extra
        if c.tags[-1][1]=='BM' and tgt[0]!=31:c.extra=save+[36]
        try:return plus(c,src,tgt,*args,**kwargs)
        finally:c.extra=save
    def head(c,src,tgt,cin,debts,C,*args,**kwargs):
        if c.tags[-1][1]!='BM_HEAD':return game(c,src,tgt,cin,debts,C,*args,**kwargs)
        assert C==3
        old=c.free;c.free=old+[36];c.live-=1
        try:return game(c,src,tgt,cin,debts,4,*args,**kwargs)
        finally:c.free=old;c.live+=1
    out=[]
    try:
        for i in [0,1]:
            if i:
                bm.plus=core.plus=add
                core.NW.game_add=head
            c,d=make(config('root'))
            stages={s[0]:s[-1] for s in d['stages'] if s[0].startswith('BM')}
            out.append(dict(raw=d['estimate'],inverse=stages))
    finally:bm.plus=core.plus=plus;core.NW.game_add=game
    assert out[0]['raw']-out[1]['raw']==11.25
    return out

def trajectory():
    ops=load('key13')
    lo,hi=9088,12802
    program=ops[lo:hi]
    taps=[o for o in program if 31 in o.q]
    assert all(o.gate in ('X','CX') and o.q[-1]==31 and o.p==1 for o in taps)
    d=classical(ops,[lo,hi],0)
    q=d[hi]
    assert [j for j,v in enumerate(q) if not v]==[26,27,32,33,34,35]
    high=[30,28,24,*range(0,15),29];v=list(range(15,22))
    assert len(high)==19
    assert all(not(q[i]>>(2**20-1))for i in [22,23,25])
    # U[19:1] and q[6:0]. Only legal x with scale bits 000 are used.
    keys=(bits_to_int(q,v)<<20)|(bits_to_int(q,high)<<1)|bits_to_int(q,[31])
    for h in [1]:
        o=classical(ops,[hi],h)[hi]
        assert q==o
    a=keys[2**20-1:]
    assert len(a)==2084877 and len(np.unique(a>>1))==len(a)
    presence=np.zeros(1<<19,np.uint8)
    np.bitwise_or.at(presence,(keys>>1)&524287,(1<<(keys&1)).astype(np.uint8))
    # Cross-check every row of the large restriction with another KMX simulator.
    sys.path.insert(0,r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts')
    import qhdl_bitsim as B
    src=key/'invsqrt.kmx'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='4fe910e8a1775f297d9f05ae74e572352e43e13f717703236a443d9644a52905'
    stream,_,xs=B.parse_kmx(src)
    m=np.arange(1<<20,N+1,dtype=np.int64)
    s=B.BitSim(stream,rows=m,num_qubits=36,x_qubits=xs,outcome=311998)
    s.run(stop=lo)
    acc=B.unpack_bits(s.q[31],s.n).copy()
    def phase(i,st):
        o=ops[i]
        if o.gate=='X':acc[:]^=True
        else:acc[:]^=B.unpack_bits(st.q[o.q[0]],s.n)
    s.run(stop=hi,snaps=[o.i for o in taps],on_snap=phase)
    assert np.array_equal(acc,B.unpack_bits(s.q[31],s.n))
    for j,w in enumerate([31]+high+v):
        assert np.array_equal(B.unpack_bits(s.q[w],s.n),(a>>j)&1)
    for w in set(range(36))-{31,*high,*v}:assert not s.q[w].any()
    return a,dict(cuts=[lo,hi],wire=31,only_target_uses=Counter(o.gate for o in taps),
              assignments_checked='uniform 0 and 1, plus independent seed 311998 for k=0',
              address_wires_low_to_high=high+v,conflicts_if_only_upper_U=int((presence==3).sum()),
              input_rows=len(a),input_interval=[2**20,N],digest=hashlib.sha256(a.tobytes()).hexdigest())

def run():
    control=price()
    rows,details=trajectory()
    with tempfile.TemporaryDirectory(dir=here) as work:
        path=Path(work)/'records.bin'
        rows.tofile(path)
        exe=Path(work)/'spectrum.exe'
        subprocess.run(['g++','-O3','-march=native','-std=c++17',str(here/'spectrum.cpp'),'-o',str(exe)],check=True)
        out=subprocess.check_output([str(exe),str(path),'26','0'],text=True)
    stats=out.splitlines()[-1].split()
    results={k:int(v) for k,v in zip(stats[::2],stats[1::2])}
    bad=[list(map(int,l.split()[1:]))for l in out.splitlines()[:-1]]
    assert len(bad)==results['bad']==9 and [z[0]for z in bad]==list(range(1,10))
    dim=results['m'];bound=math.ceil((dim-int(math.log2(results['bad']+1)))/2)
    assert bound==12
    ret=dict(trajectory=details,adder_controls=control,differences=results,
             exceptional_displacements_and_pair_counts=bad,min_products_for_separate_restoration=bound,
             gross_saving=11.25,lower_bound_extra_points=(bound-11.25)*36,
             scope='Same reverse adder program family and frozen 26 varying coordinates at 12802 with no saved side information. Requires returning q31 before RECOVER. No bound on joint inverse design.')
    (here/'low_bound.json').write_text(json.dumps(ret,indent=2)+'\n')
    print(json.dumps(ret,indent=2))
if __name__=='__main__':run()
