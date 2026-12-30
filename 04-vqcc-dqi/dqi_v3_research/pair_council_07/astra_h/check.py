# SPDX-License-Identifier: Apache-2.0
r"""Run using python -I -B ..\guard.py check.py from the assigned folder."""
from gates import *
from pathlib import Path
import math,time,hashlib,psutil,json
HERE=Path(__file__).resolve().parent
def arith():
    r=primitive_tests()
    raw=np.zeros((4096,70),np.uint16)
    raw[:,0]=np.arange(4096,dtype=np.uint16)
    m=Machine(raw)
    x=m.W[0]
    m.mark('inv12')
    m.inv12(x)
    expect=[inv(i) for i in range(4096)]
    assert np.array_equal(m.values()[:,0],expect)
    m.inv12(x)
    assert np.array_equal(m.values(),raw)
    assert m.money['inv12']['CCX']==300
    m.mark('inverse_mask')
    c,b=m.alloc(1)[0],m.alloc(1)[0]
    y=m.alloc(12)
    m.v[c]=m.one
    m.gated_inverse(x,c,y)
    assert np.array_equal(unpacked(m.get(y),4096)[:,0],expect)
    m.gated_inverse(x,c,y)
    m.v[c]=0
    m.gated_inverse(x,c,y)
    m.drop(y)
    m.drop((c,b))
    m.record()
    assert m.money['inverse_mask']['CCX']==3*156
    r.update(inv12_T=150,inv12_scratch=18,masked_xor_T=156,primitive_peak_Q=m.peak)
    return r

from program import Circuit
from information import lag
def extra():
    out=[]
    def record(p):
        x=[0]*(35-len(p))+[e[0] for e in p]
        g=[0]*(35-len(p))+[e[1] for e in p]
        out.append(x+g)
    for k in range(36):
        xyz=list(range(1,k+1))
        record(lag(xyz))
        record([(z,1) for z in xyz])
        record(lag(range(4096-k,4096)))
    xg=lag(list(range(1,36)))
    for h in range(1,36):
        record([(x,prod(g,power(x,35-h))) for x,g in xg])
    for step in (0,1,2,7):
        x=sorted(1+((i*73+step*241)%4095) for i in range(35))
        record([(a,1<<step) for a in x])
    for q in (68,69,70):
        p=lag(range(1,q+1))
        record(p[:35])
        record(p[35:])
    rng=np.random.default_rng(70535)
    for i in range(64):
        k=35-i%8
        xs=sorted((rng.choice(4095,size=k,replace=False)+1).tolist())
        record(list(zip(xs,rng.integers(1,4096,size=k).tolist())))
    return np.array(out,np.uint16)
def reference(d):
    # Independent moment and partial-fraction evaluation. Only a source of inputs/targets.
    x=d[:,:35]
    b=d[:,35:].copy()
    s=np.empty_like(d)
    for i in range(70):
        s[:,i]=np.bitwise_xor.reduce(b,axis=1)
        if i!=69:b=vm(b,x)
    z=np.zeros(len(d),np.uint16)
    n=[z];a=[np.ones(len(d),np.uint16)]
    for i in reversed(range(35)):
        n=[vm(x[:,i],v)^u^vm(d[:,i+35],p) for v,u,p in zip(n,[z]+n,a)] + [z]
        a=[vm(x[:,i],v)^u for v,u in zip(a+[z],[z]+a)]
    return s,np.stack(n[-2::-1]+a[:-1],axis=1)
start=time.monotonic()
def show(*args):
    print(round(time.monotonic()-start,2),*args,flush=True)
def near(a,b):
    if np.array_equal(a,b):return
    xy=np.argwhere(a!=b)
    i,j=xy[0]
    raise ValueError([i,j,a[i,j],b[i,j],xy[:10].tolist(),a[i].tolist(),b[i].tolist()])

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def hashfile(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def source_hashes():
    paths=[HERE/q for q in ('check.py','program.py','field.py','gates.py')]
    paths+=[R2/q for q in ('check.py','two.py','boolean.py','retain.py')]
    paths+=[R3/q for q in ('dual.py','information.py')]
    paths+=[R5/'receipts'/'linked_H.json',R5/'astra_link'/'receipt.json',
            ROOT/'pair_council_02'/'RESULTS.json',
            ROOT/'clean_sheet_290'/'receipts'/'scan_field.json',
            ROOT/'clean_sheet_290'/'receipts'/'shear.json',
            HERE.parent/'guard.py',HERE.parent/'limit.py',HERE.parent/'BRIEF.md']
    return {str(p.relative_to(ROOT)):hashfile(p) for p in paths}
def readjson(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def grades(a,d):
    # Test metadata only. Null input has no starts. Logical pivot at the first
    # pair of each block, so gaps determine h; the final gap ends at k.
    starts=a[:,::2]!=0
    k=(d[:,:35]!=0).sum(axis=1)
    group=Counter()
    first=Counter()
    counters=Counter()
    for i,mask in enumerate(starts):
        pos=np.flatnonzero(mask).tolist()+[int(k[i])]
        if k[i]==0:assert pos==[0]
        else:assert pos[0]==0
        hs=[y-x for x,y in zip(pos,pos[1:])]
        assert all(t>0 for t in hs)
        group.update(hs)
        first.update([hs[0] if hs else 0])
        counters.update([sum(v>1 for v in hs)])
    return dict(block_histogram=dict(sorted(group.items())),
                first_h=dict(sorted(first.items())),long_blocks_per_row=dict(sorted(counters.items())))
def summarize(m):
    record=m.record()
    assert record['ops']['HMR']==record['ops']['signs_checked']
    assert record['peak_Q']<=876
    return record
def run():
    old=readjson(R5/'receipts'/'linked_H.json')
    oldlow=readjson(R5/'astra_link'/'receipt.json')['VERIFIED']['H']
    compare=old['VERIFIED']
    fingerprints=source_hashes()
    prim=arith()
    show('primitive',prim)
    common=inputs()[:102440].copy()
    assert digest(common)==compare['pair_sha256']
    n=len(common)
    data=np.vstack((common,extra()))
    del common
    show('pairs',len(data))
    # Chunk only the test oracle. The bit-plane circuit processes all shots together.
    s=np.empty_like(data)
    nd=np.empty_like(data)
    for i in range(0,len(data),8192):
        chunk=slice(i,i+8192)
        s[chunk],nd[chunk]=reference(data[chunk])
    oldsha=dict(pair_sha256=digest(data[:n]),initial_sha256=digest(s[:n]),
                numerator_sha256=digest(nd[:n,34::-1]),locator_sha256=digest(nd[:n,35:]))
    for key,v in oldsha.items():assert v==compare[key],key
    show('R5 hashes checked')
    z=Circuit(s)
    z.series()
    state=z.values()
    hist=dict(weighted=grades(state[:102400],data[:102400]),
              extra=grades(state[n:],data[n:]))
    assert set(hist['extra']['first_h'])==set(range(36))
    expected_degree=(data[:,:35]!=0).sum(axis=1)
    assert np.array_equal(unpacked(list(z.get(z.k)) + [0]*6,len(data))[:,0],expected_degree)
    shaA=digest(state[:n])
    del state
    show('series and block degrees',dict(z.money))
    z.bridge()
    B=z.meet()
    shaB=hashlib.sha256(b''.join(v.to_bytes((len(data)+7)//8,'little') for v in B)).hexdigest()
    z.mirror(True)
    near(z.values(),nd)
    raw=summarize(z)
    show('S to N,D',raw['T'],raw['peak_Q'])
    z.low()
    low=z.values()
    near(low[:,:35],s[:,:35])
    near(low[:,35:],nd[:,35:])
    shaLow=digest(low[:n])
    withlow=summarize(z)
    assert withlow['T']==raw['T']+6174
    del z
    # Reinitialize from the published low,D port. No scratch, flags or sign history.
    h=Circuit(low)
    del low
    h.low(True)
    near(h.values(),nd)
    h.mirror()
    assert h.meet()==B
    del B
    show('low,D return to identical projective state')
    h.bridge(True)
    assert digest(h.values()[:n])==shaA
    h.series(True)
    near(h.values(),s)
    ret=summarize(h)
    assert ret==withlow
    assert raw['T']==ret['T']-ret['categories']['low']['CCX']
    assert h.live==set(range(846))
    show('both directions',ret['T'])
    assert source_hashes()==fingerprints
    hmr=raw['ops']['HMR']
    assert oldlow['joint_per_direction']['T']==old['PROJECTED']['T_forward']
    refT=old['PROJECTED']['T_forward']
    weights=dict(weighted=102400,directed_shared=n-102400,directed_extra=len(data)-n,
                 total=len(data),shared=oldsha,all_pairs_sha256=digest(data),A_common_sha256=shaA,
                 B_all_planes_sha256=shaB,lowD_common_sha256=shaLow)
    rec=dict(SPDX_License_Identifier='Apache-2.0',
        VERIFIED=dict(scope='Binary planes with fused CX basis changes. Local H and optional low port only. Independent signs per HMR, no submission or competition score.',
            cohorts=weights,field=prim,profile=hist,ND_each_direction=raw,
            lowD_forward=withlow,lowD_inverse=ret,marked_join_bits=len(h.k)+840+12,
            HMR_coefficients_weighted_both_directions=2*102400*hmr,
            HMR_coefficients_all_both_directions=2*len(data)*hmr,
            value_errors=0,restoration_errors=0,marker_degree_errors=0,
            phase_errors=0,dirty_output_ancillas=0,meeting_errors=0,
            rank_products_by_d={d:sum(plan(2*i-1,d)[0] for i in range(1,36)) for d in (2,4,16)}),
        PROJECTED=dict(historical_R5_ND_per_direction=refT,historical_R5_lowD_per_direction=oldlow['lowD_per_direction']['T'],
            same_interface_ND_difference_per_direction=refT-raw['T'],
            same_interface_ND_factor=refT/raw['T'],H_and_transfers_limit_strict=251855.432078,
            ND_H_alone_both=2*raw['T'],full_T=None,full_Q=None,score=None,build=False),
        source_sha256=fingerprints,peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        runtime_s=round(time.monotonic()-start,3))
    assert rec['peak_RSS_bytes']<400_000_000
    (HERE/'receipt.json').write_text(json.dumps(rec,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    show('DONE',rec['PROJECTED'],rec['peak_RSS_bytes'])
if __name__=='__main__':run()
