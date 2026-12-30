# SPDX-License-Identifier: Apache-2.0
r"""Run only with python -I -B ..\guard.py check.py from the assigned folder."""
from pathlib import Path
import hashlib,json,math,sys,time
from collections import Counter
import psutil
import numpy as np
from joint import (first,second,restore,merge,EL,CO,PAR,BASIS,pw,mul,inv,prod,
                   kernels,extend,RT,SQ,rank_hankel,unpack,shift,series,move,LOG,chart,unchart,first_from_packet)

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
R6=BASE/'pair_council_06'
def sha(data):return hashlib.sha256(data).hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def syms(points,count=70):
    out=[0]*count
    for x,g in points:
        assert bool(g) and 0<x<4096
        for i in range(count):
            out[i]^=g
            g=mul(g,x)
    return out

def pack_ref(a):
    return sum(int(x)<<(12*i) for i,x in enumerate(a)).to_bytes(105,'little')

def labels_ref(points,h):
    """Validation only, direct product by the labels, in tower coordinates."""
    w=12-h
    front=[];back=[]
    for x,g in [(0,0)]*(35-len(points))+sorted((CO[x],g) for x,g in points):
        b=x>>w;v=EL[x&((1<<w)-1)]
        if not front or front[-1][0]!=b:
            front.append((b,[1]))
            back.append([])
        d=front[-1][1]
        old=back[-1]
        n=[0]+old
        for i,a in enumerate(d):n[i]^=mul(g,a)^(mul(old[i],v) if i<len(old) else 0)
        back[-1]=n
        d[:]=prod(d,[v,1])
    return pack_ref([(b<<w)^CO[x] for b,d in front for x in d[:-1]]+[CO[x] for n in back for x in n])

def bary(xs):
    w=[]
    for x in xs:
        t=1
        for y in xs:
            if x!=y:t=mul(t,x^y)
        w.append(inv(t))
    return list(zip(xs,w,strict=True))

def extras():
    # The origin never carries a signal, but a translated suffix can be 0 with g!=0.
    yield 'empty',[]
    for k in (1,2,7,8,16,17,18,33,34,35):
        yield 'single_fiber_bary',bary([EL[64+i] for i in range(k)])
    for k in (8,17,35):
        yield 'zero_prefix_bary',bary([EL[i+1] for i in range(k)])
    for a,b in [(17,17),(17,18),(16,16),(2,2),(8,8),(9,8)]:
        yield 'paired_fibers',bary([EL[64+i] for i in range(a)])+bary([EL[128+i] for i in range(b)])
    yield 'four_subgroups',sum((bary([EL[64+8*j+i] for i in range(8)]) for j in range(4)),[])
    yield 'all_distinct',bary([EL[i<<6] for i in range(1,36)])
    yield 'nonzero_and_padding',[(EL[i],7) for i in range(1,8)]+[(EL[64+i],3) for i in range(8)]
    yield 'top_degree_gap',bary([EL[(i*103+11)%4095+1] for i in range(35)])
    for j in range(12):
        yield 'interlaced_equal',[(EL[64*(i//2+1)+i%2],1<<j) for i in range(34)]
    for j in range(36):
        yield 'weight_sweep',[(EL[i+1],1+(29*i+7*j)%4095) for i in range(j)]

def ambiguity():
    cases=[]
    for k in (1,2,3,4,5,35):
        xs=[EL[i] for i in range(1,2*k)]
        terms=bary(xs)
        M=[1]
        for x in xs:M=prod(M,[x,1])
        A=[RT[x] for x in M[1::2]]
        B=[RT[x] for x in M[::2]]
        if k<=5:
            import itertools
            blocks=list(itertools.combinations(terms,k))
        else:
            blocks=[terms[i:i+k] for i in range(k)]+[terms[::2],terms[:1]+terms[k:]]
        distinct=set()
        for block in blocks:
            s=syms(block)
            assert kernels(s,k)==(A,B)
            distinct.add(tuple(s))
        assert len(distinct)==len(set(tuple(t) for t in blocks))
        size=math.comb(2*k-1,k)
        cases.append(dict(k=k,verified_distinct=len(distinct),class_size_theorem=size,
                          minimum_extra_bits=(size-1).bit_length(),kernel_a=A,kernel_b=B))
    # All choices have 34 points on prefix 1 and one on prefix 2.
    t=bary([EL[64+i] for i in range(69)])
    sa=syms(t[:34]+t[64:65]);sb=syms(t[30:64]+t[68:69])
    assert kernels(sa,35)==kernels(sb,35)
    pa,pb=first(sa),first(sb)
    assert pa!=pb and labels_ref(t[:34]+t[64:65],6)==pa and labels_ref(t[30:64]+t[68:69],6)==pb
    prof=lambda p:[(u>>6,len(n)) for u,d,n in unpack(p,6)]
    assert prof(pa)==prof(pb)==[(1,34),(2,1)]
    size=math.comb(64,34)*5
    return dict(classes=cases,fixed_projection=dict(minimum_extra_bits=(size-1).bit_length(),
                 class_size_at_least=size,profile=prof(pa),sa=sa,sb=sb,h6_a=pa.hex(),h6_b=pb.hex()))

def ref(shared):
    # Read R6 arrays only as references. Check both raw payloads before selecting rows.
    info=load(R6/'receipts'/'tower.json')['VERIFIED']
    assert info['basis']==BASIS
    maps=[]
    for h in (6,9):
        x=np.load(R6/'tmp'/f'tower{h}.npy',allow_pickle=False,mmap_mode='r')
        assert x.shape==(116993,70) and x.dtype==np.uint16
        assert sha(memoryview(x))==info[f'sha_h{h}']
        maps.append(x)
    sys.path.insert(0,str(R6/'chair'))
    from tower import fixtures
    data=fixtures(False)
    assert sha(data.tobytes())==info['sha_pairs']
    assert sha(data[:102440].tobytes())==info['sha_common']
    shared.append(data[:102440].copy())
    rows=list(range(0,102400,800))+list(range(102400,102440))+list(range(102440,len(data),211))
    for j in rows:
        a=data[j].tolist()
        pairs=[(x,g) for x,g in zip(a[:35],a[35:],strict=True) if x]
        yield j,pairs,pack_ref(maps[0][j]),pack_ref(maps[1][j])

def chart_trials(additional):
    def poly(data):
        z=int.from_bytes(data,'little')
        return [(z>>(12*i))&4095 for i in range(35)]
    def raw(s):
        k=rank_hankel(s,35)
        _,b=kernels(s,k)
        d=next(i for i,v in enumerate(b) if v)
        return b+[0]*(35-k)+s[:2*d:2]+s[35+d:]
    xs=[pw(2,63*j) for j in range(65)]
    assert len(set(xs))==65 and all(pw(x,65)==1 for x in xs)
    terms=[(x,pw(x,4090)) for x in xs]
    s,t=syms(terms[:35]),syms(terms[35:])
    assert raw(s)==raw(t)==[0,0,0,1]+[0]*31+s[:6:2]+s[38:]
    assert [i for i in range(70) if s[i]!=t[i]]==[5] and s[5]^t[5]==1
    assert chart(s)!=chart(t) and unchart(chart(s))==s and unchart(chart(t))==t
    assert poly(chart(t))[0]==1
    all_d=[]
    for d in range(35):
        block=[(x,pw(x,(1-2*d)%4095)) for x in xs[:35]]
        a=syms(block)
        c=chart(a)
        assert unchart(c)==a and poly(c)==[0]*d+[1]+[0]*(34-d)
        additional.append((c,syms(block,72)[71]))
        all_d.append(d)
    return dict(order_tested=all_d,unanchored_ambiguity=dict(k=[35,30],generator=pw(2,63),
                different_moments=[5],delta=1,odd_kernel=[0,0,0,1],first=chart(s).hex(),
                second=chart(t).hex()),bits=840)
def main():
    start=time.monotonic()
    from odd import check_odd, circuit, construct_for_test, gate_trial
    from blocks import verify
    block_info=verify()
    print("blocks",block_info,flush=True)
    ops=circuit()
    for q,(gamma,delta,w) in PAR.items():
        for i,x in enumerate(EL[:q*q]):
            u=mul(pw(x,q)^x,inv(delta))
            assert CO[u]==i>>w and CO[x^mul(gamma,u)]==i%(1<<w)
    print("basis",BASIS,flush=True)
    stats=[Counter() for _ in range(2)]
    cases=Counter();additional=[]
    digests=[hashlib.sha256() for _ in range(3)]
    def test(points,a,b):
        assert len({x for x,g in points})==len(points)<=35
        s=syms(points)
        assert labels_ref(points,6)==a and labels_ref(points,9)==b
        c=chart(s)
        assert unchart(c)==s and len(c)==105
        additional.append((c,syms(points,72)[71]))
        h6=first_from_packet(c,stats[0])
        assert h6==a
        h9=second(h6,stats[1])
        assert h9==b
        h6back=merge(h9)
        assert h6back==h6 and restore(h6back)==s and restore(h9,9)==s
        for dig,x in zip(digests,(pack_ref(s),h6,h9)):dig.update(x)
    for name,pairs in extras():
        test(pairs,labels_ref(pairs,6),labels_ref(pairs,9))
        cases[name]+=1
    print("directed",sum(cases.values()),round(time.monotonic()-start,2),flush=True)
    amb=ambiguity();chart_info=chart_trials(additional)
    tiny=[]
    for _,p in extras():
        p=sorted(p)
        tiny.append([0]*(35-len(p))+[x for x,g in p]+[0]*(35-len(p))+[g for x,g in p])
    words,expect=construct_for_test(np.asarray(tiny,np.uint16))
    assert all(pack_ref(w)==c for w,(c,t) in zip(words,additional))
    gate_trial(words,expect,ops)
    which=[];shared=[]
    for j,pairs,a,b in ref(shared):
        test(pairs,a,b)
        which.append(j)
    print("R6",len(which),round(time.monotonic()-start,2),flush=True)
    gate=check_odd(shared[0],additional)
    print("S71",gate,round(time.monotonic()-start,2),flush=True)
    verified=dict(blocks=block_info,odd_gate=gate,scope="Exact finite word checks and algebra. No compiled end-to-end gates.",
         basis=BASIS,coordinates_tested=4160,extra_families=cases,selected_R6_rows=which,
         selected_weighted=sum(j<102400 for j in which),selected_common_directed=40,
         selected_other_directed=sum(j>=102440 for j in which),groups_6_9=stats,
         data_sha256_order_s_h6_h9=[d.hexdigest() for d in digests],checked=sum(cases.values())+len(which),
         errors=0,ambiguous_kernels=amb,compact_chart=chart_info,reference_hashes={k:v for k,v in load(R6/'receipts'/'tower.json')['VERIFIED'].items() if k.startswith('sha_')},
         runtime_s=round(time.monotonic()-start,3),peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    print(verified['checked'],stats,flush=True)
    verified['source_sha256']={f.name:sha(f.read_bytes()) for f in HERE.glob('*.py')}
    (HERE/'receipt.json').write_text(json.dumps(dict(VERIFIED=verified,PROJECTED=dict(T_forward=None,T_inverse=None,peak_Q=None,score=None)),indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()




