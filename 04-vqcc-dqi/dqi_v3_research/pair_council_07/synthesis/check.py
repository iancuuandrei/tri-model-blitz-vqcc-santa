# SPDX-License-Identifier: Apache-2.0
"""Independent scoped checks, no DLL or oracle tables read. See SYNTHESIS.md."""
import hashlib,json,random,time,psutil
from pathlib import Path
from algebra import *
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
def sha(data):return hashlib.sha256(data).hexdigest()
def load(path):return json.loads((BASE/path).read_text(encoding="utf-8-sig"))
def read(path):return load(path)['VERIFIED']
def moment(points,n=70):
    out=[0]*n
    for x,g in points:
        assert x and g
        for i in range(n):
            out[i]^=g
            g=mul(g,x)
    return out
def ref(points,mask=4088):
    out=[];non=[]
    for x,g in [(0,0)]*(35-len(points))+sorted((CO[x],g) for x,g in points):
        b=x&mask;v=EL[x^b]
        if not out or out[-1][0]!=b:
            out.append((b,[1]))
            non.append([])
        d=out[-1][1]
        q=add(times(non[-1],[v,1]),scale(d,g))
        non[-1]=q+[0]*(len(d)-len(q))
        d[:]=times(d,[v,1])
    return pack([b^CO[x] for b,d in out for x in d[:-1]]+[CO[x] for n in non for x in n])
def bary(x):
    d=diff(prod(x))
    return [(v,inv(ev(d,v))) for v in x]
def groups(pts):
    g={}
    for x,r in pts:g.setdefault(psi(x),[]).append((x,r))
    return g
def data():
    yield 'empty',[]
    for k in range(1,36):
        yield 'rank'+str(k),bary([EL[i*64] for i in range(1,k+1)])
    for m in range(1,9):
        yield 'fiber'+str(m),bary([EL[8+j] for j in range(m)])
    for m in range(1,8):
        yield 'origin'+str(m),bary(EL[1:1+m])
    for seq in ([8,8,8,8,3],[8,8,8],[1,2,3,4,5,6,7,7],[7,7,7,7,7],[6,5,4,3,2,1],[2,2,2,2]):
        yield 'multiplicities'+str(seq),sum([bary(EL[8*j:8*j+m]) for j,m in enumerate(seq,1)],[])
    yield 'origin_and_full',bary(EL[1:8])+bary(EL[8:16])+bary(EL[16:24])
    rng=random.Random(3107)
    for i in range(12):
        pts=[(x,rng.randrange(1,4096)) for x in rng.sample(range(1,4096),35-i)]
        yield 'random'+str(i),pts
        yield 'reweighted'+str(i),[(x,mul(g,psi(x)^3331)) for x,g in pts]
    for i,row in enumerate(read('receipts/tag_witness.json')['example']['xg']):
        yield 'tag'+str(i),list(zip(row[:35],row[35:]))
def thin_check(pts,layers):
    # Independently build the terminal monomial-basis channels using the test points only.
    f=prod([0]*(35-len(pts))+[psi(x) for x,g in pts])
    numer=[[] for i in range(8)]
    for x,g in pts:
        term=exact(f,[psi(x),1])
        for i in range(8):
            numer[i]=add(numer[i],scale(term,g));g=mul(g,x)
    common=f
    for t in numer:common=gcd(common,t)
    g=exact(f,common)
    q=[1]
    for c,_,_ in layers.values():q=times(q,c)
    assert q==g
    if not pts:return
    di=recip(diff(g),g)
    for i,t in enumerate(numer):
        r=mr(exact(t,common),di,g)
        for y,block in groups(pts).items():assert ev(r,y)==moment(block,8)[i]
def check_stair():
    summary=[];digest=hashlib.sha256()
    for name,p in data():
        assert len({x for x,g in p})==len(p)
        s=moment(p);k,rel,w,count=stairs(s)
        a=stratify(rel,w);e=groups(p)
        assert k==len(p)
        for j,c in enumerate(w):
            assert len(c)==sum(len(block)>j for block in e.values())
            for b,entry in enumerate(c):
                assert entry==dot([mul(g,pw(x,j)) for x,g in p],[pw(psi(x),b) for x,g in p])
        assert sum(len(t) for t in w)==k
        for m,(c,d,v) in a.items():
            assert c==prod([y for y,block in e.items() if len(block)==m])
            for y,block in e.items():
                if len(block)!=m:continue
                q=prod([x for x,g in block])
                assert [ev(z,y) for z in d]+[1]==q
                u=[]
                for x,g in block:u=add(u,scale(exact(q,[x,1]),g))
                assert [ev(z,y) for z in v]==u+[0]*(m-len(u))
        assert recover(a)==s
        cut=compact(a)
        h9=read_compact(cut)
        assert len(cut)==105 and h9==ref(p)
        h6=merge9(h9)
        assert h6==ref(p,4032) and moments6(h6)==s
        digest.update(cut);digest.update(ref(p))
        thin_check(p,a)
        u=monic(s);t=[s[i+8]^s[i+1]^mul(3331,s[i]) for i in range(62)]
        assert all(mul(pw(ev(u,x),2),g)==1 for x,g in p)
        assert grow(t[:35],u)==t
        if name.startswith('tag'):
            ext=read('receipts/tag_witness.json')['example']['common_weighted_low_and_U']
            assert t[:35]+u[:-1]==ext
        summary.append(dict(case=name,k=k,d=len(e),profile=list(map(len,w)),tested_columns=count,
           cancellations=sum(1 for block in e.values() if not moment(block,1)[0]),
           beyond_raw=sum(max(0,len(row)-((69-i)//8+1)) for i,row in enumerate(w))))
    return dict(cases=len(summary),total_real_groups=sum(r['d'] for r in summary),
      cancelled_groups=sum(r['cancellations'] for r in summary),
      max_column_tests=max(r['tested_columns'] for r in summary),max_beyond_raw=max(r['beyond_raw'] for r in summary),
      packed_and_final_sha256=digest.hexdigest(),errors=0,rows=summary)

def parity_witness():
    # Build quintics independently from their roots, then lift them to degree 35.
    B=EL[:64];u7=[x for x in B if pw(x,7)==1]
    assert len(u7)==7
    def pairs(u):
        out=[];seen=set()
        for v in B:
            x=mul(u,12)^v
            y=pw(x,7)
            if y not in seen:
                out.append((x,pw(x,64)))
                seen.update([y,pw(y,64)])
        return out
    def make(triple):
        return sorted(mul(x,b) for x in triple for b in u7)
    seen={}
    for z in sorted(set(pw(t,7) for t in B[1:])):
        r=next(x for x in B if pw(x,7)==z)
        for q in pairs(1):
            for t in pairs(70):
                w=(r,)+q+t
                vec=prod([pw(x,7) for x in w])
                key=tuple(vec[1:])
                if key not in seen:
                    seen[key]=w;continue
                old=make(seen[key]);new=make(w)
                p=prod(old);v=prod(new)
                if p==v:continue
                assert len(set(old+new))==70 and all(old+new)
                assert add(p,v)==[70]
                assert sorted(CO[x]>>6 for x in old)==sorted(CO[x]>>6 for x in new)
                assert all(g and x for x,g in bary(old)+bary(new))
                raw=b''.join(x.to_bytes(2,'little') for x in p[:-1]+v[:-1])
                assert sha(raw)==read('gemini_projection/receipt.json')['theorem1_deg35_witness_q64']['witness_sha256']
                return dict(x1=old,x2=new,delta=70,witness_sha256=sha(raw))
    raise AssertionError('missing constant-offset pair')

def raw_witness():
    # Column i of inverse Vandermonde is recovered by the functional on a cofactor.
    # Check all basis directions for a fixed union, then additional general vectors.
    rng=random.Random(17535);total=0;attempts=0;examples=[]
    tests=[[int(i==j) for i in range(70)] for j in range(70)]
    tests+=[[rng.randrange(4096) for i in range(70)] for j in range(10)]
    for z in tests:
        for cnt in range(24):
            attempts+=1
            q=[EL[(i<<6)^rng.randrange(64)] for i in rng.sample(range(1,64),35)]
            pts=q+[x^1 for x in q];p=prod(pts)
            coeff=[mul(dot(exact(p,[x,1]),z),inv(ev(diff(p),x))) for x in pts]
            if not all(coeff):continue
            block=list(zip(pts,coeff))
            assert moment(block)==z
            assert len(set(pts))==70 and all(pts)
            assert all((CO[a]>>3)==(CO[b]>>3) for a,b in zip(pts[:35],pts[35:]))
            assert len(set(CO[a]>>6 for a in pts))==35
            if total in (0,69,70):examples.append(dict(delta=z,x=pts,g=coeff))
            total+=1
            break
        else:raise AssertionError
    return dict(deltas=total,unit_words=70,bit_directions_by_scaling=840,attempts=attempts,
                per_variable_degree_bound=2378,examples=examples)


def accounting():
    names='close combined fused pencil phase radical series7 sites tag_witness thin transpose unit weighted'.split()
    q={key:read('receipts/'+key+'.json') for key in names}
    h=read('astra_h/receipt.json')
    series=q['series7'];pg=series['program_each']
    assert series['common']==h['cohorts']['shared']
    assert series['old_T_each']==h['ND_each_direction']['T']==780350
    assert pg['T']==pg['ops']['CCX']+pg['ops']['CSWAP']==753334
    assert pg['ops']['HMR']==pg['ops']['signs_checked']==69930
    assert 42*sum(r['shared'] for r in series['field_products'])==488796
    assert q['combined']['H_each_T']==pg['T']
    assert q['combined']['ledger']==q['phase']['ledger']==q['weighted']['ledger']
    assert q['combined']['sha_subset_h9']==q['phase']['sha_subset_h9']!=q['weighted']['sha_subset_h9']
    assert q['combined']['cohorts']==q['phase']['cohorts']==q['weighted']['cohorts']
    assert q['combined']['sha_moments']==q['phase']['sha_moments']==q['weighted']['sha_moments']==series['common']['initial_sha256']
    assert q['unit']['sha_input']==q['thin']['ports'][0]['input_sha']
    assert q['unit']['sha_output']==q['close']['pair_sha']==q['fused']['sha_output']==q['thin']['ports'][1]['input_sha']
    assert q['pencil']['sha_h9']==q['thin']['ports'][0]['output_sha']
    assert q['pencil']['sha_input']==q['close']['moments_sha']==q['transpose']['moments_sha']
    assert q['sites']['sha_input']==q['unit']['sha_input']
    assert q['sites']['operations']['T']==35*3*42==4410 and q['sites']['operations']['Q']==876
    assert q['tag_witness']['ordered_collisions']==240
    ex=q['tag_witness']['example']
    x,y=ex['xg']
    active=ex['tag_pair'][0]^ex['tag_pair'][1]
    assert len(set(x[:35])^set(y[:35]))==72-2*active.bit_count()
    assert active==1
    dx=moment(list(zip(x[:35],x[35:])))
    dy=moment(list(zip(y[:35],y[35:])))
    dz=[a^b for a,b in zip(dx,dy)]
    assert dz!=[0]*70 and all(dz[i+2]^dz[i+1]^mul(2048,dz[i])==0 for i in range(68))
    assert q['tag_witness']['down_T']==q['radical']['forward']['T']==7528
    for name in ('unit','transpose','fused','radical'):
        p=q[name]
        assert p['T_both']==p['forward']['T']+p['inverse']['T']
        for d in ('forward','inverse'):
            z=p[d]
            assert z['T']==sum(z['ops'].get(k,0) for k in ('CCX','CCZ','CSWAP'))
            assert z['HMR_lanes_checked']==z['ops']['HMR']*(p['weighted']+p['directed'])
    tail=q['combined']['ledger']['T']
    assert tail==22222*2+1722+19215==65381
    assert q['combined']['known_both_T']==pg['T']*2+tail
    assert q['combined']['HMR_all_priced_weighted']==(2*69930+45381)*102400
    assert q['thin']['per_input_products']==sum(q['thin']['split_grid_products'])==595
    for row in q['thin']['ports']:
        for hist,n in zip(row['checks'],[102400,14593]):
            assert hist[:3]==[n*t for t in (105,175,315)]
    a=load('astra_tower/receipt.json')
    assert a['sha_h9']==q['pencil']['sha_h9']
    assert a['combined']['scope']['weighted']['partial_only']==8138
    w=read('gemini_workspace/receipt.json')
    assert w['suite2_gate_verified_r8_102400_weighted']['T_roundtrip']==60252
    assert w['suite3_gate_verified_r35_Q876']['T_roundtrip']==610986
    assert read('gemini_dual/receipt.json')['cases_tested']['reformulation_C_Dfree_instances']==32
    assert read('astra_crt/receipt.json')['hybrid_forward_inverse_errors']==0
    assert read('neon_joint/receipt.json')['hankel_spectral_and_direct_h9']['sha_h9_ref']==a['sha_h9']
    assert read('astra_joint/receipt.json')['odd_gate']['T_forward']==1470
    def both(port):return sum(port[s]['T'] for s in ('forward','inverse'))
    paid={'direct9':tail,'nd_H_and_tail':pg['T']*2+tail,'weighted_from_ND_with_H':pg['T']*2+tail+q['unit']['T_both'],
          'fused_from_lowD':tail+q['fused']['T_both'],'monic_radical':tail+q['radical']['T_both'],
          'small_only_with_tail':tail+both(a['combined']),'public_pair_blocks':20937+both(a['alternate_cut']),
          'single_r35_and_tail':610986+tail}
    return dict(chair_receipt_sha256={k:sha((BASE/'receipts'/(k+'.json')).read_bytes()) for k in names},
        published_or_conditional_subtotals=paid,remaining_if_compatible_q876={k:round(317236.432078-v,6) for k,v in paid.items()},
        dense_thin_product_estimate_each=42*595,source_only=True)
def main():
    start=time.monotonic()
    p=parity_witness()
    print('degree-35 pair',p['witness_sha256'],flush=True)
    b=raw_witness()
    print('raw directions',b['deltas'],flush=True)
    z=check_stair()
    print('staircase',z['cases'],z['total_real_groups'],z['max_column_tests'],flush=True)
    a=accounting()
    r=dict(scope='Small independent finite and algebraic checks, read-only reconciliation of existing receipts. No new gate simulation.',
       parity_pair=p,raw_affine=b,staircase=z,accounting=a,
       source_sha256={f.name:sha(f.read_bytes()) for f in HERE.glob('*.py')},
       peak_RSS_bytes=psutil.Process().memory_info().peak_wset,seconds=round(time.monotonic()-start,3))
    (HERE/'receipt.json').write_text(json.dumps({'SPDX-License-Identifier':'Apache-2.0','VERIFIED':r,
      'PROJECTED':dict(T_forward=None,T_inverse=None,peak_Q=None,score=None)},indent=2)+'\n',encoding='utf-8')
    print('verified',r['seconds'],a['remaining_if_compatible_q876'],flush=True)
if __name__=='__main__':main()


