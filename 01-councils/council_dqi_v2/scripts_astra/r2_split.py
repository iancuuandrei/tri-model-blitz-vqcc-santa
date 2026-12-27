"""Replay f5, distinguish forced-hit/half singular, construct a legal correction, test dirty replay."""
from r2_base import *
def split():
    p=ROOM/'scripts_neon/f5_split_ring_gf12x12_breakthrough.py'
    s=p.read_text(encoding='utf-8-sig')
    a=s[:s.index('    # HONEST QUANTUM CIRCUIT PRICING')]
    a=a.replace('        t = 35','        t = WEIGHT').replace('        if trial < 100:','        if WEIGHT==35 and trial < 100:')
    a=a.replace('            if n0 != 0 and n1 != 0:',"""            if (n0 or n1) and not(n0 and n1):sample.setdefault("half",(trial,s,n0,d0,n1,d1))
            if n0 and n1 and not (d0 and d1):sample.setdefault("collision",(trial,s,n0,d0,n1,d1))
            if n0 != 0 and n1 != 0:""")
    a+='\n    return dict(ok=ok,wrong=wrong,half=case12_hits,skipped=case3_hits,collisions=d0_zero_collisions,examples=sample)\n'
    a=a.replace('        if failed:\n            continue','        if failed:\n            continue\n        if REDECODE: modes=[int(not u)+2*int(not v) for u,v in P]')
    assert 'if REDECODE:' in a and 't = WEIGHT' in a
    ns={'__name__':'split_fixture'};exec(a,ns)
    results={}
    for weight,num,reroute in [(35,1000,False),(35,1000,True),(34,80,False),(31,16,False),(1,8,False),(0,1,False)]:
        ns.update(WEIGHT=weight,REDECODE=reroute,sample={})
        o=ns['test_split_ring_d2_decoder'](num)
        assert o['ok']+o['wrong']+o['skipped']==num
        results[f'w{weight}'+('_flags_from_zero'if reroute else '')]=o
        print(weight,reroute,o,flush=True)
    assert results['w35']['collisions'] and results['w35_flags_from_zero']['wrong']
    assert results['w0']['skipped']==1
    return results,sha(p)
def mux():
    # r,s designate the singular and regular roots respectively. At any future point x,
    # write a=x+r, b=x+s, d=r+s. Case 2 is a relabeling of this same map.
    div=F12.divide
    def det(A):return M(A[0],A[3])^M(A[1],A[2])
    def add(A,B):return [a^b for a,b in zip(A,B)]
    def apply(A,n,d):return M(A[0],n)^M(A[1],d),M(A[2],n)^M(A[3],d)
    rng=Random(4719);trials=0
    for r,s in [(1,2),(2,1),(2,3),(3,2),(49,50),(50,49)]:
        for x in range(4096):
            if x in (r,s):continue
            a=x^r;b=x^s;m=M(a,b);D=r^s
            for p in (0,1,rng.randrange(1,4096)):
                P=div(M(p,a),D)
                zero=[div(P,m),F12.invert(m),1,0]
                regular=[div(p,m),F12.invert(m),1,0]
                case=[F12.invert(a),0,div(p,b),F12.invert(b)]
                assert det(case)==det(regular)==det(zero)==F12.invert(m)
                assert det(add(zero,case))==div(p,M(D,m))
                assert det(add(regular,case))==0 and regular!=case
                n,d=rng.getrandbits(12),rng.getrandbits(12)
                u,v=apply(regular,n,d);U,V=apply(case,n,d)
                assert (U,V)==(div(v,a),M(a,u)) and (M(U,a),M(b,V)^M(p,M(U,a)))==(n,d)
                trials+=1
    # Rank of a controlled linear-map difference over F2 gives the number of
    # independent coordinates multiplying the control in the resulting quadratic map.
    return dict(cases=trials,regular_difference_binary_rank_if_p_nonzero=24,constant_patch_rank=12,
                post_node_fields=2*math.comb(35,2),one_scaled_swap_per_later_field=24*math.comb(35,2),
                forward_plus_back=48*math.comb(35,2))
def dirty():
    I=[fieldinv(F12,x)for x in range(4096)]
    good=[h for h in range(4096)if I[1^h]^I[h]==1]
    assert len(good)==4 and good==[x for x in range(4096)if x in (0,1) or F12.square(x)^x^1==0]
    # Scaling by the inverse of nonzero N accounts for all other N.
    for n in range(1,4096):
        assert all((I[M(x^1,n)]^I[M(x,n)])==I[n] for x in good)
    # Literal counterexample to toggling through an inverse, lifted to the true
    # phase. s=1 and t=1 give norm and reciprocal 1. Find a distinguishing bit.
    h=next(x for x in range(4096)if x not in good)
    bad=I[h]^I[1^h];mask=(bad^1)&-(bad^1)
    assert parity(mask&bad)!=parity(mask&1)
    # Contrast with a valid dirty *linear* phase echo.
    for m in range(4096):
        assert parity(m&(1^h))^parity(m&h)==parity(m&1)
    # One singular split jet loses the full v register, independent of a.
    assert len({(M(0,7),M(0,v)^M(39,7))for v in range(4096)})==1
    return dict(good_ratios=good,wrong_per_nonzero_N=4096-len(good),wrong_all=(4096-len(good))*4095,
        counterexample=dict(s=1,t=1,h=h,want=1,actual=bad,mask=mask),
        lost_distinct_inputs_at_zero=4096,linear_echo_masks=4096)
if __name__=='__main__':
    data,h=split()
    out=dict(sha=h,replay=data,mux=mux(),dirty=dirty());print(out);dump('split.json',out)
