# SPDX-License-Identifier: Apache-2.0
"""Physical counterfactuals for allocating qubits at the arithmetic cuts.
No reference circuit, amplitudes or solution tables enter the comparisons.
"""
from core import *
from front import div2
from folded import h1
from bm import mainstage
from scale import cols
from prefix import compact,anf
from numeric import M,main
from folded import correction
from oracle import words
import json,itertools
def divider(f):
    # 18 input digits, seven divisor digits and f scale bits.
    c=Tape(36)
    c.alloc(3+f)
    D=list(range(15))+[22,23,24]
    v=list(range(15,22))
    P=div2(c,D,v)
    x=np.arange(1,65537,dtype=np.int64)
    k,n,q,dr=M.norm_root(x)
    sig,r=M.div1(q,dr)
    data=M.div2_dividend(sig,0*k)
    z,V=M.div2(q,data)
    _,p=M.quotient(z)
    s=K.Sim(len(x),36)
    s.set_word(D,data)
    s.set_word(v,q)
    before=s.q.copy()
    s.run(c.ops)
    assert np.array_equal(s.get_word(P,True),p)
    rev=c.rev(c.ops)
    s.run(rev)
    assert not np.any(s.sign) and np.array_equal(s.q,before)
    return dict(scale=f,raw_fwd=c.toffolis_exp(),raw_rev=c.toffolis_exp(rev),
                raw_stages=c.summary(),samples=len(x),clean=True)
def bank(n):
    # Supply n clean wires, use all independent sign/source/target words.
    c=Tape(36)
    c.alloc(36-22-n)
    c.tag('INVERSE')
    src=[ONE]+list(range(7))+[ONE]
    target=list(range(7,17))
    row(c,17,src,target)
    rev=c.rev(c.ops)
    for i in range(0,1<<18,32768):
        x=np.arange(i,i+32768,dtype=np.int64)
        s=K.Sim(len(x),36,seed=1+i)
        s.set_word(range(18),x)
        start=s.q.copy()
        s.run(c.ops)
        want=((x>>7)+((x&127)*2+257)*((x>>17)*2-1))&1023
        assert np.array_equal(s.get_word(target),want)
        s.run(rev)
        assert not np.any(s.sign) and np.array_equal(s.q,start)
    return dict(bank=n,forward=c.toffolis_exp(),reverse=c.toffolis_exp(rev),assignments=1<<18,
                sampled_HMR_plans_per_assignment=1)
def lifting(flags):
    # P[0..18], q[0..6] and the live scale bits consume 26+flags.
    c=Tape(36)
    c.alloc(4+flags)
    c.variant='root'
    try:
        h1(c,list(range(19)))
        return dict(flags=flags,raw_stages=c.summary(),success=True)
    except (ValueError,AssertionError) as err:
        return dict(flags=flags,success=False,stage=c.tags[-1][1],error=repr(err))
def duplicate_codes():
    x=np.arange(1,256,dtype=np.int64)
    k,n,q,dr=M.norm_root(x)
    sig,r=M.div1(q,dr)
    base=M.div2_dividend(sig,0*k)
    results=[]
    for perm in itertools.permutations([1,2,3]):
        dc=[0]+[v&1 for v in perm];uc=[0]+[v>>1 for v in perm]
        first=np.array(dc)[k-7];second=np.array(uc)[k-7]
        D=base^first
        z,V=M.div2(q,D)
        _,p=M.quotient(z)
        enc=(2*p+correction()[(p>>7)+2048])^second
        y,r=main(q,enc)
        dkey=cols(D,18)+cols(q,7)
        ukey=cols(enc,20)+cols(q,7)
        post=cols(y,25)+cols(q,3)+cols(r,2)
        def detect(bits,t):
            z=anf(bits,t,2)
            return 'ambiguous' if compact(bits,t) is None else 'above_two' if z is None else max(map(len,z))
        results.append(dict(dividend=dc,numerator=uc,
            hidden_keys_D=255-len(np.unique((q<<18)+D)),
            hidden_keys_D_given_second=255-len(np.unique(((q<<18)+D)*2+second)),
            hidden_keys_U=255-len(np.unique((q<<20)+enc)),
            after_dividend_flip=detect(dkey,first),other_bit_at_D=detect(dkey,second),
            after_numerator_flip=detect(ukey,second),first_at_word=detect(post,first),
            second_at_word=detect(post,second)))
    return results
if __name__=='__main__':
    print(json.dumps(dict(divider=[divider(i) for i in (4,3,2)],
        banks=[bank(n) for n in range(2,8)],HO=[lifting(n) for n in (3,4)],
        split_codes=duplicate_codes()),indent=2))

