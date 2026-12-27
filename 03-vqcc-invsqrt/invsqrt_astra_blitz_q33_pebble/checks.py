# SPDX-License-Identifier: Apache-2.0
"""Exhaustive independent tests of the new workspace-free kernels."""
import json
from core import *
from lower import register_add
from functions import exact,table
from vendor.invsqrt_fk_minand_sb import evaluate
from states import samples
from compact_phase import packed
from router import power

def adders():
    tests=0
    for n in range(3,10):
        x=np.arange(1<<(2*n-1),dtype=np.int64)
        for alias in (False,True):
            c=Tape(32)
            A=list(range(n-1));B=list(range(n-1,2*n-1))
            register_add(c,A,B,alias)
            s=K.Sim(len(x),32)
            s.set_word(A+B,x)
            a,b=s.get_word(A),s.get_word(B)
            s.run(c.ops)
            assert np.array_equal(s.get_word(A),a)
            assert np.array_equal(s.get_word(B),(b+a)&((1<<n)-1))
            tests+=len(x)
    return tests

def predicates():
    care=0
    for key,p in exact.items():
        lhs,rhs=key.split('|')
        t=table(tuple(rhs.split(',')),tuple(lhs.split(',')))
        names,truth=t
        for i,y in enumerate(truth):
            if y>=0:
                x=[(i>>j)&1 for j in range(len(names))]
                assert evaluate(p,len(x),x)==(y,)
                care+=1
    assert samples(['b19']+[f'v{j}' for j in range(7)],['b20']) is None
    assert samples(['b20']+[f'v{j}' for j in range(7)],['b21']) is not None
    return care

def compact():
    # These are all assignments of the eleven legal flags and each
    # individual one-hot or all-zero/all-one word. The router is linear
    # in the data phases at fixed k. Also sample arbitrary combined words.
    coef=json.loads((ROOT/'analysis/oriented135.json').read_text())
    c=Tape(32);c.alloc(10)
    F=list(range(25,29))
    packed(c,F,list(range(25)),coef,[29,30])
    words=np.r_[0,(1<<25)-1,1<<np.arange(25),np.random.default_rng(42).integers(1<<25,size=2048)]
    k=np.repeat(np.arange(11),len(words))
    word=np.tile(words,11)
    s=K.Sim(len(k),32)
    s.set_word(F,k);s.set_word(range(25),word)
    s.set_word([29,30,31],np.arange(len(k))&7)
    before=s.q.copy();s.run(c.ops)
    assert np.array_equal(s.q,before)
    shifted=((1<<25)|word)<<k
    raw=shifted|(shifted>>26)
    phase=np.full(len(k),1<<62,dtype=np.uint64)
    for j in range(35):
        a,b=power(coef,j)
        phase+=(((raw>>j)&1)^b).astype(np.uint64)*np.uint64(a%(1<<64))
    phase^=(k==10).astype(np.uint64)<<63
    assert np.array_equal(phase,s.ang^(s.sign.astype(np.uint64)<<63))
    return len(k)

if __name__=='__main__':
    out=dict(added_assignments=adders(),prefix_care_rows=predicates(),phase_cases=compact())
    print(out)
    (ROOT/'tmp').mkdir(exist_ok=True)
    (ROOT/'tmp/units.json').write_text(json.dumps(out,indent=2)+'\n')
