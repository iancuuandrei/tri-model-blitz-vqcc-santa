# SPDX-License-Identifier: Apache-2.0
"""Unequal tagged shifts in affine and arbitrary bank modes."""
from tag120 import *
def controlled_table(a,b,on,minus):
    e=Emit()
    V,stack=high_basis(e,a,b)
    tag=(1<<11)^(0 if on else ONE)
    for j in range(5):
        history=[]
        seq=[]
        skip=int(j==0 and b==7)
        if skip:assert V[j][0]==0
        for v in V[j][skip:]:
            w=e.scratch(tag,v,'tag')
            seq.append(1<<w)
            history.append((w,tag,v))
        adder(e,list(range(18+7*j-b+skip,18+7*j)),seq,minus)
        for args in reversed(history):e.undo(*args)
    for args in reversed(stack):e.undo(*args)
    assert len(e.free)==82
    return e.ops,e.stats

def variable(core,a0,a1,b,mode):
    if mode=='affine':return compile_tagged(core,a0,a1,b,0)
    # First add a0 unconditionally, then add a1-a0 on tag 1. Invert in
    # reverse order. For b=7 the tag lane uses the upper six bits only.
    diff=(a1.astype(int)-a0.astype(int))&((1<<b)-1)
    def common(minus):
        e=Emit()
        V,stack=high_basis(e,a0,b)
        for j in range(5):
            skip=int(j==0 and b==7)
            if skip:assert V[j][0]==0
            adder(e,list(range(18+7*j-b+skip,18+7*j)),V[j][skip:],minus)
        for args in reversed(stack):e.undo(*args)
        return e.ops,e.stats
    sub1,c1=controlled_table(diff,b,True,True)
    sub0,c0=common(True)
    add0,d0=common(False)
    add1,d1=controlled_table(diff,b,True,False)
    return join(sub1,sub0,core,add0,add1),dict(sub0=c0,sub1=c1,add0=d0,add1=d1)
def run():
    os.environ['COUNT_LIVE']='0'
    for A in (1501,1588):
        core,x,y,src=core_fixture(A,64,16)
        raw,d0=mark(core,x^y)
        x[:,0]&=126
        y=x^d0
        assert np.all(y[:,0]&1)
        for b,mode in itertools.product((3,4,7),('affine','perbank')):
            a0=alpha(A,b,mode,120)
            a1=alpha(A,b,mode,603)
            if b==7:
                a0[:,0]&=126
                a1[:,0]&=126
            prev,nxt=shift(x,a0,b),shift(y,a1,b)
            output,detail=variable(raw,a0,a1,b,mode)
            r=save(f'variable/A{A}_{mode}_b{b}.kmb',kc.encode_kmb(output),prev,nxt,'tagged',14000+A+b,
                 core_ccx=sum(o[0]=='CCX' for o in raw),components=detail,b=b,alpha_mode=mode,
                 prev_alpha=digest(a0),next_alpha=digest(a1),K=64,r=16)
            assert r['random_z_word_bit_errors']>0
if __name__=='__main__':run()
