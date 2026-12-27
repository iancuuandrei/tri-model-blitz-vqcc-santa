"""Round 2: in-memory guarded repair, no full file serialization.
Only accept the two pinned source streams. Also test the complete paired
LIFT adder as a literal kickmix fragment on every free operand assignment."""
from r2_sign import *
import kickmix as km
def fix5(original):
    left=original.index('HMR q35 b333')+1
    right=original.index('CCX q31 q4 q35 if b330',left)
    old=original[left:right]
    assert len(old)==70 and old[0]=='CX q31 q4' and old[-1]=='POP_CONDITION'
    assert [s for s in old if s.startswith('CCX ')]==[
        'CCX q31 q4 q35 if b333','CCX q33 q5 q27 if b333','CCX q34 q6 q35 if b333',
        'CCX q26 q7 q32 if b333','CCX q31 q4 q35 if b333']
    local=[s.split()[-1] for s in old if s.startswith('HMR ')]
    a=[]
    steps=[(31,4,None,32),(33,5,32,27),(34,6,27,35)]
    def basis(u,v,c):
        return [f'CX q{u} q{v}']+([f'CX q{c} q{u}'] if c!=None else [])
    for u,v,c,t in steps:
        ops=basis(u,v,c)
        a+=ops+[f'CCX q{u} q{v} q{t} if b333']+ops[::-1]
        if c!=None:a.append(f'CX q{c} q{t} if b333')
    a+=['Z q35 if b330','BIT_STORE0 b330 if b333']
    # two identical sign-extended source bits give c5 = a + (c3 + a) p3 p4
    ops=['CX q26 q35','CX q26 q7','CX q26 q8','X q7','X q8']
    a+=['Z q26 if b333']+ops+['CCZ q35 q7 q8 if b333']+ops[::-1]
    for b,(u,v,c,t) in zip(local,steps[::-1]):
        ops=basis(u,v,c)
        if c!=None:a.append(f'CX q{c} q{t} if b333')
        a+=ops+[f'HMR q{t} {b}','PUSH_CONDITION if b333',f'CZ q{u} q{v} if {b}','POP_CONDITION']+ops[::-1]
    # The source simplifier canceled the final CX of one repayment
    # against the first of the next. Keep the same frame at the splice.
    a.append('CX q31 q4')
    return original[:left]+a+original[right:],dict(old_start=left+24,old_end=right+23,replacement=a,
                    old_price=2.5,new_price=2.,new_HMR=3,old_HMR=5)
def cost(text):
    ctr=Counter();guards={}
    for s in text:
        g,d,b=parse(s)
        if g=='HMR':guards[d[-1]]=set()
        if g=='BIT_STORE0':guards[d[0]].add(b)
        if g in ('CCX','CCZ','CSWAP'):
            h=0 if b==None else 1+len(guards[b])
            ctr['static']+=1;ctr['expected']+=2.**-h;ctr['guard'+str(h)]+=1
        ctr[g]+=1
    return ctr

def evaluate(which):
    path=(LO if which=='lane' else OUT)/'invsqrt.kmx'
    assert fingerprint(path)==load(path.with_name('build.json'))['kmx_sha256']
    before=path.read_text().splitlines()[23:]
    after,meta=fix5(before)
    y=cost(before);z=cost(after)
    assert y['expected']-z['expected']==.5
    print(which,meta['old_start'],z,flush=True)
    stats=proof(after)
    assert stats['phase']['margin']==71998893
    return dict(patch=meta,old=y,new=z,score=36*(z['expected']+price(stats['phase']['margin'],33,2)),proof=stats)
if __name__=='__main__':
    which=sys.argv[1]
    r=evaluate(which)
    print(r['score'])
    report('patch_'+which,r,[HERE/'r2_sign.py',(LO if which=='lane' else OUT)/'invsqrt.kmx'])
