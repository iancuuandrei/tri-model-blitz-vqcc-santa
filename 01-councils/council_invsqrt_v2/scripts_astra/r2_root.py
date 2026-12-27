"""Replay both ROOT + CENTRE schedules. All measurement coefficients."""
from r2_env import *
sys.path.insert(0,str(SRC))
from core import Tape,K,root,norm_root
from vendor import imodel as M
def issue(Q):
    c=Tape(Q);c.alloc(4)
    c.tag('ROOT');root.st_root(c,list(range(22)),7)
    a=c.ops[:]
    c.tag('CENTRE');root.st_centre(c,list(range(22)),7)
    b=c.ops[len(a):]
    parts=[a,b,c.rev(b),c.rev(a)]
    c.ops=sum(parts,[])
    text=K.kmx_text(c,list(range(22))).splitlines()[23:]
    def count(s):
        return sum({'BBEG':0,'BEND':0,'CBEG':0,'CEND':0,'ANDE':2,'CANDE':4,'CREDIT':2}.get(o[0],1) for o in s)
    plan=[];i=0
    for p in parts:
        z=text[i:i+count(p)];i+=len(z)
        parsed=list(map(parse,z))
        assert not any(t[-1] is not None and t[0] in ('X','CX','CCX','CSWAP') for t in parsed)
        plan.append(parsed)
    assert i==len(text)
    return plan,dict(stages=c.stage_peaks,prices=[c.toffolis_exp(p) for p in parts],
                     counts=[dict(Counter(t[0] for t in block)) for block in plan],blocklog=getattr(c,'block_log',[]))
def run(block,q,one,debt):
    for g,d,b in block:
        if g=='HMR':
            assert d[1] not in debt
            debt[d[1]]=q[d[0]];q[d[0]]=0
        elif b is not None:
            debt[b]^=ph(g,d,q,one)
        else:opdata(g,d,q,one)
def main():
    plans={};data={}
    for Q in (35,36):
        plans[Q],data[Q]=issue(Q)
    refs=[src/'vendor/root.py' for src in (SRC,LS,WAVE)]
    assert len(set(map(fingerprint,refs)))==1
    tests={};ranks={};example={};cnt=0
    for x in chunks(65536):
        n,k=norm(x); idx=x<=3
        n[idx]=np.array(norm_root.SMALL_N,dtype=I)[x[idx]-1]
        q0=np.array([math.isqrt(t)>>3 for t in n.tolist()],I)
        raw=n-64*(q0|1)**2;delta=n-16*(2*q0+1)**2
        assert np.all((raw<0)==((q0&1)==0))
        wraw=(raw&32767)|(((~q0)&127)<<15)
        wcen=(delta&32767)|((q0&127)<<15)
        table(tests,'dropping_centre_mod15',((raw^delta)&32767)!=0,x)
        table(tests,'wrong_first_SIGN',((raw^delta)&16384)!=0,x)
        if not example:example=dict(x=1,n=n[0],q=q0[0],raw=raw[0],delta=delta[0])
        one=(1<<len(x))-1
        ori=words(n)
        if x[0]==1048577:
            for a,b,key in [(wraw,wcen,'centre'),(n,wraw,'root'),(n,wcen,'joint')]:
                B={}
                for u in [one]+words(a):rankput(B,u)
                init=len(B);paid=[]
                for j,u in enumerate(words(b)):
                    if rankput(B,u)==None:paid.append(j)
                ranks[key]=dict(sample=(int(x[0]),int(x[-1])),input_rank=init,increase=len(B)-init,pivots=paid)
        for Q,program in plans.items():
            w=ori+[0]*(Q-22);orig=w[:];debt={}
            for step,(plan,expect) in enumerate(zip(program,(wraw,wcen,wraw,n))):
                run(plan,w,one,debt)
                assert w[:22]==words(expect) and not any(w[22:]),(x[0],Q,step)
            assert not any(debt.values()) and w==orig
        cnt+=len(x)
    data.update(n=cnt,examples=example,tests=tests,rank=ranks,sign_failures=0,scratch_failures=0)
    print(data)
    report('root',data,refs+[SRC/'vendor/invsqrt_fc_arith.py',SRC/'vendor/invsqrt_fc_narrow.py'])
if __name__=='__main__':main()
