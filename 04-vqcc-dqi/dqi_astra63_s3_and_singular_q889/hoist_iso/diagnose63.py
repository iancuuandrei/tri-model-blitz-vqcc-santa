# SPDX-License-Identifier: Apache-2.0
"""Externally sampled regression cases. Trace the regular #55 denominator assumptions."""
import sys,json
from pathlib import Path
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src/'stack/fixed_input/src/dqi_v8'))
import v8_model as v
M=v.M
order=(0,1,2,15,13,11,14,7,12,10,9,5,3,8,16,4,6)
M.t_of=lambda i:2*order[i]
v.FIRST_TEST=17
Z=v.Z
def loc(D,places=tuple(range(2048,2056))):
    a=[M.sqrt(x) for x in D[1::2]]
    b=[M.sqrt(x) for x in D[::2]]
    if len(a)!=18 or not a[-1]:return ['outer',len(a),a[-1] if a else 0]
    b=M.trim(M.padd(b,M.pscale(a,M.div(b[-1],a[-1]))))
    red=[]
    for i in range(8):
        d=places[i]
        m=[d,1,1]
        assert M.trace(d)
        for label in ('first','second'):
            rem=lambda p:tuple((M.pmod(p,m)+[0,0])[:2])
            u,v=rem(a);x,y=rem(b)
            if not (x or y):return [i,label,[u,v],[x,y]]
            den=M.mul(x,x^y)^M.mul(d,M.mul(y,y))
            c=M.div(M.mul(u,x^y)^M.mul(d,M.mul(v,y)),den)
            e=M.div(M.mul(u,y)^M.mul(v,x),den)
            z,r=M.pdivmod(M.padd(a,M.pmul([c,e],b)),m)
            assert not M.trim(r)
            a,b=b,M.trim(z)
            red.append([x,y])
    return ['ok' if b and b[0] else 'leaf',b,red]
def trace(r,places=tuple(range(2048,2056))):
    S=[None]+r["shifted"]
    _,Y,g,f=v.data8(S)
    try:P,fl,c=v.extractor_old(Y)
    except M.DomainFailure as e:return dict(failed=str(e))
    A=v.pass_e(P,g[0],1,v.e_init(1,g[0],g[1],True),True)
    B=v.pass_e(P,f[0],1,v.e_init(1,f[0],f[1],False),False)
    N,D,flags,P33,P34=v.end_block(A,B); v._true_P33[0]=P33
    Nf,Df=v.synth(P,N,D)
    bad=v.closing_safe(P,N,D)
    rt=v.native_return(P,N,D,flags)
    return dict(pivot_flags=[k for k,x in fl.items() if x],zero_head=[j for j,x in enumerate(P) if x==Z],A=A,B=B,P33=P33,P34=P34,flags=flags,bad=bad,rt=rt,degree=len(Df)-1,place=loc(Df,places),Nf=Nf,N=N,D=D,Df=Df)
if __name__=="__main__":
    out=[]
    for r in json.loads((src/"tmp/controls.json").read_text()):
        z=trace(r)
        print(r['batch'],r['weight'],{k:v for k,v in z.items() if k!='Df'})
        out.append(dict(batch=r["batch"],lane=r['lane'],w=r['weight'],**z))
    (src/'tmp/pivots.json').write_text(json.dumps(out,indent=2))
