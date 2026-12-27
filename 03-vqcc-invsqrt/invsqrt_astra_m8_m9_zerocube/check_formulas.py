# SPDX-License-Identifier: Apache-2.0
"""Verify the high quotient control programs and the derived direct-square carry relation."""
from core import *
import json
from narrow import relation,quotient
from program import program
from lift import config,evaluate

def logic(p,x):
    x=list(x)
    def val(c):
        y=0
        for j in c:y^=1 if j==-1 else x[j]
        return y
    for g in p['gates']:x.append(val(g['left'])&val(g['right']))
    return val(p['outputs'][0])

def nested(x):
    p=json.loads((ROOT/'analysis/w23_nested.json').read_text())
    def parity(z):
        vec,c=z
        for i in vec:c^=x[i]
        return c
    def terms(l):
        o=0
        for g in l:
            t=1
            for i in g:t=t&x[i]
            o=o^t
        return o
    q0,q1,q2=map(terms,p['forms']);a,b=map(parity,p['select'])
    return q0^(a&(q1^(b&q2)))

def check(m):
    q,w=quotient(m)
    result={'bins':len(w[20])}
    d=json.loads((ROOT/'analysis/decisions.json').read_text())
    for j,rows in relation(m,24).items():
        v,b,z=np.array(rows).T
        a=logic(d[str(j-7)],[(v>>i)&1 for i in range(m-1,m-5,-1)]+[b])
        result[f'row{j}']=int(np.sum(a!=z))
    signals={f'q{j}':v for j,v in q.items()}|{f'w{j}':v for j,v in w.items()}
    for name in ['w22','w23','w24','q18','q19','q20','q21']:
        p=program(name);inp=[signals[x] for x in p['inputs']]
        val=logic(p,inp)
        result[name]=int(np.sum(val!=signals[name]))
        if name=='w23':result['nested']=int(np.sum(nested(inp)!=w[23]))
    assert all(v==0 for k,v in result.items() if k!='bins'),(m,result)
    return result

def carry():
    sp=config('dd8n')
    p=np.arange(-(1<<17),1<<17,dtype=np.int64)
    u=evaluate(p,sp)
    ok=(u>=-(1<<18))&(u<(1<<18))
    p,u=p[ok],u[ok]
    C=(u>>8)-(p>>7)
    assert np.all((C>=0)&(C<4))
    assert np.all(((u^(p>>7))&1)==0)
    for t in (p>>7,u>>8):
        x=t^(t>>31);a,b,c=[x>>i&1 for i in [9,8,7]]
        D=u>>7&1;e=C&1
        g=(1-c)&D
        assert np.all((a^(g&e)^(a&((1-b)&(e^g))))==(C>>1))
    return dict(count=len(u),minimum=int(C.min()),maximum=int(C.max()),bad=0)

if __name__=='__main__':
    out={m:check(m) for m in [8,9,10,6]}
    out['dd8']=carry()
    print(out)
    (ROOT/'analysis/formula_check.json').write_text(json.dumps(out,indent=2)+'\n')
