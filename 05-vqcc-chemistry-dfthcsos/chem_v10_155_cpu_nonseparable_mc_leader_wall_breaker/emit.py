# SPDX-License-Identifier: Apache-2.0
from math155 import *
import kmb77
legacy=prev/'legacy134'
for file,pin in [('leader.dll','1b05b4ce9931a0ba8cb9a47a179229e0f3303e1aa955d792d5a828c609d3a73b'),('planes89.dll','10242c0e172840d8946bc90b02e07c9ed3813f8b1940bed94b068feee6efd051')]:
    assert sha((legacy/file).read_bytes())==pin
os.environ['ASTRA_NATIVE']=str(legacy)
sys.path.insert(0,str(legacy))
import council96 as lib
import leader as lead
def high_decoder(bas,nb,T,seed=155):
    # Generate a basis of the requested high subspace. Require every product
    # to be individually liftable, so its physical terminal value is right.
    live=bas.copy(); history=[]
    mask=(1<<nb)-1
    rng=random.Random(seed)
    while len(live)<nb:
        B=linear([x&mask for x in live.values()])
        for _ in range(600):
            u,v=[sum(1<<j for j in live if j!=128 and rng.randrange(2)) for _ in (0,1)]
            x=dot(u,live)&dot(v,live)
            if T is not None and lib.lift(x&mask,T,nb)!=x:continue
            if reduce_vec(x&mask,B) is not None:continue
            t=46+len(history)
            history.append(('new',t,u,v,x))
            live[t]=x
            break
        else:raise ArithmeticError('decoder')
    return live,history
def four(k,A):
    if k==1:grp=json.loads(Path(f'g{A}.json').read_text())
    else:grp=price_groups(k,A,groups,155+k)
    H=A//16
    bas=base(k,A,4)
    d=lib.dbits(target_words(k,A))
    flat=[p for G,P,stats in grp for p in P]
    T,step=lib.extension(d,bas.values(),flat,H,4) if A%16 else (None,None)
    q,events=high_decoder(bas,H,T)
    B=lead._lookup(q,(1<<H)-1)
    for G,P,stats in grp:
        formed=set([1,2,4,8]);built=[]
        for t in G:
            if t not in formed:
                a=next(j for j in sorted(formed) if t^j in formed and (j&t)==j)
                events.append(('low',t,a,t^a,125+len(built)))
                built.append(t);formed.add(t)
        for s,a,b,f,g in P:
            y,z=(sum(1<<G[j] for j in each(x)) for x in (a,b))
            events.append(('pair',s,y,z,lead._solve(B,f),lead._solve(B,g)))
        events.extend(('clear',t) for t in reversed(built))
    events.extend(lead._terminal_185(bas,q,H+int(A%16!=0)))
    o,st=lib.compiler(5,4,d,outputs(),bas,events,lib.gauged(5),lib.gauged(5))
    st.update(terminal=T,step=step,groups=[t[2] for t in grp])
    return o,st
def target_words(k,A):
    x,y=endpoints(k,A)
    return x^y
def outputs():return [11+7*(i//6)+i%6 for i in range(30)]
def check(name,ops,k,A,st):
    from verify import run
    b=kmb77.encode_kmb(ops)
    price=sum(op[0]=='CCX' for op in ops)
    print(name,price,st,flush=True)
    return run(name,b,k,A,price,st)
if __name__=='__main__':
    for A in [1473,1408]:
        o,s=four(1,A)
        check('groups47_B1_'+str(A),o,1,A,s)

