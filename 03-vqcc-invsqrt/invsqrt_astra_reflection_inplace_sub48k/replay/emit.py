# SPDX-License-Identifier: Apache-2.0
"""Folded reflection, phase router, builds and exact row statistics."""
from compact import *
from collections import Counter
import itertools
from build import subshift
def rnet():
    centers=[2,6,24,0,25]
    masks=[(1,4),(0,8),(1,14),(1,3),(1,1)]
    for k in range(11):
        for i in range(26):
            pos=i
            for center,(inv,mask) in zip(centers,masks):
                if ((k&mask).bit_count()^inv)&1:pos=(center-pos)%26
            assert (pos+5)%26==(i+k)%26
    return centers,masks

def parity(K,mask):
    return sum(a for i,a in enumerate(K) if mask>>i&1)

def router(c,Y,K,ref=False):
    c.mark='shift'
    if ref:
        # The same circuit in a different factorization of all unconditional swaps.
        for j,k in enumerate(K):
            step=1<<j
            for start in range(math.gcd(step,26)):
                for t in range(1,26//math.gcd(step,26)):c.swap(k,Y[start],Y[(start+t*step)%26])
        # Static offset for the actual readout below.
        for i in range(1,26):
            a=Y[0];b=Y[(-5*i)%26]
            c.xor(a,b);c.xor(b,a);c.xor(a,b)
    else:
        centers,masks=rnet()
        for center,(inv,mask) in zip(centers,masks):
            ctrl=parity(K,mask)^inv
            p=next(x for x in bits(ctrl) if x>1)
            c.xor(ctrl^p,p)
            for i in range(26):
                j=(center-i)%26
                if i<j:c.swap(p,Y[i],Y[j])
            c.xor(ctrl^p,p)
    record(c,'shifted quotient',offset=5,W=Y,K=K)
    c.mark='emit'
    for i in range(10,26):c.angles([0]*i+[Y[(i-5)%26]])
    # x=1 is the only k=10 input where a one in the top lane might
    # wrap by a full turn. All ten products are kept explicitly here.
    for i in range(10):
        w=Y[(i-5)%26]
        k0,k1,k2,k3=K
        layer=len(c.layers)
        used=[]
        def prod(x,y):
            q=c.take(1)[0];used.append(q)
            c.tmp_and(x,y,q)
            return q
        def either(x,y):return prod(1^x,1^y)^1
        if i==0:gt=either(either(k0,k1),k2^k3)
        if i==1:gt=either(k1,k2^k3)
        if i==2:gt=either(prod(k0,k1),k2^k3)
        if i==3:gt=k2^k3
        if i==4:gt=k3^prod(k2,either(k0,k1))
        if i==5:gt=k3^prod(k2,k1)
        if i==6:gt=k3^prod(k2,prod(k1,k0))
        if i==7:gt=k3
        if i==8:gt=prod(k3,k1^k0)
        if i==9:gt=prod(k3,k1)
        top=prod(gt,w)
        c.xor(top,w)
        c.angles([0]*i+[w]+[0]*25+[top])
        local(c,layer)
        c.drop(used)

def reflect(c,D,f,mode,shift):
    c.mark='reflect'
    x=c.x
    for s,t in zip(x[10:],D[1:]):c.xor(s,t);c.xor(t,s)
    for t in x[:10]:c.xor(1,t)
    frac=c.take(f)
    # S=1+2[v>=256]+(2 or 4)[v>=384]. Code S/32 for n<2^21.
    # Negative one-ulp bias borrows from the integer correction above.
    assert mode in (3,5) and shift in (0,-1)
    big=D[-1]^1
    t=x[9]^x[8]^1
    u=x[9]^x[7]^1
    if shift==-1:
        for i in range(f-5):c.xor(1,frac[i])
        for i in range(f-5,f):c.xor(1^big,frac[i])
        # At n<2^21 the stored fraction must be S*2^(f-5)-1.
        t0=frac[f-4];t1=frac[f-3]
        c.xor(1^big,t0);c.xor(1^big,t1)
        c.tmp_and(big,t,t0)
        c.tmp_and(t0,u,t1)
        if mode==5:c.xor(t1,t0)
        c.xor(1^big,t0);c.xor(1^big,t1)
        carry=big
    else:
        c.xor(big,frac[f-5])
        c.tmp_and(big,t,frac[f-4])
        c.tmp_and(frac[f-4],u,frac[f-3])
        if mode==5:c.xor(frac[f-3],frac[f-4])
        carry=1
    record(c,'correction',D=D[1:],frac=frac,complement=x[:10],empty=x[10:])
    c.add([0]*11,x[:11],carry)
    # On a copied high word, successive carry bits become the new sums.
    # A conditional phase erases each one while the predecessor is live.
    for j in range(10,22):
        a=D[j-9]
        b=(-1536**2>>j)&1
        if j<21:
            c.tmp_and(a^b,x[j]^b,x[j+1])
            c.xor(b,x[j+1])
        c.xor(a^b,x[j])
    return frac+x

def divide(c,q,D,a,h,g,l,lo):
    c.mark='divide'
    R=lo+q[:-1]+c.take(1)
    c.xor(1,R[-1])
    sh=h+g+a-22
    record(c,'division input',D=D[1:],R=R)
    subshift(c,R,D,sh+1,1)
    subshift(c,R,D,sh,1)
    Y=[]
    for j in range(l):
        s=R.pop()
        c.xor(1,s)
        Y.insert(0,s)
        record(c,f'divide {j+1}',D=D[1:],R=R,Y=Y)
        if j+1<l:subshift(c,R,D,sh-j-1,s)
    Y+=c.take(1)
    c.xor(1,Y[-1])
    return Y

def compile_circuit(Q,spec,ref=False):
    a,f,h,g,l,mode,shift,dd,rm,dm=spec
    assert a==9 and dd==rm==dm==0 and l==25 and h+g==22+f
    c=Compact(Q)
    record(c,'input',x=c.x)
    K=norm(c)
    D=[1]+c.take(12)
    work=reflect(c,D,f,mode,shift)
    c.mark='root'
    q=[1]
    record(c,'root input',D=D[1:],R=work)
    for j in range(h):
        s=work.pop()
        b=s^1
        if j<h-1:subshift(c,work,[1,s,b]+q,2*(8-j)+f,b)
        c.xor(1,s)
        q.insert(0,s)
        record(c,f'root {j+1}',D=D[1:],R=work,q=q[:-1])
    Y=divide(c,q,D,a,h,g,l,work)
    router(c,Y,K,ref)
    return c

def price(c,fit):
    d=c.stats()
    d.update(charge=fit['charge'],margin=fit['margin'],expected_score=d['Q']*(d['toffoli']+fit['charge']))
    return d

def save(c,fit,stem):
    c.dump(stem+'.kmx',fit['angles'])
    Path(stem+'.tsv').write_text(angles(fit['angles']))
    stats=price(c,fit)
    for row in c.rows:
        label,f,r=c.layers[row['layer']]
        for side,op in [('forward',f),('undo',r)]:
            weight=1;t=0
            for gate,v,m in op.ops:
                if gate=='PUSH_CONDITION':weight*=.5
                if gate=='POP_CONDITION':weight*=2
                t+=weight*(gate in ('CCX','CSWAP','CCZ'))
            row[side]=t
    Path(stem+'.json').write_text(json.dumps(dict(**stats,fit=fit,events=c.events,rows=c.rows),indent=2))
    print(stem,stats,flush=True)
def main():
    variants={}
    best=None
    for f in sorted(Path('.').glob('n9_*_33.json')):
        fit=json.loads(f.read_text())
        if fit['margin']<=0:continue
        spec=fit['spec']
        if spec[5] not in(3,5) or spec[6] not in (-1,0):continue
        for Q in range(47,54):
            try:c=compile_circuit(Q,spec)
            except AssertionError as e:
                if not str(e).startswith('('):raise
                print('failed',Q,f.name,e);continue
            val=price(c,fit)
            variants[f.stem+'_'+str(Q)]=val
            print(f.stem,Q,val['toffoli'],round(val['expected_score'],3),flush=True)
            if not best or val['expected_score']<best[0]:best=val['expected_score'],c,fit
    Path('price.json').write_text(json.dumps(variants,indent=2))
    _,c,fit=best
    save(c,fit,'invsqrt')
    compile_circuit(c.Q,fit['spec'],True).dump('route_control.kmx',fit['angles'])
if __name__=='__main__':main()

