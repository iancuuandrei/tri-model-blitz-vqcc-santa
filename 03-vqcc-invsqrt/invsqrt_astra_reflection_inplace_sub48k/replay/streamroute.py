# SPDX-License-Identifier: Apache-2.0
from emit import rnet,parity,bits,record,Emit,idx
from functools import lru_cache
from itertools import permutations
def need(i):return [3,2,3,1,3,2,3,1,2,2][i] if i<10 else 0
def reach():
    centers,masks=rnet()
    rows={}
    for j,c in enumerate(centers):
        for a in range(26):
            b=(c-a)%26
            if a>=b:continue
            u={a,b}
            for h in centers[j+1:]:u|={(h-r)%26 for r in u}
            rows[j,a,b]=u
    return rows
@lru_cache(None)
def schedule(free,thermometer=False):
    row=reach()
    def score(walk):
        pos={v:j for j,v in enumerate(walk)}
        hist={}
        for key,front in row.items():
            ranks=[pos[x] for x in front]
            hist[key]=(min(ranks),max(ranks))
        slots=[free-(int((5+a)%26<10) if thermometer else need((5+a)%26)) for a in walk]
        chosen=set()
        for key,(a,b) in sorted(hist.items(),key=lambda z:(z[1][1],-z[1][0])):
            if min(slots[a:b+1])<=0:continue
            for i in range(a,b+1):slots[i]-=1
            chosen.add(key)
        return len(chosen),hist,chosen,walk
    trials=(score([(p+d*(j//2+1 if j&1 else -j//2))%26 for j in range(26)]) for p in range(26) for d in (1,-1))
    return max(trials,key=lambda t:t[0])
def stream(c,Y,K,ref=False):
    count,hist,chosen,walk=schedule(len(c.free),hasattr(c,"thresholds"))
    record(c,'streamed rotation plan',held=count,walk=' '.join(map(str,walk)))
    c.mark='shift'
    f,r=c.layer()
    c.mark='emit'
    e,_=c.layer()
    temp={}
    centers,masks=rnet()
    def swap(key,undo):
        j,a,b=key
        x,y=Y[a],Y[b]
        inv,mask=masks[j]
        ctrl=parity(K,mask)^inv
        if key in chosen:
            if not undo:
                t=c.take(1)[0]
                f.ccx(ctrl,x^y,t)
                f.cx(t,x);f.cx(t,y)
                temp[key]=t
            else:
                t=temp.pop(key)
                f.cx(t,x);f.cx(t,y)
                f.cz(ctrl,x^y,c.hmr(f,t))
                c.drop([t])
        elif ref:
            f.cx(x,y)
            f.ccx(ctrl,y,x)
            f.cx(x,y)
        else:
            p=next(x for x in bits(ctrl) if x>1)
            f.cx(ctrl^p,p)
            f.gate('CSWAP',p,x,y)
            f.cx(ctrl^p,p)
    def emit(w,i):
        if i>=10:
            f.ops.append(('ROT',(idx(w),),i))
            return
        k0,k1,k2,k3=K
        vals=[]
        def prod(x,y):
            t=c.take(1)[0]
            vals.append((x,y,t))
            f.ccx(x,y,t)
            return t
        def either(x,y):return prod(1^x,1^y)^1
        if hasattr(c,'thresholds'):
            gt=c.thresholds[i]
        else:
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
        f.cx(top,w)
        f.ops.append(('ROT',(idx(w),),i));f.ops.append(('ROT',(idx(top),),i+26))
        f.cx(top,w)
        for x,y,t in reversed(vals):
            f.cz(x,y,c.hmr(f,t));c.drop([t])
    for step,v in enumerate(walk):
        for key,(a,b) in hist.items():
            if a==step:swap(key,False)
        emit(Y[v],(v+5)%26)
        for key,(a,b) in reversed(hist.items()):
            if b==step:swap(key,True)
    assert not temp
    c.rot.extend(range(36))
