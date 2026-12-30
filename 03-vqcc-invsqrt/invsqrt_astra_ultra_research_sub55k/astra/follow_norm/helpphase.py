from helpmix import *
from random import Random
def sparse_linear(terms,target,tries=80):
    r=Random(550)
    best=None
    for _ in range(tries):
        v=list(terms)
        r.shuffle(v)
        z=system(list(map(terms.get,v)))[1](target)
        if z is None:return
        z=sorted(v[i] for i in z)
        if best is None or len(z)<len(best):best=z
    return best
def helper(d,masks,late=((4,),())):
    result={}
    info={}
    for target,j in [('a8',9),('b7',8),('hm',8)]:
        weights={'':1023,'1':P[1],**fl(j)}
        vals={}
        h=0
        for p in (0,1):
            net=d['nets'][p]
            v=model(net)
            for i,z in enumerate(v[:11]):
                if target=='a8':z=partial(z,p,late,net)
                vals['x'+str(2*i+p)]=z<<(120*p)
            for i in (2,6,7,8):
                t='ab'[p]+str(i)
                y=auxval(d,i,p)
                if target=='a8':
                    if t in ('a2','b6'):continue
                    if t=='a6':y ^= v[8]^v[15]
                elif i>=8 or (i==7 and target=='hm'):continue
                vals[t]=y<<(120*p)
            mask=masks[p]
            if target=='a8':mask &= ~sum(1<<j for j in late[p])
            h^=combo(v[11:],mask)<<(120*p)
        vals['hm']=h
        q=vals.pop(target)
        terms={((k+'*'if k else '')+l): a&(lift(w)|(lift(w)<<120)) for k,w in weights.items() for l,a in vals.items()}
        z=sparse_linear(terms,q)
        if not z:return
        result[target]=z
    return result
def main():
    d=json.load(open('pair4x.json'))
    for b in [(5,6,7),()]:
        late=((4,),b)
        a=solvehelp(d,0,late)
        c=solvehelp(d,1,late)
        z=sorted((a[k].bit_count()+c[k].bit_count(),k,a[k],c[k]) for k in a.keys()&c.keys())
        print('result',len(a),len(c),len(z),z[:5])
        seen=set()
        for _,k,x,y in z:
            if (x,y) in seen:continue
            seen.add((x,y))
            terms=helper(d,(x,y),late)
            if terms:
                print(x,y,terms)
                save('helper_plan.json',dict(steps=late,masks=(x,y),terms=terms));return
if __name__=='__main__':main()

