from portfolio import *
P,B=read()
k='scored_0051'
S,T,L,R=P[k]
v=list(S)+[0]*(48-len(S))
u={}; order={}; d={}
for i,(o,a,b,c) in enumerate(B[k]):
    x,y=v[a],v[b]
    z=x+y if o=='+' else x-y if o=='-' else x*y if o=='*' else x//y
    v[c]=z
    if z in d:
        print(i, "dup",z,'at',order[z],'uses',u.get(z), 'recipe',d[z],o,x,y)
        continue
    for p in set([x,y]): u.setdefault(p,[]).append(i)
    order[z]=i
    d[z]=(x,o,y)
live=set();cost={}
for z in reversed(d):
    i=order[z]; live.discard(z); cost[i]=len(live)+1
    x,o,y=d[z]
    live.update((x,y))
print('peak',[i for i in cost if cost[i]==49])
for z,(x,o,y) in d.items():
    i=order[z]
    print('%3d %2d %s %18d = %3d %s %3d   '%(i,cost[i],'*' if z in T else ' ',z,order.get(x,-1),o,order.get(y,-2)),u.get(z,[]))
