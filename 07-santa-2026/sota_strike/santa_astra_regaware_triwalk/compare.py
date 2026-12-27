from seeds import *
def graph(p,prog):
    S,T,L,R=p
    v=list(S)+[None]*(R-len(S))
    d={}
    for o,i,j,k in prog:
        a,b=v[i],v[j]
        z=a+b if o=='+' else a-b if o=='-' else a*b if o=='*' else a//b
        v[k]=z;d[z]=(o,a,b)
    return d
P,B=read();D={r['id']:json.loads(r['program']) for r in rows(other)}
a=[]
for k in B:
    x,y=graph(P[k],B[k]),graph(P[k],D[k])
    if set(x)==set(y):continue
    a.append(dict(id=k,base=len(B[k]),seed=len(D[k]),diff=len(B[k])-len(D[k]),base_only=len(x.keys()-y.keys()),seed_only=len(y.keys()-x.keys()),overlap=len(x.keys()&y.keys()),total=len(x.keys()|y.keys())))
    if len(B[k])<=len(D[k]):continue
    print(k,len(B[k]),len(D[k]),'diff',len(x.keys()-y.keys()),len(y.keys()-x.keys()))
    if len(y.keys()-x.keys())<16:
        for label,g,h in [('old',x,y),('new',y,x)]:
            for t in g:
                if t not in h or not set(g[t][1:])==set(h[t][1:]):
                    print(label,t,g[t])
savecsv(here/'overlap.csv',a)
print('distinct value sets:',len(a),'overlap 90+',sum(r['overlap']>=.9*r['base'] for r in a))