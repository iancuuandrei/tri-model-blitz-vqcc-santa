import json, sys, statistics as st; sys.path.insert(0,'tools')
from elf import *
import math
P=load_puzzles(PUZ); R=json.load(open('data/phase.json'))
def fam(lo,hi,tmin):
    out=[]
    for k,s,t,mb,xb,n,q,f,n2,q2,f2 in R:
        if lo<=mb<=hi and t>=tmin:
            p=P[k]; info=sum(math.log2(x) for x in p.targets)
            if min(x.bit_length() for x in p.targets)<lo-6: continue
            out.append((k,s,t,mb,n,n2,info/n,info/n2,f['bal']/t if 'bal' in f else 0,f2.get('bal',0)/t,sum(q[6:9])/n,sum(q[1:4])/n,sum(q[4:6])/n,p.L.bit_length()-mb,q))
    return out
def corr(a,b):
    ma,mb=st.mean(a),st.mean(b); return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)+1e-12)
for lo,hi in [(39,40.5),(49,50.5),(59,60.5)]:
    X=fam(lo,hi,24); print(f'== {lo}-{hi} bits: {len(X)} puzzles; frontier bits/op {st.mean(x[6] for x in X):.3f} clean {st.mean(x[7] for x in X):.3f}')
    print('   corr(bits/op, balanced share) %.2f | corr(bits/op, 60-90%% band) %.2f | corr(bits/op, 10-40%% band) %.2f | corr(bits/op, 40-60%% band) %.2f | corr(bits/op, targets) %.2f | corr(bits/op, L slack) %.2f'%tuple(corr([x[6] for x in X],[x[j] for x in X]) for j in (8,10,11,12,2,13)))
    X.sort(key=lambda x:-x[6])
    for x in X[:14]+X[-8:]: print('  ',x[0],f's{x[1]} t{x[2]} med {x[3]} Lslack {x[13]} | front {x[4]} clean {x[5]} | bits/op {x[6]:.2f} {x[7]:.2f} | bal {x[8]:.2f} {x[9]:.2f} |',x[14])
