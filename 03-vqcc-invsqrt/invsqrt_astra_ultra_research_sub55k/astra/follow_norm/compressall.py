from compressed import *
from make_p39 import descriptors
def withall(data):
    extra=[]
    for i in range(17):
        extra.append((100+i,[],[([i],[],descriptors(net,[(j,[i],[])])[0])for j,net in enumerate(data['nets'])]))
    return Search(dict(spec=data['spec']+extra))
def run(test,h):
    A=test.aid.copy()
    for i in range(9,1,-1):
        K=[s for s in range(2,i+1) if (P[s]&h).bit_count()%2]
        if K==[i]:continue
        F={str(j):P[j]^(P[min(K)]if j in K else 0)for j in range(2,i+1)if not K or j!=min(K)}
        target=F.pop(str(i))
        z=test.check(F,A,target)
        print(h,i,'pay',([v for v in z if v.startswith('cc')] or 'free') if z else None,flush=True)
        if z and i in (4,6):print(z)
if __name__=='__main__':run(withall(json.load(open('pair4x.json'))),1020)
