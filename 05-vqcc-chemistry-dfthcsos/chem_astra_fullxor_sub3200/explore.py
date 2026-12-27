import numpy as np
z=dict(np.load('guarded.npz'))
print([(k,v.shape,v.dtype) for k,v in z.items()])
w=z['angle_words'].astype(int)
print('tgauge',np.unique((w>>6)^((w>>5)&1),return_counts=True))
print('edges',z['tree_edges'].tolist())
def rows(d):
    return [int.from_bytes(np.packbits((d[:,j]>>b)&1,bitorder='little').tobytes(),'little') for j in range(5) for b in range(7)]
def rel(a):
    s={};out=[]
    for i,x in enumerate(a):
        y=1<<i
        while x:
            t=x.bit_length()
            if t not in s:s[t]=x,y;break
            u,v=s[t];x^=u;y^=v
        if not x:out.append(y)
    return out
def probe(w):
    for k in range(15):
        d=w[:,5*k:5*k+5].copy()
        if k:d^=w[:,5*k-5:5*k]
        print(k,'nonzero',[len(set(col)) for col in d.T], 'zeros',np.sum(d==0,axis=0),'rank',35-len(rel(rows(d))), 'mixed-ranks',end=' ')
        for n in [4,8,16,32,64]:
            a=d[:len(d)//n*n].reshape(-1,n,5)
            mx=a^a[:,:1]^a[:1]^a[:1,:1]
            print(35-len(rel(rows(mx.reshape(-1,5)))),end=' ')
            if n==16: print([hex(a) for a in rel(rows(mx.reshape(-1,5)))],end=' ')
        print()
probe(w)
print('dead by column')
x=np.zeros((len(w),76),bool);x[:,0]=1
for i,(a,b) in enumerate(z['tree_edges']):
    print(i,(~x[:,a]).sum(),end='; ')
    x[:,b]=x[:,a] & (w[:,i]%64!=0)
    x[:,a]&=w[:,i]%64!=32
print()
