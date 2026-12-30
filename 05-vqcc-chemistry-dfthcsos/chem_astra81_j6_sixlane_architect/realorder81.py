"""One physical permutation, no projected parities. Extension of #79's disjoint-four method."""
from passes81 import *
from chemistry81 import official_raw,official,loadcase
import itertools,collections
def assign(n,M,W,d,seed):
    block=lambda i:max(0,1+(i-76)//W)
    groups=[list(range(76))]+[list(range(a,a+W)) for a in range(76,n,W)]
    slots=[list(range(x,x+4)) for i in range(0,n,M) for x in [i+3,i+7,i+11] if x+3<n]
    inside=[[] for g in groups];cross=[]
    for x in slots:
        if block(x[0])==block(x[-1]):inside[block(x[0])].append(x)
        else:cross.append(x)
    rng=random.Random(seed)
    memo={}
    def quads(a,b,c,e):
        if (a,b,c,e) in memo:return memo[a,b,c,e]
        buckets=collections.defaultdict(list)
        for i in groups[a]:
            for j in groups[b]:
                if i<j:buckets[d[i]^d[j]].append((i,j))
        v=[(i,j,k,l) for k in groups[c] for l in groups[e] if k<l for i,j in buckets.get(d[k]^d[l],()) if j<k]
        memo[a,b,c,e]=v
        return v
    for b,g in enumerate(groups):
        if len(quads(b,b,b,b))<len(inside[b]):return
    for rep in range(12):
        avail=set(range(n));out=np.full(n,-1,'i4')
        for s in cross:
            v=quads(*map(block,s));rng.shuffle(v)
            ch=next((x for x in v if avail.issuperset(x)),None)
            if ch is None:break
            avail.difference_update(ch);out[s]=ch
        else:
            for b,g in enumerate(groups):
                cand=[x for x in quads(b,b,b,b) if avail.issuperset(x)]
                if len(cand)<len(inside[b]):break
                for it in range(80):
                    rng.shuffle(cand)
                    free=set(g)&avail;take=[]
                    for x in cand:
                        if free.issuperset(x):
                            take.append(x);free.difference_update(x)
                            if len(take)==len(inside[b]):break
                    if len(take)==len(inside[b]):break
                if len(take)!=len(inside[b]):break
                for s,t in zip(inside[b],take):out[s]=t
                left=[x for x in g if out[x]<0]
                out[left]=sorted(free)
            else:
                assert sorted(out)==list(range(n)) and all(block(i)==block(j) for i,j in enumerate(out))
                assert not np.bitwise_xor.reduce(np.asarray(d)[out[np.asarray(slots)]],axis=1).any()
                return out
def run():
    raw=official_raw();records=[];miss=[]
    for n,W,c in [(1473,127,'R11B'),(1840,63,'B28')]:
        u,w,o,*_=loadcase(c)
        e=np.load('trees/'+c+'_tree_max_followers_j6.npy')
        for B,M in [(220,16),(250,32),(220,32)]:
            q,G,width=table(n,6,B)
            p=q.reshape(n,-1)[:,:75]
            for k in range(11,1,-1):
                d=list(map(int,payload(q[:,k-1])^payload(q[:,k])))
                z=assign(n,M,W,d,8156)
                if z is None:continue
                g=G[np.arange(n)//32]
                orig=plant(p[ z ],e,g)
                assert np.array_equal(orig&63,p[z]&63)
                perm=np.pad(orig,((0,0),(0,3))).reshape(n,-1,6)
                bidx=(z[76:]-76).reshape(-1,W)%W
                wp=w[np.arange(len(w))[:,None],bidx]
                met=official(orig,e,wp,o,raw)
                refrow=next(t for t in csv.DictReader(open(f'results/{c}_chem.csv')) if t['B']==str(B) and t['tag']=='tree_max_followers_j6')
                for t in ('error_1','error_2','lambda_eff'):assert abs(met[t]-float(refrow[t]))<1.e-9
                path=f'traces/permutation/{n}_{B}_{M}'
                Path('traces/permutation').mkdir(exist_ok=True)
                np.save(path+'.npy',z)
                for mode in ('flat','56','47'):
                    x,y=perm[:,k-1],perm[:,k]
                    rec,ops=build(x,y,G,mode)
                    certify_trace(rec,ops,x,y,path=path+'_'+mode+'.kmb',independent=True)
                    r0,_=build(q[:,k-1],q[:,k],G,mode)
                    rec.update(B=B,k=k,order_M=M,base_ccx=r0['ccx'],order=path+'.npy',order_sha=sha(path+'.npy'),e1_mHa=met['error_1']*1000,e2_mHa=met['error_2']*1000)
                    records.append(rec);csvsave('results/permutation.csv',records)
                    print(n,B,M,k,width[k],mode,r0['ccx'],rec['ccx'],rss(),flush=True)
                break
            else:
                miss.append([n,B,M]);print('miss',n,B,M,flush=True)
    save('receipts/order.json',dict(peak_rss=check(),n=len(records),miss=miss))
if __name__=='__main__':run()
