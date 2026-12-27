"""Exact DP over all commuting whole-block linear extensions and in-block orders."""
from tables import *
def optimize_blocks(q,e):
    n=len(q)
    addr=[2**n-1]+[vec(np.arange(n)>>j&1) for j in range(11)]
    groups=[];prev={};pre=[0]*15
    for i,edge in enumerate(e):
        for x in edge:
            if x in prev and prev[x]!=i//5:pre[i//5]|=1<<prev[x]
            prev[x]=i//5
    ranks=[]
    for k in range(15):
        ws=range(k*5,k*5+5)
        dep=[(a,b) for a,b in itertools.combinations(ws,2) if set(e[a])&set(e[b])]
        c={i:[vec(q[:,i]>>j&1) for j in range(6)] for i in ws}
        options=[]
        for p in itertools.permutations(ws):
            if any(p.index(a)>p.index(b) for a,b in dep):continue
            bank=sum([c[i] for i in p],[])
            rels=[v>>12 for v in null(addr+bank)]
            options.append((p,{xor(rels[j] for j in bits(z)) for z in range(1,1<<len(rels))}))
        groups.append(options);ranks.append(30-len(rels))
    global_rank=len(span(addr+[vec(q[:,j]>>t&1) for j in range(75) for t in range(6)]))-12
    assert global_rank==sum(ranks)
    # With no dependency between distinct blocks, delta null vectors
    # are precisely the intersection of their two local kernels.
    slot_cost=np.zeros((76,76),np.int32)
    cols=np.column_stack([q&63,np.zeros(n,np.uint8)])
    pop=np.array([v.bit_count() for v in range(64)],np.uint8)
    for i in range(76):slot_cost[i]=pop[cols^cols[:,i:i+1]].sum(0)
    weight=10_000_000
    arcs={}
    def arc(a,b):
        if (a,b) not in arcs:
            pa=groups[a] if a!=-1 else [((75,)*5,set())]
            pb=groups[b]
            x=np.array([p for p,u in pa]);y=np.array([p for p,u in pb])
            dist=slot_cost[x[:,None,:],y[None,:,:]].sum(2)
            rank=np.array([[(31-(1+len(s&t)).bit_length()) if a!=-1 else ranks[b] for p,t in pb] for _,s in pa])
            arcs[a,b]=rank*weight+dist
        return arcs[a,b]
    paths={0:1};cost={(0,-1):np.zeros(1,np.int64)};back={}
    for mask in range(1<<15):
        if mask not in paths:continue
        for b in range(15):
            if (mask>>b)&1 or pre[b]&mask!=pre[b]:continue
            new=mask|1<<b
            paths[new]=paths.get(new,0)+paths[mask]
            for a in range(-1,15):
                if (mask,a) not in cost:continue
                choices=cost[mask,a][:,None]+arc(a,b)
                p=choices.argmin(axis=0);best=choices[p,np.arange(len(p))]
                idx=(new,b)
                if idx not in cost:
                    cost[idx]=best
                    back[idx]=np.stack([np.full_like(p,a),p])
                else:
                    use=best<cost[idx];cost[idx][use]=best[use]
                    back[idx][0,use]=a;back[idx][1,use]=p[use]
    full=2**15-1
    val,tail,choice=min((int(c.min()),i,int(c.argmin())) for (m,i),c in cost.items() if m==full)
    perm=[];mask=full
    while mask:
        perm[:0]=groups[tail][choice][0]
        nxt,p=back[mask,tail][:,choice]
        mask^=1<<tail;tail,choice=int(nxt),int(p)
    rr=split_rank(q[:,perm],5)
    assert sum(x[1] for x in rr)==val//weight and sum(x[1] for x in rr)>=global_rank
    assert np.array_equal(trace(q,e),trace(q[:,perm],e[perm]))
    return dict(order=perm,block_orders=paths[full],ideals=len(paths),min_total_delta_rank=val//weight,
                total_word_distance=val%weight,rank_by_loader=rr)
if __name__=="__main__":
    d={}
    for p in sorted(Path('inputs').glob('*.npz')):
        t=load(p)
        d[p.name]=optimize_blocks(t['angle_words'],t['tree_edges'])
        print(p.name,d[p.name]['min_total_delta_rank'],d[p.name]['block_orders'],flush=True)
    Path('logs/blocks.json').write_text(json.dumps(d,indent=2))
