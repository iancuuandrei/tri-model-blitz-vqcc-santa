"""Search all commuting permutations inside each five-rotation window.
Dynamic programming minimizes sum of exact delta ranks, breaking ties by
the Hamming distance of the six-bit tables, then lexicographic order."""
from synth import *
from packet import emit
from audit import parse,check,endpoints
def optimize(q,e):
    n=len(q)
    addr=[2**n-1]+[vec(np.arange(n)>>j&1) for j in range(11)]
    old={():([0]*30,[],0,0,())}
    widths=[]
    for k in range(15):
        ws=list(range(5*k,5*k+5))
        pairs=[(i,j) for i,j in itertools.combinations(ws,2) if set(e[i])&set(e[j])]
        groups={};cols={j:[vec(q[:,j]>>t&1) for t in range(6)] for j in ws}
        for perm in itertools.permutations(ws):
            if any(perm.index(i)>perm.index(j) for i,j in pairs):continue
            bank=sum([cols[j] for j in perm],[])
            # Candidate dependencies must be in the kernel of the new bank
            # modulo address, because all global dependencies split by batch.
            rels=[r>>12 for r in null(addr+bank)]
            winner=None
            for oldbank,last,rank,dist,trace in old.values():
                dif=len(rels)+len(last)-len(span(rels+last))
                key=(rank+30-dif,dist+sum((x^y).bit_count() for x,y in zip(oldbank,bank)),trace+perm)
                if winner is None or key<winner:winner=key
            groups[perm]=(bank,rels,*winner)
        widths.append(len(groups));old=groups
    best=min(v[2:] for v in old.values())
    ix=list(best[2])
    if not np.allclose(trace_check(q,e,ix),trace_check(q,e,list(range(75))),rtol=0,atol=1e-14):raise ValueError
    return dict(order=ix,rank=best[0],distance=best[1],widths=widths)
def trace_check(q,e,ix):return trace(q[:,ix],e[ix])
def apply(path,method,k,order=None):
    t=load(path)
    q=t['angle_words'];L=7 if len(q)==1473 else 9
    if order is not None:q=q[:,order]
    seed=7100+k+L*17
    g=grid(q,k,L)
    p=choose_planes(g,seed,1 if L==9 else 10)
    s=schedule(g,p,[],k,seed,nfront=36 if L==9 else 13,effort=12,anchor_n=9)
    raw=emit(s)
    r=check(*parse(raw),endpoints(q,k),True)
    info=s['info'];info["selector"]=r['ccx']-info['writes']-info['high']-info['low']
    assert info['selector']==(21 if L==9 else 0)
    return dict(k=k,**r,**info,sha256=hashlib.sha256(raw).hexdigest(),seed=seed,layout=L+1),raw
def main():
    out={};plan={}
    for path in sorted(Path('inputs').glob('*.npz'),key=lambda p:'rank426' not in p.name):
        t=load(path);q=t['angle_words'];e=t['tree_edges']
        info=optimize(q,e)
        if sum(v[1] for v in split_rank(q,5))!=sum(v[1] for v in split_rank(q[:,info['order']],5)):print('SAVINGS',info['rank'])
        assert sum(v[1] for v in split_rank(q[:,info['order']],5))==info['rank']
        plan[path.name]=info;print(path.name,info['rank'],flush=True)
        Path('logs/rotation_dp.json').write_text(json.dumps(plan,indent=2))
    for path in sorted(Path('inputs').glob('*.npz'),key=lambda p:'rank426' not in p.name):
        for method in (['raw','rank_dp'] if 'rank426' in path.name else ['raw']):
            key=path.name+'-'+method
            order=None if method=='raw' else plan[path.name]['order']
            ledger=[]
            out[key]=ledger
            for k in range(15):
                record,_=apply(path,method,k,order);ledger.append(record)
                print(key,k,record["ccx"],flush=True)
                Path('logs/bench.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
