"""One physical order per pass. The three emitters consume exactly the same adjacent words."""
from proof81 import *
SHAPES={1219:(9,127,45),1346:(10,127,43),1473:(11,127,37),1840:(28,63,24)}
MODES=('47','56','38')
def control(n,j):
    z=np.load('inputs/'+('B28_ref' if n==1840 else 'R11B_ref')+'.npz')
    e=z['tree_edges'];q=z['angle_words']
    assert len(q)==n
    G=high_label((n+31)//32,j)
    w=plant(q,e,G[np.arange(n)//32])
    x=np.pad(w,((0,0),(0,(-75)%j))).reshape(n,-1,j)
    return x,G,[min(j,75-k*j)*6 for k in range(x.shape[1])]
def do(n,j,B):
    folder=f'traces/{n}_{j}_{B}'
    path=f'results/pass_{n}_{j}_{B}.csv'
    if Path(path).exists() and os.environ.get('J6_REBUILD')!='1':
        rows=list(csv.DictReader(open(path)))
        if len(rows)==len(MODES)*math.ceil(75/j) and sum(int(v['selected']) for v in rows)==math.ceil(75/j):return
    q,G,w=control(n,j) if B=='control' else table(n,j,B)
    assert q.shape==(n,math.ceil(75/j),j)
    if j==6:assert not q[:,-1,3:].any()
    start=time.monotonic();details=[];total=0
    for k in range(q.shape[1]):
        p=q[:,k-1] if k else np.zeros_like(q[:,0]);b=q[:,k]
        low_mask=np.uint64((1<<(6*min(j,75-k*j)))-1)
        m=rank((payload(p)^payload(b))&low_mask,16,j)
        if B!='control':assert m==w[k],(n,j,k,B,m,w[k])
        key=(10**6,);win=None
        for mode in MODES:
            rec,ops=build(p,b,G,mode)
            rec.update(B=B,k=k,new_bits=m,selected=0)
            raw=kmb77.encode_kmb(ops,11,7,j)
            rec.update(inspect_raw(raw,p,b,rec))
            rec['trace']=''
            details.append(rec)
            sort=(rec['ccx'],rec['nq'],rec['ops'])
            if sort<key:
                key=sort;win=rec;best=raw
        total+=win['ccx'];win['selected']=1
        f=Path(folder)/f'angle_k_{k}.kmb'
        f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(best)
        win['trace']=f.as_posix()
    csvsave(path,details)
    print(n,j,B,total,rss(),round(time.monotonic()-start,1),flush=True)
def run(n,mask='both'):
    for B in (['control'] if n in [1473,1840] else [])+list(BUDGETS):
        for j in [5,6]:
            if mask=='both' or str(j)==mask:do(n,j,B)
    save('receipts/passes_'+str(n)+'_'+mask+'.json',dict(peak_rss=check()))
if __name__=='__main__':
    for n in sys.argv[1:] or SHAPES:run(int(n))

