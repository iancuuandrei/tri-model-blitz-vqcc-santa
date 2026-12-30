from proof81 import *
W=(16,18,20,22,24,26,28,30,36)
NS=(1219,1346,1473,1840)
def three(x,M):
    z=x.copy()
    for i in [3,7,11]:
        for h in range(0,len(z)-i-3,M):
            z[h+i+3]=z[h+i]^z[h+i+1]^z[h+i+2]
    return z
def fixture(n,m,role,checks,mode):
    q,G,w=table(n,6,450)
    k={'lead':0,'follow':11,'tail':12}[role]
    a=q[:,k-1] if k else np.zeros_like(q[:,0])
    b=q[:,k]
    x=payload(a);y=payload(b);md=min(m,18) if role=='tail' else m
    # Freeze all but the md independent low payload directions; still clear the last three lanes.
    z=x^((y^x)&np.uint64((1<<md)-1))
    if role=='tail':z&=np.uint64((1<<18)-1)
    if checks:
        M={'47':16,'56':32,'38':8,'flat':16}[mode]
        assert M!=8
        x=three(x,M);z=three(z,M)
    a=words(x,6,(a>>6)^((a>>5)&1))
    b=words(z,6,(b>>6)^((b>>5)&1))
    if role=='tail':assert not b[:,3:].any()
    return a,b,G,md,k
def run(n):
    rows=[];start=time.monotonic()
    path=f'results/grid_{n}.csv'
    if Path(path).exists() and os.environ.get('J6_REBUILD')!='1':rows=list(csv.DictReader(open(path)))
    for m in W:
        for role,checks,mode in ([('lead',0,'38'),('lead',0,'47'),('lead',0,'56'),('follow',0,'38'),('follow',0,'47'),('follow',0,'56'),('follow',3,'flat'),('follow',3,'56'),('tail',0,'47'),('tail',0,'56'),('tail',0,'38')]):
            name=f'{n}_{m}_{role}_{checks}_{mode}'
            if any(x['id']==name for x in rows):continue
            p,q,g,md,k=fixture(n,m,role,checks,mode)
            rec,ops=build(p,q,g,mode)
            rawrank=rank((payload(p)^payload(q))&np.uint64((1<<(18 if k==12 else 36))-1),rec['M'],6)
            assert rawrank==md,(name,rawrank,md)
            assert rec['m_xor']==md+(18 if k==12 else 0)
            if k==11 and mode=='56':assert rec['evict']==0
            rec.update(id=name,m6=m,k=k,role=role,new_bits=md,low_checks=checks)
            t=f'traces/grid/{name}.kmb'
            certify_trace(rec,ops,p,q,path=t)
            rows.append(rec);csvsave(path,rows)
        print(n,m,len(rows),round(time.monotonic()-start,1),rss(),flush=True)
    save('receipts/grid_'+str(n)+'.json',dict(peak_rss=check(),n=len(rows),seconds=time.monotonic()-start))
if __name__=='__main__':
    for n in list(map(int,sys.argv[1:])) or NS:run(n)

