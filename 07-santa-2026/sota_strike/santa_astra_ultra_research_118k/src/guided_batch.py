from guided import *
# One bounded whole-program query per row. Records are appended only to this
# run's private JSONL. A timeout is a measurement gap, never an infeasibility.
def run():
    mode,start,stop,secs,run_id=sys.argv[1:6]; start=int(start);stop=int(stop);secs=float(secs)
    P=load();A=programs();B=programs(SCRATCH)
    file=ROOT/f'results/{run_id}.jsonl'
    done=set()
    if file.exists():done={json.loads(l)['id'] for l in file.read_text().splitlines()}
    with file.open('a',encoding='utf8') as f:
        for i in list(P)[start-1:stop]:
            if i in done:continue
            g=Graph(P[i],A[i]);h=Graph(P[i],B[i])
            w=variants(i,g,h)['A2']
            if mode!='A2':
                w.update(map(int,(ROOT/f'results/{i}_{mode}.pool').read_text().split()))
            u=Universe(P[i],w);upper=len(set(g.v))-u.s
            best,rec=solve_limited(u,upper,timeout=secs,prune=1)
            if best:export_witness(u,best,f'results/{i}_{run_id}.txt')
            rec.update(id=i,A=len(A[i]),distinct_A=upper)
            if best is not None or rec['status']=='unresolved':print(rec,flush=True)
            f.write(json.dumps(rec)+'\n');f.flush()
if __name__=='__main__':run()
