from synthesis import *
import traceback
def process(P,A,B,i,tag,w):
    g=Graph(P[i],A[i])
    t=time.process_time()
    u=Universe(P[i],w);base=len(set(g.v))-u.s
    best,rc=optimize(u,base,mode='rc2',secs=60)
    if not rc['certified'] or best is None:return dict(id=i,upper=base,status='incomplete',**{k:v for k,v in rc.items() if k!='upper'})
    assert len(best)<=base
    cnt=len(set(x[0] for x in best)-set(g.v))
    if len(best)<base or i in IDS:
        export_witness(u,best,'results/'+i+'_'+tag+'.txt')
    return dict(id=i,n=u.n,base=base,ref=len(A[i]),activation=cnt,best=len(best),status='optimal',time=time.process_time()-t,**rc)

def run():
    P=load();A=programs();B=programs(SCRATCH)
    mode=sys.argv[1]
    sel=IDS if 'cohort' in sys.argv else list(P)
    name='sat_'+mode+('_cohort' if 'cohort' in sys.argv else '')
    path=ROOT/f'results/{name}.jsonl'
    done=set()
    if path.exists():
        for l in path.read_text().splitlines():
            z=json.loads(l)
            if z['status']=='optimal':done.add(z['id'])
    with path.open('a',encoding='utf8') as f:
        for i in sel:
            if i in done:continue
            print('start',i,flush=True)
            try:
                g=Graph(P[i],A[i]);h=Graph(P[i],B[i])
                val=variants(i,g,h)['A2']
                if mode!='A2':
                    path2=ROOT/f'results/{i}_{mode}.pool'
                    val.update(map(int,path2.read_text().split()))
                z=process(P,A,B,i,name,val)
            except Exception:
                z=dict(id=i,status='error',detail=traceback.format_exc());print(z,flush=True)
            f.write(json.dumps(z)+'\n');f.flush()
            if z['status']=='optimal' and z['best']<z['ref']:print('candidate',z,flush=True)
if __name__=='__main__':run()
