from explore import *
def main():
    q,tags=material("submission_v3.npz")
    logs=Path('logs/runsearch.json')
    result={}
    for k in [*range(1,15),0]:
        g=grid(q,k,7)
        start=time.time()
        for j in range(5):
            seed=71105+97*k+j
            p=choose_planes(g,seed,130)
            if len(p)==96:break
        print('planes',k,seed,len(p),round(time.time()-start,1),flush=True)
        choices=[]
        for i in range(4 if k else 1):
            kwargs=dict(seed=71493+11*k+i,anchor_n=(2,3,3,4)[i] if k else 9,nfront=(13,14,12,15)[i],effort=16 if k else 15)
            try:
                s=schedule(g,p,tags,k,**kwargs)
                u=s["info"]
                cost=u['writes']+u['low']+u['high']
                choices.append(dict(kwargs=kwargs,ccx=cost,details=u,plane_seed=seed))
                print('candidate',k,i,cost,u,round(time.time()-start,1),flush=True)
                if cost<=275:break
            except ValueError as ex:print('fail',ex,flush=True)
        result[str(k)]=sorted(choices,key=lambda z:z['ccx'])
        logs.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
