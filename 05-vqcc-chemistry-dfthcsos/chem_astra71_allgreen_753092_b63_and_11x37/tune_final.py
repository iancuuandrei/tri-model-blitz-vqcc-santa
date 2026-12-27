from explore import *
q,tags=material("submission_v3.npz")
for k in (1,):
    g=grid(q,k,7);info=json.load(open("logs/runsearch.json"))[str(k)][0];p=choose_planes(g,info['plane_seed'],130)
    for n in (10,11,12,13,14,15):
        for ex in (4,0):
            t=time.time()
            try:
                s=schedule(g,p,tags,k,71504,anchor_n=2,nfront=n,effort=16,headroom=ex)
                print(n,ex,s['info'],round(time.time()-t,2),flush=True)
            except Exception as e:print(e)
