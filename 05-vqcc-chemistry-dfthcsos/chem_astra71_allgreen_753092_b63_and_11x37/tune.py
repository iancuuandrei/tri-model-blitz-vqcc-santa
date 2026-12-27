from synth import *
t=load("inputs/submission_v3.npz");ix=list(range(75));ix[2],ix[3]=3,2
q,tags=gauge(t['angle_words'][:,ix],t['tree_edges'][ix])
for k in (1,):
 g=grid(q,k,7);p=choose_planes(g,783+k,30)
 for n in (6,7,8,9,10,11,12,13,14):
    x=time.time()
    try:
        m=schedule(g,p,tags,k,71+k,headroom=0,nfront=n,effort=17);print(k,n,m['info'],time.time()-x,flush=True)
    except Exception as e: print(e)
