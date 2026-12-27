from synth import *
for name in ('submission_v3.npz','submission_28_63_24_j5_rank426.npz'):
 t=load(Path('inputs')/name);q=t['angle_words'];L=9 if len(q)==1840 else 7
 if L==7:
    ix=list(range(75));ix[2],ix[3]=3,2
    q,tags=gauge(q[:,ix],t['tree_edges'][ix])
    print('gauge rank',len(span(tags)))
 else:tags=[]
 for k in (1,0,2):
    start=time.time();g=grid(q,k,L);p=choose_planes(g,177+k,12 if L==7 else 1);print(name,k,len(p),time.time()-start)
    m=schedule(g,p,tags,k,71+k,verbose=True)
    print(m['info'],time.time()-start)

