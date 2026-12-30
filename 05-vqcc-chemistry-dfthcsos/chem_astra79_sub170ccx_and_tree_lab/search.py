from common import *
from full_colors import design,test
import heapq
from v5_skew import skew_tree
def huffman(masses):
    pq=[(v,i) for i,v in enumerate(masses)]
    heapq.heapify(pq)
    edges=[]
    while len(pq)>1:
        a,p=heapq.heappop(pq);b,q=heapq.heappop(pq)
        p,q=sorted([p,q])
        edges.append([p,q])
        heapq.heappush(pq,(a+b,p))
    return np.array(edges[::-1])
def improve(u,h,e,seed,constrained,steps,penalty):
    lib=ct.CDLL(str(HERE/'trees.dll'))
    f=lib.improve
    f.argtypes=[ct.c_int]+[ct.c_void_p]*4+[ct.c_int]*3+[ct.c_double]
    f.restype=None
    u,h,e=[np.ascontiguousarray(x,dtype=d) for x,d in [(u,'<f8'),(h,'<f8'),(e,'<i4')]]
    out=np.empty_like(e)
    f(len(h),u.ctypes.data,h.ctypes.data,e.ctypes.data,out.ctypes.data,steps,seed,constrained,penalty)
    if constrained: assert test(out).all()
    return out.astype('<i8')
def metrics(u,w,h,e):
    sd=h[:,None]*(u**2@support(e).T)
    th=angles(u,e)
    d=th/step-np.rint(th/step)
    costs=sd.sum(0).reshape(15,5).sum(1)
    return dict(raw_mHa=e2(decode(snap(u,e),e),w),
        expected_local_mHa=2000*step*np.sqrt(sd.sum()/12),
        observed_local_mHa=2000*step*np.sqrt((sd*d*d).sum()),depth=int(support(e).sum(0).max()),
        stiffness=costs.tolist(),safe=int(test(e).sum()),leader3_to_rest=costs[:3].mean()/costs[3:].mean())
def run(case,steps=11000,repeats=5):
    u,w,o,e,z=loadcase(case)
    h=stiffness(u,w)
    if not z.size:z=skew_tree(u,w,e)
    masses=h@(u*u)
    f=design(masses)
    hf=huffman(masses)
    start=time.monotonic()
    res={}
    def add(name,t):
        res[name]=metrics(u,w,h,t)
        np.save('trees/'+case+'_'+name+'.npy',t)
        print(case,name,round(res[name]['raw_mHa'],4),round(res[name]['observed_local_mHa'],4),res[name]['safe'],round(time.monotonic()-start,1),rss(),flush=True)
        save('results/'+case+'_search.json',res)
    for name,t in zip(['balanced','skew','huffman','safe_start'],[e,z,hf,f]):add(name,t)
    for i in range(repeats):
        for safe in [0,1]:
            init=f if safe else [z,hf,e][i%3]
            t=improve(u,h,init,79003+19*i+safe,safe,steps,[0.,.00005,.00001,0.,.00003][i%5])
            add(('safe' if safe else 'min')+str(i),t)
    for pref,out in [('safe','max_followers'),('min','min_q')]:
        k=min([n for n in res if n.startswith(pref)],key=lambda n:res[n]['raw_mHa'])
        t=np.load('trees/'+case+'_'+k+'.npy')
        np.save('trees/'+case+'_tree_'+out+'.npy',t)
        if case=='R11B':np.save('tree_'+out+'.npy',t)
        print(case,pref,k,res[k],flush=True)
    check()
if __name__=='__main__':
    for c in sys.argv[1:] or ['R11B','B28','R11','R14']:run(c)
