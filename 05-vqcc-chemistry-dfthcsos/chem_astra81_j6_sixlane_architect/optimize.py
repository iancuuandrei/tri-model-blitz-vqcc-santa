from design import *
def improve(u,h,e,seed,constrained,steps,penalty):
    lib=ct.CDLL(str(HERE/'trees.dll'))
    f=lib.improve
    f.argtypes=[ct.c_int]+[ct.c_void_p]*4+[ct.c_int]*3+[ct.c_double]
    f.restype=None
    u,h,e=[np.ascontiguousarray(x,dtype=d) for x,d in [(u,'<f8'),(h,'<f8'),(e,'<i4')]]
    out=np.empty_like(e)
    f(len(h),u.ctypes.data,h.ctypes.data,e.ctypes.data,out.ctypes.data,steps,seed,constrained,penalty)
    if constrained: certify(out.astype('<i8'))
    return out.astype('<i8')

def run(c):
    u,w,o,e,_=loadcase(c)
    h=stiffness(u,w);mass=h@(u*u)
    f=design(mass,json.load(open('bridge.json')))
    certify(f)
    vals={}
    def add(key,t):
        sig=certify(t)
        st=support(t)@mass
        raw=e2(decode(snap(u,t),t),w)
        vals[key]=dict(raw=raw,leader=st[:12].sum(),followers=st[12:].sum(),mass=st.tolist(),root=sig)
        np.save('trees/'+c+'_'+key+'.npy',t)
        save('results/'+c+'_search.json',vals);print(c,key,round(raw,6),round(st[:12].sum(),3),round(st[12:].sum(),3),rss(),flush=True)
    add('initial',f)
    for i in range(8):
        t=improve(np.sqrt(mass)[None,:],np.ones(1),f,8181+i,1,80000,-1.)
        add('stiff'+str(i),t)
    best=min(vals,key=lambda k:vals[k]['followers'])
    np.save('trees/'+c+'_tree_stiff_prefix_j6.npy',np.load('trees/'+c+'_'+best+'.npy'))
    for i in range(8):
        t=improve(u,h,f,81003+19*i,1,14000,[0.,.00005,.00001,0.,.00003][i%5])
        add('anneal'+str(i),t)
    best=min(vals,key=lambda k:vals[k]['raw'])
    t=np.load('trees/'+c+'_'+best+'.npy')
    np.save('trees/'+c+'_winner.npy',t)
    save('receipts/search_'+c+'.json',dict(peak_rss=check()))
if __name__=='__main__':
    for c in sys.argv[1:] or ['R11B','B28']:run(c)
