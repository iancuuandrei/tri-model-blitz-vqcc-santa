"""Matched, fixed-weight comparisons. Uses original reference.py + dfthc_math.py."""
from synth import *
from grid import csvsave
import gc
def official_raw():
    pins=json.load(open('source_hashes.json'))
    for f in [dm.__file__,ref.__file__,ref.PACKAGED_FIXED_SHIFTS,ref.PACKAGED_FCIDUMP]:
        assert sha(f)==pins[str(f)]
    for name,val in json.load(open('cache/hashes.json')).items():assert val==sha('cache/'+name)
    raw=dict(np.load('cache/meta.npz'))
    for k in ['electrons','ecore','orbitals']:raw[k]=raw[k].item()
    raw['tei']=np.load('cache/tei.npy',mmap_mode='r')
    return raw
def official(q,e,w,o,raw):
    s,b=shifts()
    v=dm.evaluate_dfthc_angle_words(q,w,o,s,b,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    return {k:float(x) if k!='gap_in_domain' else bool(x) for k,x in v.items()}
from design import certify
BUDGETS=(450,420,380,340,310,280,250,220)
def plan(j,B):
    # groups 0:3 and 3:J, in chronological order, allocate r proportionally
    blocks=[(k,g) for k in range(2,math.ceil(75/j)) for g in (0,3) if k*j+g<75]
    tot=0;counts={}
    for k,g in blocks:
        m=3 if not g else j-3
        old=tot
        tot+=m
        counts[k,g]=int(tot*(450-B)//(75-2*j)-old*(450-B)//(75-2*j))
    widths=[min(j,75-k*j)*6-sum(counts.get((k,g),0) for g in (0,3)) for k in range(math.ceil(75/j))]
    assert sum(widths)==B and max(counts.values())<=11
    return counts,widths
def labels(m,r):
    # nested full-rank checks on the least significant bits + fixed random columns
    p=np.random.default_rng(8151+m).integers(0,1<<r,size=(m,6),dtype='u2')
    for s in range(r):
        p[s%m,s//m]=(1<<s)|(int(p[s%m,s//m])&((1<<s)-1))
    v=(np.arange(64)[:,None]>>np.arange(6))&1
    return np.bitwise_xor.reduce((v[None]*p[:,None]).astype('u2'),axis=2)
def project(q,curv,j,B):
    counts,widths=plan(j,B)
    out=q.copy()
    if B==450:return out,widths
    f=ct.CDLL(str(HERE/'chain81.dll')).project_chain
    f.argtypes=[ct.c_int]*4+[ct.c_void_p]*5;f.restype=ct.c_int
    for g,m in [(0,3),(3,j-3)]:
        starts=list(range(j+g,75,j))
        idx=np.add.outer(starts,np.arange(m))
        K=len(starts)
        rr=np.array([0]+[counts[k,g] for k in range(2,K+1)]+[0],dtype='i4')
        r=int(rr.max())
        if not r:continue
        L=np.ascontiguousarray(labels(m,r),'u2')
        old=np.ascontiguousarray(q[:,idx],'u1')
        h=np.ascontiguousarray(curv[:,idx],'f8')
        new=np.empty_like(old)
        code=f(len(q),K,m,r,*[x.ctypes.data for x in [old,h,L,rr,new]])
        assert code==0,code
        sy=np.bitwise_xor.reduce(L[np.arange(m),new&63],axis=2)
        assert not np.any((sy[:,1:]^sy[:,:-1])&((1<<rr[1:-1])-1))
        out[:,idx]=new
    return out,widths
def tests(c,ev=True):
    start=time.monotonic()
    u,w,o,e0,z=loadcase(c)
    raw=official_raw()
    s,b=shifts()
    v=dm.evaluate_dfthc_vectors(np.vstack([np.linalg.eigh(h1(u,w,o))[1].T,u]),w,o,s,b,raw,energy_upper=ref.UPPER_ENERGY)
    ec=1000*v['error_2'];assert abs(e2(u,w)-ec)<2e-8
    st=stiffness(u,w);mass=st@(u*u)
    rows=[]
    for tag,j in [('j5',5),('tree_max_followers_j6',6),('tree_stiff_prefix_j6',6),('balanced',6)]:
        e=e0 if tag=='balanced' else np.load('trees/'+c+'_'+tag+'.npy')
        if tag!='balanced':certify(e,j)
        q2=snap(u,e);v=decode(q2,e)
        val,vec=np.linalg.eigh(h1(v,w,o))
        q0=plant(np.vstack([snap(vec.T,e),q2]),e,np.zeros((len(u)+76,j),'u1'))
        assert not np.any((q0>>6)^((q0>>5)&1))
        curv=np.maximum(1e-14,np.r_[val**2,st][:,None]*(np.vstack([vec.T,u])**2@support(e).T))
        weights=support(e)@mass
        lead=weights[:2*j].sum();foll=weights[2*j:].sum()
        if tag=='j5':
            # Exercise the rejection in the original evaluator, before the large contraction.
            bad=e.copy()
            bad=np.where(bad==0,1,np.where(bad==1,0,bad))
            try:official(q0,bad,w,o,raw)
            except ValueError as ex:
                assert 'rooted at 0' in str(ex)
                save('receipts/root_'+c+'.json',{'message':str(ex)})
            else:raise AssertionError
        for B in (BUDGETS if tag in ('j5','tree_max_followers_j6') else [450]):
            q,widths=project(q0,curv,j,B)
            G=high_label((len(q)+31)//32,j)
            ph=plant(q,e,G[np.arange(len(q))//32]) if tag!='balanced' else q
            assert np.array_equal(ph&63,q&63)
            sz=np.pad(ph,((0,0),(0,(-75)%j))).reshape(len(q),-1,j)
            a=np.zeros_like(sz[:,0]);rank_in=[];rank_d=[]
            for k,bb in enumerate(sz.transpose(1,0,2)):
                d=payload(a)^payload(bb)
                rank_in.append(rank(d&np.uint64((1<<(6*min(j,75-k*j)))-1),16,j))
                rank_d.append(rank(d,16,j));a=bb
            assert rank_in==widths,(j,B,rank_in,widths)
            file=f'chem/{c}_{tag}_{B}.npz'
            np.savez(file,tree_edges=e,words=ph,canonical=q,widths=widths,G=G)
            met=official(ph,e,w,o,raw)
            e1=1000*met['error_1'];e2v=1000*met['error_2']
            packedval=e2(decode(q[76:],e),w)
            assert abs(e2v-packedval)<2.e-8,(e2v,packedval)
            passed=max(e1,e2v)<=20 and met['gap_in_domain'] and met['E_gap']>3.914898 and met['Lambda']>49 and math.isfinite(met['lambda_eff'])
            row=dict(case=c,tag=tag,J=j,B=B,actual_active=sum(rank_in),xor_rank=sum(rank_d),rank_by_loader=' '.join(map(str,rank_d)),
                new_rank=' '.join(map(str,rank_in)),continuous=ec,e1=e1,e2=e2v,extra=math.sqrt(max(0,e2v**2-ec**2)),packed_e2=packedval,
                stiff_leaders=lead,stiff_followers=foll,leader_share=lead/(lead+foll),ratio=(lead/2)/(foll/(math.ceil(75/j)-2)),
                passed=bool(passed),physical_score='inf' if not passed else 'needs_circuit',file=file,hash=sha(file),peak=rss(),**met)
            rows.append(row);csvsave('results/'+c+'_chem.csv',rows)
            print(c,tag,B,round(e1,4),round(e2v,4),sum(rank_d),rss(),round(time.monotonic()-start,1),flush=True)
    save('receipts/chem_'+c+'.json',dict(peak_rss=check(),n=len(rows),seconds=time.monotonic()-start))
if __name__=='__main__':
    for c in sys.argv[1:] or ['R11B','B28']:tests(c)
