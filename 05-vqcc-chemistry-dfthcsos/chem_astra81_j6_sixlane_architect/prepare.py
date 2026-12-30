from common import *
import gc
from scipy.optimize import linear_sum_assignment
import heapq
v5=HERE.parent/'chem_astra_v5apex_rtx5050_allgreen'
v4=HERE.parent/'chem_astra_v4apex_rtx5050_allgreen'
for d in ['cache','inputs','trees','tests','results','circuits']:Path(d).mkdir(exist_ok=True)
pins={str(p):sha(p) for p in (ref.check_fcidump(),ref.PACKAGED_FIXED_SHIFTS,dm.__file__,ref.__file__,OFFICIAL/'scoreinfra/costs_prepare.py',OFFICIAL/'verify.py',OFFICIAL/'scoreinfra/circuits.py')}
assert sha(dm.__file__)=='ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8'
def copy(f,to):
    pins[str(f)]=sha(f)
    shutil.copyfile(f,to)
    assert sha(to)==pins[str(f)]
for f,name in [(v5/'submission_11_127_37.npz','R11B_ref'),(v4/'submission_28_63_24_tight.npz','B28_ref')]:
    copy(f,'inputs/'+name+'.npz')
for case in ['R11B','B28']:
    p=(v4 if case=='B28' else v5)/'runs'/case
    z=p/'continuous/gap_corrected'
    pins[str(z/'state.json')]=sha(z/'state.json')
    d={}
    for key,s in json.loads((z/'state.json').read_text()).items():
        f=z/(key+'.npy')
        assert sha(f)==s
        pins[str(f)]=s
        d[key]=np.load(f,allow_pickle=False)
    assert np.array_equal(d['tie'].ravel(),np.arange(len(d['u'])))
    print(case,[(k,v.shape) for k,v in d.items()],np.linalg.norm(d['u'],axis=1).min())
    if case!='B28':
        for name,tag in [('balanced','cluster'),('skew','skew')]:
            f=p/'probe'/tag/'edges.npy'
            pins[str(f)]=sha(f)
            d[name]=np.load(f)
    else:
        d['balanced']=np.load('inputs/B28_ref.npz')['tree_edges']
        # A #74-like skew is generated separately from this checkpoint.
        d['skew']=np.empty((0,2),dtype=np.int64)
    np.savez('inputs/'+case+'.npz',**d)
old=HERE.parent/'chem_astra79_sub170ccx_and_tree_lab'
for case in ['R11B','B28']:copy(old/'trees'/(case+'_tree_max_followers.npy'),'trees/'+case+'_j5.npy')
save('source_hashes.json',pins)
print('loading official FCIDUMP',flush=True)
raw=ref.load_reference(ref.check_fcidump())
s,b=shifts()
np.save('cache/tei.npy',raw['tei'])
np.savez('cache/meta.npz',**{k:v for k,v in raw.items() if k!='tei'})
np.save('cache/base.npy',raw['h1_thc']-0.5*raw['electrons']*s+b*np.eye(N))
m=np.empty((len(I),len(I)))
for r,(i,j) in enumerate(zip(I,J)):m[r]=raw['tei'][i,j,I,J]*sc[r]*sc
del raw
gc.collect()
m+=.5*(np.outer(pack(s),pack(np.eye(N)))+np.outer(pack(np.eye(N)),pack(s)))
np.save('cache/M.npy',m)
del m
save('cache/hashes.json',{p.name:sha(p) for p in Path('cache').glob('*.np*')})
for case in ['R11B','B28']:
    u,w,o,e,_=loadcase(case)
    h=stiffness(u,w)
    print(case,'continuous',e2(u,w),'balanced',e2(decode(snap(u,e),e),w),'h',np.percentile(h,[0,50,95,100]),'hshare',np.cumsum(np.sort(h)[::-1])[[1,9,49,99,499]]/sum(h),flush=True)
check()
save('receipts/prepare.json',dict(peak_rss=check()))
