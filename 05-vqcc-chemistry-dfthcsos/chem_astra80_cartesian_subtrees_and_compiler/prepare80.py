# SPDX-License-Identifier: Apache-2.0
from common import *
import gc
lab=HERE.parent
a=lab/'chem_astra79_sub170ccx_and_tree_lab'
b=lab/'chem_neon77_hybrid_38_47_allgreen'
c=lab/'chem_astra_v6apex_rtx5050_allgreen'
v5=lab/'chem_astra_v5apex_rtx5050_allgreen'
v4=lab/'chem_astra_v4apex_rtx5050_allgreen'
for d in ['cache','inputs','chem','proof','results']:Path(d).mkdir(exist_ok=True)
pins={}
def pin(f,dest=None):
    pins[str(f)]=sha(f)
    if dest is not None:
        shutil.copyfile(f,dest)
        assert sha(dest)==pins[str(f)]
for f in [dm.__file__,ref.__file__,ref.check_fcidump(),ref.PACKAGED_FIXED_SHIFTS,OFFICIAL/'scoreinfra/costs_prepare.py',OFFICIAL/'verify.py',OFFICIAL/'scoreinfra/circuits.py',a/'common.py',a/'synth.py',a/'planes.cpp',a/'quad.py',b/'compiler47_77.py',b/'hybrid77.cpp',b/'compiler38_77.py',b/'kmb77.py',c/'schedule.py',c/'physics.py']:pin(f)
for case,p,n in [('R11B',v5,'submission_11_127_37.npz'),('B28',v4,'submission_28_63_24_tight.npz')]:
    pin(p/n,'inputs/'+case+'_ref.npz')
    pin(a/'trees'/(case+'_tree_max_followers.npy'),'inputs/'+case+'_tree.npy')
    z=p/'runs'/case/'continuous/gap_corrected'
    pin(z/'state.json')
    data={}
    for key,v in json.loads((z/'state.json').read_text()).items():
        f=z/(key+'.npy');pin(f);assert pins[str(f)]==v
        data[key]=np.load(f,allow_pickle=False)
    assert np.array_equal(data['tie'].ravel(),np.arange(len(data['u'])))
    np.savez('inputs/'+case+'.npz',**data)
for ext in ['npz','widths.json']:
    pin(c/('submission_11_127_42_f11_strict11.'+ext),'inputs/strict.'+ext)
assert sha('inputs/strict.npz')==json.load(open('inputs/strict.widths.json'))['sha256']
save('source_hashes.json',pins)
print('loading raw',check(),flush=True)
raw=ref.load_reference(ref.check_fcidump());s,beta=shifts()
np.save('cache/tei.npy',raw['tei'])
np.savez('cache/meta.npz',**{k:v for k,v in raw.items() if k!='tei'})
np.save('cache/base.npy',raw['h1_thc']-0.5*raw['electrons']*s+beta*np.eye(N))
m=np.empty((len(I),len(I)))
for r,(i,j) in enumerate(zip(I,J)):m[r]=raw['tei'][i,j,I,J]*sc[r]*sc
del raw
gc.collect()
for i in range(len(I)):
    m[i]+=.5*(pack(s)[i]*pack(np.eye(N))+pack(np.eye(N))[i]*pack(s))
np.save('cache/M.npy',m)
del m
h={p.name:sha(p) for p in Path('cache').glob('*.np*')}
for key in ['tei.npy','M.npy','base.npy']:assert h[key]==json.load(open(a/'cache/hashes.json'))[key]
save('cache/hashes.json',h)
save('results/prepare.json',dict(peak=check(),pins=len(pins),cache=h))
