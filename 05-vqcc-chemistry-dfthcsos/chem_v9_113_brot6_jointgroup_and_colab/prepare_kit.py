# SPDX-License-Identifier: Apache-2.0
"""Create the portable source tree from read-only wave artifacts."""
import hashlib,shutil,json
from pathlib import Path
w=Path(__file__).parent.resolve()
def lab(n):return next(w.parent.glob(f'chem_v9_{n}_*'))
target=w/'colab_v9_sub200m'
origin=lab(110)/'colab_v9_turbo'
target.mkdir(exist_ok=True)
pins={}
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def copy(path,rel=None):
    dst=target/(rel or path.name)
    dst.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(path,dst)
    pins[dst.relative_to(target).as_posix()]=[path.relative_to(w.parent).as_posix(),sha(path)]
for f in origin.rglob('*'):
    if f.is_file() and f.suffix not in ['.dll','.so','.pyc'] and f.name not in ['SHA256SUMS.txt','build.sh','README.md']:
        copy(f,f.relative_to(origin))
for name in 'v9_lock topology discrete followers coupled codes native orientation continuation recover table'.split():
    copy(lab(106)/(name+'.py'))
for name in ('NOTICE101','trellis96.cpp','raw_replay.json'):
    copy(lab(106)/name)
for tag in ['margin','compressed']:
    f=lab(106)/'exports'/('15_95_29_'+tag+'.npz')
    copy(f,'checks/'+f.name)
for tag in ['26_63_20','16_95_26','24_63_20']:
    f=lab(109)/('tuned' if tag=='24_63_20' else 'seeds_sub200')/(tag+'.npz')
    copy(f,'checkpoints/'+f.name)
for name in ('15_95_29','24_63_24'):
    assert sha(target/'checkpoints'/(name+'.npz'))==sha(lab(105)/'checkpoints'/(name+'.npz'))
for tree in ['T167_archived','T167_refined','T212_refined','T212_native']:
    folder=next(w.parent.glob('chem_astra_gpu101_*'))/'runs'/tree
    assert sha(folder/'edges.npy')==json.loads((folder/'state.json').read_text())['edges']
    copy(folder/'edges.npy','trees/'+tree+'.npy')
def patch(name,*pairs):
    p=target/(name+'.py')
    z=p.read_text(encoding='utf8')
    for a,b in pairs:
        assert a in z,(name,a)
        z=z.replace(a,b)
    p.write_text('# Modified for #113 portable execution. SPDX-License-Identifier: Apache-2.0\n'+z,encoding='utf8',newline='\n')
patch('codes',("('trellis96.dll')","('trellis96.dll' if os.name=='nt' else 'trellis96.so')"))
patch('common',('import numpy as np','import numpy as np\nfrom types import SimpleNamespace'),('def density(','''def reconstruct_u_vectors(turns,edges):
    q=np.asarray(turns,dtype=float)*np.pi
    u=np.zeros((len(q),len(edges)+1))
    u[:,0]=1.
    for j,(a,b) in enumerate(edges):
        u[:,b]=u[:,a]*np.sin(q[:,j])
        u[:,a]*=np.cos(q[:,j])
    return u
dm=SimpleNamespace(lambda_h2=lambda_h2,reconstruct_u_vectors=reconstruct_u_vectors)
def density('''))
patch('coupled',('np, dm, ref, json','np, dm, json'))
patch('topology',("ROOT.parent/'chem_v9_105_gpu_lm_shape_strike'/'checkpoints'","ROOT/'checkpoints'"),
 ("""    meta=json.loads(file.with_suffix('.json').read_text())
    assert sha(file)==meta['sha256']""","""    if shape not in (15,24):raise ValueError('legacy lock requires 15 or 24')"""),
 ("""        path=A/'runs'/name/'edges.npy'
        assert sha(path)==json.loads((path.parent/'state.json').read_text())['edges']""","""        path=ROOT/'trees'/(name+'.npy')"""))
patch('v9_lock',('            assert peak()<850000000','            # Colab has its own host memory budget.'),('    zero=clock()',"""    (ROOT/'runs').mkdir(exist_ok=True)
    zero=clock()"""))
patch('discrete',('            if peak()>845000000:raise MemoryError()','            # Colab runner reports peak RSS via common.log.'))
patch('recover',('        if peak()>=850000000:raise MemoryError()','        # Colab runner reports peak RSS via common.log.'),("np.load('M.npy'","np.load(ROOT/'M.npy'"))
patch('followers',("np.load(Path('checks')/base)","np.load(ROOT/'checks'/base)"))
patch('native',('self.rtc=ct.CDLL("libnvrtc.so.12")','''major=t.version.cuda.split('.')[0]
            choices=[f'libnvrtc.so.{major}','libnvrtc.so']
            for folder in (lib.parent.parent/'nvidia/cuda_nvrtc/lib',lib.parent.parent/'nvidia/cu13/lib',Path('/usr/local/cuda/lib64')):
                choices.extend(str(f) for f in folder.glob('libnvrtc.so*'))
            for name in choices:
                try:
                    self.rtc=ct.CDLL(name)
                    break
                except OSError:pass
            else:raise RuntimeError('Install NVRTC matching the PyTorch CUDA major version')'''))
patch('turbo',('default=3000','default=4000'),('code={f.name:sha(f) for f in ROOT.glob(\'*.py\')}','code={f.name:sha(f) for f in [*ROOT.glob(\'*.py\'),*ROOT.glob(\'*.cpp\')]}'),
 ("a.out=a.out.resolve()","a.out=a.out.resolve()"))
patch('test_cpu',('iters==3000','iters==4000'))
(target/'UPSTREAM.json').write_text(json.dumps(pins,indent=2,sort_keys=True)+'\n',newline='\n')
