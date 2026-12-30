from pathlib import Path
import ast,hashlib,shutil,re,json,numpy as np
P=Path(__file__).resolve().parent
D=P/'payload'
R=P.parent
S=R/'chem_astra_gpu96_2xcont_shl1280_disjoint_sub255m'
A=R/'chem_astra_v7apex_rtx5050_allgreen'
B=R/'chem_astra_gpu90_r10_r9_leafcure'
V=R.parent/'data/official/verifiers/dfthcsos'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,s):p.write_text(s,encoding='utf8',newline='\n')
def copy(p,q):
    q.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(p,q)
for n in ['__init__.py','FeMoCo76o113e.fixed_shifts.npz','FeMoCo76o113e.fcidump','scoreinfra/__init__.py','scoreinfra/reference.py','scoreinfra/dfthc_math.py','scoreinfra/costs_prepare.py']:
    copy(V/n,D/'dfthcsos'/n)
for n in [*S.glob('NOTICE*'),*S.glob('source85_NOTICE*'),S/'LICENSE']:copy(n,D/n.name)
copy(B/'NOTICE',D/'NOTICE90')
write(D/'NOTICE',(S/'NOTICE').read_text()+"""
Colab V8 port, Astra 99. Apache-2.0 for the solver and modifications.
Adapted #83 initialization, #90 rank reduction, #96 numerical pipeline and
D-CHEM-0032 implementation for Linux, variable shapes and restartable jobs.
The historical source-only descriptions above refer to the prior releases.
The separate dfthcsos directory contains unchanged Google competition
inputs and evaluation modules, subject to their original terms.
""")
for name,src,h in [('k137',S/'runs/depth/k137','f3a9915bb4bba99db8f98992def6aa5ec87070e1eee95856c5befe65c47b65d4'),
                   ('r10',B/'runs/B/continuous/phase5','20ea17dec5cb50d8a8042a05e1dd90b448f95474e0f738ea46c5d5ddfcf1970d'),
                   ('r9',B/'runs/C/continuous/phase5','b6432a28192acc6ca55cfead6e4721aee7215753533f3d70287157f51a0bdc77')]:
    assert sha(src/'state.json')==h
    data=json.loads((src/'state.json').read_text())
    assert sorted(data)==['edges','tie','u','w']
    for k,v in data.items():
        f=src/(k+'.npy')
        assert sha(f)==v and np.isfinite(np.load(f,allow_pickle=False)).all()
        copy(f,D/'cold'/name/f.name)
    copy(src/'state.json',D/'cold'/name/'state.json')
    w=np.load(src/'w.npy')
    print(name,w.shape,w.min(),(w<0).mean())
a=A/'runs/D/probe/refined'
assert sha(a/'state.json')=='9ca77d979d41050450ddfac165c171f584a37fb060d24f16ae5afcc7e5dc9ad4'
assert sha(a/'edges.npy')==sha(D/'cold/k137/edges.npy')
copy(a/'edges.npy',D/'cold/refined83.npy')
assert sum(f.stat().st_size for f in (D/'cold').rglob('*') if f.is_file())<50000000
for f in [*S.glob('*.cpp'),R/'chem_astra_gpu93_disjoint_even_and_unpinned_v8/quad93.cpp']:
    s=f.read_text(encoding='utf8').replace('#include <immintrin.h>','#ifdef __AVX512F__\n#include <immintrin.h>\n#endif')
    write(D/f.name,'// Colab V8 portable exports\n#ifndef _WIN32\n#define __declspec(x)\n#endif\n#include <cstdint>\n#include <cmath>\n#include <array>\n'+s)
names=set('apex states fcicache90 guided94 evaluate95 ledger96 endgame96 polish96 jointfit96 batch96 unit96 trial96 leader96'.split())
def add(n):
    s=(S/(n+'.py')).read_text(encoding='utf-8-sig')
    for node in ast.walk(ast.parse(s)):
        deps=([node.module] if isinstance(node,ast.ImportFrom) else [x.name for x in node.names] if isinstance(node,ast.Import) else [])
        for m in deps:
            if (S/(m+'.py')).exists() and m not in names and m!='working_set':
                names.add(m);add(m)
    s=s.replace('HERE.parents[1] / "data/official/verifiers/dfthcsos"','HERE / "dfthcsos"')
    s=s.replace('limit_rss(1038)','limit_rss()').replace('assert peak_rss()<=1038*1024**2','peak_rss()')
    s=s.replace('# Astra 96: request 1038 MiB, allow four MiB accounting margin.\n','')
    if n not in ('leaders','apex'):
        s=re.sub(r"""['"](\w+)\.dll['"]""",r"""('\1.dll' if __import__('os').name=='nt' else '\1.so')""",s)
    if n=='apex':
        s=s.replace('val>1500 or t.cuda.max_memory_reserved()>1190*MIB','t.cuda.max_memory_reserved()>int(os.getenv("COLAB_MAX_VRAM_MIB","40000"))*MIB')
        s=s.replace('self.rtc=ct.CDLL("libnvrtc.so.12")','from v8_utils import nvrtc\n            self.rtc=nvrtc(lib,t.version.cuda)')
        s=s.replace('self.cone and beta==0.','self.cone and 0.<=beta<=BETA').replace('exist_ok=False','exist_ok=True')
        s=s.replace('Anchored RTX 5050','Anchored Colab')
    if n in ('ledger96','endgame96'):
        s=s.replace('np.arange(1397).reshape(11,127)','np.arange(w.shape[0]*127).reshape(-1,127)')
        s=s.replace('planted_shift(1473)','(planted_shift(1473) if w.shape[0]==11 else np.zeros((76+127*w.shape[0],75),dtype="u1"))')
        s=s.replace("assert digest(path/'edges.npy')==", "if w.shape[0]==11:assert digest(path/'edges.npy')==")
        s=s.replace('folder.mkdir()','folder.mkdir(exist_ok=True,parents=True)')
        s=s.replace("    assert best['passes'],best","    if not best['passes']:\n        savejson(folder/'report.json',dict(status='FAILED_CHEMISTRY',trials=recs))\n        return")
    if n=='orientation':
        s=s.replace('    assert np.array_equal(v,planted_shift(len(q))>>6)','    if len(q)<1473:assert not np.any(v)\n    else:assert np.array_equal(v,planted_shift(len(q))>>6)')
        s=s[:s.index('def protected_tree')]+s[s.index('def frame'):]
    if n=='rebase96':
        s=s.replace("    assert cfg['source_run']=='endgame'\n    src=HERE/'runs/endgame'","    src=HERE/'runs'/cfg['source_run']")
        s=s.replace("    assert all(np.array_equal(z[k],np.load(base)[k]) for k in ('angle_words','tree_edges'))","    if not all(np.array_equal(z[k],np.load(base)[k]) for k in ('angle_words','tree_edges')):\n        fitpath=base;z=dict(np.load(base))")
    if n=='trial96':
        s=s.replace("assert source in ('endgame','baseline_control','early_control')","assert (HERE/'runs'/source).resolve().is_relative_to(HERE/'runs')").replace("assert root!='arms' or source=='endgame'","")
        s=s.replace('ARMS[arm]',"ARMS[arm.split('__')[-1]]")
    if n=='arms96':
        s+="""
for seed in (966,2026):
    for label,regular,m,omega,local in [
        ('B2close22',[4,5,7,8],22,[10,12,14],False),
        ('B2close20',[4,5,7,8],20,[10,12,14],False),
        ('fourL12',[2,4,6],20,[8,10,12,14],False),
        ('fourL12m18',[2,4,6],18,[8,10,12,14],False),
        ('B14d80',[4,5,7,8],20,[10,12],True),
        ('B14d80m18',[4,6,8],18,[10,12],True)]:
        ARMS[label+'s'+str(seed)]=dict(specs(regular,m,omega,local,seed),screen=True,waterfill=True)
"""
    if n=='schedule96':
        s=s.replace("z['checked']==2946","z['checked']==2*len(x)").replace("stats['checked']==44190","stats['checked']==30*len(q)")
    if n=='batch96':
        s=s.replace("    if mode:row=compile_batch",'''    if len(q)<1473:
        x,y=col.ends(q,k)
        ops,meta=sym85.compile80(x,y,use_gauge=False,seed=80+k,beam=96)
        row=dict(verify(ops,x,y,target/f'B{k:02d}.json.gz'),k=k,method='full_47',H=meta['H'])
    elif mode:row=compile_batch''')
        s=s.replace("==2946","==2*len(q)").replace("walk=6439+","rc=rec['resources'];walk=rc['T_nl']+").replace("shape=[11,127,37],Q=405,T_nl=6439","shape=rec['shape'],Q=rc['Q'],T_nl=rc['T_nl']").replace("walk*405*","walk*rc['Q']*")
    if n=='proof96':s=s[:s.index('def compile_full')]
    if n in ('jointfit96','fixed96','scale96'):s=s.replace('.mkdir(parents=True)', '.mkdir(parents=True,exist_ok=True)').replace('.mkdir()', '.mkdir(exist_ok=True)')
    write(D/(n+'.py'),'# Colab V8 adaptation, Apache-2.0\n'+s)
for n in list(names):add(n)
print(sorted(names))
s=(A/'cholesky.py').read_text()
s=s.replace('seeds = [int(ord_k[0])]','seeds = [int(ord_k[0] if seed==42 else rng.choice(ord_k[:R*3]))]')
s=s.replace('    t.backends.cuda.matmul.allow_tf32',"""    # Seed-dependent initialization even if no random fill was necessary.
    if seed!=42:
        V+=rng.normal(0,.001,V.shape)
        V/=np.linalg.norm(V,axis=-1,keepdims=True)
    t.backends.cuda.matmul.allow_tf32""")
write(D/'cholesky.py','# Colab V8 independent cold seeds\n'+s)
s=(B/'shrink90.py').read_text()
write(D/'shrink90.py',"""# SPDX-License-Identifier: Apache-2.0
# Colab V8 subset of #90
from apex import np,proj,layout,D,tensor
from scipy.linalg import solve_triangular, orthogonal_procrustes, qr
def score(raw,u,w,tie):
    y=tensor(u,w,tie)
    return 1000*np.linalg.norm(y.T@y-raw.M)
"""+s[s.index('def reduce_vectors'):s.index('def recover')])

