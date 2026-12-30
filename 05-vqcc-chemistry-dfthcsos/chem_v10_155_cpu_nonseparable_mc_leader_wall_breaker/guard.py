# SPDX-License-Identifier: Apache-2.0
import os,sys,ctypes as ct
for k in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS'.split(): os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
assert sys.flags.dont_write_bytecode and __debug__
cap=226000000
h=ct.c_void_p(-1)
dll=ct.WinDLL("kernel32",use_last_error=True)
assert dll.SetProcessWorkingSetSizeEx(h,ct.c_size_t(1048576),ct.c_size_t(cap),4),ct.get_last_error()
def peak():
    v=(ct.c_size_t*11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(h,v,ct.sizeof(v))
    assert 0<v[1]<=240000000
    return int(v[1])
import atexit,json,hashlib,io,zipfile
from pathlib import Path
here=Path(__file__).resolve().parent
assert Path.cwd().resolve()==here
os.environ['TMP']=os.environ['TEMP']=str(here)
base=here.parent
official=base.parent/'data/official/verifiers'
kmroot=base.parent.parent/'00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/_km'
prev=base/'chem_v10_148_certify_144_255m_allgreen'
src=prev/'src'
zpath=prev/'release/best.zip'
sys.path[:0]=[str(kmroot),str(official),str(src)]
def sha(data):
    return hashlib.sha256(data).hexdigest()
def save(name,data):
    p=Path(name)
    assert p.resolve().is_relative_to(here)
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
def finish():
    assert not any(x.split('.')[0] in ('torch','cupy','cuda') for x in sys.modules)
    r={'command':sys.argv,'peak_RSS_bytes':peak(),'hard_max_bytes_requested':cap}
    print(r,flush=True)
    with open('rss.jsonl','a',encoding='utf8') as f:f.write(json.dumps(r)+'\n')
atexit.register(finish)
assert sha(zpath.read_bytes())=='a8f13645d39f68d8d6ed7f0a90e0c00762c923272acabcabf00d90827cef0166'
assert sha((kmroot/'kickmix.cp313-win_amd64.pyd').read_bytes())=='cf84657d91fb53d7558872ac64969dd5ad88d0bf7fdd8ae5f7e00b8c95fdf4cc'
assert sha((official/'dfthcsos/scoreinfra/circuits.py').read_bytes())=='fc027b52fdcebe14404f403a089122485d097ed65d03e6d989623d620b1ab68c'
import numpy as np
def words():
    with zipfile.ZipFile(zpath) as z, np.load(io.BytesIO(z.read('submission.npz')),allow_pickle=False) as d:
        return d['angle_words']
def raw(k):
    with zipfile.ZipFile(zpath) as z:return z.read(f'angle_k_{k}.kmb')
def plan(k):
    b=(src/f'inputs/b{k}.jsonl').read_bytes()
    item=json.loads((src/'pins.json').read_text())['loaders'][k]
    assert sha(b)==item['schedule'] and sha(raw(k))==item['sha256']
    return [json.loads(x) for x in b.splitlines()]
def endpoints(k,A=1473):
    w=words()[:A]
    return (w[:,k*5-5:k*5] if k else np.zeros_like(w[:,:5])),w[:,k*5:k*5+5]
def each(m):
    while m:
        yield (m&-m).bit_length()-1
        m&=m-1
def dot(m,vec):
    z=0
    for i in each(m):z^=vec[i]
    return z
def pack(x):
    return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')
def linear(vec):
    d={}
    for i,x in enumerate(vec):
        v=1<<i
        while x:
            j=x.bit_length()-1
            if j not in d:
                d[j]=x,v
                break
            a,b=d[j]
            x^=a;v^=b
    return d
def reduce_vec(x,d):
    v=0
    while x:
        j=x.bit_length()-1
        if j not in d:return None
        a,b=d[j];x^=a;v^=b
    return v
def rank(vec):return len(linear(vec))

