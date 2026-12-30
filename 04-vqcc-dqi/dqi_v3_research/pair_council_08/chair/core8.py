# SPDX-License-Identifier: Apache-2.0
"""Shared R8 fixtures and guarded local writes. All prior folders stay read-only."""
from pathlib import Path
import sys,ctypes as C,os,json,hashlib,time
import numpy as np
import psutil
HOME=Path(__file__).resolve().parents[1]
R7=HOME.parent/'pair_council_07'
R6=HOME.parent/'pair_council_06'
sys.path.insert(0,str(R6/'chair'))
from tower import COORD,ELEM,fixtures
from fixtures import pack,unpack,load,sha
from labels8 import Labels,m8,anf,CHANGE,HITS
from tail import price
sys.path.insert(0,str(R7/'neon_tower'))
from gf_gates import TowerSim
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def write(name,obj):
    assert name.isidentifier()
    expected=HOME/'receipts'/(name+'.json')
    text=json.dumps(obj,indent=2,ensure_ascii=False)+'\n'
    if os.environ.get('DQI_R8_REPLAY')=='1':
        dest=HOME/'tmp'/'replayed'
        dest.mkdir(exist_ok=True)
        (dest/expected.name).write_text(text,encoding='utf-8')
        before=read(expected);after=json.loads(text)
        for t in (before,after):assert 0<t['VERIFIED'].pop('peak_RSS_bytes')<400_000_000
        assert before==after,expected
        print("VERIFIED reproducible",name)
    else:expected.write_text(text,encoding='utf-8')
def peak():return int(psutil.Process().memory_info().peak_wset)
def fetch(name,small=False):
    key={'moments':'sha_input','direct9':'sha_h9'}[name]
    arr=np.load(R7/'tmp'/(name+'.npy'),allow_pickle=False,mmap_mode='r')
    assert arr.shape==(116993,70) and arr.dtype==np.uint16
    assert hashlib.sha256(memoryview(arr)).hexdigest()==load(R7/'receipts'/'pencil.json')[key]
    if small:return np.vstack((arr[:128],arr[102400:102540],arr[-256:]))
    return arr
def dll(name):return C.CDLL(str(HOME/'tmp'/(name+'.dll')))
def call(fn,*vs):
    fn.argtypes=[C.c_int]+[C.c_void_p]*len(vs)
    for v in vs:assert v.flags.c_contiguous
    rc=fn(len(vs[0]),*(v.ctypes.data for v in vs))
    assert rc==0,(fn,rc)
def unbits(planes,n):
    b=np.frombuffer(b''.join(v.to_bytes((n+7)//8,'little') for v in planes),dtype=np.uint8).reshape((len(planes),-1))
    return np.packbits(np.unpackbits(b,axis=1,bitorder="little")[:,:n].T,axis=1,bitorder="little")
def bits_from_bytes(a):
    assert a.dtype==np.uint8
    b=np.packbits(np.unpackbits(a,axis=1,bitorder='little'),axis=0,bitorder='little')
    return [int.from_bytes(w.tobytes(),'little') for w in b.T]
