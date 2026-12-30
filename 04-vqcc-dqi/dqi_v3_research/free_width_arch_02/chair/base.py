# SPDX-License-Identifier: Apache-2.0
"""Local utilities. The original round and all fixtures remain read-only."""
from pathlib import Path
import sys,math,psutil,json,hashlib,collections,csv,io,importlib.util
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared import *
def prior(tag):
    spec=importlib.util.spec_from_file_location('history_'+tag,OLD/tag/'check.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
def extras():
    _,x=prior('neon_cuts').make_long_jump_and_low_weight_witnesses()
    z=np.vstack((directed(),x.T.astype(np.uint16)))
    assert z.shape==(664,70)
    return z
def write(name,verified,projected):
    assert name.isidentifier() and projected['build'] is False
    if '--fast' in sys.argv:return
    file=ROUND/'receipts'/(name+'.json')
    verified['peak_RSS_bytes']=psutil.Process().memory_info().peak_wset
    doc=json.dumps(dict(VERIFIED=verified,PROJECTED=projected),ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if '--replay' in sys.argv:
        a,b=read(file),json.loads(doc)
        for obj in (a,b):assert 0<obj['VERIFIED'].pop('peak_RSS_bytes')<400_000_000
        assert a==b,name
        print('VERIFIED reproducible',name)
    else:file.write_text(doc,encoding='utf-8')
def eq(a,b):assert a.shape==b.shape and np.array_equal(a,b),(a.shape,b.shape)
def first(x):
    if not len(x):return np.zeros(x.shape[1],np.int32)
    return np.where(x.any(axis=0),np.argmax(x!=0,axis=0),len(x))
def groups(val):
    for k in np.unique(val):
        sel=val==k
        yield int(k),slice(None) if sel.all() else sel
def pieces(a,size=2048):
    for i in range(0,len(a),size):yield i,a[i:i+size].T.astype(np.int32)
def blank(n,w):return np.zeros((n,w),np.int32)
def cut(x,n):
    if len(x)>=n:return x[:n]
    return np.vstack((x,blank(n-len(x),x.shape[1])))
def small(src):
    return np.vstack((src[::137][:700],src[-14:])) if '--fast' in sys.argv else src
def fingerprint(x):return sha(x.T.astype('<u2'))
