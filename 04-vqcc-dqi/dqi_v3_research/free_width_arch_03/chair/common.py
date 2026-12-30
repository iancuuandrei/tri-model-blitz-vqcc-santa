# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from joint import *
def rec3(k):return read(HERE3/'receipts'/(k+'.json'))
def done3(k,verified,projected):
    assert projected['build'] is False and projected['net_saving'] is None
    if '--fast' in sys.argv:return
    peak=psutil.Process().memory_info().peak_wset
    assert peak<400_000_000
    dest=HERE3/'receipts'/(k+'.json')
    doc=json.dumps(dict(VERIFIED=verified,PROJECTED=projected),ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if '--replay' in sys.argv:assert read(dest)==json.loads(doc)
    else:dest.write_text(doc,encoding='utf-8')
    print('VERIFIED',k,'peak',peak,digest(dest),flush=True)
def homogeneous(n,m=1):return np.ones((m,n),np.int32)
def sh(x,n):return np.vstack((blank(n,x.shape[1]),x))
def add_to(x,y):
    assert len(x)>=len(y)
    x[:len(y)]^=y
    return x
def Hs(*names):
    return {name:hashlib.sha256() for name in names}
def hexes(group):return {k:h.hexdigest() for k,h in group.items()}
