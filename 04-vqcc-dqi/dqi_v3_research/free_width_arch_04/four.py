# SPDX-License-Identifier: Apache-2.0
"""Shared readers for the joint three-step transfer. No writes on import."""
from pathlib import Path
import sys
HERE4=Path(__file__).resolve().parent
OLD3=HERE4.parent/'free_width_arch_03'
sys.path.insert(0,str(OLD3))
sys.path.insert(0,str(OLD3/'chair'))
from common import *
from gauge_tree import ag
from direct3 import direct,transition,ratio
COHORTS={'weighted':slice(0,102400),'historical':slice(102400,102414),'directed':slice(102414,103078),'all':slice(None)}
def fixture(m):
    assert m in (18,28)
    a=np.load(HERE4/'tmp'/('site'+str(m)+'.npy'),allow_pickle=False,mmap_mode='r')
    assert a.shape==(103078,40) and a.dtype==np.uint16
    return a
def views(x):
    # All polynomials in ascending order at z=0. Only (a,b,T,active) are
    # available at the right boundary. All other fields are reference data.
    return dict(active=x[0]!=0,a=x[1:9],b=x[9:15],T=x[15:17],Y=x[17:19],
                d0=x[19:21],H=x[21:27],u=x[27:30],f2=x[30:32],f3=x[32:34],
                d1=x[34:38],f1=x[38:40])
def batches4(m,cohort='all',size=4096):
    for pos,x in pieces(fixture(m)[COHORTS[cohort]],size):yield pos,views(x)
def project4(T_both,q=889):
    return whole3(85962+T_both,q)
def room4(q=889,goal=300):
    return budget3(q,goal)-85962
def rec4(k):return read(HERE4/'receipts'/(k+'.json'))
def done4(k,v,p):
    assert p['net_saving'] is None and p['build'] is False
    if '--fast' in sys.argv:return
    assert psutil.Process().memory_info().peak_wset<400_000_000
    dest=HERE4/'receipts'/(k+'.json')
    doc=json.dumps(dict(VERIFIED=v,PROJECTED=p),ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if '--replay' in sys.argv:assert read(dest)==json.loads(doc)
    else:dest.write_text(doc,encoding='utf-8')
    print('VERIFIED',k,digest(dest),flush=True)
