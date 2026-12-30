# SPDX-License-Identifier: Apache-2.0
"""Shared readers for the three 4-degree windows. Reference only."""
from pathlib import Path
import sys
HERE8=Path(__file__).resolve().parent
OLD7=HERE8.parent/'free_width_arch_07'
sys.path.insert(0,str(OLD7))
from seven import *
sys.path.insert(0,str(OLD7/'chair'))
WINDOWS=(9,17,25)
def batches8(m,cohort='all',size=4096):
    assert 1<=m<=31
    for pos,v in batches6(cohort,size):
        sel=v['level']>=m+4
        w=subset(v,sel)
        A,B=rows6(w,m)
        D,Q=rows6(w,m+4)
        yield pos,v,sel,A,B,w['S'][2*m:2*m+8],D,Q

def check7():
    path=OLD7/'RESEARCH.sha256'
    assert digest(path)=='40472cb09c635c0053044eed43bd332273d8c7a220eb0548ebd4bd308c127346'
    for i,line in enumerate(path.read_text().splitlines(),1):
        h,rel=line.split(maxsplit=1);f=(OLD7/rel).resolve(strict=True)
        assert f.is_relative_to(OLD7) and f.suffix not in ('.kmx','.kmb') and digest(f)==h
    assert i==61
    assert digest(HERE8.parent/'architecture_review_07'/'evidence.json')=='498a3fb8cf61f115b27710808316a80c44aeead4fbaff5c8d20059424b51dbca'
    check6()
def rec8(k):return read(HERE8/'receipts'/(k+'.json'))
def done8(k,v,p):
    assert p['net_saving'] is None and p['build'] is False
    if '--fast' in sys.argv:return
    assert psutil.Process().memory_info().peak_wset<400000000
    dest=HERE8/'receipts'/(k+'.json')
    doc=json.dumps(dict(VERIFIED=v,PROJECTED=p),ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if '--replay' in sys.argv:assert read(dest)==json.loads(doc)
    else:dest.write_text(doc,encoding='utf-8')
    print('VERIFIED',k,digest(dest),flush=True)
