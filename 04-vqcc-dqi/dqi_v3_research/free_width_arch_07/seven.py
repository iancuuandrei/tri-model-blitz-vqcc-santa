# SPDX-License-Identifier: Apache-2.0
"""Shared readers for the controlled 7 -> 9 problem. No fixture generation in prior rounds."""
from pathlib import Path
import sys
HERE7=Path(__file__).resolve().parent
OLD6=HERE7.parent/'free_width_arch_06'
sys.path.insert(0,str(OLD6))
from six import *
sys.path.insert(0,str(OLD6/'chair'))
def batches7(cohort='all',size=4096):
    for pos,v in batches6(cohort,size):
        sel=v['level']>=9
        w=subset(v,sel)
        A,B=rows6(w,7)
        D,Q=rows6(w,9)
        yield pos,v,sel,A,B,w['S'][14:18],D,Q

def check6():
    path=OLD6/'RESEARCH.sha256'
    assert digest(path)=='0f5899c4ac307bcd3dbf7cef64edb3031946cee422fb17430b319b172823450a'
    for i,line in enumerate(path.read_text().splitlines(),1):
        h,rel=line.split(maxsplit=1);f=(OLD6/rel).resolve(strict=True)
        assert f.is_relative_to(OLD6) and f.suffix not in ('.kmx','.kmb') and digest(f)==h
    assert i==62
    assert sha(data6())==rec6('tape')['VERIFIED']['hash']
def rec7(k):return read(HERE7/'receipts'/(k+'.json'))
def done7(k,v,p):
    assert p['net_saving'] is None and p['build'] is False
    if '--fast' in sys.argv:return
    assert psutil.Process().memory_info().peak_wset<400000000
    dest=HERE7/'receipts'/(k+'.json')
    doc=json.dumps(dict(VERIFIED=v,PROJECTED=p),ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if '--replay' in sys.argv:assert read(dest)==json.loads(doc)
    else:dest.write_text(doc,encoding='utf-8')
    print('VERIFIED',k,digest(dest),flush=True)
