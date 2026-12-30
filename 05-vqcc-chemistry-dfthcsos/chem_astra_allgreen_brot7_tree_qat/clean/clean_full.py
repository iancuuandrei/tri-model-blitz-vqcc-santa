# SPDX-License-Identifier: Apache-2.0
"""Run only within a fresh source extraction with its own local raw.py products."""
import os,sys,runpy,subprocess,gc,time,ctypes
from pathlib import Path
import replay
def memory():
    if os.name!='nt':return
    from ctypes import wintypes as w
    class Counter(ctypes.Structure):
        _fields_=[('size',w.DWORD),('faults',w.DWORD)]+[(s,ctypes.c_size_t) for s in ('peak','rss','q1','q2','q3','q4','q5','q6')]
    p=Counter();p.size=ctypes.sizeof(p)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(p),p.size)
    print('process_peak_bytes',p.peak,'rss',p.rss,flush=True)
    assert p.peak<2560*2**20
def main():
    variants=['45','48']
    replay.compare(['reference.npz','density.npy'])
    replay.train(variants)
    memory()
    import torch as t
    gc.collect();t.cuda.empty_cache()
    runpy.run_module('strict',run_name='__main__')
    gc.collect();t.cuda.empty_cache()
    memory()
    print('GPU reserved',t.cuda.max_memory_reserved(),flush=True)
    assert t.cuda.max_memory_reserved()<3*2**30
if __name__=='__main__':main()
