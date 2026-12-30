# SPDX-License-Identifier: Apache-2.0
"""Serialize the memory-heavy CPU side against independent archive readers."""
import os,ctypes as ct,atexit
def acquire():
    if os.environ.get('ASTRA90_CPU_LEASE'):return
    k=ct.WinDLL('kernel32',use_last_error=True)
    k.CreateMutexW.restype=ct.c_void_p
    h=ct.c_void_p(k.CreateMutexW(None,False,'Local\\ChemAstra90CPU_1227'))
    assert h and k.WaitForSingleObject(h,0xffffffff) in (0,128)
    os.environ['ASTRA90_CPU_LEASE']=str(os.getpid())
    def release():
        k.ReleaseMutex(h)
        k.CloseHandle(h)
    atexit.register(release)

