# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Restrict *this process* only, before numerical imports. Also use small batches."""
import os,ctypes
if os.name=='nt':
    from ctypes import wintypes as w
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    setws=k.SetProcessWorkingSetSizeEx;setws.argtypes=[w.HANDLE,ctypes.c_size_t,ctypes.c_size_t,w.DWORD]
    setws.restype=w.BOOL
    assert setws(ctypes.c_void_p(-1),1024**2,424*1024**2,4),ctypes.get_last_error()
    f=k.GetProcessWorkingSetSizeEx
    f.argtypes=[w.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(w.DWORD)]
    mn=ctypes.c_size_t();mx=ctypes.c_size_t();flags=w.DWORD()
    assert f(ctypes.c_void_p(-1),ctypes.byref(mn),ctypes.byref(mx),ctypes.byref(flags))
    assert mx.value<=450000000 and flags.value&4,(mx.value,flags.value)
