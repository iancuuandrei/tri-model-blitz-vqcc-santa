# SPDX-License-Identifier: Apache-2.0
import guard143 as g
import ctypes as ct
def refresh():
    # Current process only. Apply after numerical and native imports.
    assert g._K32.SetProcessWorkingSetSizeEx(g._HPROC,ct.c_size_t(1024*1024),ct.c_size_t(218000000),ct.c_ulong(4))
    minimum=ct.c_size_t()
    maximum=ct.c_size_t()
    flags=ct.c_ulong()
    assert g._K32.GetProcessWorkingSetSizeEx(g._HPROC,ct.byref(minimum),ct.byref(maximum),ct.byref(flags))
    assert maximum.value<=218010000 and flags.value & 4
    return maximum.value


