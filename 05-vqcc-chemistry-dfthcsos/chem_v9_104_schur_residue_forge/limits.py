# SPDX-License-Identifier: Apache-2.0
"""Only applied by the CPU verification commands, never on import by users."""
def cpu():
    import os,ctypes
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','RAYON_NUM_THREADS'):
        os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    if os.name=='nt':
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        fn=k.SetProcessWorkingSetSizeEx
        fn.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_uint32]
        if not fn(k.GetCurrentProcess(),1<<20,447000000,4):
            raise ctypes.WinError(ctypes.get_last_error())

