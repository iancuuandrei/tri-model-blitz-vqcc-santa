# SPDX-License-Identifier: Apache-2.0
"""Validate the disk tier on an ordinary Python allocation without importing the verifier."""
import ctypes
lib=ctypes.CDLL(None)
lib.malloc.argtypes=(ctypes.c_size_t,)
lib.malloc.restype=ctypes.c_void_p
lib.free.argtypes=(ctypes.c_void_p,)
p=lib.malloc(2**31)
assert p
for line in open('/proc/self/maps'):
    pair=line.split()[0].split('-')
    if int(pair[0],16)<=p<int(pair[1],16):
        print('Workspace large allocation',line,flush=True)
        assert '/tmp/scratch/' in line
        break
else:raise AssertionError
for i in [0,2**30,2**31-1]:
    cell=ctypes.c_uint8.from_address(p+i)
    cell.value=199
    assert cell.value==199
lib.free(p)
print('Mapped storage probe complete')

