"""Verify serialized KMB delivered on stdin, avoiding slow WSL path reads."""
import sys
import os
import hashlib
import json
from pathlib import Path
src=sys.stdin.buffer.read()
digest=hashlib.sha256(src).hexdigest()
print('Received',len(src),'bytes',digest,flush=True)
import kickmix as km
import ctypes
# This anonymous descriptor exists only in RAM for the duration of this process.
memfd=ctypes.CDLL(None,use_errno=True).memfd_create
memfd.argtypes=[ctypes.c_char_p,ctypes.c_uint]
memfd.restype=ctypes.c_int
fd=memfd(b'dqi-native-input',1)
if fd<0:
    raise OSError(ctypes.get_errno(),'memfd_create')
with os.fdopen(fd,'w+b') as f:
    f.write(src)
    del src
    f.flush()
    c=km.Circuit.from_file('/proc/self/fd/'+str(fd),format='kmb')
print('Native parse',digest,c.num_qubits,c.operation_statistics(),flush=True)
from verify import verify
from evidence import stress
e=stress(c)
print(e,flush=True)
Path('structured.json').write_text(json.dumps(e,indent=2)+'\n')
r=verify(None,batch=1024,jobs=2,loaded=(c,digest))
Path('stream.verify.json').write_text(json.dumps(r,indent=2)+'\n')
print(r,flush=True)

