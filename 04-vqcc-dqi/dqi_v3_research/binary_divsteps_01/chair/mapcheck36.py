# SPDX-License-Identifier: Apache-2.0
"""Check WSL file semantics using a single temporary buffer inside this tree."""
import os,mmap,tempfile,pathlib
assert os.environ['CUDA_VISIBLE_DEVICES']==''
parent=pathlib.Path(os.environ['TMPDIR']).resolve()
assert str(parent).startswith('/mnt/d/tri-model-blitz/') and parent.name=='tmp'
print('workspace scratch',parent)
for i in [False]:
    name=None
    try:
        try:
            fd=os.open(str(parent),os.O_TMPFILE|os.O_RDWR|os.O_CLOEXEC,0o600)
        except OSError as e:
            print('O_TMPFILE',e)
            fd,name=tempfile.mkstemp(dir=parent)
        try:
            if i and name:
                try:os.unlink(name);name=None
                except OSError as e:print('early unlink',e)
            os.ftruncate(fd,4194304)
            buf=mmap.mmap(fd,4194304)
            buf[42]=55
            os.close(fd);fd=-1
            if name:
                try:os.unlink(name);name=None
                except OSError as e:print('late unlink',e)
            for j in range(0,4194304,4096):buf[j]=(j>>12)&255
            buf.flush()
            assert all(buf[j]==(j>>12)&255 for j in range(0,4194304,4096))
            print('mapping',i,buf[42])
            buf.close()
        finally:
            if fd>=0:os.close(fd)
    except OSError as e:print('failure',e)
    finally:
        if name:os.unlink(name)
