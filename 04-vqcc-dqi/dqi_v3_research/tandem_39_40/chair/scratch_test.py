# SPDX-License-Identifier: Apache-2.0
import os,tempfile,mmap
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
for j in range(3):
    fd,s=tempfile.mkstemp(dir=str(Path.cwd()/'tmp'))
    try:
        try:
            if j==0:os.unlink(s)
            os.ftruncate(fd,4194304)
            if j==1:os.unlink(s)
            with mmap.mmap(fd,4194304)as buf:
                if j==2:os.unlink(s)
                buf[100]=12;assert buf[100]==12
            print(j,'ok')
        except OSError as e:print(j,e)
    finally:
        os.close(fd)
        Path(s).unlink(missing_ok=True)
