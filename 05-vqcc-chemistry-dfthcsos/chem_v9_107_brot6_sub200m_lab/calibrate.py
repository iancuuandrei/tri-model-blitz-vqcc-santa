# SPDX-License-Identifier: Apache-2.0
from lab import *
import struct
# Only static opcode counts from four synthetic seven-bit samples.
# No loader implementation imports or external tables.
rows=[]
for file in sorted((ROOT.parent/'chem_v9_103_dynamic38_compiler'/'verified_samples').glob('*_r30_*.kmb')):
    buf=file.read_bytes()
    version,q,nb,nreg,n=struct.unpack_from('<4IQ',buf,16)
    assert version==2
    pos=104
    while pos<len(buf):
        section,size=struct.unpack_from('<QQ',buf,pos)
        pos+=16
        if section==1:
            op=buf[pos:pos+size]
            assert len(op)==n and set(op)<={17,33,49,80,128,144,160}
            A=int(file.name[1:5]);cc=op.count(49)
            model=(A+7)//8-9+4+105+3
            rows.append(dict(file=file.name,hash=sha(file),q=q,ccx=cc,model=model,delta=cc-model))
            break
        pos+=size
log(rows);save('calibration.json',dict(anchors=rows,peak_bytes=peak()))

