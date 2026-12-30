# SPDX-License-Identifier: Apache-2.0
import guard143,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,'src')
import kmb77
z=zipfile.ZipFile(sys.argv[1])
p=Path("src/inputs/lower.npz")
p.write_bytes(z.read("submission.npz"))
print(hashlib.sha256(p.read_bytes()).hexdigest())
w=np.load(p)["angle_words"]
print(w.shape,w.dtype,hashlib.sha256(w.tobytes()).hexdigest())
nq,nb,ops=kmb77.decode_kmb(z.read("angle_k_0.kmb"))
from itertools import groupby
print([(x,len(list(g))) for x,g in groupby(''.join('w' if o[3]<46 else 's' for o in ops if o[0]=='CCX'))][:40])
print(''.join('w' if o[3]<46 else 's' for o in ops if o[0]=='CCX'))
import lock144

