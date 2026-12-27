# SPDX-License-Identifier: Apache-2.0
"""Dump from Google deserialization, binding the text to immutable bytes."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import kickmix
for name in sys.argv[1:]:
    root=Path(name)
    dest=Path(name+'.proof_inputs')
    dest.mkdir(exist_ok=True)
    words=np.load(root/'submission.npz')['angle_words']
    rec=[]
    for k in range(15):
        f=root/f'angle_k_{k}.kmb'
        circuit=kickmix.Circuit.from_file(f,format='kmb')
        normalized=str(circuit)
        out=dest/f'{k}.txt';out.write_text(normalized)
        w=words[:,k*5:k*5+5]
        table=(w*(1<<(7*np.arange(5)))).sum(axis=1).astype('<u8')
        table.tofile(dest/f'{k}.bin')
        rec.append(dict(k=k,kmb=hashlib.sha256(f.read_bytes()).hexdigest(),text=hashlib.sha256(out.read_bytes()).hexdigest(),words=hashlib.sha256(table.tobytes()).hexdigest()))
    (dest/'binding.json').write_text(json.dumps(rec,indent=2)+'\n')
