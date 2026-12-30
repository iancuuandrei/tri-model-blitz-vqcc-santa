# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys,hashlib
import kickmix as km
for name in sys.argv[1:]:
    path=Path(name)
    c=km.Circuit.from_file(path)
    out=path.with_suffix('.kmb')
    c.to_file(out,format='kmb')
    assert c==km.Circuit.from_file(out,format='kmb')
    assert path.read_bytes()!=out.read_bytes()
    print(out.name,c.num_qubits,len(c),hashlib.sha256(out.read_bytes()).hexdigest())
