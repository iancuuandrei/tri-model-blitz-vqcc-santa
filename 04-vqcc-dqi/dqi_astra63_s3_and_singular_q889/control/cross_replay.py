# SPDX-License-Identifier: Apache-2.0
"""Replay every failed native draw batch on both binaries with original seeds.
Run with one extracted source tree as cwd, after setting up scope.sh.
Each argument is the absolute receipt directory for one compiled variant.
No original circuit enters generation. This program is a diagnostic only."""
import json,sys,os
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import replay11
def rows():
    for path in sys.argv[1:]:
        for f in sorted(Path(path).glob('engine-?.json')):
            r=json.loads(f.read_text())
            for b in r.get('failed_batches',[]):
                for lane in b['value']+b['phase']:
                    yield r['circuit_sha256'],r['salt'],b['index'],lane
replay11.cases=rows
assert len(list(rows()))>=2
out=Path('receipts/cross')
out.mkdir(exist_ok=True)
replay11.run(Path('dqi.kmb'),out)
