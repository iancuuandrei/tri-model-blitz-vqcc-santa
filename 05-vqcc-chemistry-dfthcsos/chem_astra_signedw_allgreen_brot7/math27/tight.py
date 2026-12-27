# SPDX-License-Identifier: Apache-2.0
"""Retune only identity offsets and the one-body rows on the late 45-copy chart."""
from refine import process
from pathlib import Path
from audit import measure
import json
if __name__=='__main__':
    rows={}
    for i,mu in enumerate((0.,.05,.025,.085)):
        k='tight45_'+str(i)
        r=process('strongedit',rounds=24,price=mu,alias=k)
        rows[k]=r
        if r['error_1']<.0199 and r['lambda_eff']<=46.95:break
    Path('tight.json').write_text(json.dumps(rows,indent=2)+'\n')
    measure('last-official',list(rows))
