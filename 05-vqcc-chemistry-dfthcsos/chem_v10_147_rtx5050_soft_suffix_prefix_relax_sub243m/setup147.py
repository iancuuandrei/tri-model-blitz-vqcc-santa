# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json,hashlib
def patch(path,changes):
 p=Path(path);s=p.read_text()
 for a,b in changes:
    assert a in s,a
    s=s.replace(a,b)
 p.write_text('# Modified for V10-147. SPDX-License-Identifier: Apache-2.0\n'+s)
patch('guard142.py',[('2380','1630'),('2800','1630'),('5100','5200'),('VQCC142','VQCC147'),('    free=int',"    assert int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits','-i','0']).strip())==0\n    free=int")])
patch('solve142.py',[('if floor<(2400<<20)', 'if worst>(2000<<20) or floor<(2400<<20)'),('assert mem[4]==0','assert mem[4]==0 and mem[3]>=5200<<20')])
patch('repair142.py',[('        hist.append(a.anchor())',"""        assert np.array_equal((np.rint(cpu(th)/STEP)%128).astype('u1')[:,locked],q[76:,locked])
        hist.append(a.anchor())"""),('            sweeps.append',"""            assert np.array_equal((np.rint(cpu(grid.q))%128).astype('u1')[:,locked],fixed[76:])
            sweeps.append"""),('        return err',"""        assert np.array_equal(q[:,locked],fixed)
        return err"""),('        q,w,hist=prefix_relax(p,q,e,w,locked,car)',"""        q,w,hist=prefix_relax(p,q,e,w,locked,car)
        assert np.array_equal(q[:,locked],fixed)
        check(q,car,layout)""")])
for p in Path("inputs").glob("*.npz"):
 p.with_suffix('.json').write_text(json.dumps(dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
