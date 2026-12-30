# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
def adapt(name,*pairs):
    p=Path(name)
    s=p.read_text(encoding="utf-8-sig")
    for a,b in pairs:
        assert a in s,a
        s=s.replace(a,b)
    p.write_text('# Modified for #129 Windows dispatch, chart or resource bounds.\n'+s,encoding='utf8')
base="chem_v9_106_gpu_v9_locking_strike"
adapt('common.py',('limit(mib=614)','limit(mib=269)'))
adapt('chemistry.py',('chem_v9_105_gpu_lm_shape_strike',base))
p=Path('lm_engine.py')
s=p.read_text()
p.write_text(s[:s.index('def start():')]+'''def start():
    raise RuntimeError("use #129 entrypoint")
'''+s[s.index('class Problem:'):])
adapt('lm_engine.py',('chem_v9_105_gpu_lm_shape_strike',base))
adapt('guard126.py',('CUDA_VISIBLE_DEVICES=""','CUDA_VISIBLE_DEVICES=os.getenv("CUDA_VISIBLE_DEVICES","")'),('set_rss_cap(CAP_BYTES)','if os.getenv("STRIKE_GPU")!="1":set_rss_cap(CAP_BYTES)'),('path = DIR_105 /','path = DIR_106 /'),('(DIR_105 /','(DIR_106 /'))
adapt('discrete.py',('trial=t.where(self.forbid[:,None],old[:,None],signed.clamp(-32,31))','''off=self.offset[:,None]
            v=(signed-off+64).remainder(128)-64
            trial=t.where(self.forbid[:,None],old[:,None],off+v.clamp(-32,31))'''))
# Preserve five per-bank gauge bits in the signed angle chart.
adapt('coupled.py',('AIM=3.914912;', 'AIM=3.91491205;'),('illegal=(q[j,col].astype(int)+turn+64)%128-64','offset=(((q[j,col]>>6)^((q[j,col]>>5)&1)).astype(int))*64\n                illegal=(q[j,col].astype(int)+turn-offset+64)%128-64'))
d=Path(sys.argv[1])
s=(d/'cpu_l12.py').read_text()
Path('lane.py').write_text('# SPDX-License-Identifier: Apache-2.0\n# From #123. Lane projection ported for #129.\nimport numpy as np\n'+s[s.index('def quad('):s.index('def check(')]+s[s.index('def lane('):s.index('def run_arm(')])
s=(d/'table.py').read_text()
Path('ranks.py').write_text('# SPDX-License-Identifier: Apache-2.0\n# #123 mixed rank audit\nimport numpy as np\n'+s[s.index('def gf2('):s.index('def strict(')])
