# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss
limit_rss(1038)
from pathlib import Path
src=Path('weights94.py').read_text()
a=src.index('    def evaluate(self,x,weight')
b=src.index('def free_one',a)
body=src[a:b].replace('        err1=np.linalg.norm(e)','''        real1=np.linalg.norm(e)
        if not np.array_equal(perm,self.keep):
            self.switches+=1
            perm=self.keep
            e=(self.one.T*ev[perm])@self.one-base
        err1=np.linalg.norm(e)''').replace('        gw=(f.lin+cov)@wh','''        norm=np.sqrt(AIM*(2*(np.abs(ev).sum()+dm.lambda_h2(wh,oh))-AIM))
        self.last=real1,np.sqrt(e2sq),norm
        gw=(f.lin+cov)@wh''')
Path('fixed_model96.py').write_text('# SPDX-License-Identifier: Apache-2.0\n# Astra 96. Fixed permutation optimization based on weights94.Coupled.\nfrom weights94 import *\nclass FixedAssignment(Coupled):\n'+body)

