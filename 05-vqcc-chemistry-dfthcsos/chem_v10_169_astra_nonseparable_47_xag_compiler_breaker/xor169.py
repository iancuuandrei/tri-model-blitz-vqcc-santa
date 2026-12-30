# SPDX-License-Identifier: Apache-2.0
"""Two levels of shared XORs in existing registers within each stable high-bank window."""
from common import *
from batched_cczif_153 import Emit153
from algebra import each
import itertools
class Subtable(Emit153):
    def gate(self,U,V,targets,category):
        if category!='writes':return super().gate(U,V,targets,category)
        self.ops.append(('PAIR169',U,V,targets))
        self.stats['writes']=self.stats.get('writes',0)+1
    def expand(self,ops):
        res=[]
        for is_pair,run in itertools.groupby(ops,key=lambda p:p[0]=='PAIR169'):
            if not is_pair:
                res.extend(run)
                continue
            batch=list(run)
            cols=[z for _,u,v,_ in batch for z in (u,v)]
            controls=0
            outputs=0
            for _,u,v,t in batch:
                controls|=u|v;outputs|=t
            assert not (controls&outputs)
            qs=list(each(controls&((1<<128)-1)))
            pre=[]
            for level in range(2):
                vec={q:sum(((c>>q)&1)<<i for i,c in enumerate(cols)) for q in qs}
                gains=[]
                for a,b in itertools.permutations(qs,2):
                    gain=vec[a].bit_count()-(vec[a]^vec[b]).bit_count()-1
                    if gain>0:gains.append((gain,a,b))
                taken=set()
                for gain,a,b in sorted(gains,reverse=True):
                    if a in taken or b in taken:continue
                    taken.update([a,b])
                    pre.append(('CX',a,b))
                    cols=[c^(((c>>b)&1)<<a) for c in cols]
                    k=f'level{level+1}_pairs'
                    self.stats[k]=self.stats.get(k,0)+1
            sub=Emit153()
            for i,(_,u,v,t) in enumerate(batch):
                sub.gate(cols[2*i],cols[2*i+1],t,'writes')
            res.extend(pre+sub.ops+pre[::-1])
        return res
