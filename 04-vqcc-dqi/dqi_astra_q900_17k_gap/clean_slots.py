# SPDX-License-Identifier: Apache-2.0
"""A local liveness certificate, checked on every scheduled macro."""
import numpy as np
from post import K, ED

class Scratch:
    def __init__(self,k):
        self.k=k
        self.s=ED.Source(k)
        self.depth=K.condition_depth(k.op_types)
    def slots(self,at,excluded,n=6):
        assert self.depth[at]==0
        # Find every non-register's preceding reference in a conservative
        # window. If the last touch is a top-level HMR or R it is clean.
        lo=max(0,at-700000)
        t=self.k.op_types[lo:at]
        c=self.s.at(lo) if lo>=self.s.pos else ED.Source.counts(self.k.op_types[:lo])
        last=np.full(self.k.num_qubits,-1,np.int32)
        for group,names,key in ((0x30,['qqq0','qqq1','qqq2'],'q3'),(0x20,['qq0','qq1'],'q2'),(0x10,['q0'],'q1')):
            indices=np.flatnonzero((t&0x30)==group)
            for name in names:
                qs=self.s.src[name][c[key]:c[key]+len(indices)]
                keep=qs>=840
                np.maximum.at(last,qs[keep],indices[keep])
        eligible=[]
        for q,j in enumerate(last):
            if q>=840 and q not in excluded and j>=0 and t[j] in (K.HMR,K.R) and self.depth[lo+j]==0:
                eligible.append(q)
        if len(eligible)<n:
            print("uncertified",at,[(q,int(lo+j),int(t[j]),int(self.depth[lo+j])) for q,j in enumerate(last) if q>=864 and q not in excluded])
        assert len(eligible)>=n,(at,eligible)
        return eligible[:n]
