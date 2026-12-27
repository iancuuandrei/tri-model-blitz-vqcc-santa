# SPDX-License-Identifier: Apache-2.0
"""Trace charged operations without adding markers to the generated circuit."""
import sys, json, os
from collections import Counter
import kickmix as km
from instrumentation import Meter
class Audit(Meter):
    def __init__(self,b,out):
        self.by_call=Counter()
        self.all_paths={}
        self.charges=[]
        self.enabled=os.getenv("DQI_TRACE","1")=="1"
        super().__init__(b,out)
    def tick(self,n):
        if not self.enabled or not n:return
        f=sys._getframe(2)
        keys=[]
        while f:
            c=f.f_code
            keys.append(os.path.basename(c.co_filename)+':'+str(f.f_lineno)+'/'+c.co_name)
            if c.co_name=='<module>':break
            f=f.f_back
        key=(self.stages[-1]["stage"],' > '.join(reversed(keys)))
        self.by_call[key]+=n
        token=self.all_paths.setdefault(key,len(self.all_paths))
        self.charges.extend([token]*n)
    def tr(self,x,y,z):
        n=1
        for a in (x,y,z):
            if isinstance(a,km.b):return 0
            if isinstance(a,km.q):continue
            if not len(a) or isinstance(a[0],km.b):return 0
            n=max(n,len(a))
        return n
    def ccx(self,x,y,z,*a,**kw):
        self.tick(self.tr(x,y,z))
        return self.b.ccx(x,y,z,*a,**kw)
    def ccz(self,x,y,z,*a,**kw):
        self.tick(self.tr(x,y,z))
        return self.b.ccz(x,y,z,*a,**kw)
    def init_and(self,x,y,z,*a,**kw):
        self.tick(self.tr(x,y,z))
        return self.b.init_and(x,y,z,*a,**kw)
    def cswap(self,x,y,z,*a,**kw):
        self.tick(self.tr(x,y,z))
        return self.b.cswap(x,y,z,*a,**kw)
    def complete(self):
        super().complete()
        if self.enabled:
            out=[dict(stage=s,path=p,static_T=n) for (s,p),n in self.by_call.items()]
            (self.out/'calls.json').write_text(json.dumps(out,indent=2))
            (self.out/'path_order.json').write_text(json.dumps(self.charges))
            print('Observed at builder:',sum(self.by_call.values()),flush=True)
