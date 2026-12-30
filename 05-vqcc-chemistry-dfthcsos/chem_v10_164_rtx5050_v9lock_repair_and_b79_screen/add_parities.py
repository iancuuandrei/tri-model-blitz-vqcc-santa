# SPDX-License-Identifier: Apache-2.0
"""Extend #164 locking to a fixed legal residue class during a follower pass."""
from pathlib import Path
p=Path("v9_lock_repaired.py")
s=p.read_text()
s=s.replace("self.guide=job.guide.clone()","self.guide=job.guide.clone()\n        self.period,self.offset=job.period,job.offset")
s=s.replace("return (self.guide*(64*x).sin().square()).sum()/4096","return (self.guide*self.period**2*(64*(x-self.offset)/self.period).sin().square()).sum()/4096")
s=s.replace("gg=self.inv*self.guide*(128*self.th).sin()/64","phase=128*(self.th-self.offset)/self.period\n        gg=self.inv*self.guide*self.period*phase.sin()/64")
s=s.replace("self.guide*(128*self.th).cos()","self.guide*phase.cos()")
s=s.replace("self.flips=self.refresh_count=0\n    def join","self.flips=self.refresh_count=0\n        self.period,self.offset=1.,0.\n        self.gentle=False\n    def join")
s=s.replace("f=.25*err+self.beta*tax+(self.guide*(64*th).sin().square()).sum()/4096\n        gt=(gt+self.guide*(128*th).sin()/64)*self.active",'''phase=64*(th-self.offset)/self.period
        f=.25*err+self.beta*tax+(self.guide*self.period**2*phase.sin().square()).sum()/4096
        gt=(gt+self.guide*self.period*(2*phase).sin()/64)*self.active''')
s=s.replace("v=th/STEP\n        lo=v.floor()\n        hi=v.ceil()",'''v=(th-self.offset)/(STEP*self.period)
        lo=v.floor()
        hi=v.ceil()
        if self.gentle:
            lower=((-32-self.offset/STEP)/self.period).ceil()
            upper=((31-self.offset/STEP)/self.period).floor()
            lo,hi=lo.clamp(lower,upper),hi.clamp(lower,upper)''')
s=s.replace("d=q*STEP-th","d=q*(STEP*self.period)+self.offset-th").replace("delta=q*STEP-th","delta=q*(STEP*self.period)+self.offset-th")
s=s.replace(".5*STEP**2*h+1e-30",".5*(STEP*self.period)**2*h+1e-30")
s=s.replace("th.view(-1)[ix]=q.view(-1)[ix]*STEP","th.view(-1)[ix]=(q*(STEP*self.period)+self.offset).view(-1)[ix]")
p.write_text(s)

