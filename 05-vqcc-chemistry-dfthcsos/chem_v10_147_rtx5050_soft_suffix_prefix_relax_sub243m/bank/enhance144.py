# SPDX-License-Identifier: Apache-2.0
"""Apply to workspace once after preparation. Keep the 39 sweeps on all arms."""
from pathlib import Path
def edit(s,*changes):
 p=Path(s+'.py')
 text=p.read_text()
 for a,b in changes:
    assert a in text,a
    text=text.replace(a,b)
 p.write_text(text)
edit('accel144',('    def call(grid,rows,mem,*args):',"    if name==b'dp5':check(driver.cuFuncSetAttribute(f,8,65536))\n    def call(grid,rows,mem,*args):"),('S<=2048','S<=4096'),('and k>11','and k>12'))
edit('fast144',('k>11','k>12'),('    delta=bank.signed(np.arange(64))-bank.signed(x[:,s])[...,None]','    delta=bank.signed(np.arange(64))-bank.signed(x[:,s])[...,None]'))
edit('fit144',("    if (HERE/'accel144.py').exists():__import__('accel144').install()\n q,w,o=loadq(path/'coupled0.npz')"," q,w,o=loadq(path/'coupled0.npz')"),("    record('two')","    e2=record('two')['official']['error_2']"),('fit(raw,q,w,o,285,','fit(raw,q,w,o,285 if e2<.0217 else 115,'),(" if rec['official']['error_2']<.024:", " if rec['official']['error_2']<.023:"),("4 if anchor['official']['error_2']<.022 else 2","3 if anchor['official']['error_2']<.0213 else 2"),("4 if rec['official']['error_2']<.022 else 2","3 if rec['official']['error_2']<.0213 else 2"),("        save(raw,sc,Path(f).stem,q,w,o,records,inp)","        save(raw,sc,Path(f).stem,q,w,o,records,inp)"))
for s in ('relax98','regrow98'):
 orig='3' if s=='relax98' else '4'
 edit(s,('    for i in range('+orig+'):','    far=original["official"]["error_2"]>.0225\n    for i in range(1 if far else '+orig+'):'),
      ('        q=two(raw,q,w,spec,','        q=two(raw,q,w,spec,4 if far else '),
      ('        for j in range(12):','        for j in range(6 if far else 12):'),
      ('            n=step_joint(', '            if j==0 and i==0:refresh(raw,q,w,o,spec,a)\n            n=step_joint('),
      (',n=305)' if s=='relax98' else ',n=280)',',n=75 if far else '+('305)' if s=='relax98' else '280)')),
      ('    def assess():\n        y=y_of(decode(q[76:],raw.e),w)\n        one=1000*np.linalg.norm(matched(raw.base-unpack(o.ravel()@y),decode(q[:76],raw.e))[0])\n        return one,1000*np.linalg.norm(y.T@y-raw.M)', '''    def assess():
        from fast144 import d,project,cpu
        u=decode(q[76:],raw.e);r,b,c=w.shape
        y=(d(w).transpose(1,2)@project(d(u)).reshape(r,b,-1)).reshape(r*c,-1)
        one=1000*np.linalg.norm(matched(raw.base-unpack(cpu(d(o.ravel())@y)),decode(q[:76],raw.e))[0])
        return one,1000*(y.T@y-raw.gM).norm().item()'''))
edit('engine144',(" raw.gtarget=t.as_tensor(raw.target,device='cuda')"," raw.gtarget=t.as_tensor(raw.target,device='cuda')\n raw.gM=t.as_tensor(raw.M,device='cuda')"))
for s in ('weights94','fixed_model96'):
 edit(s,("base=self.raw.base-unpack(v.ravel()@self.vs)","base=self.raw.base-unpack(self.matvec(v.ravel(),True))"),("dv=(self.vs@pack(w1*e+(U*eig)@U.T)).reshape(v.shape)","dv=self.matvec(pack(w1*e+(U*eig)@U.T),False).reshape(v.shape)"))
edit('weights94',('    def metric(self,alpha,damp):', '''    def matvec(self,x,transpose):
        if not os.getenv('SEARCH144'):return x@self.vs if transpose else self.vs@x
        from fast144 import d,cpu
        if not hasattr(self,'gvs'):self.gvs=d(self.vs)
        return cpu(d(x)@self.gvs if transpose else self.gvs@d(x))
    def metric(self,alpha,damp):'''))
edit('engine38_140',('DIR_131 / "native100" / "leader.dll"','__import__("guard143").NATIVE_100 / "leader.dll"'))

