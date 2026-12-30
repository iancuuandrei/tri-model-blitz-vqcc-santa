# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
p=Path("prefix132.py")
s=p.read_text()
a=s.index("def physical(");b=s.index("def solve(")
s=s[:a]+'''def carry(p,one,e,stop,u,w,o,Htarget,final=False):
    from joint1 import joint
    Y=tensor(u,w)
    H=hamiltonian(p,u,w,o)
    # Preserve the k3 joint correction in the new factor basis. Orthogonal
    # rotations of W can otherwise silently scramble the offset coordinates.
    A=Y@Y.T+2.e-5*np.eye(len(Y))
    rhs=Y@pack(H-Htarget)
    trial=o+np.linalg.solve(A,rhs).reshape(o.shape)
    two=sr.chart(u.reshape(-1,N),e)[0]
    x=np.vstack((one,two))
    candidates=[]
    for off in [o,trial]:
        wc,oc=co.gap_retract(p.chem,Y,w,off)
        m,H=co.summary(p.chem,tensor(u,wc),wc,oc)
        v,d=refine(H,one,e,stop,180)
        e2=p.error(gpu(u),gpu(wc))
        candidates.append((v,wc,oc,dict(**m,e1=d,e2=e2)))
    base=min(candidates,key=lambda v:v[-1]['e1'])
    x[:N]=base[0]
    wc,oc=base[1:3]
    for mu in ([.0002,.00006,.0005] if final else [.00035]):
        a,off,det=joint(p.chem,x,e,wc,oc,stop,mu,260)
        w1,o1=co.gap_retract(p.chem,tensor(u,wc),wc,off)
        m,H=co.summary(p.chem,tensor(u,w1),w1,o1)
        v,d=refine(H,a,e,stop,150)
        e2=p.error(gpu(u),gpu(w1))
        candidates.append((v,w1,o1,dict(**m,e1=d,e2=e2)))
    def score(v):
        m=v[-1]
        return max(m['e1']/17.5,m['e2']/20)+.003*m['e1']+.001*m['e2']
    best=min(candidates,key=score)
    best[-1].update(trials=[[a[-1]['e1'],a[-1]['e2']] for a in candidates])
    return best
def physical(p,job,one,e,stop,Htarget):
    y,w=job.state()
    u=decode(y/STEP,e).reshape(*w.shape[:2],N)
    wc,o,_=p.chem.correct(u,w,iterations=360,spin=45)
    wc,o=co.gap_retract(p.chem,tensor(u,wc),wc,o)
    v,_,_,measure=carry(p,one,e,stop,u,wc,o,Htarget)
    return v,measure
'''+s[b:]
s=s.replace("    job=init(p,x,e,w,L)","    Htarget=hamiltonian(p,decode(x[N:],e).reshape(*w.shape[:2],N),w,o)\n    job=init(p,x,e,w,L)").replace('physical(p,job,one,e,stop)','physical(p,job,one,e,stop,Htarget)')
s=s.replace("    x,w=solve(p,key,state)","    Htarget=hamiltonian(p,decode(old[N:],e).reshape(*w.shape[:2],N),w,o)\n    x,w=solve(p,key,state)")
s=s.replace("    m,H=co.summary(p.chem,tensor(u,w),w,o)\n    q1,hist=",'''    x[:N],w,o,transported=carry(p,x[:N],e,stop,u,w,o,Htarget,True)
    m,H=co.summary(p.chem,tensor(u,w),w,o)
    q1,hist=''').replace('report=dict(moves=moves,','report=dict(before_one_lock=transported,moves=moves,')
p.write_text(s)
p=Path("discrete.py")
s=p.read_text()
s=s[:s.index('        if getattr(self,"canonical"')]+s[s.index('        best=[];changes=[]'):]
p.write_text('# Modified #132. Rephase full accepted moves in caller. Apache-2.0.\n'+s)
p=Path("shared_residue.py")
s=p.read_text()
i=s.index('    for lane in range(5):',s.index('def fit('))
j=s.index('    return (y+mid)',i)
p.write_text(s[:i]+s[j:])

