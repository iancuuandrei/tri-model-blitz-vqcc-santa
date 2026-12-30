# SPDX-License-Identifier: Apache-2.0
# Adaptation of #139 Grid and job_04da's zero-carrier joint fit.
from guard135 import start135,release135
start135()
from discrete import *
import coupled as co,recover as re
from table import gauge,export,audit
from joint_tree_1body import solve_one
from shared_residue import plan,parity
from lambda_floor_polish import polish
def main(tag):
 p=Problem()
 q,w,ed=load(tag)
 q=gauge(q.astype('u1'),ed)
 assert not parity(q).any()
 g=Grid(p,((q.astype(int)+64)%128-64),w,ed)
 g.canonical=True
 g.mid=t.zeros_like(g.q)
 log('grid_start',tag=tag,**g.summary())
 for i,n in enumerate([8,6,6,5,4]):
    g.refit(5,.50 if not i else .82)
    moves=[]
    for j in range(n):
        moves.append(g.sweep(j%2==1))
        if j>0 and not any(a for a,b in moves[-2:]):break
    log('grid',tag=tag,moves=moves,**g.summary(),**stats())
 g.refit(10,.95)
 q=(np.rint(cpu(g.q)).astype(int)%128).astype('u1')
 w=cpu(g.w)
 del g
 flush()
 u=co.decode(q,ed).reshape(*w.shape[:2],N)
 p.chem.prev=None
 w,o,rec=p.chem.correct(u,w,iterations=1200,spin=180)
 w,o,rot=polish(u,w,o,n=200)
 y=tensor(u,w)
 H=p.chem.base-full(o.ravel()@y)
 one,o,info=solve_one(H,ed,np.zeros((N,5),int),plan(0),w,o,y,p.chem.g0,bits=7,seed=401,rounds=260,limit=46.99998)
 q=np.vstack((one,q)).astype('u1')
 assert not parity(q).any()
 raw=re.rawmodel(ed)
 records=[]
 def mark(label):
    m=re.screen(raw,q,ed,w,o)
    log('coupled',tag=tag,label=label,**m,**stats())
    v=max(m['e1_mHa'],m['e2_mHa'])
    key=(v>20 or m['E_gap']<=3.914898 or m['Lambda']<=49,max(0.,v-20),m['e2_mHa']+0.12*max(0,m['e1_mHa']-19.6)+.5*max(0.,m['lambda_eff']-46.96))
    records.append((key,label,m,q.copy(),w.copy(),o.copy()))
    export(tag+'_'+label,q,ed,w,o,'exports')
 mark('one')
 for j,(eta,alpha,cut) in enumerate([(1.2e-6,14.,.01975),(3e-7,14.,.01975),(1e-7,14.,.01975),(5e-7,24.,.01990)]):
    y=tensor(u,w)
    H=raw.base-full(o.ravel()@y)
    x,rows,err=co.polish_one(H,q[:N],ed,rounds=14)
    q[:N]=gauge(x,ed)
    if err>.0192:o=co.absorb_one(raw,y,w,o,rows,cut=.0192)
    w,o=co.gap_retract(raw,y,w,o)
    w,o,st=co.fit(raw,q,w,o,390,alpha,eta,cut)
    mark('fit'+str(j))
 _,label,m,q,w,o=min(records,key=lambda a:a[0])
 assert not parity(q).any()
 path=export(tag+'_base',q,ed,w,o,'exports')
 save('receipts/'+tag+'.fit.json',dict(selected=label,metrics=m,sha256=sha(path),rank=audit(q),history={a[1]:a[2] for a in records}))
 log('fit_done',tag=tag,selected=label,**m)
if __name__=='__main__':
 try:main(sys.argv[1])
 finally:release135(sys.argv[1])
