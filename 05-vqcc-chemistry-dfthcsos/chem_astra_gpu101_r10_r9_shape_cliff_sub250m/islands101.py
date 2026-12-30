# SPDX-License-Identifier: Apache-2.0
"""Astra 101. Port the #98 disjoint jobs and handle the partial bank explicitly."""
from prepare101 import *
def main():
    copy(B,'axis96.py steady98.py deep96.py'.split())
    s=source(B,'resources.py')
    emit('resources.py',s[:s.index('def generic(')]+s[s.index('def rank('):s.index('def entropy(')])
    s=source(B,'project96.py')
    s=s[:s.index('OFF=')]+'''OFF=planted_shift(76)  # fixed one-body prefix only
'''+s[s.index('def info('):]
    s=s.replace('    start,stop,m=ch','    V=colors(len(src))[np.arange(len(src))//8]\n    start,stop,m=ch')
    s=s.replace('    sel=np.empty((N,width','    sel=np.empty((len(order),width')
    s=s.replace('    post=frame(q,e,OFF)[0]','    N=len(q);OFF=planted_shift(N)\n    post=frame(q,e,OFF)[0]')
    s=s.replace('    pure(q)\n','    N=len(q)\n    pure(q)\n')
    s=s.replace("    u,y,res,g,h=derivatives","    N=len(q);OFF=planted_shift(N)\n    assert N==76+np.prod(w.shape[:2])\n    u,y,res,g,h=derivatives")
    s=s.replace('size=(93,width)','size=((N+15)//16,width)').replace('range(0,N-1,16)','range(0,N,16)').replace('w.reshape(-1,37)[order[76:]-76].reshape(11,127,37)','w.reshape(-1,w.shape[-1])[order[76:]-76].reshape(w.shape)')
    s=s.replace('range(0,len(cost)-1,16)','range(0,len(cost),16)').replace('        sl=slice(i,i+16)\n        mat=bank.prices(cost[sl],GP,False)[0]','''        sl=slice(i,i+16)
        n=len(cost[sl])
        # Fill only the absent suffix with zero-cost cells. Enforce all 16 rows
        # of the same legal coset and retain the actual prefix, including rows 1 and 2.
        paid=np.zeros((16,5,64),dtype=cost.dtype)
        paid[:n]=cost[sl]
        mat=bank.prices(paid,GP,False)[0]''').replace('ptr(cost[sl]),GP','ptr(paid),GP').replace('ptr(cost[sl]),ptr(codes)','ptr(paid),ptr(codes)').replace('delta[sl]=bank.unpack5(dst)','delta[sl]=bank.unpack5(dst)[:n]').replace('cost[sl][np.arange(16)','cost[sl][np.arange(n)').replace('    if len(inp)%16:delta[-1]=(inp[-1,0]^inp[-1,1])&63','')
    emit('project96.py',s[:s.index("if __name__")])
    s=source(B,'polish96.py').replace('    x=q^OFF[start:start+n]','    OFF=planted_shift(start+n)\n    x=q^OFF[start:start+n]')
    emit('polish96.py',s[:s.index("if __name__")])
    s=source(B,'bank98.py').replace('final singleton','partial final bank').replace('sl=slice(4,len(u)-1)','sl=slice(4,len(u)-(len(u)+76)%16)')
    emit('bank98.py',s)
    s=source(B,'rebase96.py')
    s=s.replace("in ('anchor96','endgame')","in ('end9','end10','end41')").replace("if cfg['source_run']=='endgame':","if (src/'warm_start.json').exists():")
    s=s.replace('np.arange(1397)','np.arange(len(idx))').replace('w.reshape(-1,37)[idx].reshape(11,127,37)','w.reshape(-1,w.shape[-1])[idx].reshape(w.shape)')
    emit('rebase96.py',s[:s.index('def rerun')])
    s=source(B,'prep98.py').replace("HERE/'runs/endgame'","HERE/'runs'/sys.argv[1]")
    emit('prep101.py',s)
    s=source(B,'trial98.py').replace('from hybrids98 import designs','from designs101 import designs').replace("assert source in ('anchor96','endgame') and arm.isalnum()","assert source in ('end9','end10','end41') and arm.replace('_','').isalnum()").replace("    assert arm.startswith('P')==(source=='anchor96')\n",'')
    s=s.replace('    cfg=designs()[design]',"""    cfg=designs()[design]
    cfg.pop('projected_ccx',None)
    assert rec['addresses']==76+np.prod(rec['shape'][:2])""")
    emit('trial101.py',s)
    s=source(B,'masks96.py').replace('rng.choice(1397,83','rng.choice(len(x)-76,83')
    emit('masks96.py',s)
if __name__=='__main__':main()
