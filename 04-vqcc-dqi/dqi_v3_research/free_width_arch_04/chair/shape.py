# SPDX-License-Identifier: Apache-2.0
"""Entire reassociated 17-step tree, including gaps, at the word level."""
from local4 import *
from gauge_tree import transfer,leaf
CHOSEN=rec4('pricepath')['PROJECTED']['selection']['floor']['tree']
PLAN={(a,b):k for a,k,b,cost in CHOSEN}
assert len(PLAN)==16
def visit(z,lev,i,b,back,stats):
    if i+1==b:return leaf(z,lev,b,back,stats)
    k=PLAN[i,b]
    if back:visit(z,lev,k,b,True,stats)
    else:visit(z,lev,i,k,False,stats)
    if not back and k-i>=4:
        tag='connection_'+str(k)
        stats[tag+'_nonempty']+=pop(lev>i)
        stats[tag+'_below']+=pop((lev<k)&(lev>i))
        stats[tag+'_identity']+=pop(lev<=i)
    transfer(z,lev,i,k,b,back,None if back else stats)
    if back:visit(z,lev,i,k,True,stats)
    else:visit(z,lev,k,b,False,stats)
def run(src):
    hist=collections.Counter()
    hs=Hs('frame_sha','final_DQ_sha','retained_scale','gauge_normal')
    for pos,s in pieces(src,4096):
        w=blank(71,s.shape[1]);lev=np.zeros(s.shape[1],np.int32)
        for idx,N,D,P,Q,E in packets(s):
            w[:,idx]=ag.encode(D,Q,E);lev[idx]=len(Q)
        before=w.copy();old=lev.copy()
        visit(w,lev,18,35,False,hist)
        final=ag.unscale(w)
        degree_out=degree_code(final[1:]);eq(degree_out,lev)
        w=ag.unscale(final,True)
        visit(w,degree_out,18,35,True,hist)
        eq(degree_out,old);eq(w,before)
        for h,x in zip(hs.values(),(w[1:],final[1:],final[:1],final)):
            h.update(canonical_bytes(x))
        if not pos:print('VERIFIED tree',len(src),dict(hist),flush=True)
    return dict(rows=len(src),stats=dict(hist),**hexes(hs),forward_errors=0,reverse_errors=0)

def main():
    src=source();old=rec3('gauge_tree')['VERIFIED']['cohorts'];tests={}
    for name,x in [('directed',extras()),('historical',src[102400:]),('weighted',src[:102400])]:
        r=run(x)
        for k in ('rows','frame_sha','final_DQ_sha','retained_scale','gauge_normal'):
            assert r[k]==old[name][k],(name,k)
        for k in [22,23,24,25,27,29,31,33]:
            assert r['stats'].get('connection_'+str(k)+'_identity',0)+r['stats'].get('connection_'+str(k)+'_nonempty',0)==len(x)
        tests[name]=r
        print('VERIFIED',name,len(x),r['final_DQ_sha'],flush=True)
    done4('shape',dict(cohorts=tests,tree=CHOSEN,scope='Word-level reference only. Reconstructs every old prefix. No free quantum memory assumed.'),
          dict(full_Q=None,charged_T=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
