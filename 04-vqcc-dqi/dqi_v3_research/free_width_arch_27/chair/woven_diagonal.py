# SPDX-License-Identifier: Apache-2.0
"""Combine R26 short masks and the newly supplied diagonal. Keeping the last
triple trigger live during a long tail would cost an extra wire. Extract it
only at the diagonal, from the physical pivot two slots earlier.
"""
from pathlib import Path
import sys,importlib.util,hashlib
ROOT=Path(__file__).resolve().parents[1]
R26=ROOT.parent/'free_width_arch_26'
sys.path.insert(0,str(R26/'chair'))
import short_mask as H
from short_mask import *
def member():
    path=R26/'max_diag'/'check.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='78f4bbbce9cb68335a54b8736cf38cab5a238b05b9405ebd9813b7784ba5b549'
    spec=importlib.util.spec_from_file_location('dqi27_diagonal',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
D=member()
reverse_scales=D.reverse_scales
from product import finish
def lane(s, steps, rows, i, t, triple, reverse, carry):
    """q already sits on a[0], for the first, second AND third digit."""
    k = 17-i
    q = steps[i][0][0]
    digits = [row[k-1] for row in rows]

    def exchange():
        for row in rows:
            if reverse and triple is not None: cswap(s, triple, row[k], row[k+1])
            if t is not None: cswap(s, t, row[k-1], row[k])
            if not reverse and triple is not None: cswap(s, triple, row[k], row[k+1])

    def links():
        if t is not None:
            first = steps[i-1][0][1]
            if triple is not None and k+2<H.CUT: s.cx(triple, first[0])
            v, finish = mask(s, t, first)
            for row in rows: xorprod(s, v, row[k], row[k-1])
            finish()
            if triple is not None and k+2<H.CUT: s.cx(triple, first[0])
        if triple is not None:
            v, finish = mask(s, triple, steps[i-2][0][1])
            for row in rows: xorprod(s, v, row[k+1], row[k-1])
            finish()

    if reverse:
        exchange()
        reverse_scales(s, q, digits, None if carry is None else carry.pop(i))
        links()
    else:
        links()
        u = make(s, q, False)
        for d in digits: scale(s, q, u, d, True)
        if carry is None: clear(s, q, u, False)
        else: carry[i] = s.hmr(u)
        exchange()



def hybrid_step(s,step,rows,j,t,up,rev,price,z,x,pending):
    a,c,prev=step;m=len(c)-1
    def tail():
        if up:bill(s,price,'out_control',mw.end_step,a,c,prev,j,t,True,True)
        bill(s,price,'den_tail',den_product,a,c,j,x)
        if not up:bill(s,price,'out_control',mw.end_step,a,c,prev,j,t,False,True)
    if up:
        tail()
        bill(s,price,'payload',row_tail,c,rows,j,x,up!=rev)
    u=bill(s,price,'reciprocal',make,c[0],False)
    if up or rev:base.settle_mask(s,pending.pop(len(c)),u)
    if up:bill(s,price,'den_head',hybrid_head,a,c,j,u,True,t,z,x)
    def heads(s):
        for r in rows:
            if not up:shift.fan(s,j,r[m],r[:m],shift.high_weights(m,m),up!=rev)
            scale(s,c[0],u,r[m],not rev)
            if up:shift.fan(s,j,r[m],r[:m],shift.high_weights(m,m),up!=rev)
    bill(s,price,'payload',heads)
    if not up:bill(s,price,'den_head',hybrid_head,a,c,j,u,False,t,z,x)
    if not up or not rev:
        assert len(c) not in pending
        pending[len(c)]=s.hmr(u)
    else:bill(s,price,'reciprocal',clear,c[0],u,False)
    if not up:
        bill(s,price,'payload',row_tail,c,rows,j,x,up!=rev)
        tail()


def together(s,w,reverse):
    old=s.hmr_targets.copy(),s.hmr_paid.copy()
    if reverse:
        pending,carry=s.combo_debts;del s.combo_debts
        assert len(pending)==len(carry)==17
        for group in (pending,carry):
            for ids in group.values():
                for mid in ids:
                    old[0].pop(mid)
                    assert old[1].pop(mid)==0
    else:pending={};carry={}
    price=Counter();begin=s.t_count()
    rows=[w[36:70:2],w[37:70:2]]
    steps=base.arrange(w)
    bill(s,price,'prepare_both',base.four.initial,w[:36:2],w[1:36:2],False)
    debts={};t=None;shift.HOLD=1
    def visit(i,j,t,up):
        if len(steps[i][1])<CUT:D.visit(s,steps[i],rows,j,t,up,reverse,price,z,pending,True)
        else:hybrid_step(s,steps[i],rows,j,t,up,reverse,price,z,x,pending)
    def diagonal(i,t):
        # The bit two slots earlier already has a representative in the tape.
        # Decode only its conjunction with t. No additional live bit in a tail.
        start=s.t_count();last=None
        if i>=2:
            last=s.alloc(1);zero(s,steps[i-2][0][0],last,t)
        lane(s,steps,rows,i,t,last,reverse,carry)
        if last is not None:
            zero(s,steps[i-2][0][0],last,t);s.release(last)
        price['diagonal']+=s.t_count()-start
    for i,(a,c,pr) in enumerate(steps):
        j,z,x=s.alloc(1),s.alloc(1),s.alloc(1)
        bill(s,price,'front',front,a,c,j,z,x,False)
        visit(i,j,t,False)
        debts[i]=dict(stop=s.hmr(z))
        if not reverse:diagonal(i,t)
        if 3<=len(c)<CUT:bill(s,price,'rotation',rotate_one,x,a[2:],True)
        debts[i]['triple']=s.hmr(x)
        if i:debts[i]['tag']=s.hmr(t)
        t=j
    j=t
    z=s.alloc(1);s.cx(j,z);x=s.alloc(1)
    for i in range(16,-1,-1):
        a,c,pr=steps[i];note=debts.pop(i)
        if i:
            t=s.alloc(1);bill(s,price,'flags',zero,pr[0],t)
            base.settle_mask(s,note.pop('tag'),[t])
        else:t=None
        base.settle_mask(s,note.pop('stop'),[z])
        base.settle_mask(s,note.pop('triple'),[x])
        assert not note
        if reverse:diagonal(i,t)
        if 3<=len(c)<CUT:bill(s,price,'rotation',rotate_one,x,a[2:],False)
        visit(i,j,t,True)
        zp=xp=None
        if i:
            # Backward local recursion. A stop has an all-one suffix.
            # A triple has a run 110. A double has a run 10.
            zp=s.alloc(1);xp=s.alloc(1)
            s.ccx(t,z,zp);s.ccx(t,j,xp);s.cx(zp,xp);price['flags']+=2
        bill(s,price,'front',front,a,c,j,z,x,True)
        j,z,x=t,zp,xp
    assert not debts and s.live==852
    bill(s,price,'prepare_both',base.four.initial,w[:36:2],w[1:36:2],True)
    assert sum(price.values())==s.t_count()-begin
    if reverse:
        assert not carry and not pending
    else:
        assert len(carry)==len(pending)==17
        for group in (pending,carry):
            for ids in group.values():
                for mid in ids:
                    assert mid not in old[0]
                    old[0][mid]=s.hmr_targets[mid]
                    old[1][mid]=0
        s.combo_debts=(pending,carry)
    assert old==(s.hmr_targets,s.hmr_paid)
    return dict(price)



def main():
    q='--fast' in sys.argv
    out=[]
    for kind in ([2] if q else (0,1,2)):
        x,y,h=histories(kind)
        if q:
            ix=np.r_[np.arange(0,len(x),37),len(x)-1]
            x,y=x[ix],y[ix]
        print('VERIFIED generated',len(x),h,flush=True)
        a=D.test_port(x,y,together)
        assert a['pending_at_entry']==408
        out.append(dict(physical=a,histories=h))
    finish('combined',dict(families=out),missing=['Other degrees, global preparation, inverse and qualification'])
if __name__=='__main__':main()
