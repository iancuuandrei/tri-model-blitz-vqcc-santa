# SPDX-License-Identifier: Apache-2.0
r"""A delayed change of basis at the double pivot, on the 71-word DQI port.
Run here with the CPU prefix and python -I -B ..\guard.py check.py.
"""
from pathlib import Path
import sys
import hashlib
import json
from collections import Counter
from functools import cache

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'chair'))
import carry17 as base
from carry17 import (zero, cswap, cadd, add, mask, make, scale, clear,
                     xorprod, payprod, hold, powrow, table, ag, M, filtered)
from all_patterns import histories

HOLD = 10  # Retain this many zero predicates through the diagonal.
N = 17

def selected(s, j, x, y, t=None):
    """Select (1+j+t)x+j*y in GF(4096). The flags overlap only on stops."""
    if t is None:
        add(s,x,y)
        z,finish=mask(s,j,y)
        add(s,x,z)
        def done():
            add(s,x,z);finish();add(s,x,y)
    else:
        z=s.alloc(12)
        s.cx(t,j);s.x(j)
        cadd(s,j,x,z)
        s.x(j);s.cx(t,j)
        cadd(s,j,y,z)
        def done():
            m=s.hmr(z)
            for h,u,v in zip(m,x,y,strict=True):
                s.pay_z(h,u)
                s.pay_cz(h,j,u);s.pay_cz(h,t,u);s.pay_cz(h,j,v)
            s.settle(m)
    return z,done

@cache
def high_weights(m,d):
    """X^d mod product_{r=0}^{m-1}(X+r), ascending coefficients."""
    assert m>0 and d>=m
    out=[0]*m
    for r,w in enumerate(table(m)):
        a=powrow(r,d+1)[-1]
        for i,b in enumerate(w):out[i]^=M.mul(a,b)
    return tuple(out)

def fan(s,control,x,dst,weights,transpose=False):
    """One optional conditional field add, conjugated by linear maps."""
    if not any(weights):return
    if transpose:
        z,done=hold(s,dst,weights)
        if control is None:add(s,z,x)
        else:cadd(s,control,z,x)
        done();return
    if control is None:
        for y,b in zip(dst,weights,strict=True):base.axpy(s,x,y,b)
        return
    p=next(i for i,v in enumerate(weights) if v)
    v=weights[p]
    def distribute():
        for i,(y,b) in enumerate(zip(dst,weights,strict=True)):
            if i!=p and b:base.axpy(s,dst[p],y,M.div(b,v))
    distribute()
    z,done=hold(s,[x],[v])
    cadd(s,control,z,dst[p])
    done();distribute()

def shifted_rhs(s,j,src,row,h,transpose):
    # src and row are in ASCENDING powers of X. The coefficient below
    # the current head sees src*(h + j*h*(1+X)) modulo X^m.
    m=len(src)
    assert m==len(row)
    if not transpose:
        z,done=mask(s,j,h)
        add(s,z,h)
        for r,weights in enumerate(table(m)):
            a,undo_a=hold(s,src,powrow(r,m))
            b,undo_b=hold(s,[h,z],[1,r])
            ag.spread(s,a,b,row,weights)
            undo_b();undo_a()
        add(s,z,h);done()
    else:
        z=s.alloc(12)
        for t,weights in enumerate(table(m)):
            a,undo_a=hold(s,src,powrow(t,m))
            b,undo_b=hold(s,row,weights[:m])
            ag.spread(s,a,b,[h,z],[1,t^1])
            undo_b();undo_a()
        cadd(s,j,z,h)
        debt=s.hmr(z)
        for i,b in enumerate(row):
            payprod(s,src[i],b,debt)
            if i:payprod(s,src[i-1],b,debt)
        y,done=hold(s,row,high_weights(m,m))
        payprod(s,src[-1],y,debt);done()
        s.settle(debt)

def shifted_tail(s,a,c,j,t,prior):
    # Low degrees only. q0 = (1+j+t)*beta+j*(1+gamma).
    # q1 = (1+j)*alpha + j*beta. q2 = j*alpha.
    alpha,beta=a[:2]
    q0,release=selected(s,j,beta,c[1],t if prior is not None else None)
    if len(c)==3:
        xorprod(s,q0,c[2],a[3]);release();return
    q2,done=mask(s,j,alpha)
    add(s,q2,alpha)
    cadd(s,j,beta,alpha)
    dst=a[3:][::-1];src=c[2:][::-1]
    m=len(dst)
    for r,weights in enumerate(table(m)):
        x,close=hold(s,src,powrow(r,m))
        z,unpick=hold(s,[q0,alpha,q2],[1,r,M.mul(r,r)])
        ag.spread(s,x,z,dst,weights[:m])
        unpick();close()
    cadd(s,j,beta,alpha)
    add(s,q2,alpha);done();release()

def front(s,a,c,j,up,z):
    k=len(c)
    if not up:
        zero(s,c[0],j)
        if k>1:zero(s,c[1],z,j)
        else:s.cx(j,z)
        cswap(s,z,a[0],c[0])
        if k>=2:cadd(s,j,c[1],c[0])
        if k==2:cadd(s,j,c[0],c[1])
    else:
        if k==2:cadd(s,j,c[0],c[1])
        if k>=2:cadd(s,j,c[1],c[0])
        cswap(s,z,a[0],c[0])
        if k>1:zero(s,c[1],z,j)
        else:s.cx(j,z)
        zero(s,c[0],j)
        s.release(z);s.release(j)

def last(s,a,c,prior,j,t,up,high):
    # High: the R+C shear was incorporated in q0 during interpolation.
    # Short: a single controlled addition, in the unshifted coordinates.
    k=len(c)
    # A retained marker locates the scale in either slot. Move it only
    # when the marker must be reconstructed from the tape on ascent.
    if N-k>=HOLD:cswap(s,t,a[0],prior[0])
    if not high:
        def restore_lead():
            if k>=2:
                if k==2:cadd(s,j,c[0],c[1])
                cadd(s,j,c[1],c[0])
        if not up:restore_lead()
        for u,v in zip(c[1:],a[2:],strict=True):
            if up:cadd(s,j,u,v)
            add(s,v,u)
            if not up:cadd(s,j,u,v)
        if up and k>=2:
            cadd(s,j,c[1],c[0])
            if k==2:cadd(s,j,c[0],c[1])
    else:
        for u,v in zip(c[2:],a[3:],strict=True):add(s,v,u)
        cadd(s,j,a[2],c[0])

def short_tail(s,a,c,j,t,cross):
    k=len(c)
    if k==1:return
    alpha,beta=a[:2]
    if k==2:
        if cross:
            v,end=mask(s,t,beta);add(s,v,beta)
        xorprod(s,beta,c[1],a[2])
        if cross:
            add(s,v,beta);end()
        return
    assert not cross
    p,end=mask(s,j,beta)
    q2,done=mask(s,j,alpha)
    add(s,p,beta);add(s,q2,alpha);add(s,p,alpha)
    dst=a[2:][::-1];src=c[1:][::-1]
    m=len(dst)
    for r,weights in enumerate(table(m)):
        x,close=hold(s,src,powrow(r,m))
        z,unpick=hold(s,[beta,alpha,q2],[1,r,M.mul(r,r)])
        ag.spread(s,x,z,dst,weights)
        unpick();close()
    add(s,p,alpha);add(s,q2,alpha);add(s,p,beta)
    done();end()

def operate(s,a,c,prior,rows,up,rev,price,j,t,full):
    k=len(c)
    high=full and k>=3
    def pay(name,fun,*args):
        p=s.t_count();fun(s,*args);price[name]+=s.t_count()-p
    def tail():
        if high:pay('den_tail',shifted_tail,a,c,j,t,prior)
        else:pay('den_tail',short_tail,a,c,j,t,full and k==2)
    if up:
        pay('out_control',last,a,c,prior,j,t,True,high)
        tail()
    x=c[0]
    u=make(s,x,False)
    def heads(s):
        # Known high coefficients let us interpolate on just m points.
        # Feed them to the low wires on either side of the old head XORs.
        dst=a[3 if high else 2:][::-1]
        m=len(dst)
        w0=high_weights(m,m) if m>=2 else None
        w1=high_weights(m,m+1) if m>=2 else None
        def top_outer():
            if m<2:return
            if high:fan(s,j,a[1],dst,w1)
            else:
                fan(s,j,a[0],dst,w1)
                fan(s,None,a[1],dst,w0)
        def top_inner():
            if m<2:return
            if high:fan(s,j,a[1],dst,w1)
            else:
                s.x(j);fan(s,j,a[1],dst,w0);s.x(j)
        def low():
            # v = A2 + beta*phi1 + alpha*phi2, except on the pause.
            # Fold alpha*phi2 + j*beta*phi1 into the low interpolation.
            def tap1():
                d,end=selected(s,j,c[1],c[2],t if prior is not None else None)
                xorprod(s,a[1],d,a[2]);end()
            def tap2():
                if k>=4:
                    d,end=selected(s,j,c[2],c[3])
                else:
                    d,end=mask(s,j,c[2]);add(s,c[2],d)
                xorprod(s,a[0],d,a[2])
                if k==3:add(s,c[2],d)
                end()
            if up:
                if m>=2:fan(s,None,a[2],dst,w0)
                tap2()
            else:
                if m>=2:fan(s,j,a[2],dst,w0)
                tap1()
            if m>=2:
                s.x(j);fan(s,j,a[2],dst,w0);s.x(j)
            if up:
                tap1()
                if m>=2:fan(s,j,a[2],dst,w0)
            else:
                tap2()
                if m>=2:fan(s,None,a[2],dst,w0)
        def compress():
            if up:
                filtered(s,j,x,u,c[1],False)
                cadd(s,j,c[1],a[2]);add(s,a[2],c[1])
            else:
                add(s,a[2],c[1]);cadd(s,j,c[1],a[2])
                filtered(s,j,x,u,c[1],True)
        if up:
            if high:compress();low()
            scale(s,x,u,a[1],False)
            top_inner()
        else:
            top_outer()
            scale(s,x,u,a[0],True)
        if k>=3:
            d,end=selected(s,j,c[1],c[2])
            xorprod(s,a[0],d,a[1]);end()
        elif k==2:xorprod(s,a[0],c[1],a[1])
        if up:
            scale(s,x,u,a[0],False)
            top_outer()
        else:
            top_inner()
            scale(s,x,u,a[1],True)
            if high:low();compress()
    def payload(s):
        for row in rows:
            h=row[k-1]
            def correction():
                if k>=3:fan(s,j,h,row[:k-1],high_weights(k-1,k-1),up!=rev)
            if not up:
                correction();scale(s,x,u,h,not rev)
            if k>=3:shifted_rhs(s,j,c[1:][::-1],row[:k-1],h,up!=rev)
            elif k==2:
                if up!=rev:xorprod(s,c[1],row[0],h)
                else:xorprod(s,c[1],h,row[0])
            if up:
                scale(s,x,u,h,not rev);correction()
    if up:pay('den_head',heads)
    pay('payload',payload)
    if not up:pay('den_head',heads)
    clear(s,x,u,False);price['reciprocal']+=102
    if not up:
        tail();pay('out_control',last,a,c,prior,j,t,False,high)

def edge(s,z,rows,i,trans):
    # At a shifted second tick i, add its scalar to the next true
    # unshifted C column. It is at i+2 when that block is a double.
    # A terminal suffix has no such column.
    def use(control,h):
        for r in rows:
            x,y=r[16-i],r[16-h]
            if trans:x,y=y,x
            cadd(s,control,x,y)
    p=z[i-1];q=z[i+1];v=z[i+2]
    single=s.alloc(1);double=s.alloc(1)
    s.x(q);s.ccx(p,q,single);s.x(q)
    use(single,i+1)
    s.cx(p,single)
    if v is None:
        s.release(double)
        m=s.hmr(single);s.pay_cz(m[0],p,q);s.settle(m)
        return
    s.x(v);s.ccx(single,v,double);s.x(v)
    use(double,i+2)
    d=s.hmr(double);s.pay_z(d[0],single);s.pay_cz(d[0],single,v);s.settle(d)
    m=s.hmr(single);s.pay_cz(m[0],p,q);s.settle(m)

def diagonal(s,steps,rows,rev,price,full,held):
    m=15 if full else 0
    start=s.t_count()
    def at(i):
        if i<0 or i>16:return None
        if i<len(held):return held[i]
        r=s.alloc(1);zero(s,steps[i][0][0],r);return r
    def drop(i,r):
        if r is not None and i>=len(held):
            zero(s,steps[i][0][0],r);s.release(r)
    def links(pre):
        if not full:return
        bits={i:at(i) for i in range(m+3)}
        for i in (range(m,0,-1) if pre else range(1,m+1)):
            edge(s,bits,rows,i,rev if pre else not rev)
        for h,g in bits.items():drop(h,g)
    links(True)
    keep=None
    for i in (range(16,-1,-1) if rev else range(17)):
        a,c,prior=steps[i];q=a[0];k=len(c)
        j=at(i-1) if rev else keep
        now=keep if rev else at(i) if i<16 else None
        def aux():
            if 0<i<HOLD:cadd(s,j,steps[i-1][0][0],q)
            if i>=HOLD-1 and now is not None:cadd(s,now,steps[i+1][0][0],q)
        def swap():
            if j is not None:
                for r in rows:cswap(s,j,r[k-1],r[k])
        def middle():
            if j is not None:
                b,done=mask(s,j,prior[1])
                for r in rows:xorprod(s,b,r[k],r[k-1])
                done()
        if rev:swap()
        else:middle()
        aux();u=make(s,q,False)
        for r in rows:scale(s,q,u,r[k-1],not rev)
        clear(s,q,u,False);aux()
        if rev:
            middle();drop(i,now);keep=j
        else:
            swap();drop(i-1,j);keep=now
    assert keep is None
    links(False)
    price['diagonal']+=s.t_count()-start

def core(s,w,reverse,full):
    old=(s.hmr_targets.copy(),s.hmr_paid.copy())
    price=Counter();t0=s.t_count()
    rows=[w[36:70:2],w[37:70:2]]
    steps=base.arrange(w)
    base.four.initial(s,w[:36:2],w[1:36:2],False)
    a=s.t_count()
    # Z_i is true on a double start and on every stop. Z_i Z_{i+1}
    # detects a stop; for the final clock use Z_16 alone.
    held=[];debts={}
    t=None
    for i,(u,c,pr) in enumerate(steps):
        tick=s.t_count()
        j=s.alloc(1);z=s.alloc(1)
        front(s,u,c,j,False,z)
        debts[i]=dict(stop=s.hmr(z))
        price['in_control']+=s.t_count()-tick
        operate(s,u,c,pr,rows,False,reverse,price,j,t,full)
        if i<HOLD:held.append(j)
        if i>HOLD:debts[i]['tag']=s.hmr(t)
        t=j
    # The last tag is the zero test of the final scale. Release it here.
    zero(s,steps[-1][0][0],t);s.release(t);price['in_control']+=11
    diagonal(s,steps,rows,reverse,price,full,held)
    j=s.alloc(1);zero(s,steps[-1][0][0],j);price['in_control']+=11
    z=s.alloc(1);s.cx(j,z)
    for i in range(16,-1,-1):
        u,c,pr=steps[i];tick=s.t_count()
        d=debts.pop(i)
        if i>HOLD:
            t=s.alloc(1);zero(s,pr[0],t)
            base.settle_mask(s,d.pop('tag'),[t])
        else:t=held[i-1] if i>0 else None
        base.settle_mask(s,d.pop('stop'),[z])
        assert not d
        price['in_control']+=s.t_count()-tick
        operate(s,u,c,pr,rows,True,reverse,price,j,t,full)
        tick=s.t_count()
        zprev=None
        if i:
            zprev=s.alloc(1);s.ccx(t,j,zprev)
        front(s,u,c,j,True,z)
        price['in_control']+=s.t_count()-tick
        j=t;z=zprev
    assert not debts and s.live==852
    b=s.t_count()
    base.four.initial(s,w[:36:2],w[1:36:2],True)
    price['prepare_both']=a-t0+s.t_count()-b
    assert sum(price.values())==s.t_count()-t0
    assert old==(s.hmr_targets,s.hmr_paid)
    return dict(price)

def solve_gates(s,w,reverse):
    """No controlled permutations of tails. One controlled shear per pair."""
    return core(s,w,reverse,False)

def solve_fixed(s,w,reverse):
    """No length-dependent controlled permutation or shear of either tail."""
    return core(s,w,reverse,True)

def witnesses():
    # Coefficients in {0,1} suffice; all operations agree with GF(4096).
    # B=X^3+1, C=X. Payload J=X. Ascending M=[1,C,XC]=I.
    # After the shear M'=[1,C+1,XC], and D swaps coordinates 1 and 2.
    def change(v,trans):
        x,y,z=v
        return [x,y^x,z] if trans else [x^y,y,z]
    def run(fix):
        f=change([0,1,0],False)
        if fix:f=change(f,False)
        y=[f[0],f[2],f[1]]
        if fix:y=change(y,True)
        return change(y,True)
    correct=run(True);bad=run(False)
    assert correct==[0,0,1] and bad==[1,1,1]
    # At m=2, X^2 is read as X by the finite points 0 and 1.
    assert high_weights(2,2)==(0,1)
    for m in range(2,17):
        for d in (m,m+1):
            w=high_weights(m,d)
            for x in range(m):
                p=powrow(x,d+1);v=0
                for a,b in zip(w,p):v^=M.mul(a,b)
                assert v==p[d]
    return dict(column_example=dict(B=[1,0,0,1],C=[0,1],J=[0,1,0],
                                   correct=correct,without_links=bad,
                                   remainder=[1],second_column=[1,1]),
                interpolation=dict(m=2,polynomial='X^2',finite_residue=[0,1],
                                   truncated=[0,0],all_points_checked=True))

def compare(src,tgt,solver,ref):
    rec=base.gate_test(src,tgt,solver)
    for key in ('rows','input_sha','output_sha'):assert rec[key]==ref[key]
    assert rec['failed_values']==rec['failed_phases']==rec['unclean_scratch']==0
    assert rec['forward_T']==rec['return_T']<66191 and rec['peak_Q']<=889
    assert rec['forward_ledger']==rec['return_ledger']
    assert rec['sign_lane_pairs']==rec['rows']*(rec['HMR_forward']+rec['HMR_return'])
    return rec

def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(name,obj):
    (here/name).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,
                                     ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')

def main():
    refpath=here.parent/'receipts'/'carry17.json'
    ref=base.read(refpath)['VERIFIED']
    baseline=sum(ref['physical'][k] for k in ('forward_T','return_T'))
    assert baseline==132382
    # Imported inputs reads the archived fixtures in 2048-row slices.
    # Filtering is outside the simulated solver. Its only inputs are w and
    # public compilation choices (direction and which circuit to emit).
    x,y,cohorts=base.inputs(False)
    assert len(x)==102468 and json.loads(json.dumps(cohorts))==ref['cohorts']
    assert cohorts['weighted']['linked']==102400 and cohorts['weighted']['doubles']==356
    px,py,h=histories()
    assert h==ref['histories'] and len(px)==20292
    assert h['patterns']==6764 and h['stops']==list(range(18))
    cert=witnesses()
    cases={};brief={}
    for name,solver,cost,tail in [('fixed',solve_fixed,131348,0),
                                  ('shear',solve_gates,121736,135)]:
        print('Checking',name,flush=True)
        a=compare(x,y,solver,ref['physical'])
        b=compare(px,py,solver,ref['synthetic'])
        for key in ('forward_T','return_T','forward_ops','return_ops','peak_Q',
                    'forward_ledger','return_ledger','HMR_forward','HMR_return'):
            assert a[key]==b[key]
        total=a['forward_T']+a['return_T']
        assert total==cost
        brief[name]=dict(entry=solver.__name__,core_both_T=total,
                         local_matched_delta_both_T=baseline-total,peak_Q=a['peak_Q'],
                         sign_lane_pairs=a['sign_lane_pairs']+b['sign_lane_pairs'],
                         tail_cswaps_per_traversal=0,tail_rotations_per_traversal=0,
                         controlled_adds_beyond_head_per_traversal=tail)
        cases[name]=dict(physical=a,synthetic=b,**brief[name])
    projected=dict(build=False,net_saving=None,new_score=None,
                   missing=['Degree drops above two (610 directed rows).',
                            'Upstream tape, scan and whole-circuit qualification.'])
    sources={str(path.relative_to(here.parent)).replace('\\','/'):fingerprint(path)
             for path in [Path(__file__).resolve(),refpath,here.parent/'chair'/'carry17.py',
                          here.parent/'chair'/'split17.py',here.parent/'chair'/'dual_solver17.py',
                          here.parent/'chair'/'all_patterns.py',here.parent/'max_fuse'/'check.py']}
    scope='DQI dual 71-word port only. Fixed schedules with no supplied stop or gap labels.'
    checked=dict(scope=scope,cohorts=cohorts,histories=h,baseline_both_T=baseline,
                 programs=cases,examples=cert,sources_sha256=sources,retained_flags=HOLD)
    write('receipt.json',dict(VERIFIED=checked,PROJECTED=projected))
    write('handoff.json',dict(track='max_shift',scope=scope,baseline_both_T=baseline,
          gate_rows=len(x),weighted_gate_rows=102400,weighted_doubles=356,
          synthetic=h,programs=brief,run=r'python -I -B ..\guard.py check.py',
          core_both_T=brief['shear']['core_both_T'],peak_Q=brief['shear']['peak_Q'],
          entry='solve_gates',constant_control_entry='solve_fixed',
          receipt_sha256=fingerprint(here/'receipt.json'),**projected))
    print('VERIFIED',brief,flush=True)

if __name__=='__main__':main()
