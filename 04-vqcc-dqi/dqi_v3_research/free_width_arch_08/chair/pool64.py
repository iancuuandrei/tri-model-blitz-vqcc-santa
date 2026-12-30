# SPDX-License-Identifier: Apache-2.0
"""A controlled middle product in 24 transient qubits.
Adapted interfaces from free_width_arch_06/chair/recent.py.
Gate and tower library from s3_chien_s2_council_01/neon_walk/check.py.
"""
from local8 import *
from rows35 import wire_layout,make,clear,pa,pack,equal
from recent import prepare,tri,mask
from pivot import xorprod,add,g,bitpack
from functools import cache
C=852
FIELD=g.M6
BASIS=g.quad_basis(12)
def powers(x,n):
    t=1
    for _ in range(n):
        yield t
        t=FIELD[x][t]
def dot(a,b):
    v=0
    for x,y in zip(a,b,strict=True):v^=FIELD[x][y]
    return v
@cache
def plan6(m):
    n=m+3
    assert 4<=m and n<=64
    power=[list(powers(i,n)) for i in range(n)]
    v=[list(row)+[int(i==j) for j in range(n)] for i,row in enumerate(zip(*power))]
    for j in range(n):
        i=next(i for i in range(j,n) if v[i][j])
        v[i],v[j]=v[j],v[i]
        v[j]=[FIELD[g.INV6[v[j][j]]][a] for a in v[j]]
        for k,r in enumerate(v):
            if k!=j and r[j]:v[k]=[a^FIELD[r[j]][b] for a,b in zip(r,v[j])]
    u=[r[n:n+m] for r in v]
    for i,col in enumerate(zip(*power)):
        for j,h in enumerate(zip(*u)):assert dot(col,h)==int(i==j)
    return [(u[i],p[:m][::-1],p[:4]) for i,p in enumerate(power)]
@cache
def cols(c):
    return [FIELD[c][1<<i] for i in range(6)]
@cache
def ops(c):
    return g.cx_ops_for_rows(g.rows_from_cols(cols(c)))
def ax(s,x,y,t):
    if t:s.xor_linear_cols(x,y,cols(t))
def linear(s,x,u):
    i=next(i for i,v in enumerate(u) if v)
    v=u[i]
    def prep():
        for j,w in enumerate(u):
            if i!=j:ax(s,x[j],x[i],FIELD[g.INV6[v]][w])
    prep()
    s.apply_linear(x[i],ops(v))
    def drop():
        s.apply_linear(x[i],ops(v)[::-1])
        prep()
    return x[i],drop
def middle(s,x,y,z):
    # z[h] += sum_i x[i]*y[m-1+h-i]. All coordinates in K=GF(64).
    for left,right,out in plan6(len(x)):
        l,close=linear(s,x,left)
        r,finish=linear(s,y,right)
        def spread():
            for j in range(1,4):ax(s,z[0],z[j],out[j])
        spread()
        xorprod(s,l,r,z[0])
        spread()
        finish()
        close()
@cache
def binary():
    return [(i,j,k) for i in range(6) for j in range(6) for k in g.bits(FIELD[1<<i][1<<j])]
def erase(s,x,y,z):
    # The measured rows are paid in the coefficient basis independently
    # of the point basis used to form them, with no nonlinear data gates.
    m=len(x)
    for h,w in enumerate(z):
        ms=s.hmr(w)
        for k in range(h,m):
            a=x[k];b=y[m-1+h-k]
            for i,j,t in binary():s.pay_cz(ms[t],a[i],b[j])
        s.settle(ms)
def send(s,z,v,arm):
    for w,d in zip(z,v,strict=True):
        if arm==0:add(s,d[:6],d[6:])
        if arm==1:s.apply_linear(d[:6],ops(BASIS['delta'])[::-1])
        for a,b in zip(w,d[6:] if arm==2 else d[:6],strict=True):s.ccx(C,a,b)
        if arm==1:s.apply_linear(d[:6],ops(BASIS['delta']))
        if arm==0:add(s,d[:6],d[6:])
def pooled(s,x,y,v):
    # Extension u^2=u+delta. Three sums over K for 4 outputs at a time.
    for a in x+y+v:s.apply_linear(a,BASIS['to_ops'])
    for arm in (0,1,2):
        def mix():
            if arm==2:
                for a in x+y:add(s,a[6:],a[:6])
        mix()
        a,b=([w[6:] if arm==1 else w[:6] for w in rows] for rows in (x,y))
        z=[s.alloc(6) for _ in range(4)]
        middle(s,a,b,z)
        send(s,z,v,arm)
        erase(s,a,b,z)
        mix()
    for a in x+y+v:s.apply_linear(a,BASIS['from_ops'])
def project(s,d,r,t,v,back):
    def diagonal():
        diag,finish=mask(s,C,d[0])
        pa.flip0(s,diag,t)
        tri(s,d[1:],[],diag,t,v,not back)
        pa.flip0(s,diag,t)
        finish()
    f=s.t_count()
    if not back:diagonal()
    pooled(s,d[1:],r,v)
    if back:diagonal()
    assert s.t_count()-f==450+45*(len(r)+3)+72
def test(src,m,fun=project,stress=None):
    if stress is None:
        flag,defect,raw,after,_,_,inv,_=prepare(src,m)
    else:flag,defect,raw,after,inv=stress
    n=len(flag)
    words,steps=wire_layout()
    a,r,v=steps[m]
    fv=bitpack(flag)[0]
    s=g.ExactGateSim(pack(raw.T)+[fv],n,36,853)
    orig=s.v.copy()
    p=make(s,a[0])
    equal(s,[p],inv)
    setup=s.t_count()
    fun(s,a,r,p,v[:4],False)
    equal(s,words,after.T)
    equal(s,[p],inv)
    assert s.v[C]==fv and not s.hmr_targets and s.live==865
    fw=s.t_count();mid=s.next_mid;ops0=s.ops.copy()
    phase=ag.phase_probe(s,853);ops1=s.ops.copy()
    fun(s,a,r,p,v[:4],True)
    equal(s,[p],inv)
    stop=s.t_count()
    clear(s,a[0],p)
    r=ag.measurement(s,orig,phase,ops0,mid,n,fw,s.t_count()-fw,ops1)
    assert setup==69 and s.t_count()-stop==39 and s.peak==889
    r.update(m=m,inside_fwd=fw-setup,inside_back=stop-fw,control_sha=sha(flag),
             input_hash=sha(raw),output_hash=sha(after),active=pop(flag),
             weighted_active=pop(flag[:102400]),defective=pop(defect>0))
    old=rec6('recent')['VERIFIED']['sites'][str(m)]
    if stress is None and len(src)==103078:
        for key in ('control_sha','active','weighted_active','defective'):assert r[key]==old[key]
        for key in ('input_hash','output_hash','rows','peak_Q'):assert r[key]==old['port'][key]
    r['prior_internal_T']=old['port']['inside_fwd']+old['port']['inside_back']
    r['local_drop_T']=r['prior_internal_T']-r['inside_fwd']-r['inside_back']
    print('VERIFIED',m,n,r['inside_fwd'],r['inside_back'],r['local_drop_T'],r['sign_lane_pairs'],flush=True)
    return r
def main():
    check7()
    fast='--fast' in sys.argv
    src=data6()
    if fast:src=src[-1250:]
    rs={m:test(src,m) for m in ((9,25,33) if fast else range(9,35,2))}
    if fast:return
    q=sum(r['local_drop_T'] for r in rs.values())
    assert q==3744
    done8('pool64',dict(sites=rs,delta=BASIS['delta'],reduction_local_T=q,
        weighted_samples=102400,historical=14,directed=664,
        signs=sum(r['sign_lane_pairs'] for r in rs.values()),
        scope='Isolated controlled A,R,T to A,R,E. Identical port including packet and idle wires.'),
        dict(chart_T=None,net_saving=None,new_score=None,build=False,full_T=None,full_Q=None))
if __name__=='__main__':main()
