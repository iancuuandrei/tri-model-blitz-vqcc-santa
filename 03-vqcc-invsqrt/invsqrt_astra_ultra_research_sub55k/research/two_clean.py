# SPDX-License-Identifier: Apache-2.0
"""A two-clean inverse addition of arbitrary length, including constant and
repeated source digits. Each ghost family is dispatched by highest active bit.
Recursion only visits strictly shorter prefixes and uses the same two lines.
"""
from core import NW,ONE
from functools import lru_cache
from fractions import Fraction
@lru_cache(None)
def expected(r):
    # Number of in-register carries (excluding the final target toggle).
    return Fraction(r)+sum((1+expected(j-2))*Fraction(1,2**(r-j)) for j in range(2,r))
def reverse_two(c,src,tgt,cin,debts):
    n=len(tgt)
    src=(list(src)+[None]*n)[:n]
    if n<=2:
        NW.game_add(c,src,tgt,cin,debts,len(c.free));return
    bank=c.free[:]
    def lin(w,m):
        if w[0]=='w':
            c.z(w[1],m)
            if w[2]:c.neg(m)
        elif w[1]:c.neg(m)
    def write(i,carry):
        NW._xor_src(c,src[i],tgt[i])
        NW._xor_lit(c,carry,tgt[i])
    first=NW._lit(cin)
    write(0,first)
    start=0
    while start<=n-2:
        f=NW._form_s(src[start],tgt[start],first)
        if f[0]=='and':break
        first=('k',f[1]) if f[0]=='const' else ('w',f[1],f[2])
        start+=1
        write(start,first)
    if start==n-1:return
    L=n-2-start
    def desc(r,lo):
        return NW._form_s(src[start+r-1],tgt[start+r-1],lo)
    def place(r,lo):
        _,a,b,basis=desc(r,lo)
        NW._emit(c,basis)
        t=c.and_compute(a,b)
        NW._emit(c,basis[::-1])
        NW._xor_lit(c,lo,t)
        return ('w',t,0)
    def remove(r,lo,hi):
        _,a,b,basis=desc(r,lo)
        NW._xor_lit(c,lo,hi[1])
        NW._emit(c,basis);c.and_erase(a,b,hi[1]);NW._emit(c,basis[::-1])
    def repay(r,lo,m):
        f=desc(r,lo)
        if f[0]=='const':lin(('k',f[1]),m)
        elif f[0]=='alias':lin(('w',f[1],f[2]),m)
        else:
            _,a,b,basis=f
            lin(lo,m)
            NW._emit(c,basis);c.cz(a,b,m);NW._emit(c,basis[::-1])
    def repay_pair(r,lo,m):
        repay(r,lo,m)
        _,x,y,basis=desc(r-1,lo)
        z=tgt[start+r-1];b=src[start+r-1]
        NW._xor_src(c,b,z);c.x(z)
        NW._emit(c,basis);c.ccz(x,y,z,m);NW._emit(c,basis[::-1])
        c.x(z);NW._xor_src(c,b,z)
    def final(lo):
        _,x,y,basis=desc(L+1,lo)
        NW._emit(c,basis);c.ccx(x,y,tgt[-1]);NW._emit(c,basis[::-1])
        write(n-1,lo)
    def advance(r,first_pass,finish,owed):
        carry={0:first};ghosts={}
        def clear(i):
            t=carry.pop(i)[1]
            ghosts[i]=c.hmr(t);c.free_([t])
        for i in range(1,r+1):
            carry[i]=place(i,carry[i-1])
            if i in owed:c.z(carry[i][1],owed[i])
            if first_pass:write(start+i,carry[i])
            if 2<=i<r:
                if i==2:remove(1,first,carry.pop(1))
                else:clear(i-1)
        finish(carry[r])
        if r:
            remove(r,carry[r-1],carry.pop(r))
        if r>2:clear(r-1)
        elif r==2:remove(1,first,carry.pop(1))
        assert not set(carry)-{0}
        for j in range(r-1,1,-1):
            outcome=ghosts[j]
            def pay(last):
                if j-1 in ghosts:repay(j-1,last,ghosts[j-1])
                repay_pair(j,last,outcome)
            c.push_cond(outcome)
            advance(j-2,False,pay,ghosts)
            c.pop_cond()
            for h in range(2,j):c.bit_store0(ghosts[h],outcome)
    advance(L,True,final,{r-start:m for r,m in debts.items() if r>start})
    assert set(c.free)==set(bank)
    c.free=bank
def add(c,src,tgt,cin=None):
    if not tgt:return
    original=c.free[:];before=len(c.ops)
    debt=NW.fwd(c,src,tgt,cin)
    def undo():
        c.flip(tgt);reverse_two(c,src,tgt,cin,debt);c.flip(tgt)
    c.install(before,undo,original)
