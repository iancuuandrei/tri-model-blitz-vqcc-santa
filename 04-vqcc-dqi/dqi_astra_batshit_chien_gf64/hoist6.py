# SPDX-License-Identifier: Apache-2.0
"""Six-point extrapolation of two double-node corrections before the query sweep.

Independent field model only. The transparent two-pass schedule costs too much
live storage to be selected by the native 889..900 compiler.
"""
from pathlib import Path
import json, random
from functools import reduce
from operator import xor

ROOT=Path(__file__).resolve().parent
EXP=[1]
for j in range(4094):
    x=EXP[-1]<<1
    EXP.append(x^(0x1053 if x&4096 else 0))
assert len(set(EXP))==4095
LOG=[0]*4096
for j,v in enumerate(EXP): LOG[v]=j
EXP+=EXP
def mul(x,y):return EXP[LOG[x]+LOG[y]] if x and y else 0
def inv(x):
    assert x
    return EXP[4095-LOG[x]]
def sqrt(x):return EXP[(2048*LOG[x])%4095] if x else 0
def prod(x,y):
    a,b=x&4095,x>>12
    c,d=y&4095,y>>12
    ac=mul(a,c)
    return ac^mul(2048,mul(b,d))^((mul(a^b,c^d)^ac)<<12)
def cap(j):return 2048^(2*j)^mul(2*j,2*j)
def psi(j,z):return prod(z,z)^z^cap(j)
def ev(v,z):return v[0]^prod(v[1],z)
def radical(v,j,z):return sqrt(v[0])^prod(sqrt(v[1]),z^sqrt(cap(j)))

def sweep(v,z,Y):
    n,d,e=Y,1,0
    for j in range(3):
        div=inv(psi(j,z))
        if j:
            A=v[2*j-1]
            e^=prod(n,sqrt(A[1]))
            n,d=prod(d^prod(ev(A,z),n),div),n
        B=v[2*j]
        e^=prod(n,radical(B,j,z))
        n,d=prod(d^prod(ev(B,z),n),div),n
        e=prod(e,div)
    return prod(e,prod(psi(0,z),prod(psi(1,z),psi(2,z))))

def factors(v,z):
    p,A,B,C,D=v
    q0,q1,q2=(psi(j,z) for j in range(3))
    x0,x1,x2=[radical(t,j,z) for j,t in enumerate((p,B,D))]
    m=prod(q2,sqrt(C[1]))^prod(x2,ev(C,z))
    k=prod(q2,x1)^prod(q1,x2)^prod(m,ev(B,z))
    c=prod(q1,m^prod(q2,sqrt(A[1])))^prod(k,ev(A,z))
    h=prod(prod(q1,q2),x0)^prod(q0,k)^prod(c,ev(p,z))
    return c,h

def interp(z):
    return [reduce(prod,(prod(z^j,inv(i^j)) for j in range(6) if j!=i),1) for i in range(6)]

def check():
    rng=random.Random(2741)
    weights={a:interp((2*a)^4096) for a in range(3,17)}
    tested=0
    for j in range(2048):
        v=[(rng.randrange(4096),rng.randrange(4096)) for _ in range(5)]
        if j<12:v=[((1<<j),0)]*5
        points=[factors(v,p) for p in range(6)]
        for a,L in weights.items():
            z=(2*a)^4096
            c,h=(reduce(xor,(prod(k,t[idx]) for k,t in zip(L,points))) for idx in (0,1))
            assert (c,h)==factors(v,z)
            Y=rng.randrange(1<<24)
            assert prod(c^prod(h,Y),inv(mul(psi(1,z),psi(2,z))))==sweep(v,z,Y)
            tested+=1
    # Retain six numerator values, with m,k,c evaluated per point. Measured
    # cleanup of h recomputes m,k,c and then clears that stack by HMR.
    setup=6*(4+3)*42
    new=setup+14*99
    old=546+15*99
    per_dir=3*(183+198-198)+11*(332-198)+old-new-(99+84+99)
    data=dict(tested=tested,failed=0,stages=[3,16],points=6,raw_ancilla_words=9,
              arithmetic_setup=setup,unhoisted_node_two_charge=282,
              extra_vs_stage_b=new-old,isolated_estimate_saved_per_direction=per_dir,
              width_with_carry=864+9*12,width_with_fully_available_carry=840+9*12,
              admitted=False,reason="This explicit interpolation schedule needs 108 workspace wires. No fits at Q <= 900. This is not a lower bound for other schedules. Chart transitions and carry restoration are unpriced.")
    (ROOT/'receipts/hoist6.json').write_text(json.dumps(data,indent=2))
    print(data)
if __name__=='__main__':check()
