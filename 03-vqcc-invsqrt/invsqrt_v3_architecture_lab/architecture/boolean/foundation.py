"""Shared environment and measured 9+10 arithmetic."""
from pathlib import Path
import sys,os,math,json,hashlib
import numpy as np
from functools import lru_cache
HOME=Path(__file__).resolve().parent
ARCH=HOME.parent
BASE=ARCH/'implicit'
sys.path[:0]=[str(BASE),str(ARCH/'joint')]
from packed import first9,inputx,second,main,observable,offset,reference,wrap,N
from gates9 import head9,tail10,join,V,F,frame
from primitives import K,Tape,ONE,dirty,product,add0,lookup,fan
from gates import Graph,parity,indices,var,expand,affine,product_gate,table
from support import xor_fn
from core import row,plus,NW
import close as impl
from collections import Counter

M=[14]+list(range(26,34))
D=[3]+list(range(4,13))+M
X=list(range(22))
def read(p):return json.loads(Path(p).read_bytes())
def save(p,entry):
    (HOME/p).write_text(json.dumps(entry,indent=2)+'\n')

def test_batches(full=True):
    n=N if full else 8192
    for i in range(0,n,65536):
        x=np.arange(i+1,min(i+65536,n)+1,dtype=np.int64)
        if not full:x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
        yield x
def blank(cap,free,tag):
    c=Tape(cap)
    c.variant='root'
    c.free=list(free)
    c.live=c.peak=cap-len(free)
    c.tag(tag)
    return c
def cut(c):return len(c.ops)
def back(c,at):return c.mirror(c.ops[at:])
def price(c,ops=None):return c.toffolis_exp(ops)
def ctr(c,cs,t):
    cs=list(cs)
    product(c,cs,t,dirty(c,cs+[t],max(0,len(cs)-2)))
def ccx_vec(c,cs,dst):
    if dst:
        fan(c,dst,cs,dirty(c,cs+dst,max(0,len(cs)-2)))
def diff(c,src,dst):
    c.flip(dst)
    add0(c,src,dst)
    c.flip(dst)
def flipby(c,control,word):
    for w in word:c.cx(control,w)
def add_ctrl(c,control,word):
    # Unsigned controlled increment with no extra clean wire.
    add0(c,[control],word)
def sign_reg(c,w,word):
    for x in word:c.cx(w,x)
def guard(c,cs,w):
    if cs:ctr(c,cs,w)
    else:c.x(w)
def pa(x):return [int(y) for y in x]

