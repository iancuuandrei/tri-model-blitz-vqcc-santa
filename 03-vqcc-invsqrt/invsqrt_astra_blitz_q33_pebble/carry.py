# SPDX-License-Identifier: Apache-2.0
"""One-shot reversible ripple game. Optimize exact doubled expected cost.
Carries in the lower prefix may be stored destructively in operand bits.
The clean suffix uses contiguous checkpoints or explicit one-pass ghosts.
"""
from functools import lru_cache
from core import NW, ONE
from ortools.sat.python import cp_model as sat

reports={}
@lru_cache(None)
def checkpoints(L,C):
    # A path from (0,0) to end chooses a partition of the carry chain.
    # An interior block leaves its last carry on the board. It can therefore
    # be measured at exit and repaired using its lower neighbour, prob 1/2.
    if L==0: return (('top',),),1.
    if C<min(2,L): return None,float('inf')
    m=sat.CpModel()
    edges=[]
    start=(0,0)
    end=(L,-1)
    for k in range(min(L,C)):
        for i in range(k,L):
            if k==0 and i:continue
            for b in range(1,min(C-k,L-i)+1):
                dest=(i+b,k+1) if i+b<L else end
                edges.append(((i,k),dest,b,0 if dest==end else b-1,m.new_bool_var('seg')))
    nodes={start,end}|{a for e in edges for a in e[:2]}
    for p in sorted(nodes):
        m.add(sum(z for i,j,b,d,z in edges if i==p)-sum(z for i,j,b,d,z in edges if j==p)==int(p==start)-int(p==end))
    m.minimize(sum(d*z for _,_,_,d,z in edges))
    so=sat.CpSolver()
    so.parameters.num_search_workers=1
    st=so.solve(m)
    costs=[]
    if st==sat.OPTIMAL:
        chunks=tuple(b for i,j,b,d,z in edges if so.value(z))
        mv=tuple(NW._moves_from_sizes(L,chunks))
        val=NW.run_moves(L,C,mv)
        assert val*2==so.best_objective_bound+2*(L+1)
        costs.append((val,mv))
    else: assert st==sat.INFEASIBLE
    # Enumerate static non-contiguous main lines too. An internal carry
    # is placed once. All simultaneous removals are highest-first.
    if C<=4 and L<=12 and not costs:
        extra=enumerate_sparse(L,C)
        if extra:costs.append(extra)
    if not costs:return None,float('inf')
    val,mv=min(costs)
    return mv,val

@lru_cache(None)
def enumerate_sparse(L,C):
    # State after a placement, before the next placement. Pending phases
    # attach to the closest lower surviving carry. NW.run_moves independently
    # replays the resulting optimal sequence, validating all repair traces.
    @lru_cache(None)
    def visit(i,live,pending):
        if i>L:
            assert L in live
        best=None
        def walk(board,owed,k,moves,cost):
            nonlocal best
            if best and cost>best[0]:return
            if i>L:
                if not board:
                    penalty=0
                    for g in owed:
                        q=NW._peb(g-1,C)
                        if q is None:return
                        penalty+=q[0]
                    item=(cost+penalty,moves)
                    if best is None or item<best:best=item
            elif len(board)<C:
                sub=visit(i+1,board+(i,),owed)
                if sub:
                    item=(cost+sub[0],moves+(('place',i),)+sub[1])
                    if best is None or item<best:best=item
            for j in reversed(board):
                if j>=k or (j==i-1 and i<=L):continue
                pending2=[]
                aug=0
                for g in owed:
                    an=max((b for b in board if b<g),default=0)
                    if an!=j:
                        pending2.append(g)
                    else:
                        q=NW._peb(g-j-1,C-len(board))
                        if q is None:break
                        aug+=q[0]
                else:
                    ghost=j!=1 and j-1 not in board
                    if ghost:pending2.append(j)
                    walk(tuple(b for b in board if b!=j),tuple(sorted(pending2)),j,
                         moves+(('ghost' if ghost else 'remove',j),),cost+aug)
        walk(live,pending,L+1,(('top',),) if i>L else (),0)
        return best
    v=visit(1,(),())
    if not v:return None
    h,moves=v
    value=L+1+h/2
    assert NW.run_moves(L,C,moves)==value
    return value,moves

# The vendored emitter calls this API when generating the inverse.
NW.plan=checkpoints

@lru_cache(None)
def choose(src,cin,n,fwd,rev):
    F=NW.free_prefix(src,n,cin)
    L=n-2-F
    if L<=0:return ('free',0)
    options=[]
    if fwd>=min(2,L):
        for d in range(L+1):
            # MAJ prefix may use a data input as carry only if distinct.
            if d:
                if not (F==1 or (not F and isinstance(cin,int))): break
                if not isinstance(src[F+d-1],int):break
            mv,c=checkpoints(L-d,rev)
            if mv is not None:
                options.append((int(2*(L+1+2*d+c)),'game',d))
    # A wholly dirty double sweep, with a suffix of columns kept clean.
    if F in (0,1) and (F or isinstance(cin,int)) and all(isinstance(s,int) for s in src[F:n-2]):
        options.append((2*(2*(L+1)+max(0,L-fwd)+max(0,L-rev)),'hybrid',0))
    if not options:return ('fallback',0)
    price,kind,d=min(options)
    reports[(L,fwd,rev,kind,d)]=price/2
    return kind,d

def ripple(c,src,tgt,cin,debts,d,bank,hybrid=False):
    """Prefix uses dirty MAJ, suffix uses the selected game or a clean stack."""
    n=len(tgt)
    F=NW.free_prefix(src,n,cin)
    if hybrid:
        d=max(0,n-2-F-bank)
    if d==0:
        NW.game_add(c,src,tgt,cin,debts,bank)
        return
    lo=tgt[0] if F else cin
    stack=[]
    for j in range(F,F+d):
        a,b=src[j],tgt[j]
        c.cx(a,b);c.cx(a,lo);c.ccx(lo,b,a)
        if j+1 in debts:c.z(a,debts[j+1])
        stack.append((a,b,lo))
        lo=a
    p=F+d
    NW.game_add(c,src[p:],tgt[p:],lo,{r-p:v for r,v in debts.items() if r>p},bank)
    for a,b,w in reversed(stack):
        c.ccx(w,b,a);c.cx(a,w);c.cx(w,b)
    if F:c.x(tgt[0])

def add(c,src,tgt,cin=None,extra=()):
    import core
    n=len(tgt)
    src=(list(src)+[None]*n)[:n]
    if n<3:return original(c,src,tgt,cin,extra)
    bank=c.free+c.extra+list(extra)
    assert len(set(bank))==len(bank) and not set(bank)&(set(tgt)|set(src)|{cin})
    kind,d=choose(tuple(src),cin,n,len(c.free),len(bank))
    if kind in ('free','fallback'):return original(c,src,tgt,cin,extra)
    start=len(c.ops)
    if kind=='hybrid':
        debts={}
        ripple(c,src,tgt,cin,debts,0,len(c.free),True)
    else:
        debts=NW.fwd(c,src,tgt,cin)
    def undo():
        c.flip(tgt)
        ripple(c,src,tgt,cin,debts,d,len(bank),kind=='hybrid')
        c.flip(tgt)
    c.install(start,undo,bank)
    z=c.ops[start:]
    c.rows.append([c.tags[-1][1],list(tgt),src,cin,len(c.free),len(bank),c.toffolis_exp(z),c.toffolis_exp(c.rev(z)),kind,d])

import core
original=core.plus
def activate():
    import front, h1, bm, stream
    core.plus=front.plus=h1.plus=bm.plus=stream.plus=add

if __name__=='__main__':
    for w in range(2,7):
        print(w,[checkpoints(L,w)[1] for L in range(1,13)],flush=True)
