# SPDX-License-Identifier: Apache-2.0
"""Family D price of a concrete sub-28-rotation truncation on the selected topology."""
from exact import *
from build import reflect
def main():
    report=json.loads(Path('selected.json').read_text())
    c=reflect(**report['kw'])
    # Keep only rotations at positions 4..30 and the top three Clifford/T controls.
    for _,a,b in c.layers:
        for t in (a,b):
            t.ops=[op for op in t.ops if op[0]!='ROT' or op[2]>=6]
    c.rot=[r for r in c.rot if r>=6]
    w=np.fromfile(report['fit']+'.raw',dtype='u8')>>6
    target,tol=reference()
    gap=(target[:-1]-target[1:]).view('i8')
    conflict=np.flatnonzero((w[:-1]==w[1:])&(gap>tol[:-1]+tol[1:]))
    i=int(conflict[-1])
    base=[1<<(34+j) for j in range(30)]
    e=(quant(w,base)-target).view('i8')
    # A two-row infeasible subset is sufficient. Keep the actual angular
    # variables, so even arbitrary refits of the same controls are covered.
    A=design(w[i:i+2],list(range(27)))
    rhs=np.r_[tol[i:i+2]-e[i:i+2],tol[i:i+2]+e[i:i+2]]/S
    lp=linprog([0]*27+[-1],A_ub=np.column_stack([np.vstack([A,-A]),np.ones(4)]),
               b_ub=rhs,bounds=(None,None))
    assert lp.success
    v=metrics(e,tol,base)
    v.update(lp_upper_units=lp.x[-1]*S,lp_scope='two conflicting inputs, 27 free angle corrections')
    data=dict(c.stats(),N=N,positions=30,conflicting_pairs=len(conflict),witness=[i+1,i+2],
              gap=int(gap[i]),sum_tolerance=int(tol[i]+tol[i+1]),lp=v)
    assert v['lp_upper_units']<0
    Path('sub28.json').write_text(json.dumps(data,indent=2))
    print(data['conflicting_pairs'],data['witness'],v['failed'],v['margin'])
if __name__=='__main__':main()
