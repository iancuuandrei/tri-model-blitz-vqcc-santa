# SPDX-License-Identifier: Apache-2.0
"""A support gate for proposed drop-in forward words. No changed gate claimed."""
from limited import *
import difflib,contextlib,tempfile
from collections import Counter,defaultdict
from itertools import product
import numpy as np
snippet='''
def _checked_lane(net, length):
    """Check all simultaneous supported shifts, including the empty end slots."""
    for k in range(10):
        slots = list(range(length-k)) + [None]*k
        for _, a, b, terms in net:
            assert 0 <= a < length and 0 <= b < length and a != b
            if sum(k >= j for j in terms) % 2:
                slots[a], slots[b] = slots[b], slots[a]
        target = [None]*k + list(range(length-k))
        if slots != target:
            raise ValueError(("unsupported shift", length, k, slots, target))
    return net


NET11 = _checked_lane(NET11, 11)
NET10 = _checked_lane(NET10, 10)
'''
def patch(src):
    name='vendor/norm_root.py'
    old=(src/name).read_text(encoding='utf-8')
    anchor='# Exact odd normalized replacements'
    assert old.count(anchor)==1
    new=old.replace(anchor,snippet+'\n'+anchor)
    diff=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+name,'b/'+name))
    (HERE/'support.patch').write_text(diff,encoding='utf-8',newline='\n')
    (src/name).write_text(new,encoding='utf-8',newline='\n')
def pack(v):
    return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def simulate(ops,q,full,controls,debt):
    s=defaultdict(int,debt); stack=[]; n=0;zps=[]
    for op in ops:
        g=op[0]
        if g in ('BBEG','BEND'):continue
        if g=='PUSH':stack.append(controls[op[1]]);continue
        if g=='POP':stack.pop();continue
        if not all(stack):continue
        if g=='BST0':controls[op[1]]&=1-controls[op[2]]
        elif g=='HMR':
            _,a,b=op
            if b in controls:s[None]^=q[a] if controls[b] else 0
            else:s[b]^=q[a]
            q[a]=0
        elif g=='X':
            _,a,c=op;assert c==None
            q[a]^=full
        elif g=='CX':
            _,a,b,c=op;assert c==None
            q[b]^=q[a]
        elif g=='CSWAP':
            _,c,a,b=op
            v=q[c]&(q[a]^q[b]);q[a]^=v;q[b]^=v;n+=1
        elif g in ('ANDC','CANDC','CCX','ANDE'):
            a,b,z=op[1:4]; v=q[a]&q[b]
            if g=='CANDC' and not controls[op[4]]:continue
            if g=='ANDE':assert q[z]==v
            elif g!='CCX':assert not q[z]
            q[z]^=v;n+=int(g!='ANDE')
        elif g=='ZP':
            _,a,t,c=op;assert c==None and t==1<<61
            zps.append(q[a])
        elif g in ('Z','CZ','CCZ'):
            l=len(g);cond=op[l+1] if len(op)==l+2 else None
            if cond in controls:
                if not controls[cond]:continue
                cond=None
            v=full
            for w in op[1:l+1]:v&=q[w]
            s[cond]^=v
            if g=='CCZ':n+=.5 if cond!=None else 1
        else:raise ValueError(op)
    assert not stack and not any(s.values())
    return n,zps
def check(forced_count=2,reverse_price=42.75):
    from core import Tape,norm_root
    c=Tape(36);c.tag('NORM')
    F=norm_root.st_norm(c,list(range(22)))
    assert F==[22,23,25,29] and c.free==[35,32,34,33,27,31,30,26,24,28]
    inv=c.rev(c.ops);forced=set()
    for o in inv:
        if o[0]=='PUSH':forced.add(o[1])
        if o[0]=='CANDC':forced.add(o[4])
        if o[0]=='BST0':forced.update(o[1:])
    hmr={o[2] for o in inv if o[0]=='HMR'}
    assert len(forced)==forced_count and forced<=hmr and c.fold_e_phase not in hmr
    tallies=Counter();classes=Counter()
    for lo in range(1,N+1,65536):
        x=np.arange(lo,min(lo+65536,N+1),dtype=np.int64)
        k=sum((x<4**i).astype(np.int64) for i in range(2,11));k[x<=3]=8
        classes.update({int(j):int(v) for j,v in enumerate(np.bincount(k))})
        w=x<<(2*k)
        for t,a in enumerate((4194301,1527887,1600561),1):w[x==t]=a
        ini=[pack(x>>i&1) for i in range(22)]+[0]*14
        norm=[pack(w>>i&1) for i in range(22)]+[0]*14
        for j,h in enumerate(F):norm[h]=pack(k>>j&1)
        full=(1<<len(x))-1
        q=ini.copy()
        n,zps=simulate(c.ops,q,full,{}, {None:pack((x==2)|(x==3))})
        assert q==norm and n==52 and zps==[pack(((x>=16)&(x<=63))|((x>=4)&(x<=7))|(x==2))]
        for v in product(range(2),repeat=len(forced)):
            q=norm.copy()
            n,zps=simulate(inv,q,full,dict(zip(sorted(forced),v)),{c.fold_e_phase:pack(k>=7)})
            assert q==ini and not zps
            tallies[v,n]+=len(x)
    cost=sum(n for v,n in tallies)/(1<<forced_count)
    assert len(tallies)==1<<forced_count and all(t==N for t in tallies.values()) and cost==reverse_price
    return dict(pass_rows=N,k_histogram=dict(classes),forward_products=c.toffolis_exp(),reverse_products=cost,
        low_angle_eighth='16..63 or 4..7 or 2',high_angle_half='2 or 3',inverse_debt='[k>=7] * fold_e_phase',
        conditional_sign_variables=sorted(forced),symbolic_inverse_hmrs=len(hmr-forced),
        temporary_AND_erases=[sum(g[0]=='ANDE' for g in ops) for ops in (c.ops,inv)],
        branches=[dict(inputs=d,assignment=t,expected_cost=n) for (t,n),d in tallies.items()],
        residual_signs=0,dirty_outputs=0,scale_wires=F,pool=c.free,peak_wires=c.peak)
if __name__=='__main__':
    frozen()
    with tempfile.TemporaryDirectory(dir=HERE) as name:
        src=Path(name).resolve()
        assert src.parent==HERE
        with zipfile.ZipFile(ARCHIVE) as z:
            assert all((src/p).resolve().is_relative_to(src) for p in z.namelist())
            z.extractall(src)
        (src/'tmp').mkdir(exist_ok=True)
        patch(src);use(src)
        proof=check()
        import build,ledger,audit_cost
        out=src/'output'
        with (HERE/'build.log').open('w',encoding='utf8') as f,contextlib.redirect_stdout(f):
            build.build()
            ledger.compute('output')
        c=audit_cost.count(out/'invsqrt.kmx')
        assert c['expected']==1426
        stage=json.loads((out/'stages.json').read_text())
        assert stage==json.loads((KEY/'output/stages.json').read_text())
        assert digest(out/'invsqrt.kmb')==digest(KEY/'output/invsqrt.kmb')=='a8394e92e2b78133aa2b82d186471c7ab2873d9180276655837221f8a0ea5bd4'
        assert digest(out/'invsqrt.kmx')==digest(KEY/'output/invsqrt.kmx')
        save('release.json',dict(norm=proof,source_sha256=digest(ARCHIVE),patch_sha256=digest('support.patch'),
            kmb_sha256=digest(out/'invsqrt.kmb'),kmx_sha256=digest(out/'invsqrt.kmx'),stage=stage['stages'][0],
            full_expected=stage['expected_score'],removed=0,exact_count=c,build_log_sha256=digest('build.log')))

