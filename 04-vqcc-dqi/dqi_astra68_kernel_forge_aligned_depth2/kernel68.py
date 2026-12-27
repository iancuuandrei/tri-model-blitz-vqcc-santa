# SPDX-License-Identifier: Apache-2.0
"""Optional #55-Clean building blocks. Rows are x0, x1, [x2]. Columns y0,y1.
All operands and all dirty word targets must be pairwise disjoint.
There is deliberately no auto-install in the registered decoder.
"""
from functools import cache
import tensor as t
# Two published witnesses transcribed from Neon #51 verify_all_breakthroughs.py.
# Each triple (L,R,W) toggles W when the parities L and R of the input are both 1.
OUT2X2_GF8_23 = (
    (3, 1728, 16),
    (9, 704, 466),
    (40, 2880, 2080),
    (2, 1152, 133),
    (5, 320, 2340),
    (6, 3456, 1560),
    (10, 192, 146),
    (19, 64, 45),
    (36, 2304, 8),
    (1, 576, 490),
    (45, 320, 2336),
    (54, 3072, 1536),
    (16, 1024, 2733),
    (25, 128, 448),
    (36, 256, 576),
    (24, 1536, 1024),
    (45, 2560, 32),
    (48, 384, 1755),
    (4, 256, 585),
    (8, 512, 4050),
    (32, 2304, 520),
    (54, 384, 1563),
    (18, 1088, 173),
)
OUT2X2_GF16_33 = (
    (134, 57344, 30208),
    (12, 3072, 14995),
    (15, 47872, 52226),
    (17, 49408, 2304),
    (6, 26112, 30305),
    (238, 28160, 26129),
    (8, 34816, 1542),
    (1, 256, 2313),
    (75, 2816, 52736),
    (14, 60928, 26128),
    (28, 53248, 14848),
    (209, 49152, 2464),
    (4, 65280, 49344),
    (204, 56320, 14992),
    (232, 24576, 1553),
    (68, 64256, 49152),
    (240, 45056, 60450),
    (110, 32768, 26214),
    (208, 56576, 39584),
    (221, 7424, 37024),
    (102, 34304, 30310),
    (244, 1024, 49186),
    (191, 3840, 52428),
    (136, 59392, 1536),
    (205, 4096, 37008),
    (192, 52224, 14736),
    (255, 46080, 52258),
    (13, 3328, 37034),
    (96, 1536, 29030),
    (187, 20224, 52940),
    (224, 3584, 26385),
    (11, 17408, 52780),
    (176, 16384, 11980),
)
def _lin(terms,n):
    return tuple(t.value(terms,1<<i) for i in range(n))

def _mixed16(m):
    # Reuse the published five-cross-term leaf and share the four unary
    # corrections per operand. A linear part remains from Boolean squares.
    leaf=t.leaf(4)
    cross,first,second=leaf[:5],leaf[5:9],leaf[9:]
    terms=[]
    for i in range(m):
        for j in range(2):
            def proj(u):return ((u&15)<<(4*i))^((u>>4)<<(4*(m+j)))
            for l,r,w in cross:terms.append((proj(l),proj(r),w<<(4*(2*i+j))))
        for l,r,w in first:terms.append((l<<(4*i),r<<(4*i),(w*17)<<(8*i)))
    for j in range(2):
        for l,r,w in second:
            terms.append((l<<(4*(m+j-1)),r<<(4*(m+j-1)),sum(w<<(4*(2*i+j)) for i in range(m))))
    return tuple(terms)

def _toom64():
    # Evaluate a quadratic over GF(4) at all five projective points.
    from polarized_gf16_kernels import OUTER2X2_GF4_11 as leaf
    mul=lambda a,b:t.mul(a,b,6,0x43)
    beta=next(a for a in range(2,64) if mul(a,a)^a==1)
    cols=[mul(t.pw(2,j,mul),b)for j in range(3)for b in (1,beta)]
    lut=t.gauss((u,1<<i)for i,u in enumerate(cols))
    assert len(lut)==6
    co=[t.red(lut,1<<i)for i in range(6)]
    def at(x,p):
        if p==4:return x>>4
        return (x&3)^t.M4((x>>2)&3,p)^t.M4(x>>4,t.M4(p,p))
    forms=[t.rows([at(x,p)for x in co],2)for p in range(5)]
    def evalpair(x,y):
        return sum(t.M4(at(x,p),at(y,p))<<(2*p)for p in range(5))
    rec=t.gauss((evalpair(x,y),mul(1<<i,1<<j))for i,x in enumerate(co)for j,y in enumerate(co))
    assert len(rec)==10
    terms=[]
    for p,F in enumerate(forms):
        inp=[v<<(6*j)for j in range(4)for v in F]
        for l,r,w in leaf:
            mask=sum(t.red(rec,((w>>(2*j))&3)<<(2*p))<<(6*j) for j in range(4))
            terms.append((t.act(inp,l),t.act(inp,r<<4),mask))
    return tuple(terms)

@cache
def plan(degree,m=2):
    if (degree,m)==(3,2):terms=OUT2X2_GF8_23
    elif (degree,m)==(4,2):terms=OUT2X2_GF16_33
    elif (degree,m)==(4,3):terms=_mixed16(m)
    elif (degree,m)==(6,2):terms=_toom64()
    else:raise ValueError((degree,m))
    assert len(terms)=={(3,2):23,(4,2):33,(4,3):50,(6,2):55}[degree,m]
    return tuple(terms),_lin(terms,degree*(m+2))

def outer(builder,xs,ys,targets):
    """Emit targets[i][j] ^= xs[i] * ys[j] using CNOT and CCX only."""
    from polarized_gf16_kernels import _emit_same_reg_fanout
    d=len(xs[0]);m=len(xs)
    assert len(ys)==2 and len(targets)==m and all(len(row)==2 for row in targets)
    words=[*xs,*ys,*(word for row in targets for word in row)]
    assert all(len(w)==d for w in words)
    src=[q for w in words[:m+2] for q in w]
    dst=[q for w in words[m+2:] for q in w]
    assert len(set(src+dst))==len(src)+len(dst)
    terms,lin=plan(d,m)
    for x,col in zip(src,lin,strict=True):
        for j,q in enumerate(dst):
            if col>>j&1:builder.cx(x,q)
    for l,r,w in terms:_emit_same_reg_fanout(builder,src,l,r,[dst],[w])
    return len(terms)

def xor_dag(builder,source,targets,gates,outputs):
    """Output masks index source followed by AND values in topological order.
    Internal gates have one clean qubit each. Leaves go straight to dirty
    fanout targets. Only one measurement bit need be live at once.
    """
    from polarized_gf16_kernels import _pivots_same_reg, _emit_same_reg_fanout
    n=len(source);N=n+len(gates)
    assert len(set([*source,*targets]))==n+len(targets)==n+len(outputs)
    assert all(0<=m<(1<<N) for m in outputs)
    for i,(l,r) in enumerate(gates,n):
        if not (0<l<(1<<i) and 0<r<(1<<i) and l!=r):raise ValueError((i,l,r))
    used=0
    for l,r in gates:used|=l|r
    internal=[i for i in range(n,N) if used>>i&1]
    if builder.num_allocated_qubits+len(internal)>889:raise ValueError('insufficient clean qubits')
    signals=list(source)
    slots=list(range(n));history=[]
    def pack(x):
        return sum(((x>>s)&1)<<i for i,s in enumerate(slots))
    def pivot(l,r):
        return _pivots_same_reg(builder,signals,l,r)
    def undo(moves):
        for i,j in reversed(moves):builder.cx(signals[i],signals[j])
    def fan(i):
        return sum(((m>>i)&1)<<j for j,m in enumerate(outputs))
    for j,m in enumerate(outputs):
        for i,q in enumerate(source):
            if m>>i&1:builder.cx(q,targets[j])
    for i,(u,v) in enumerate(gates,n):
        l,r=pack(u),pack(v)
        w=fan(i)
        if i not in internal:
            if w:_emit_same_reg_fanout(builder,signals,l,r,[targets],[w])
            continue
        a,b,moves=pivot(l,r)
        q=builder.alloc_qubits(1);builder.ccx(a,b,q[0]);undo(moves)
        for j,tgt in enumerate(targets):
            if w>>j&1:builder.cx(q[0],tgt)
        history.append((l,r,q));signals.append(q[0]);slots.append(i)
    for l,r,q in reversed(history):
        assert signals.pop()==q[0]
        m=builder.alloc_bits(1)
        builder.hmr(q,m)
        a,b,moves=pivot(l,r)
        builder.push_condition(m[0])
        builder.cz(a,b)
        builder.pop_condition()
        undo(moves)
        builder.free(m);builder.free(q)
    return len(internal)
