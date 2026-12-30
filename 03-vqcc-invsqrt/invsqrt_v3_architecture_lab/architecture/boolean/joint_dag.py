"""Direct 13-output and 7-output XOR-AND synthesis, without a correction
word, a separate rounded square or a forward-only assumption.
"""
from emit import *

def bits(x,n):
    return [(x>>i)&1 for i in range(n)]
def add(bins,expr,j):
    if 0<=j<len(bins) and expr:bins[j].append(expr)
def const(bins,value):
    for i,b in enumerate(bits(value,len(bins))):add(bins,b,i)
def lut(g,signals,tree,digits):
    # A decision is shared across all outputs. Compute one enable, use
    # parent XOR enable for the complementary branch. Only return affine
    # expressions, no separate physical lookup word.
    masks=[0]*digits
    def visit(t,p):
        if isinstance(t,int):
            for i in range(digits):
                if (12-t)>>i&1:masks[i]^=p
            return
        k,l,h=t
        q=g.mul(p,signals[k])
        visit(l,p^q);visit(h,q)
    visit(tree,1)
    return masks

def folded_square(g,m,bins,negative):
    # Write 3*A*(A+1)/32 straight into the target heap.
    # 3*x = 4*x - x. Use bitwise complements and a constant bias.
    a=[w^m[8] for w in m[:8]]
    terms=[]
    for i in range(8):
        terms.append((a[i],i))
        terms.append((a[i],2*i))
        if i<7: # at A=128 all lower digits are zero.
            for j in range(i):
                terms.append((g.mul(a[i],a[j]),i+j+1))
    bias=15 if negative else 16
    for p,k in terms:
        for i,neg in [(k,not negative),(k+2,negative)]:
            if i>=len(bins):continue
            add(bins,p^int(neg),i)
            if neg:bias-=1<<i
    const(bins,bias)

def forward(cap,m,r,tree,upper=False):
    g=Graph(cap)
    d=[1]+list(map(var,V))+[1]
    aa=[1]+list(map(var,r[1:]))
    z=list(map(var,m))
    ctl=d[4:8]+aa[5:9]+[aa[9]^1]+[z[i]^z[7] for i in range(2,7)]
    enc=lut(g,ctl,tree,5)
    if upper:
        # Five-bit modular subtraction of the signed high residual
        # enabled by the leading folded magnitude bit.
        b=[g.mul(ctl[13],q) for q in aa[5:10]]
        enc=g.heap([[x,y^1,int(k==0)] for k,(x,y) in enumerate(zip(enc,b))])
    bins=[[] for _ in range(18)]
    # For positive z add enc-12. For negative z add ~enc-19.
    for i,p in enumerate(enc):add(bins,p^z[8],5+i)
    const(bins,-12<<5)
    for i,b in enumerate(bits(-7,13)):
        if b:add(bins,z[8],5+i)
    for j in range(11):add(bins,aa[min(9,j)],j+7)
    for j,p in enumerate(d):add(bins,p,j+7)
    folded_square(g,z,bins,True)
    result=g.heap(bins)[5:]
    return g,result

def inverse(cap,m,R,upper=False):
    g=Graph(cap)
    d=[1]+list(map(var,V))+[1]
    z=list(map(var,m))
    bins=[[] for _ in range(18)]
    for j,v in enumerate(R):add(bins,var(v),j+5)
    for j,p in enumerate(d):add(bins,p^1,j+7)
    const(bins,-511<<7)
    folded_square(g,z,bins,False)
    # a mod 8 = -(2m+1)d mod 8. For v=4a-sign*t, subtract the
    # low residue and offset by 6 or 7 if positive, by 19 if negative.
    # The remaining deviation is in [0,26] and vanishes on >>5.
    for i in (0,1):add(bins,z[i]^d[i+1],i+8)
    bias=7 if upper else 6
    const(bins,(bias-4-24)<<5)
    for i in range(4):
        if (19-bias)>>i&1:add(bins,z[8],i+5)
    return g,g.heap(bins)[10:]

def low2(c,m,r):
    c.x(r[0])
    for i in range(2):c.xor(r[i+1],ONE,m[i],V[i])

def direct(cap=500,upper=False):
    _,m,r=head9()
    c=blank(cap,[q for q in reversed(range(cap)) if q not in V+F+r+m],'JOINT13')
    R=c.alloc(13)
    # Recover the two affine low bits only through the input here.
    g,out=forward(cap,m,r,read(HOME/('selected.json' if upper else 'logic.json'))['binary_tree'],upper)
    g.emit(c,list(zip(R,out)))
    c.tag('CLEAR7')
    h,y=inverse(cap,m,R,upper)
    h.emit(c,list(zip(r[3:],y)))
    low2(c,m,r)
    c.free_(r)
    permute(c,m+R,M+list(range(1,14)))
    return c

if __name__=='__main__':
    from shift import check_shift
    c=direct()
    print(c.summary(),c.peak,len(c.ops),flush=True)
    check_shift(c,next(test_batches(False)))
    print('direct OK')

