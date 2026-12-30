# SPDX-License-Identifier: Apache-2.0
"""Direct h x middle -> one-bit accumulator -> low selector. No carriers for 2|3|6 or 1|2|8."""
from emit import *
def splitmask(mask):return list(each(mask&((1<<128)-1))),mask>>128
def make(k,A,l,m,wide=False):
    b=l+m;B=1<<b;H=(A+B-1)//B
    assert (l,m) in [(2,3),(2,2),(1,3),(1,2)]
    use_tail=(A%B==1 and (b==4 or (b==5 and not wide)))
    h0=H-int(use_tail)
    x=target(k,A)
    z=np.zeros(H*B,dtype='int64');z[:A]=x
    co=anf(z.reshape(H,B),b)
    g=kmb77.InvolutionBuilder()
    g.emit_gauge_conjugation()
    st=dict(split=[l,m,11-b],high=0,middle=0,low=0,paired_mid=0,single_mid=0,final=0,high_tiles=0)
    if m==2:groups=[[(1,2),(3,0)]]
    elif b==4 and use_tail:groups=[[(1,2),(3,7)],[(4,5),(6,0)]]
    else:groups=[[(1,2),(3,7),(4,5),(6,0)]]
    def coef(z,a,r,M):
        if a<0:return 0
        return pack((co[:,z|(a<<l)]>>r)&1)&M
    def prod(a,b,t):
        assert g.emit_product_to_target(*splitmask(a),*splitmask(b),t)==1
    def unprod(a,b,t):
        g.emit_hmr_and_quad_phase(t,*splitmask(a),*splitmask(b))
    def write(a,t):
        g.emit_linear_xor(*splitmask(a),t)
    if use_tail:
        # Only the intercept is observed at the tail. Solve the coupled
        # quadratic constraints on its high x high products.
        intercept=[]
        for gr in groups:
            for a,c in gr:
                if c:
                    for r in range(30):
                        intercept.append((1<<r,0,0,coef(0,a,r,(1<<h0)-1),coef(0,c,r,(1<<h0)-1)))
        T,step=lib.extension(lib.dbits(target_words(k,A)),base(k,A,b).values(),intercept,h0,b)
        st.update(terminal=T,step=step)
    else:T=None
    for start in range(0,H,64 if b==3 else H):
        st['high_tiles']+=1
        if b==3:
            # pi(a) = 1 for the selected 64-row tile. Subset monomials down
            # to the partial-tile boundary give a triangular interpolation matrix.
            rsize=min(64,H-start)
            mask=((1<<rsize)-1)<<start
            q={};high=[]
            u,v=[(1<<(9+i))|((1-((start>>(6+i))&1))<<128) for i in range(2)]
            for j in range(rsize):
                t=46+j
                if j: u,v=1<<(46+(j&(j-1))),1<<(b+(j&-j).bit_length()-1)
                prod(u,v,t);high.append((u,v,t))
                q[t]=pack((np.arange(rsize)&j)==j)<<start
        else:
            mask=(1<<h0)-1
            q,hist=high_decoder(base(k,A,b),h0,T)
            high=[(a,c,t) for tag,t,a,c,_ in hist]
            for a,c,t in high:prod(a,c,t)
        st['high']+=len(high)
        hm=linear([v&mask for v in q.values()])
        def high_wire(f):
            v=reduce_vec(f&mask,hm)
            assert v is not None
            return dot(v,[1<<i for i in q])
        nxt=46+len(high)
        low={1<<i:i for i in range(l)}
        if l==2:
            low[3]=nxt;nxt+=1;g.add('CCX',0,1,low[3]);st['low']+=1
        for gi,gr in enumerate(groups):
            mid={1<<i:i+l for i in range(m)}
            made=[]
            for j in sorted({v for pair in gr for v in pair if v}):
                if j in mid:continue
                a=next(i for i in mid if j&i==i and j^i in mid)
                t=nxt+len(made)
                g.add('CCX',mid[a],mid[j^a],t);made.append((1<<mid[a],1<<mid[j^a],t))
                mid[j]=t
            st['middle']+=len(made)
            temp=nxt+len(made);assert temp<128
            for z0 in range(1<<l):
                for r,o in enumerate(outputs()):
                    tgt=temp if z0 else o
                    h=coef(z0,0,r,mask) if gi==0 else 0
                    terms=[];lin=0
                    for a,c in gr:
                        f=coef(z0,a,r,mask);j=coef(z0,c,r,mask) if c else 0
                        if f and j:
                            # (m_a + J) (m_c + F) has two desired cross terms.
                            u=(1<<mid[a])^high_wire(j);v=(1<<mid[c])^high_wire(f)
                            h^=f&j
                            lin^=1<<mid[a|c]
                            st['paired_mid']+=1
                        elif f or j:
                            u=1<<mid[a if f else c];v=high_wire(f|j)
                            st['single_mid']+=1
                        else:continue
                        prod(u,v,tgt);terms.append((u,v))
                    lin^=high_wire(h)
                    write(lin,tgt)
                    if z0:
                        g.add('CCX',low[z0],temp,o);st['final']+=1
                        write(lin,temp)
                        bit=g.next_bit;g.next_bit+=1;g.add('HMR',temp,bit)
                        for u,v in terms:g.emit_quad_phase(bit,*splitmask(u),*splitmask(v))
            for a,c,t in reversed(made):unprod(a,c,t)
        if l==2:unprod(1,2,low[3])
        for a,c,t in reversed(high):unprod(a,c,t)
    g.emit_gauge_conjugation()
    assert g.ccx_count==sum(st[j] for j in ['high','middle','low','paired_mid','single_mid','final'])
    return g.ops,st
if __name__=='__main__':
    for A in [1473,1408]:
        for l,m in [(2,2),(2,3),(1,3),(1,2)]:
            name=f'tri{l}{m}{11-l-m}_B1_{A}'
            if Path(f'artifacts/{name}.json').exists():continue
            o,s=make(1,A,l,m,wide=True)
            check(name,o,1,A,s)
    if not Path('artifacts/tri236_lift_B1_1473.json').exists():
        o,s=make(1,1473,2,3)
        check('tri236_lift_B1_1473',o,1,1473,s)
