# SPDX-License-Identifier: Apache-2.0
"""A movable quotient-difference boundary for the regular VQCC trajectories.

All arrays use samples LAST. No history is passed to the reverse map. Only
word operations are tested. The gate prices below are conditional estimates.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import eight as j
import numpy as np
from collections import Counter
import json
import hashlib

mul, I, eq, zero, sq = j.mul, j.I, j.eq, j.blank, j.sq
RADIX=36
HERE=Path(__file__).resolve().parent

# Same u*v/w as mul(u,mul(v,I[w])). Zero sentinel on rejected trials.
log=j.p.L.copy()
log[0]=16384
ilog=log[I]
exp=np.zeros(3*16384+1,np.int32)
exp[:3*4095]=np.tile(j.p.E[:4095],3)

def cell(u,v,w):
    return exp[log[u]+log[v]+ilog[w]]

def jacobi(a,b,inv):
    """External rows -> (h0, alpha_1, beta_1, ..., alpha_m)."""
    m=len(b)
    r=zero(2*m,a.shape[1])
    t=mul(a[1],inv)
    for k in range(m,1,-1):
        ih=I[b[0]]
        v=mul(b[1],ih)
        r[2*k-1]=al=t^v
        if k>2:
            l=mul(a[0],ih)
            u=mul(l,al)
            c=a[2:]^mul(u,b[1:])
            c[:-1]^=mul(l,b[2:])
            r[2*k-2]=mul(c[0],inv)
            a,b=b,c
        else:
            r[2]=inv
        t,inv=v,ih
    r[0],r[1]=inv,t
    return r

def rows(r):
    """Jacobi parameters -> BOTH scaled external rows and carried packet."""
    l=I[r[0]]
    b=np.ones_like(r[:1])
    a=np.stack((l,mul(l,r[1])))
    for i in range(2,len(r)//2+1):
        l=I[mul(r[2*i-2],l)]
        y=zero(i+1,r.shape[1])
        y[:-1]=mul(a,l)
        y[1:]^=mul(a,mul(l,r[2*i-1]))
        y[2:]^=b
        a,b=y,a
    return a,b,I[a[0]]

def try_edge(r,z):
    """Jacobi -> edge in chart z=0,1. Return first bad degree or 0.

    For P_0=1 and P_s=(x+z)x^(s-1) (s>0) write Y_s=F(P_s).
    ed ends in q_m^0. Only its last live element is frozen per sweep.
    """
    m=len(r)//2
    ed=zero(2*m-1,r.shape[1])
    ed[0]=r[1]^z
    for i in range(1,m):
        ed[2*i-1]=mul(r[2*i],I[ed[2*i-2]])
        ed[2*i]=r[2*i+1]^z^ed[2*i-1]
    bad=np.full(r.shape[1],RADIX,dtype=np.int32)
    y=raw=r[0]
    for s in range(2*m-1):
        x=ed[:2*m-1-s]
        q=x[::2]
        missing=q==0
        if missing.any():
            kk,ii=np.nonzero(missing)
            np.minimum.at(bad,ii,1+kk+(s+1)//2)
        y=mul(y,q[0])
        raw=y^raw if z else y
        # The next e depends on the next q to the left. Work left to right.
        e=x[1::2]
        for k in range(len(e)):
            q[k]^=e[k]^(z if s==0 else 0)
            if k:q[k]^=e[k-1]
            if k+1<len(q):e[k]=cell(e[k],q[k+1],q[k])
    bad[bad==RADIX]=0
    return np.vstack((raw,y,ed)),bad

def unedge(x,z):
    """Recover Jacobi using the reverse triangle. No past moment vector."""
    y=x[1]
    ed=x[2:].copy()
    m=(len(ed)+1)//2
    for length in range(1,2*m):
        u=ed[:length]
        q,e=u[::2],u[1::2]
        for k in range(len(e)-1,-1,-1):
            if k+1<len(q):e[k]=cell(e[k],q[k],q[k+1])
            q[k]^=e[k]^(z if length==2*m-1 else 0)
            if k:q[k]^=e[k-1]
        y=mul(y,I[q[0]])
    q,e=ed[::2],ed[1::2]
    r=zero(2*m,x.shape[1])
    r[0]=y
    r[1::2]=q^z
    r[3::2]^=e
    r[2::2]=mul(q[:-1],e)
    return r

def mode(tag):
    return (tag>0).astype(np.int32)+(tag>=RADIX)

def groups(tag):
    t=mode(tag)
    for z in range(3):
        ii=np.flatnonzero(t==z)
        if len(ii):yield z,ii

def pack(r):
    """Canonical code: 2m+2 words INCLUDING the space for the reciprocal."""
    x,d=try_edge(r,0)
    sel=np.flatnonzero(d)
    if len(sel):
        alt,fail=try_edge(r[:,sel],1)
        x[:,sel]=alt
        bad=sel[fail>0]
        if len(bad):
            threshold=np.maximum(d[bad],fail[fail>0])
            d[bad]+=RADIX*threshold
            x[0,bad]=0
            x[1:,bad]=r[:,bad]
    return np.vstack((d,x))

def unpack(w):
    r=zero(len(w)-2,w.shape[1])
    for z,ii in groups(w[0]):
        r[:,ii]=unedge(w[1:,ii],z) if z<2 else w[2:,ii]
    return r

def sweep(x,t,z):
    """Append one moment. Only the boundary moves, no triangle or rows."""
    raw,y=x[:2]
    ed=x[2:]
    u=t^raw if z else t
    v=zero(len(ed)+1,len(t))
    v[0]=mul(u,I[y])
    q,e=v[::2],v[1::2]
    for k in range(len(e)):
        e[k]=q[k]^ed[2*k]
        if k:e[k]^=ed[2*k-1]
        if k+1<len(q):q[k+1]=cell(ed[2*k],e[k],ed[2*k+1])
        else:e[k]^=z
    return np.vstack((t,u,v))

def unsweep(x,z):
    raw,y=x[:2]
    q,e=x[2::2],x[3::2]
    ed=zero(len(x)-3,len(raw))
    for k in range(len(e)):
        ed[2*k]=q[k]^e[k]
        if k:ed[2*k]^=ed[2*k-1]
        if k+1<len(q):ed[2*k+1]=cell(ed[2*k],e[k],q[k+1])
        else:ed[2*k]^=z
    old_y=mul(y,I[q[0]])
    old_raw=raw^y if z else old_y
    return np.vstack((old_raw,old_y,ed)),raw

def jac_step(r,t=None):
    """Exact total chart for singular shifts. None requests the inverse."""
    old=r if t is not None else r[:-2]
    m=len(old)//2
    al,be=old[1::2],old[2::2]
    c=np.ones_like(old[:1])
    h=zero(m,r.shape[1])
    h[0]=old[0]
    for i in range(1,m+1):
        a=mul(c,al[:i])
        if i>1:
            h[i-1]=mul(h[i-2],be[i-2])
            a[1:]^=c[:-1]
            a[:-1]^=mul(c[1:],be[:i-1])
        if i<m:c=np.vstack((a,np.ones_like(c[:1])))
    u=mul(h,sq(a))
    even=np.bitwise_xor.reduce(u,axis=0)
    odd=np.bitwise_xor.reduce(mul(u,al),axis=0)
    if t is not None:
        nxt=even^t[0]
        assert nxt.all()
        return np.vstack((old,mul(nxt,I[h[-1]]),mul(odd^t[1],I[nxt])))
    nxt=mul(h[-1],r[-2])
    return old,np.stack((even^nxt,odd^mul(nxt,r[-1])))

def advance(w,t):
    """Result plus the two monic row coefficients for audit only."""
    m=(len(w)-2)//2
    y=zero(len(w)+2,w.shape[1])
    p=zero(2,w.shape[1])
    y[0]=w[0]
    for z,ii in groups(w[0]):
        if z==2:
            y[2:,ii]=jac_step(w[2:,ii],t[:,ii])
            p[:,ii]=y[-2:,ii]
            continue
        mid=sweep(w[1:,ii],t[0,ii],z)
        out=sweep(mid,t[1,ii],z)
        fail=(mid[2:]==0).any(axis=0)|(out[2:]==0).any(axis=0)
        y[1:,ii]=out
        p[0,ii]=mul(w[-1,ii],mid[-1])
        p[1,ii]=mid[-1]^out[-1]^z
        if fail.any():
            jj=ii[fail]
            # Re-enter only on the failed subset, from the INPUT edge.
            r=jac_step(unedge(w[1:,jj],z),t[:,jj])
            p[:,jj]=r[-2:]
            if not z:
                alt,bad=try_edge(r,1)
                y[0,jj]=m+1
                y[1:,jj]=alt
                r,jj=r[:,bad>0],jj[bad>0]
            y[0,jj]+=RADIX*(m+1)
            y[1,jj]=0
            y[2:,jj]=r
    return y,p

def retreat(y):
    """Input is exclusively one true packed output (including its tag)."""
    d=(len(y)-2)//2
    x=zero(len(y)-2,y.shape[1])
    t=zero(2,y.shape[1])
    x[0]=y[0]
    for z,ii in groups(y[0]):
        if z==2:
            r,t[:,ii]=jac_step(y[2:,ii])
            x[2:,ii]=r
            crossing=y[0,ii]//RADIX==d
            jj=ii[crossing]
            if len(jj):
                x[0,jj]%=RADIX
                x[0,jj]=np.where(x[0,jj]==d,0,x[0,jj])
                for prev,where in groups(x[0,jj]):
                    kk=jj[where]
                    x[1:,kk],bad=try_edge(x[2:,kk],prev)
                    assert not bad.any()
            continue
        mid,t[1,ii]=unsweep(y[1:,ii],z)
        x[1:,ii],t[0,ii]=unsweep(mid,z)
        if z:
            jj=ii[y[0,ii]==d]
            if len(jj):
                x[0,jj]=0
                x[1:,jj],bad=try_edge(unedge(x[1:,jj],1),0)
                assert not bad.any()
    return x,t

# Prices for one arithmetic path, full shifts with a failed trial still run.
# Control selection, clearing and ancillas are NOT scalar multiplications.
def plus(*costs):
    return tuple(map(sum,zip(*costs)))

def metric(c):
    m,i=c
    return dict(M=int(m),I=int(i),T_if_I_free=int(42*m),T_if_I_69=int(42*m+69*i))

def extr(k,interp):
    return (2*k-2+sum(2+(i if interp else 2*i-3) for i in range(3,k+1)),k-1)

def back_rows(k,interp):
    return (2*k-1+sum((i+1 if interp else 2*i) for i in range(2,k+1)),k+1)

def trial(k):
    return 2*(k-1)**2+3*k-2,(k-1)**2+k-1

def unwind(k):
    return trial(k)[0],k*k

def move(k,before,after,rev):
    # The monic beta emitted by advance is charged in the direct program.
    q=(4*k+int(not rev),2*k+1)
    jstep=(k*k+3*k+1,0 if rev else 2)
    if before==after:return jstep if after==2 else q
    assert before<after
    if rev:
        return plus(jstep if after==2 else plus(q,unwind(k)),trial(k))
    return plus(q,unwind(k),jstep,trial(k+1) if before==0 else (0,0))

def price(lo,hi,first=0,last=0,rev=False,interp=True):
    a,b=(hi,lo) if rev else (lo,hi)
    u,v=(last,first) if rev else (first,last)
    entry=plus(extr(a,interp),trial(a),trial(a) if u else (0,0))
    leave=plus(back_rows(b,interp),unwind(b) if v!=2 else (0,0))
    same=plus(*(move(k,0,0,rev) for k in range(lo,hi)))
    return entry,same,leave

def costs(lo,hi,threshold):
    parts={}
    counts={}
    for name,interp in (('direct',False),('interpolated',True)):
        f,b=(price(lo,hi,rev=rev,interp=interp) for rev in (False,True))
        total=plus(*f,*b)
        counts[name]=total
        parts[name]=dict(forward=list(map(metric,f)),reverse=list(map(metric,b)),
                         forward_total=metric(plus(*f)),reverse_total=metric(plus(*b)),
                         both=metric(total))
    interior=plus(f[1],b[1])
    local=42*(interior[0]-(hi-lo))
    parts['moving_boundary_without_beta_audit']=metric((local//42,interior[1]))
    parts['threshold_exclusive_T']=threshold
    parts['gap_even_at_free_I']=42*counts['interpolated'][0]-threshold
    # qd triangle with mandatory separate local ratio cells over independent inputs.
    n=sum(4*k-2 for k in range(lo,hi))+(lo-1)**2*2+(hi-1)**2*2
    # sum(4k-2) counts the 2*(2k-1) cells moving both ways per degree.
    parts['three_factor_cells_both']=n
    parts['cell_model_min_T']=84*n
    parts['without_any_port_cell_min_T']=84*sum(4*k-2 for k in range(lo,hi))
    return parts

def exception_costs(lo,hi):
    return {str(k):{
        'try_edge':metric(trial(k)),
        'undo_edge':metric(unwind(k)),
        'moves_F_R':{str(a)+str(b):[metric(move(k,a,b,rev)) for rev in (False,True)]
                     for a in range(3) for b in range(a,3)}}
        for k in range(lo,hi)}


def port(src,lo,hi,rev):
    """The input is a physical word image plus supplied c. Log is write-only."""
    out=src.copy()
    ii=np.flatnonzero(src[-1])
    logbook={}
    if not len(ii):return out,logbook
    k=hi if rev else lo
    a=src[:k+1,ii];b=src[k+1:2*k+1,ii]
    w=pack(jacobi(a,b,src[-2,ii]))
    logbook[k]=w
    if rev:
        for i in range(hi-1,lo-1,-1):
            w,t=retreat(w)
            out[2*i+1:2*i+3,ii]=t
            logbook[i]=w
        k=lo
    else:
        for i in range(lo,hi):
            w,p=advance(w,src[2*i+1:2*i+3,ii])
            logbook[i+1]=w
            logbook[-i]=p
        k=hi
    a,b,u=rows(unpack(w))
    out[:k+1,ii]=a
    out[k+1:2*k+1,ii]=b
    out[-2,ii]=u
    return out,logbook

def common_root(a):
    # Reversed a has a repeated root iff the two parities have a common
    # factor. Coefficient square roots do not change the gcd degree.
    def drop(x,y):
        if len(x)==1:return np.zeros(x.shape[1],bool)
        r=np.ones(x.shape[1],bool)
        assert x[0].all()
        deg=np.where(y.any(axis=0),np.argmax(y!=0,axis=0),len(y))
        for h in np.unique(deg):
            if h==len(y):continue
            u=np.flatnonzero(deg==h)
            b=y[h:,u]
            t=x[:,u]
            v=I[b[0]]
            for s in range(len(x)-len(b)+1):
                t[s+1:s+len(b)]^=mul(b[1:],mul(t[s],v))
            r[u]=drop(b,t[len(x)-len(b)+1:])
        return r
    return drop(a[::2],a[1::2])

def stats():
    return dict(count=Counter(),trans=Counter(),witness={},cost=Counter(),
                hashes={s:hashlib.sha256() for s in ('input','output','recovered','edges')})

def verify(d,pos,v,sel,a,b,t,D,Q,lo,hi):
    n=len(sel)
    idx=np.flatnonzero(sel)
    assert a.shape==(lo+1,len(idx)) and t.shape==(2*(hi-lo),len(idx))
    x=np.vstack((np.ones((1,n),np.int32),v['S'],zero(1,n),sel[None].astype(np.int32)))
    assert x.shape==(73,n)
    z=x.copy()
    x[:2*lo+1,idx]=np.vstack((a,b))
    eq(x[2*lo+1:2*hi+1,idx],t)
    x[-2,idx]=I[a[0]]
    z[:2*hi+1,idx]=np.vstack((D,Q))
    z[-2,idx]=I[D[0]]
    y,u=port(x,lo,hi,False)
    eq(y,z)
    restored,w=port(y,lo,hi,True)
    eq(restored,x)
    assert not x[-2,~sel].any()
    hashes=d['hashes']
    for name,val in [('input',x),('output',y),('recovered',restored)]:
        hashes[name].update(j.canonical_bytes(val))
    count=d['count']
    count.update(dict(rows=n,active=len(idx),inactive=n-len(idx)))
    if not len(idx):return
    ids=pos+idx
    def hit(key,flag):
        count[key]+=int(np.sum(flag))
        if flag.any():d['witness'].setdefault(key,int(ids[np.argmax(flag)]))
    hit('weighted',ids<102400)
    hit('historical',(ids>=102400)&(ids<102414))
    hit('directed',ids>=102414)
    for name,c in (('A',a),('B',b),('D',D),('Q',Q)):
        hit(name+'_trailing_zero',c[-1]==0)
    hit('A_repeated',common_root(a))
    hit('D_repeated',common_root(D))
    f=v['f'][...,sel]  # reference ONLY after both complete runs
    for k in range(lo,hi+1):
        eq(u[k],w[k])
        assert u[k].shape==(2*k+2,len(idx))
        tag=u[k][0]
        assert int(tag.max())<=1295
        hashes['edges'].update(j.canonical_bytes(u[k]))
        which=mode(tag)
        for i in range(3):
            if k in (lo,hi):
                hit(('entry_' if k==lo else 'exit_')+str(i),which==i)
        if k==hi:break
        alpha=mul(f[k,1],I[f[k,0]])
        beta=I[mul(f[k-1,0],f[k,0])]
        eq(u[-k],np.stack((beta,alpha)))
        new=mode(u[k+1][0])
        assert (new>=which).all()
        for code,number in enumerate(np.bincount(which*3+new,minlength=9)):
            if not number:continue
            o,p=divmod(code,3)
            key=str(o)+'->'+str(p)
            d['trans'][key]+=int(number)
            if o!=p:
                h=np.argmax(which*3+new==code)
                d['witness'].setdefault(key,[int(ids[h]),k+1,int(u[k+1][0,h])])
            for rev in (False,True):
                M,J=move(k,o,p,rev)
                side='R' if rev else 'F'
                d['cost'][side+'_interior_M']+=int(number)*M
                d['cost'][side+'_interior_I']+=int(number)*J

def finalize(d,lo,hi):
    count=d['count']
    assert count['rows']==103078
    assert sum(d['trans'].values())==(hi-lo)*count['active']
    assert count['active']==sum(count[s] for s in ('weighted','historical','directed'))
    hashes={k:h.hexdigest() for k,h in d['hashes'].items()}
    assert hashes['input']==hashes['recovered']
    tally=d['cost']
    for rev in (False,True):
        a,b=(hi,lo) if rev else (lo,hi)
        x,y=('exit_','entry_') if rev else ('entry_','exit_')
        for side,cost,base,extra,num in [
            ('ports',plus(extr(a,False),back_rows(b,False)),trial(a),trial(a),count[x+'1']+count[x+'2']),
            ('decode',(0,0),(0,0),unwind(b),count['active']-count[y+'2'])]:
            for i,op in enumerate(('M','I')):
                tally[('R' if rev else 'F')+'_ports_'+op]+=(cost[i]+base[i])*count['active']+extra[i]*num
    return dict(counts=dict(count),transitions=dict(sorted(d['trans'].items())),
                first_witness_zero_based=d['witness'],hashes=hashes,
                direct_arithmetic_all_active=dict(tally),word_errors=0,
                monic_pairs_checked=(hi-lo)*count['active'],
                packed_state_equalities=(hi-lo+1)*count['active'])


def write(name,obj):
    data=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n'
    (HERE/name).write_text(data,encoding='utf-8',newline='\n')

def main():
    vals=np.arange(4096,dtype=np.int32)
    eq(cell(vals,vals^1471,vals^803),mul(vals,mul(vals^1471,I[vals^803])))
    results={}
    extra=stats()
    budgets=(14184,19368,24552)
    rates={}
    for m,threshold in zip(j.WINDOWS,budgets):
        d=stats()
        for pos,v,sel,A,B,T,D,Q in j.batches8(m):
            verify(d,pos,v,sel,A,B,T,D,Q,m,m+4)
            if m==9:
                # A separate, longer interface. Read fresh operands in sequence.
                live=v['level']>=35
                ref=j.subset(v,live)
                a,b=j.rows6(ref,9)
                last,prev=j.rows6(ref,35)
                verify(extra,pos,v,live,a,b,ref['S'][18:70],last,prev,9,35)
        name=str(m)+'-'+str(m+4)
        results[name]=finalize(d,m,m+4)
        rates[name]=costs(m,m+4,threshold)
        print(name,results[name]['counts'],results[name]['transitions'],flush=True)
    results['9-35']=finalize(extra,9,35)
    rates['9-35']=costs(9,35,125424+13104)
    print('9-35',results['9-35']['counts'],results['9-35']['transitions'],flush=True)
    scope='Regular path only, c supplied. 9,17,25 to m+4 separately and 9 to 35 continuously. Word maps only.'
    v=dict(scope=scope,runs=results,packed_words_including_packet='2m+2 plus raw suffix and c',
           code='d0 + 36*dJ with 0 for an absent transition',
           chart_order=['quotient differences at 0','first Christoffel shift at 1','monic Jacobi'],
           hashes='SHA256. uint16 little endian, samples outer. Edges in batch then degree order.',
           source_sha256=j.sha(j.data6()),gates=None,gate_T=None,HMR=None,phase=None,scratch=None,global_Q=None,Q=None)
    p=dict(build=False,net_saving=None,gates=None,gate_T=None,global_Q=None,Q=None,HMR=None,
           phase=None,scratch=None,score=None,
           scope='Straight arithmetic on label 0. Both senses. No coherent chart tests or controls, no cleanup. No harness.',
           unit_cost='M=42 T. I shown at 0 or 69 T. No erasure included.',
           arrays='In order: input to packed, packed movement, packed to output. F/R per exceptional move in table.',
           cell_model='Every local u*v/w is a separate module on three independent arguments. Unary maps and affine binary mixing allowed before the products.',
           windows=rates,exception_components=exception_costs(9,35),
           prefix_0_9_T=23434,old_local_9_35_T=125424,old_separate_rank_T=13104,
           available_beyond_prefix_at_285B_T=235316.425,certified_76_B=306.231705418)
    hand=dict(track='max_state',scope=scope,
              verified={k:dict(active=r['counts']['active'],error_words=0,transitions=r['transitions']) for k,r in results.items()},
              projected={k:dict(interpolated_M_only_T=r['interpolated']['both']['T_if_I_free'],
                                cell_model_min_T=r['cell_model_min_T']) for k,r in rates.items()},
              missing=['Coherent branches and jumps','Reversible packing, phase and scratch bound','Terminal map and global accounting'],
              gates=None,HMR=None,global_Q=None,build=False,net_saving=None)
    write('receipt.json',dict(VERIFIED=v,PROJECTED=p))
    write('handoff.json',hand)
    print('VERIFIED',j.digest(HERE/'receipt.json'),flush=True)

if __name__=='__main__':main()
