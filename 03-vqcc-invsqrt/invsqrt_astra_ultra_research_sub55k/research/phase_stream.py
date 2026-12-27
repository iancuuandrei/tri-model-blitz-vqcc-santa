# SPDX-License-Identifier: Apache-2.0
"""Move the least significant rotation to an affine form of live work qubits.
No change to the scale path or output routing arithmetic.
"""
from angle_lp import *
from time_span import Trace,source,pack
def view(w):
    # At the exit of the last recurrence row physical sign bits are inverted.
    # An affine form can be tapped with two CNOT frames and no products.
    def col(m,n):return (m.astype(U)>>n)&1
    a=[(f'y{i}',col(w['Y'],i)) for i in range(22)]
    a +=[(f'r{i}',col(w['end'],i)) for i in range(2)]
    a +=[(f'd{i}',col(w['q'],i)) for i in range(7)]
    a +=[(f'k{i}',col(np.minimum(w['k'],7),i)) for i in range(3)]
    a+=[('one',np.ones(len(w),U))]
    return dict(a)
def lin_name(key):
    return '^'.join(key) if not isinstance(key,str) else key
def select(w,key):
    t=np.zeros(len(w),U)
    for s in key:
        if s=='one': t^=1;continue
        y=w[dict(y='Y',d='q',k='k',r='end',p='P',u='U',f='D')[s[0]]]
        if s[0]=='k':y=np.minimum(y,7)
        t^=(y.astype(U)>>int(s[1:]))&1
    return t
def small_gen(w):
    from itertools import combinations
    d=view(w);d.update({s+str(i):select(w,[s+str(i)]) for s,n in [('p',19),('u',20),('f',18)] for i in range(n)})
    for k in d:
        if k!='one':
            yield (k,),d[k]
            yield (k,'one'),d[k]^1
    for b in list(d)[:34]:
        if b=='y0':continue
        for a in range(8):
            keys=['y0',b]+['k'+str(i) for i in range(3) if a>>i&1]
            if len(keys)!=len(set(keys)):continue
            yield tuple(keys),select(w,keys)
            yield tuple(keys+['one']),select(w,keys)^1
    for vs in (['y0','y1','y2','y3','r0','r1','d6','k0','k1'],['u0','u1','u2','u3','u4','u5','d0','k0'],['p0','p1','p2','p3','p4','p5','d0','k0']):
        for k in range(1,1<<len(vs)):
            if k.bit_count()<2:continue
            keys=tuple(b for i,b in enumerate(vs) if k>>i&1)
            yield keys,select(w,keys)
            yield keys+('one',),select(w,keys)^1
def err0(w):
    e,t=base_errors(w)
    e-=(w['W']&1).view(I)*SCALE
    return e,t
def full(w,key,starter,free=False):
    e,t=err0(w);W=(w['W']&U(MASK-1))|select(w,key)
    return full_fit(W,e,t,33,starter,free=free)
def trial():
    w=get()
    e,t=base_errors(w);start=critical(w,e,t,180)
    del e,t
    seeds=['y0','y0^one','r0','r1','r0^y0','r1^y0','u0','p0','d0','k0']
    d={}
    for s in seeds:
        z=full(w,s.split('^'),start)
        print(s,z['min_margin'],z['failures'],flush=True)
        d[s]=z
    write('phase_stream_exact',dict(candidates=d))
def fast():
    w=get();e,t=base_errors(w);start=critical(w,e,t,72)
    candidates=[];seen=set()
    # Learned constraint pool includes 32-variable extrema. This is a
    # row restriction, so the resulting candidate margin is an upper bound.
    x=w[start];e=e[start]-(x['W']&1).view(I)*SCALE;t=t[start]
    z=x['W']&U(MASK-1)
    for g,v in small_gen(x):
        b=pack(v); 
        if b in seen:continue
        seen.add(b)
        s=solve_lp(z|v,e,t,33)
        candidates.append([s['upper'],lin_name(g)])
    print('candidates',len(candidates),sorted(candidates,reverse=True)[:12],flush=True)
    candidates.sort(reverse=True)
    current=58713142
    end={}
    learn=start.copy()
    # Fully separate promising candidates. Learn counterexamples and
    # re-bound the remaining candidates against the stronger pool.
    e,t=err0(w)
    for j,(b,key) in enumerate(candidates):
        if b<current:break
        parts=key.split('^')
        x=w[learn]
        small=solve_lp((x['W']&U(MASK-1))|select(x,parts),e[learn],t[learn],33)
        if small['upper']<current:
            candidates[j][0]=small['upper'];continue
        W=(w['W']&U(MASK-1))|select(w,parts)
        q=full_fit(W,e,t,33,learn)
        end[key]=q;current=max(q['min_margin'],current)
        print(j,key,b,q['min_margin'],len(learn),flush=True)
        learn=np.unique(np.r_[learn,[o[0]-1 for o in q['dual']]])
        del W
    write('phase_stream_candidates',dict(total=len(candidates),initial_pool=len(start),last_pool=len(learn),upper_scores=candidates,full_checks=end))
if __name__=='__main__': (fast if 'fast' in sys.argv else trial)()
