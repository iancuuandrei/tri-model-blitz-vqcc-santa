# SPDX-License-Identifier: Apache-2.0
"""A shifted single pole on the normalized centred residual replaces
DIV1, DIV2 and the high correction. The final division by the seed stays.
The first denominator comes from displaced original input bits, with no table."""
from one_div import *
from core import root
from numeric import M,main
from bm import mainstage
from endpoint import recode
def numerical(x):
    k,n,q,r=M.norm_root(x)
    assert np.all(n==(x<<(k*2)))
    D=(n>>3)-(r>>5)-((r>>4)&1)
    assert np.all((D>=1<<17)&(D<1<<19))
    v=-64*r-1
    s=(v<0).astype(I);u=-s
    for j in range(1,20):
        w=22-j;shift=j-2
        a=D<<(-shift) if shift<=0 else (D+(1<<(shift-1)))>>shift
        v=v+(2*s-1)*a
        assert np.all(M._wrap(v,w)==v)
        s=(v<0).astype(I);u=2*u+1-s
    y,_=main(q,u)
    assert np.all((y>=1<<25)&(y<1<<26))
    return y.astype(U)<<(28+k).astype(U)
def norm(c):
    q=list(range(22));k=c.alloc(4)
    for i in (3,2,1,0):
        d=2<<i;ls=q[-d:]
        c.flip(ls)
        chain=[ls[0]]
        for x in ls[1:-1]:chain.append(c.and_compute(chain[-1],x))
        c.ccx(chain[-1],ls[-1],k[i])
        for x in reversed(ls[1:-1]):
            z=chain.pop()
            c.and_erase(chain[-1],x,z)
        c.flip(ls);shift(c,q,d,k[i])
    return q,k
def assemble_pole():
    c=Tape(66)
    c.tag('pair_normalization')
    X,k=norm(c)
    c.tag('retain_high')
    den=c.alloc(19)
    for q,r in zip(X[3:],den):c.cx(q,r)
    c.tag('root_and_centre')
    root.st_root(c,X,7);root.st_centre(c,X,7)
    rem,v=X[:15],X[15:]
    c.tag('pole_denominator')
    # D = (n>>3) - ((r + 16)>>5), including signed r. The numerator
    # is ones' complement of r followed by six lower ones, i.e. -64r-1.
    c.flip(den)
    plus(c,rem[5:]+[rem[-1]]*9,den,rem[4])
    c.flip(den)
    u=c.alloc(6)+rem+c.alloc(1)
    c.cx(rem[-1],u[-1]);c.flip(u)
    c.tag('pole_division')
    for j in range(1,20):
        s=u[22-j]
        a=max(0,j-2);lo=max(0,2-j)
        win=u[lo:22-j]
        assert len(den[a:])+1==len(win)
        row(c,s,den[a:],win,den[a-1] if a else None)
    word=u[2:];c.flip(word[:-1])
    reg,close=mainstage(c,word,v)
    inv=c.rev(c.ops)
    c.tag('final_phase')
    taps=[]
    for (i,key,n),(j,_,_) in zip(c.tags,c.tags[1:]):
        sub=c.ops[i:j]
        taps.append(dict(stage=key,Q=c.stage_peaks[key],forward=c.toffolis_exp(sub),inverse=c.toffolis_exp(c.rev(sub))))
    i=len(c.ops)
    Y,restore=recode(c,v,reg)
    high=c.alloc()[0];c.x(high);Y.append(high)
    start=len(c.ops)
    z=field(c,26,k,Y)
    back=c.mirror(c.ops[start:])
    kick(c,26,z);c.ops.extend(back);c.free_(z[len(Y):])
    Y.pop();c.x(high);c.free_([high]);restore();close()
    taps.append(dict(stage='final_phase',Q=c.stage_peaks['final_phase'],forward=c.toffolis_exp(c.ops[i:]),inverse=0))
    c.ops.extend(inv)
    assert c.toffolis_exp()==sum(t['forward']+t['inverse'] for t in taps)
    code=K.kmx_text(c,list(range(22)))
    cc=km.Circuit(code)
    assert c.peak==cc.num_qubits
    return cc,dict(Q=c.peak,products=c.toffolis_exp(),ops=len(cc),stages=taps,kmx_sha256=digest(code.encode('ascii')))
def prove():
    cc,info=assemble_pole()
    print(info,flush=True)
    x=np.unique(np.r_[np.arange(1,2049),[4**i+j for i in range(1,11) for j in (-1,0,1)],np.random.default_rng(501).integers(1,N+1,6144)])
    xq,anc=official().validate_registers(cc,official().ProblemSpecInvSqrt.for_n_p(10))
    sim=km.Simulator(batch_size=len(x),debug_print=False,counting_operations=True,seed=182)
    inp=official().to_bits(x.astype(U),22);sim.clear_for_shot();sim.write_across_shots(xq,inp);sim.do(cc)
    assert np.array_equal(inp,sim.read_across_shots(xq)) and not sim.read_across_shots(anc).any()
    w=numerical(x)
    z=np.fromiter((official().half_turns_to_units(sim.read_shot_phase(i)) for i in range(len(x))),U,len(x))
    j=np.flatnonzero(w!=z)
    assert not len(j),[(int(x[i]),int(w[i]),int(z[i])) for i in j[:10]]
    print('probes',len(x),'correct',flush=True)
    # Exact canonical binary pass with the independent verifier's uint64 check.
    d=native(cc,expected=numerical)
    assert d['status']=='PASS'
    print('verdict',d['score'],d['min_margin'],flush=True)
    write('rootpole_circuit',dict(measured=d,emitter=info,profile=dict(g=1,b=6,bias=-1,mode=2),analytical_score=info['Q']*(info['products']+d['rotation_eq']+.25)))
if __name__=='__main__':prove()
