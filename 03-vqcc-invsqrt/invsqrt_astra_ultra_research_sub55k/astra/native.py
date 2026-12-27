# SPDX-License-Identifier: Apache-2.0
"""Stream the actual one-register KMX circuit in memory to the native simulator."""
from gates import *
from collections import Counter
import io
def simulate():
    km=kickmix()
    # Deterministic stress set, including absolute and relative worst cases.
    info=json.loads(pathlib.Path('scan.json').read_text())['variants'][str(WIN)]
    examples={1,2,3,4,N,N-1,info['margin_x'],info['worst_x']}
    for i in range(22):
        for j in range(-4,5):
            if 1<=(1<<i)+j<=N:examples.add((1<<i)+j)
    examples.update(np.random.default_rng(20261227).integers(1,N+1,8192).tolist())
    xs=np.array(sorted(examples),I)
    count=len(xs)
    print('native inputs',count,flush=True)
    s=km.Simulator(batch_size=count,seed=182,counting_operations=True,debug_print=False)
    s.clear_for_shot()
    reg=lambda ids:km.array([km.q(i) for i in ids])
    bits=lambda q:s.read_across_shots(reg(q))
    def val(q):
        return np.sum(bits(q).astype(I)<<np.arange(len(q),dtype=I)[:,None],axis=0)
    s.write_across_shots(reg(ADDR),((xs[None,:]>>np.arange(22)[:,None])&1)!=0)
    k,N0=scale(xs)
    diff=centre(P,0,0,3)-((N0*3)<<(P-24))
    prefix=np.zeros_like(xs)
    steps=[]
    ckt=hashlib.sha256()
    stats=Counter()
    stagecost={}
    header=HEADER
    prior=''
    def ck(q,z,tag):
        v=val(q); bad=np.flatnonzero(v!=z)
        if len(bad):
            i=int(bad[0])
            raise AssertionError((tag,int(xs[i]),int(v[i]),int(np.broadcast_to(z,v.shape)[i])))
    def boundary(tag):
        nonlocal prefix,diff
        if tag=='scale': ck(E,k,tag);ck(ADDR,N0,tag)
        if tag=='triple': ck(W,((N0*3)<<(P-24)),tag)
        if tag=='initial difference':ck(W,diff%(1<<(P+1)),tag)
        if tag.startswith('digit '):
            j=int(tag.split()[1]);m=P-j
            a,sym,w=tables(*WIN)[j]
            b=(diff>=0).astype(I)
            if sym:diff+=w[prefix>>(j-a)]*(1-2*b)
            prefix=2*prefix+b
            if not sym:diff+=w[prefix]
            ck(W[:m],diff%(1<<m),tag)
            ck(W[m:],prefix,tag)
            ck(WORK,0,tag);ck(E,k,tag)
            steps.append(j)
        if tag=='last':ck(W[-24:],2*prefix+(diff>=0),tag)
    for tag,op in pipeline():
        if not op:continue
        grp=tag[:8] if tag.startswith('digit ') else tag[:13] if tag.startswith('undo digit ') else tag
        if grp!=prior:
            if prior:boundary(prior)
            if grp in ('digit 09','digit 13','last','undo digit 13','undo digit 08','undo scale'):print(grp,round(time.perf_counter()-start,2),peak(),flush=True)
            prior=grp
        data=header+'\n'.join(op)+'\n'
        ckt.update(data.encode('ascii'))
        c=km.Circuit(data)
        if header:
            assert c.num_registers==1 and list(c.register_data['x'])==[km.q(i) for i in ADDR]
            header=''
        assert c.num_qubits<=Q and c.num_bits==0
        z=c.operation_statistics()
        stats['ops']+=len(c)
        stats['toffoli']+=int(z.num_toffoli_like)
        stats['t']+=int(z.num_t_like)
        stats['arbitrary']+=int(z.num_z_pow(min_clifford_hierarchy_level=4))
        stagecost[tag]=stagecost.get(tag,0)+int(z.num_toffoli_like)
        s.do(c)
    ck(ADDR,xs,'restore');ck(list(range(22,Q)),0,'zero')
    assert steps==list(range(23))
    def unit(i):
        num,den=s.read_shot_phase(i).as_integer_ratio()
        return ((((num<<64)//den)+1)>>1)&MASK
    theta=np.fromiter(map(unit,range(count)),U,count)
    est,wraps=arithmetic(xs,WIN)
    assert np.array_equal(theta,est),(xs[np.flatnonzero(theta!=est)[:5]],theta[:10],est[:10])
    sims=s.operation_statistics()
    assert int(sims.num_toffoli_like)==count*stats['toffoli']
    assert int(sims.num_t_like)==count*stats['t']
    assert int(sims.num_z_pow(min_clifford_hierarchy_level=4))==count*stats['arbitrary']
    phasecheck={}
    check(phasecheck,xs,theta,reference(xs))
    assert phasecheck['fails']==0 and phasecheck['margin_units']==info['margin_units']
    data=dict(method='streamed KMX on Windows Kickmix, no measurements, selected inputs only',params=WIN,
       x_sha256=hashlib.sha256(xs.astype('<i8').tobytes()).hexdigest(),
       kmx_sha256=ckt.hexdigest(),module=km.__file__,module_sha256=digest(km.__file__),
       registers=['x'],Q=Q,statistics=stats,mean_toffoli=int(sims.num_toffoli_like)/count,
       pricing=score(Q,stats['toffoli'],stats['arbitrary'],stats['t'],info['margin_units']),
       stage_products=stagecost,checks=phasecheck,steps_checked=steps,
       restore_errors=0,dirty=0,different_from_word=0)
    print(stats,data['pricing'],phasecheck,data['kmx_sha256'],flush=True)
    save('native',data,['common.py','digits.py','bound.py','gates.py','native.py','scan.json'])
if __name__=='__main__':simulate()
