"""Independent coefficient derivation and row arithmetic for the read-only RQ4 lane.
Rebuild KMX via its original assembly functions with independently supplied constants.
No import of RQ4 common/guard, no cache updates there. All artifacts stay in memory.
"""
from common import *
from decimal import Decimal as D, localcontext, ROUND_HALF_EVEN
from fractions import Fraction
import ast,io
lane=ROOT.parent
receipt=lane/'receipts/single_minimax_128_F25_g18_u1.json'
script=lane/'research/one_div.py'
def table(prec=90):
    # The upper contact has a double-root partner at 1/t. Matching the
    # cubic coefficients eliminates C, leaving this independent quartic.
    def rnd(v):return int(v.to_integral_value(rounding=ROUND_HALF_EVEN))
    q=[]
    with localcontext() as ctx:
        ctx.prec=prec
        for segment in range(128):
            l=D((64+segment%64)<<15);r=l+(1<<15)
            M=(l*r).sqrt()
            mid=(l+r)/2
            Z=(r/M).sqrt()
            a=D(1);b=Z
            for _ in range(315):
                t=(a+b)/2
                if t**4+2*t**3/Z-2*Z*t-1<=0:a=t
                else:b=t
            t=(a+b)/2
            C=1/t**2+2*Z/t
            peak=Z*(Z**2+C)/(C*Z**2+1)
            gain=2/(peak+1/peak)
            factor=(D(1<<(21-segment//64))/M).sqrt()*gain
            def true(h):return factor*(h+C*M)/(C*h+M)
            slope=factor*M*(1-C*C)/(C*mid+M)**2
            d=rnd((l+M/C)/(1<<14))<<14
            md=mid-l+d
            B=-slope*md**2
            A=true(mid)-B/md
            def err(h):return A+B/(h-l+d)-true(h)
            A-=(err(l)+err(r))/4
            a=rnd(A*(1<<25)+D('0.5'))
            b=rnd(((A+B/md)*(1<<25)-a+D('0.5'))*md/(1<<18))
            q.append((a,b,d))
    return np.array(q,I)
def word(xs,tab,stats):
    k,m=scale(xs)
    b=m>>21
    h=m<<(1-b)
    address=(b<<6)+((h>>15)&63)
    row=tab[address]
    d=row[:,2]+(h&32767)
    A=row[:,0]
    B=row[:,1]
    stats['min_D']=min(stats.get('min_D',1<<23),int(d.min()))
    stats['max_D']=max(stats.get('max_D',0),int(d.max()))
    assert np.all((d>=1<<21)&(d<1<<23))
    r=B.copy()
    y=np.zeros_like(xs)
    # No collapse of the seven most significant steps.
    for i in range(24,-1,-1):
        dv=(d<<(i-18)) if i>=18 else (d+(1<<(17-i)))>>(18-i)
        r+=np.where(r<0,dv,-dv)
        # Compare as signed integers on the physical register width for this row.
        signlimit=1<<(23+i-18)
        assert np.all((r>=-signlimit)&(r<signlimit))
        y=(y<<1)+(r>=0)
    # Independent check of the induction bound in actual integer units.
    drift=(B<<18)-y*d
    assert np.all((drift>=-1601991)&(drift<=d+1601991))
    stats['peak_drift_numerator']=max(stats.get('peak_drift_numerator',0),int((-drift).max()),int((drift-d).max()))
    return (A+y).astype(U)<<(29+k).astype(U)
def digest_bytes(x):return hashlib.sha256(x).hexdigest()
def reconstruct(tab):
    km=kickmix()
    # Read the six original source functions, with no top-level path or filesystem effects.
    sys.path.insert(0,str(lane/'r69'))
    from core import Tape,K,ONE,plus,row
    funcs=[u for u in ast.parse(script.read_text('utf8')).body if isinstance(u,ast.FunctionDef) and u.name in ('shift','normalize','lookup','field','kick','assemble')]
    assert len(funcs)==6
    gl=dict(km=km,np=np,Tape=Tape,K=K,ONE=ONE,plus=plus,row=row,tables=lambda *args:tab,digest=digest_bytes)
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(script),'exec'),gl)
    return gl['assemble']()
def run(use_native):
    orig=json.loads(receipt.read_text())
    m=orig['measured'];e=orig['emitter']
    tab=table()
    assert np.array_equal(tab,table(125))
    tabsha=digest_bytes(tab.astype('<i8').tobytes())
    assert tabsha==e['table_sha256'],(tabsha,e['table_sha256'])
    text,info=reconstruct(tab)
    km=kickmix();ckt=km.Circuit(text)
    buf=io.BytesIO();ckt.to_file(buf,format='kmb')
    kmbsha=digest_bytes(buf.getvalue())
    assert kmbsha==m['sha256']
    assert info['kmx_sha256']==e['kmx_sha256'] and info['products']==e['products']
    print('KMB',kmbsha,'table',tabsha,flush=True)
    stats={}
    q=km.array([km.q(i) for i in range(22)])
    anc=km.array([km.q(i) for i in range(22,ckt.num_qubits)])
    products=0
    phase=hashlib.sha256()
    for xs in chunks(8192 if use_native else 65536):
        y=word(xs,tab,stats)
        phase.update(y.astype('<u8').tobytes())
        check(stats,xs,y,reference(xs))
        if use_native:
            sim=km.Simulator(batch_size=len(xs),seed=473227+int(xs[0]),counting_operations=True,debug_print=False)
            raw=((xs[None,:]>>np.arange(22)[:,None])&1)!=0
            sim.clear_for_shot();sim.write_across_shots(q,raw);sim.do(ckt)
            assert np.array_equal(sim.read_across_shots(q),raw)
            assert not sim.read_across_shots(anc).any()
            def units(j):
                z,den=sim.read_shot_phase(j).as_integer_ratio()
                return ((((z<<64)//den)+1)>>1)&MASK
            theta=np.fromiter(map(units,range(len(xs))),U,len(xs))
            assert np.array_equal(theta,y)
            st=sim.operation_statistics()
            assert st.num_t_like==len(xs) and st.num_z_pow(min_clifford_hierarchy_level=4)==32*len(xs)
            products+=st.num_toffoli_like
            assert peak()<470000000
    assert stats['count']==N and stats['fails']==0 and stats['margin_units']==m['min_margin'] and phase.hexdigest()==m['phase_sha256']
    assert stats['max_ratio']==m['worst_ratio']
    report=dict(method='independent quartic coefficients and all signed steps, original source emitter, no parent imports with write effects',
        parent_file_hashes={str(p.relative_to(lane)):digest(p) for p in (script,receipt,lane/'research/pade.py',lane/'research/taper.py',lane/'r69/core.py')},
        Q=ckt.num_qubits,kmx=info['kmx_sha256'],kmb=kmbsha,table=tabsha,phase=phase.hexdigest(),results=stats,
        products=info['products'],expected=score(ckt.num_qubits,info['products'],32,1,stats['margin_units']))
    if use_native:
        report.update(native=dict(shot_count=N,seed_rule='473227 + first x in batch of 8192',module=digest(km.__file__),dirty=0,
            restoration_errors=0,phase_errors=0,total_products=products,mean_products=products/N,
            price=score(ckt.num_qubits,products/N,32,1,stats['margin_units'])))
    print(report,flush=True)
    save('r2_pole_native' if use_native else 'r2_pole_math',report,['common.py','r2_pole_run.py'])
if __name__=='__main__':run('--native' in sys.argv)
