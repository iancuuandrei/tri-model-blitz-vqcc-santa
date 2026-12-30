# SPDX-License-Identifier: Apache-2.0
# Adapted from #148 search148.py. Reuse 68 high products from the verified #161 pose,
# stopping before the observed missed lock, then search the remaining controls anew.
from run161 import *
import v10_hybrid_compile_v159 as h
import cache89_153 as l
from factor161 import kmb77
import time,functools
print(limit.check())
x,y=pair(h.load_candidate_input(source)[0],0)
p=Path('build/pose161/angle_k_0.kmb')
assert g.sha256_file(p)==json.loads((p.parent/'b0.json').read_text())['verify']['sha256']
ctrl=[]
q=[1<<i for i in range(129)]
for name,*op in kmb77.decode_kmb(p.read_bytes())[2]:
    if name=='HMR':break
    if name=='X':q[op[0]]^=q[128]
    if name=='CX':q[op[1]]^=q[op[0]]
    if name=='CCX' and op[2]>=50:
        a,b,t=op
        assert t==50+len(ctrl)
        ctrl.append((q[a],q[b]))
assert len(ctrl)==78
base=l._steer_192
memo={}
trial=int(sys.argv[2])
alternate=np.random.default_rng(trial)
def steer(H,live,goals,rng,budget,mask):
    if H==184 and len(live)<87:
        d=len(live)
        if d<77:
            a,b=ctrl[d-9]
            return a,b,l.dot(a,live)&l.dot(b,live),0
        if d not in memo:
            memo[d]=base(H,live,goals,alternate,max(16000000,budget),mask)
            assert memo[d] is not None
        return memo[d]
    return base(H,live,goals,alternate,budget,mask)
l._steer_192=steer
def once(fn):
    saved=[]
    @functools.wraps(fn)
    def wrapped(*args,**kw):
        if not saved:saved.append(fn(*args,**kw))
        return saved[0]
    return wrapped
l.solve_l7_pairs_best=once(l.solve_l7_pairs_best)
l.solve_post_prefix_extension=once(l.solve_post_prefix_extension)
for anc,cut in [(3,20),(4,21),(3,22),(4,19),(3,19)]:
    started=time.monotonic()
    try:
        raw,m,mode=l.compile_cache89_153(x,y,mode='strict',seed=161,prefix_budget=180000000,max_gap_lock=26,max_ccz=0,n_keep_anc=anc,cut=cut,stream_budget=150000,debug=True,use_rolling_b0=True)
    except Exception as ex:
        print('skip',anc,cut,repr(ex));continue
    print(anc,cut,m)
    if m['ccx']>279:continue
    r=h.verify_single_kmb(raw,x,y,mode=mode,salt=f'161-prefix-{anc}-{cut}',repeats=16)
    assert r['verified'] and r['mutations_rejected']>=11 and r['qubits']<=128 and r['z_pow']==0
    assert r['shots_per_addr_per_dir']==64 and not any(r[key+'_errors'] for key in ['word','phase','selection','scratch'])
    out=Path('build')/f'prefix{trial}-{anc}-{cut}'
    out.mkdir(exist_ok=True)
    (out/'angle_k_0.kmb').write_bytes(raw)
    g.safe_dump_json(out/'b0.json',dict(k=0,deep=False,seed=161,stream_seed=trial,cut=cut,anc=anc,replayed_high_products=68,mode=mode,meta=m,verify=r,elapsed_s=time.monotonic()-started,limits=limit.check(),sha256=g.sha256_bytes(raw)))
    if m['ccx']<=278:break

