# SPDX-License-Identifier: Apache-2.0
"""Fixed 3-step RS boundary with 853 occupied bits and 36 scratch bits."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import four as j

from collections import Counter
import hashlib
import json
import time
from chart import pack, equal, powrow, vdm, cross
from pivot import g, add, xorprod, payprod, bitpack
from unit import mask, scale
from opening import triangular_nonunit

HERE = Path(__file__).resolve().parent
np, ag, mul, sq, I = j.np, j.ag, j.mul, j.sq, j.I
C = 16 * 12
BASE = 71 * 12 + 1
WORDS = [list(range(12*i,12*(i+1))) for i in range(16)]
AW, BW, TW = WORDS[:8], WORDS[8:14], WORDS[14:]
COHORTS = (("weighted",0,102400),("historical",102400,102414),("directed",102414,103078))
ACTIVE = {18:[102293,14,185],28:[64708,10,145]}


# ---------------- Gates. Exactly 16 accessible words, plus the bit C. --------

def diagonal(sim, x, r, work):
    """Use a masked reciprocal r. Activate both scalars as one on bypass."""
    d, clear = mask(sim,C,x)
    def toggle():
        sim.x(C)
        for w in (r,d):
            sim.cx(C,w[0])
        sim.x(C)
    toggle()
    work(d,r)
    toggle()
    clear()


def scale_tail(sim, x, r, squared, times):
    def apply(d, iv):
        if squared:
            ops = ag.square_ops()
            for u in (d,iv):
                sim.apply_linear(u,ops)
            for w in TW:
                scale(sim,d,iv,w,not times)
            for u in (d,iv):
                sim.apply_linear(u,ops[::-1])
        else:
            triangular_nonunit(sim,C,[AW[1]],d,iv,TW,times)
    diagonal(sim,x,r,apply)


def prediction_frame(sim, undo, back):
    """A_hi <-> high four words of x^2/a. Also pre/postcondition T."""
    a = AW
    x = a[0]
    r = ag.reciprocal(sim,x,C)
    # Enter forward with x^2 T, leave forward dividing by (x+a1*z).
    # Inverse enters with (x+a1*z) times the input, leaves dividing by x^2.
    scale_tail(sim,x,r,undo==back,not undo)
    s = sim.alloc(12)
    xorprod(sim,r,a[1],s)
    def p(i):
        for k in (0,1):
            ag.times_square(sim,s,a[i+k],a[i+2+k])
    def q():
        # q^(1/2) = r*a2 + s^2
        u = sim.alloc(12)
        xorprod(sim,r,a[2],u)
        def adjust():
            ops = ag.square_ops()
            sim.apply_linear(s,ops)
            add(sim,s,u)
            sim.apply_linear(s,ops[::-1])
        adjust()
        for k in range(4):
            ag.times_square(sim,u,a[k],a[k+4])
        adjust()
        ag.erase_product(sim,r,a[2],u)
    def t():
        # t^(1/2) = r*(a3 + p*a1). The borrowed a3 is restored here.
        ag.times_square(sim,s,a[1],a[3])
        u = sim.alloc(12)
        xorprod(sim,r,a[3],u)
        for k in (0,1):
            ag.times_square(sim,u,a[k],a[6+k])
        ag.erase_product(sim,r,a[3],u)
        ag.times_square(sim,s,a[1],a[3])
    if undo:
        t()
        q()
        p(2)
        p(4)
    else:
        p(4)
        p(2)
        q()
        t()
    ag.erase_product(sim,r,a[1],s)
    ag.reciprocal(sim,x,C,r)


def head_frame(sim, undo):
    """On: b1=k, a1=g, a[2:4]=d1[:2]. Off: also reversible."""
    x,y,v,w = AW[:4]
    b,k,B,D = BW[:4]
    r = ag.reciprocal(sim,b,C)
    def first():
        diagonal(sim,b,r,lambda d,iv: scale(sim,d,iv,k,not undo))
    def second():
        xorprod(sim,x,k,y)
    def third():
        # Here y=g, k=b1/b0. The unmasked g*k also runs off branch.
        l = sim.alloc(12)
        xorprod(sim,r,x,l)
        xorprod(sim,l,B,v)
        xorprod(sim,l,D,w)
        ag.erase_product(sim,r,x,l)
        m = sim.alloc(12)
        xorprod(sim,r,y,m)
        xorprod(sim,m,B,w)
        ag.erase_product(sim,r,y,m)
        xorprod(sim,y,k,v)
    for act in ((third,second,first) if undo else (first,second,third)):
        act()
    ag.reciprocal(sim,b,C,r)


def project_into_tail(sim):
    """XOR x^2*eta into T. No saved field product or H after exit."""
    x,g0,v,w = AW[:4]
    k = BW[1]
    h = ag.reciprocal(sim,v,C)
    ell = sim.alloc(12)
    ag.times_square(sim,h,w,ell)
    xorprod(sim,h,k,ell)
    def inject(left,right,offset,include_mid):
        # One Karatsuba product is live. Both output words are physical T.
        p = sim.alloc(12)
        xorprod(sim,left,right,p)
        for i in range(2):
            u,b = AW[offset+i],AW[5+i]
            if include_mid:
                add(sim,b,u)
            xorprod(sim,p,u,TW[i])
            if include_mid:
                add(sim,b,u)
        ag.erase_product(sim,left,right,p)
    inject(x,h,6,True)
    inject(g0,ell,4,True)
    add(sim,g0,x)
    add(sim,ell,h)
    inject(x,h,5,False)
    add(sim,ell,h)
    add(sim,g0,x)
    for w0,dst in zip(AW[4:6],TW):
        for b,t in zip(w0,dst):
            sim.ccx(C,b,t)
    ms = sim.hmr(ell)
    ag.times_square(sim,h,w,ms,True)
    payprod(sim,h,k,ms)
    sim.settle(ms)
    ag.reciprocal(sim,v,C,h)


def divisor_frame(sim, level, undo, m):
    # The internal frames may change on bypass. Both are restored.
    # Temporarily leave the second coefficient of the numerator sheared.
    # This permits the last d[m+1] contribution with no extra product.
    if level==1:
        den, dest, x, y = BW, AW[2:6], AW[0], AW[1]
    else:
        den, dest, x, y = AW[2:6], BW[2:4], BW[0], BW[1]
    r = ag.reciprocal(sim,den[0])
    l = sim.alloc(12)
    xorprod(sim,r,x,l)
    if not undo:
        xorprod(sim,l,den[1],y)
    t = sim.alloc(12)
    xorprod(sim,r,y,t)
    if level==2 and m==18:
        xorprod(sim,l,den[3],dest[1])
        xorprod(sim,t,den[2],dest[1])
    else:
        cross(sim,den[1:],[l,t],dest)
    ag.erase_product(sim,r,y,t)
    if undo:
        xorprod(sim,l,den[1],y)
    ag.erase_product(sim,r,x,l)
    ag.reciprocal(sim,den[0],discard=r)


def divide_tail(sim,m,back):
    if m==18:
        u,done = mask(sim,C,BW[3])
        xorprod(sim,u,TW[0],TW[1])
        done()
    else:
        ag.triangular_gate(sim,C,BW[2:4],TW,back,False)


def run_gates(sim,m,back,checkpoint):
    book = Counter()
    def bill(name,fn,*args):
        t = sim.t_count()
        fn(sim,*args)
        sim.check_clean()
        assert sim.phase==baseline and not sim.hmr_targets
        book[name] += sim.t_count()-t
    def divisor():
        bill("d1_full_prepare_restore",divisor_frame,1,False,m)
        checkpoint("d1")
        bill("d0_prepare_restore",divisor_frame,2,False,m)
        checkpoint("d0")
        bill("d0_apply",divide_tail,m,back)
        bill("d0_prepare_restore",divisor_frame,2,True,m)
        bill("d1_full_prepare_restore",divisor_frame,1,True,m)
    baseline = sim.phase
    if back:
        divisor()
    bill("W_and_scale_out" if back else "W_and_scale_in",prediction_frame,False,back)
    checkpoint("W")
    bill("head_prepare_restore",head_frame,False)
    checkpoint("head")
    bill("project",project_into_tail)
    checkpoint("post_back" if back else "post")
    bill("head_prepare_restore",head_frame,True)
    bill("W_and_scale_in" if back else "W_and_scale_out",prediction_frame,True,back)
    if not back:
        divisor()
    return dict(book)


# ---------------- Independent field plan and test-only checkpoints -----------

def middle(x,y):
    # For len(x)=n and len(y)=r, coefficients r-1 through n-1.
    n,r = len(x),len(y)
    assert n>=r
    out = j.blank(n-r+1,x.shape[1])
    for point,row in enumerate(vdm(n)):
        l = np.bitwise_xor.reduce(mul(x,np.asarray(row,np.int32)[:,None]),axis=0)
        w = np.asarray(powrow(point,r)[::-1],np.int32)
        h = np.bitwise_xor.reduce(mul(y,w[:,None]),axis=0)
        p = mul(l,h)
        out ^= mul(p,np.asarray(powrow(point,n-r+1),np.int32)[:,None])
    return out


def words(m,v):
    # Reference fields are consulted only for comparisons.
    a,b,T = (v[k][:,v["active"]] for k in ("a","b","T"))
    assert a[0].all() and b[0].all()
    def ref(k):
        return v[k][:,v["active"]]
    def quotient(A,B):
        ir = I[B[0]]
        l = mul(A[0],ir)
        return np.stack((l,mul(A[1]^mul(l,B[1]),ir)))
    f = quotient(a,b)
    d = a[2:6]^middle(b[1:6],f)
    assert d[0].all()
    z = quotient(b,d)
    if m==18:
        w = np.stack((np.ones_like(b[0]),b[3]^mul(z[0],d[3])^mul(z[1],d[2])))
    else:
        w = b[2:4]^middle(d[1:4],z)
    assert w[0].all()
    h0,h2 = mul(f[0],z[0]),mul(f[1],z[1])
    h1 = h0^h2^mul(f[0]^f[1],z[0]^z[1])
    u = np.stack((h0,h1,h2^1))
    for k,data in (("d0",w),("d1",d),("f3",f),("f2",z),("u",u)):
        j.eq(data,ref(k))
    # Five products, via r=a*r^2. The initial reciprocal itself is extra.
    r0 = I[a[0]]
    r1 = mul(a[1],sq(r0))
    r2 = mul(a[2],sq(r0))^mul(a[0],sq(r1))
    r3 = mul(a[3],sq(r0))^mul(a[1],sq(r1))
    H2 = sq(np.stack((r0,r1,r2,r3)))
    hi = np.empty_like(d)
    zero = j.blank(1,T.shape[1])
    for s in (0,1):
        hi[s::2] = middle(np.vstack((zero,a[s::2])),H2)
    eta = middle(hi,u)
    # Independent serial solve checks the projection, not a gate port.
    rhs = j.blank(8,T.shape[1])
    rhs[:3] = u
    j.eq(eta,ag.solve(rhs,a,8)[6:8])
    Y = ag.solve(j.prod(a[:2],T^eta)[:2],w,2)
    j.eq(Y,ref("Y"))
    j.eq(ag.solve(j.prod(w,Y)[:2],a,2)^eta,T)
    k = mul(b[1],I[b[0]])
    g0 = a[1]^mul(a[0],k)
    W = mul(hi,sq(a[0]))
    return dict(d1=(AW[2:6],d),
                d0=(BW[3:4],w[1:]) if m==18 else (BW[2:4],w),
                W=(AW[4:8],W),
                head=([BW[1],AW[1]]+AW[2:4],np.vstack((k,g0,d[:2]))),
                post=(TW,mul(sq(a[0]),T^eta)),
                post_back=(TW,mul(sq(a[0]),T))),eta,w


def verify(m,v):
    active = v["active"]
    N = len(active)
    checkpoints,eta,d = words(m,v)
    z = np.vstack((v["a"],v["b"],v["T"]))
    target = z.copy()
    target[14:,active] = v["Y"][:,active]
    j.eq(target[14:],v["Y"])
    ctl = bitpack(active.astype(np.int32))[0]
    # The other 55 occupied words have no gate indices. Base width counts
    # them in full. Only fresh allocations above BASE can be scratch.
    sim = g.ExactGateSim(pack(z)+[ctl],N,36,BASE)
    initial = sim.v.copy()
    checked = Counter()
    def probe(name):
        regs,want = checkpoints[name]
        for group,row in zip(regs,want,strict=True):
            full = np.zeros(N,np.int32)
            full[active] = row
            assert [sim.v[i]&ctl for i in group]==bitpack(full),(m,name)
        checked[name] += 1
        assert sim.v[C]==ctl
    book = run_gates(sim,m,False,probe)
    equal(sim,WORDS,target)
    assert sim.v[C]==ctl and sim.phase==0 and not sim.hmr_targets
    sim.check_clean()
    f = sim.t_count()
    mid,ops = sim.next_mid,sim.ops.copy()
    assert sim.hmr_checked_lanes==N*mid
    phase = ag.phase_probe(sim,C+1)
    after = sim.ops.copy()
    rev = run_gates(sim,m,True,probe)
    assert rev==book and sum(book.values())==f
    assert checked==dict(W=2,head=2,d0=2,d1=2,post=1,post_back=1)
    out = ag.measurement(sim,initial,phase,ops,mid,N,f,f,after)
    assert out["peak_Q"]==889 and out["sign_lane_pairs"]==N*sim.next_mid
    out["T_each_by_stage"] = book
    out["checkpoints_each_row"] = dict(checked)
    return out,target,eta,d


def site(m):
    digests = {name:hashlib.sha256() for name in
               ("fixture","input","output","Y","active_eta_d0_Y","mask")}
    active = [0,0,0]
    inputs = 0
    checks = 0
    ledger = None
    for pos,v in j.batches4(m,cohort='all',size=4096):
        assert pos==inputs
        sel = v["active"]
        n = len(sel)
        for ix,(_,lo,hi) in enumerate(COHORTS):
            i,k = max(pos,lo),min(pos+n,hi)
            if i<k:
                active[ix] += int(np.count_nonzero(sel[i-pos:k-pos]))
        result,physical,eta,d = verify(m,v)
        checks += result.pop("sign_lane_pairs")
        assert result.pop("rows")==n
        if ledger is None:
            ledger = result
        assert result==ledger
        inputs += n
        masked = sel.astype(np.int32)[None,:]
        for name,value in (
            ("fixture",j.fixture(m)[pos:inputs].T),
            ("input",np.vstack((masked,v["a"],v["b"],v["T"]))),
            ("output",np.vstack((masked,physical))),
            ("Y",physical[14:]),("mask",masked),
            ("active_eta_d0_Y",np.vstack((eta,d,physical[14:,sel])))):
            digests[name].update(j.canonical_bytes(value))
    assert inputs==103078 and active==ACTIVE[m]
    assert checks==inputs*(ledger["HMR_forward"]+ledger["HMR_return"])
    stats = {name:dict(rows=k-i,active=a,identity=k-i-a)
             for (name,i,k),a in zip(COHORTS,active,strict=True)}
    return dict(m=m,rows=inputs,active=sum(active),identity=inputs-sum(active),
                cohorts=stats,sign_lane_pairs=checks,**ledger,
                sha256={k:h.hexdigest() for k,h in digests.items()})


# ---------------- Accounting. No external files written. ---------------------

def pricing(table):
    full = {}
    floors = {}
    for m in (18,28):
        floor = dict(ratio3_and_d1=8,ratio2_and_d0=5 if m==18 else 6,
                     u=3,two_parities=10,final_projection=4)
        floors[str(m)] = sum(floor.values())
        parts = dict(**floor,low_reciprocal=5,apply_a=3,apply_d0=1 if m==18 else 3)
        full[str(m)] = dict(products=sum(parts.values()),inverses=3 if m==18 else 4,
                            parts=parts)
    assert floors=={"18":30,"28":31}
    assert [v["products"] for v in full.values()]==[39,42]
    limit = j.room4()
    def model(t):
        return dict(both_sites_both_directions_T=t,
                    over_envelope_T=t-limit,whole_replacement_T=85962+t,
                    whole_B=j.project4(t),meets_300_B=bool(t<limit))
    bound = model(2*42*sum(floors.values()))
    assert 4898<limit<4899 and bound["both_sites_both_directions_T"]==5124
    charged = sum(v["forward_T"]+v["return_T"] for v in table.values())
    missing = ["construct and erase c","nonunit jumps and different cuts",
               "other internal nodes, routing and full algorithm phases"]
    return dict(scope="Static 889 Q. Both transfers replace exactly 2*(467+563) in 88022. All other terms fixed.",
                room_both_T=limit,retained_T=85962,
                direct3_prior_products_each_direction=90,
                separate_GF_lower_bound=dict(
                    model="Generic GF-bilinear stages with 2 scalar products for each reciprocal ratio. Share its correction product with row contractions. Two parity outputs may share products. Both senses use this separation. Free reciprocals, initial reciprocal series and T update.",
                    products_each_direction=floors,**bound),
                word_plan=dict(sites=full,products_each_direction=81,
                               tariff="42 T per product, reciprocals, control, phase and storage free. Forward data flow priced symmetrically.",
                               complete_Q=None,HMR=None,charged_T=None,**model(2*42*81)),
                physical_local_substitution=model(charged),
                missing=missing,complete_Q=None,complete_HMR=None,complete_T=None,
                net_saving=None,build=False)


def save(name,obj):
    data = json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    (HERE/name).write_text(data,encoding="utf-8")


def main():
    start = time.process_time()
    assert (HERE/"REPORT.md").is_file()
    table = {}
    for m in (18,28):
        z = table[str(m)] = site(m)
        print("VERIFIED",m,z["active"],z["forward_T"],z["return_T"],z["peak_Q"],
              z["sign_lane_pairs"],z["T_each_by_stage"],"cpu_s",round(time.process_time()-start,3),flush=True)
    total = lambda key: sum(t[key] for t in table.values())
    verified = dict(scope="Fixed DQI RS [4095,4025,71], c supplied. Only normal t=3 branches active. All other words bypass.",
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    layout=dict(accessible_words=16,parked_words=55,control_bits=1,
                                occupied_Q=BASE,clean_Q=36,old_H_words=0),
                    hash_format="SHA256 little-endian uint16 per row, low z first. Input and output include c first.",
                    sites=table,rows=total("rows"),active=total("active"),identity=total("identity"),
                    forward_T=total("forward_T"),return_T=total("return_T"),
                    both_directions_T=total("forward_T")+total("return_T"),
                    peak_Q=max(a["peak_Q"] for a in table.values()),
                    HMR=dict(forward=total("HMR_forward"),reverse=total("HMR_return"),
                             sign_lane_pairs=total("sign_lane_pairs")),
                    failed_values=0,failed_phases=0,unclean_scratch=0)
    projected = pricing(table)
    handoff = dict(track="astra_front",input="c, a=d3[:8], b=q3[:6], T[:2]. Other 55 occupied words inaccessible.",
                   output="c, a, b, Y. c=0 identity. Exact inverse restores T and all data.",
                   compatible_with=["right boundary at m=18 and m=28 on three unit jumps",
                                    "replace only the two transfer charges in the 88022 T model"],
                   forward_T=verified["forward_T"],return_T=verified["return_T"],
                   peak_Q=verified["peak_Q"],HMR=verified["HMR"],
                   scope="Two standalone boundary sites combined, supplied flag. Local gates fully priced. No H or quotient ports.",
                   verified={str(k):{key:v[key] for key in ("rows","active","identity","forward_T","return_T","peak_Q","sign_lane_pairs")} for k,v in table.items()},
                   projected=projected,missing=projected["missing"],net_saving=None,build=False)
    assert j.psutil.Process().memory_info().peak_wset<400_000_000
    save("receipt.json",dict(VERIFIED=verified,PROJECTED=projected))
    save("handoff.json",handoff)
    print("BOTH",verified["both_directions_T"],verified["HMR"],"PROJECTED",
          projected["physical_local_substitution"],"cpu_s",round(time.process_time()-start,3),flush=True)


if __name__=="__main__":
    main()
