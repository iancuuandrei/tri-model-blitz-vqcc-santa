# SPDX-License-Identifier: Apache-2.0
"""A reversed head chart and shared in-place partial row / residual, DQI only.
All circuit arguments are occupied bit registers or explicitly allocated ancillas.
Word calculations supply fixtures and independently check the six boundaries.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joint as j
sys.path.insert(0, str(j.R2/'chair'))
from collections import Counter
from functools import cache
from hashlib import sha256
import json
import time
from sweep import reverse
from exchange import group_head
import opening
from unit import scale, couple, triangle
from chart import pack, cross, triangular
# joint imports an older module also named bridge. Load the round-02 reference
# under a private name, without replacing the module used by its dependencies.
from importlib.util import spec_from_file_location, module_from_spec
spec = spec_from_file_location('wires_baseline_r2',j.R2/'chair'/'bridge.py')
baseline = module_from_spec(spec)
spec.loader.exec_module(baseline)
accumulate,short_reference = baseline.accumulate,baseline.short_reference
from pivot import g, payprod, bitpack
from hybrid import extract

np = j.np
ROOT = Path(__file__).resolve().parent
LIMITS = (23, 27, 30, 32, 34, 35)
COHORTS = dict(weighted=slice(0,102400), historical=slice(102400,102414),
               designed=slice(102414,103078))
N = 103078
# One public placement for both preparations and the common middle operation.
# D[1:], Q[:4], nineteen slots, X (or u), the full T.
OLD_PORTS = [*range(7), *range(22,26), *range(31,39),
             *range(41,46), *range(26,31), *range(46,54)]
DISABLED = OLD_PORTS + [i for i in range(70) if i not in OLD_PORTS]
assert len(OLD_PORTS) == 37 and sorted(DISABLED) == list(range(70))


def row(d, q, u, v, s):
    """u is already divided by z**s. Degree caps are represented by padding."""
    a = j.prod(d, v)
    if len(q):
        a[s+2:] ^= j.prod(q, u)
    return a


def prefix_v(d, q0, u, a, t, s):
    z = a[:t+1].copy()
    if len(q0):
        z[s+2:] ^= j.cut(j.prod(q0, u), t-s-1)
    return j.series(z, d, t+1)


def decode(d, kept, front, x, s):
    """The inverse reads only retained slots, with m,t,s fixed by the branch."""
    m = len(d)-1
    t = len(x)+s
    b = min(m, len(x)-1)
    assert len(kept)==b and len(front)==t+m-b
    a = np.vstack((np.ones_like(x[:1]), front))
    u = j.prod(a[:len(x)], x)[:len(x)]
    assert u[0].all()
    v = prefix_v(d, kept, u, a, t, s)
    if m == b:
        q = kept
    else:
        rem = a ^ j.prod(d, v)[:len(a)]
        assert not rem[:s+2].any() and len(rem)==m+s+2
        k = j.I[u[0]]
        q = j.series(j.mul(rem[s+2:], k), j.mul(u,k), m)
        j.eq(q[:b], kept)
    full = row(d, q, u, v, s)
    j.eq(full[:len(a)], a)
    # Solve A Y = (A X) >> x mod z^t. No U, Y or E from before the operation.
    f = j.prod(full[:len(x)+t], x)[len(x):]
    y = j.series(f, a, t)
    h = np.vstack((j.blank(s, len(x[0])), x, y))
    return q, full, u, v, h


def move(d, q, e, expected_a, s, t):
    """Extract the compact input by the key equation. Prepare and invert the chart."""
    m = len(q)
    b = min(m, t-s-1)
    h, tail = e[:2*t], e[2*t:]
    u = j.prod(expected_a[:t-s], h[s:t])[:t-s]
    v = prefix_v(d, q[:b], u, expected_a, t, s)
    # The following computation starts from (D,Q,U,v,T), without old H or A.
    a = row(d,q,u,v,s)
    front = a[1:1+t+m-b]
    x = j.series(u, a, t-s)
    assert m+b+len(front)+s+len(x)+len(tail)==70
    q1, a1, u1, v1, h1 = decode(d, q[:b], front, x, s)
    for got, want in ((q1,q),(u1,u),(v1,v),(h1,h),(a1,expected_a)):
        j.eq(got,want)
    n = len(tail)
    if n:
        c = j.cut(j.prod(a1, h1[s:])[2*t-s:], n)
        val = j.series(j.prod(a1, tail)[:n] ^ c, d, n)
        again = j.series(j.prod(d, val)[:n] ^ c, a1, n)
        j.eq(again, tail)
    else:
        val = tail
    return val, front, u, v


class Inputs:
    def __init__(self):
        self.enable = np.zeros(N,np.uint16)
        self.old = np.empty((70,N),np.uint16)
        self.compact = np.empty_like(self.old)
        self.common = np.empty_like(self.old)
        self.result = np.empty((8,N),np.uint16)
        self.reason = np.full(N, -1, np.int8)

    def inactive(self, idx, d, q, e):
        # Occupy all the wires, reproducing the exact old 37-port bypass order.
        full = np.vstack((e[:18], d[1:], q, e[18:]))[np.argsort(DISABLED)]
        self.compact[:,idx] = full
        self.old[:,idx] = full
        self.common[:,idx] = full
        self.result[:,idx] = full[46:54]
        self.reason[idx] = 1 if len(q)!=18 else np.where(e[0]==0,2,3)

    def active(self, idx, d, q, e, a, b, values):
        val, front, u, v = values
        # A separate reference advances the 18-word prefix by normalized pushes.
        direct = short_reference(d,q,e[:18])
        j.eq(direct[:46:2], a[1:])
        j.eq(direct[1:46:2], b)
        j.eq(direct[46:], val[:8])
        assert len(front)==19 and (u[0]!=0).all()
        self.compact[:,idx] = np.vstack((d[1:],q[:4],v[1:],q[4:],u,e[10:]))
        self.old[:,idx] = np.vstack((d[1:],q[:4],u[1:],e[5:10],a[10:20],e[:5],e[10:]))
        self.common[:,idx] = np.vstack((d[1:],q[:4],front,e[:5],e[10:]))
        self.result[:,idx] = direct[46:]
        self.enable[idx] = 1
        self.reason[idx] = 0


def march(packet, level, stop, counts, gates, offset):
    """Block reference. Only the short section is supplied to the head solver."""
    for m, group in j.groups(level.copy()):
        ids = np.arange(len(level))[group]
        d,q,e = j.unpack(packet[:,ids], m)
        head, reached = group_head(d,q,e[:2*(stop-m)])
        # Each batch has its own public dimensions here, without a gate claim.
        for code, group2 in j.groups(36*reached+j.first(e[:stop-m])):
            k,s = divmod(code,36)
            ix = np.arange(len(ids))[group2]
            if k==m:
                counts["no_change"] += len(ix)
                continue
            t = k-m
            assert 0<=s<t
            D,Q,E = d[:,ix],q[:,ix],e[:,ix]
            A,B,rest = j.unpack(head[:,ix],k)
            data = move(D,Q,E,A,s,t)
            out = data[0]
            j.eq(out[:len(rest)],rest)
            into = ids[ix]
            packet[:,into] = j.join(A,B,out)
            level[into] = k
            counts["moves"] += len(ix)
            counts["delayed"] += len(ix) if s else 0
            counts["old_split_needed"] += len(ix) if m<2*(t-s-1) else 0
            counts["all_Q_retained"] += len(ix) if m<=t-s-1 else 0
            counts["max_t"] = max(t,counts["max_t"])
            counts["max_s"] = max(s,counts["max_s"])
            counts["stop_"+str(stop)] += len(ix)
            if stop==23 and (m,t,s)==(18,5,0):
                gates.active(offset+into,D,Q,E,A,B,data)


def words(src, offset, gates, oracle):
    hin, hout, hret = sha256(), sha256(), sha256()
    stats = Counter()
    for pos,moments in j.pieces(src,2048):
        levels = np.full(moments.shape[1],-1,np.int32)
        state = j.blank(70,len(levels))
        for ids,_,d,_,q,e in j.packets(moments):
            state[:,ids] = j.join(d,q,e)
            levels[ids] = len(q)
            gates.inactive(offset+pos+ids,d,q,e)
        assert np.min(levels)>=0
        start = state.copy()
        cuts = levels.copy()
        hin.update(j.canonical_bytes(start))
        for stop in LIMITS:
            march(state,levels,stop,stats,gates,offset+pos)
        j.eq(j.degree_code(state),levels)
        hout.update(j.canonical_bytes(state))
        # No tape of chart values is used on this reverse reference.
        returned,back,_ = reverse(state,18)
        j.eq(returned,start)
        j.eq(back,cuts)
        hret.update(j.canonical_bytes(returned))
        if pos==0:
            print("Word batch", len(src), dict(stats), flush=True)
    assert hin.hexdigest()==hret.hexdigest()==oracle['frame_sha']
    assert hout.hexdigest()==oracle['final_DQ_sha']
    assert stats['no_change']+stats['moves']==len(LIMITS)*len(src)
    return dict(rows=len(src), moments_sha256=j.sha(src), frame_sha=hin.hexdigest(),
                final_DQ_sha=hout.hexdigest(), restored_frame_sha=hret.hexdigest(),
                counters=dict(stats), chart_errors=0, inverse_errors=0, terminal_errors=0)


# ----- Gate operations. No word oracle can be called from these functions. -----

class Trace(g.ExactGateSim):
    def __init__(self, planes, n):
        assert len(planes)==841
        super().__init__(planes,n,48,841)
        self.pending_peak = self.stage_pending = 0
        self.stage_peak = 841

    def alloc(self, k=1):
        ids = super().alloc(k)
        self.stage_peak = max(self.stage_peak,self.live)
        return ids

    def hmr(self, wires, release=True):
        z = super().hmr(wires,release)
        self.pending_peak = max(self.pending_peak,len(self.hmr_targets))
        self.stage_pending = max(self.stage_pending,len(self.hmr_targets))
        return z


class Ledger:
    def __init__(self, sim):
        self.sim = sim
        self.costs = Counter()

    def run(self, key, op, *args):
        t = self.sim.t_count()
        value = op(self.sim,*args)
        self.costs[key] += self.sim.t_count()-t
        return value


@cache
def band(n, radius):
    # A crossing only needs the last radius inputs on the left and the
    # first radius targets on the right, with one full convolution there.
    if n<=1 or not radius:
        return (0,0)
    return min((band(i,radius)[0]+band(n-i,radius)[0]
                +min(i,radius)+min(n-i,radius)-1,i) for i in range(1,n))


def band_action(sim, flag, kernel, r, ri, q, back):
    # Back substitution (or its inverse), with sanitized diagonal and scope.
    if len(q)==1:
        scale(sim,r,ri,q[0],back)
        return
    _, pivot = band(len(q),len(kernel))
    lo, hi = q[:pivot], q[pivot:]
    first, last = (lo,hi) if back else (hi,lo)
    band_action(sim,flag,kernel,r,ri,first,back)
    couple(sim,flag,kernel,lo[-len(kernel):],hi[:len(kernel)])
    band_action(sim,flag,kernel,r,ri,last,back)


def affine_d(sim, flag, d, dest):
    for word, target in zip(d,dest):
        for a,b in zip(word,target):
            sim.ccx(flag,a,b)


def preparation(sim, reg, flag, back):
    """D, Q[:4], v[1:], Q[4:], u, T  <->  D, Q[:4], A[1:20], X, T."""
    d, qlow, v = reg[:18], reg[18:22], reg[22:27]
    qhigh, u = reg[27:41], reg[41:46]
    bill = Ledger(sim)
    pay = bill.run

    def upper():
        at = sim.t_count()
        r,ri,erase = opening.conditional_reciprocals(sim,flag,u[0])
        t0 = sim.t_count()
        band_action(sim,flag,u[1:],r,ri,qhigh,back)
        ct = sim.t_count()-t0
        assert ct==42*len(qhigh)+54*band(len(qhigh),4)[0]
        erase()
        bill.costs['Qhigh_times_u'] += ct
        bill.costs['scales_setup'] += sim.t_count()-at-ct

    def high_add():
        # Positions 6..19 of D*v, all v wires still intact.
        pay('Dv_high',couple,flag,d,v,qhigh)
        pay('D_linear',affine_d,flag,d[5:],qhigh)

    def vpart():
        if back:
            pay('D_linear',affine_d,flag,d[:5],v)
        pay('Dv_low',triangle,flag,d,v,back)
        if not back:
            pay('D_linear',affine_d,flag,d[:5],v)

    def shared():
        # One rank-eight product drives four v wires AND four q wires.
        pay('Qlow_times_u_joint',accumulate,flag,qlow,u,v[1:]+qhigh[:4])

    def xpart():
        # X = u / A mod z^5, with A_0 already one.
        pay('u_to_X',triangle,flag,v,u,not back)

    seq = [upper,high_add,vpart,shared,xpart]
    for step in (seq[::-1] if back else seq):
        step()
    return dict(bill.costs)


def old_adapter(sim, reg, flag, back):
    # The published reader is imported as an actual gate routine.
    return opening.run(sim,flag,reg[22:26],reg[41:46],reg[26:31],back)


def settle_low(sim, a, x, low):
    # For y_i the signed HMR value is the sum of A_{x+i-j} h_j for
    # j < x+i. Eliminate in descending i while these controls still exist.
    for i in reversed(range(len(low))):
        target = sim.hmr(low[i])
        for power,h in enumerate(reversed(x+low[:i])):
            payprod(sim,a[power],h,target)
        sim.settle(target)


def bridge(sim, reg, flag, back):
    d,a,x,t = reg[:18],reg[22:41],reg[41:46],reg[46:54]
    bill = Ledger(sim)
    pay = bill.run
    if back:
        pay('D',triangle,flag,d,t,False)
    else:
        pay('A',triangle,flag,a,t,False)
    low = [sim.alloc(12) for _ in range(3)]
    borrowed = d[-2:]
    # Uncontrolled temporary synthesis is intentional, including on bypass.
    # A*W -> A*W + (A*X >> 5) -> W+Y in the last two positions.
    pay('prebias_W',triangular,a,borrowed,1,False)
    pay('source_X',cross,a[:9],x,low+borrowed)
    pay('solve_Y',triangular,a,low+borrowed,1,True)
    # This one middle product contains all of JY, hi(PY), hi(JX) and KH.
    pay('whole_head',couple,flag,a[:17],x+low+borrowed,t)
    # Release the dirty suffix without reversing the clean prefix.
    pay('remove_suffix',triangular,a,borrowed,1,False)
    pay('remove_suffix',cross,a[:9],x+low,borrowed)
    pay('remove_suffix',triangular,a,borrowed,1,True)
    pay('offset_W',couple,flag,a[:9],borrowed,t)
    pay('erase_low',settle_low,a,x,low)
    if back:
        pay('A',triangle,flag,a,t,True)
    else:
        pay('D',triangle,flag,d,t,True)
    return dict(bill.costs)


def step(sim, reg, func, back):
    sim.check_clean()
    sim.stage_peak = 841
    sim.stage_pending = 0
    before, mid, sign = sim.ops.copy(), sim.next_mid, sim.phase
    paid = func(sim,reg,840,back)
    sim.check_clean()
    assert sign==sim.phase and len(sim.spare)==48 and not sim.hmr_paid
    ops = sim.ops-before
    assert sum(paid.values())==ops["CCX"]+ops["CCZ"]
    assert sim.next_mid-mid==ops["HMR"]
    assert sim.next_mid*sim.n==sim.hmr_checked_lanes
    return dict(T=sum(paid.values()),peak_Q=sim.stage_peak,ledger=paid,
                HMR=sim.next_mid-mid,peak_pending_HMR=sim.stage_pending,ops=dict(ops))


def readback(sim, enable, expected, updated=None):
    """Extract 840 data wires regardless of branch. Phase and scratch checked separately."""
    assert sim.v[840]==enable
    arr = extract(sim.v[:840],sim.n)
    if updated is None:
        j.eq(arr,expected)
    else:
        j.eq(arr[:46],expected[:46])
        j.eq(arr[46:54],updated)
        j.eq(arr[54:],expected[54:])
    return arr


def fingerprint_by_set(z):
    return {name:j.fingerprint(z[:,ids]) for name,ids in COHORTS.items()}


def replay(data, legacy):
    inp = data.old if legacy else data.compact
    enable = bitpack(data.enable)[0]
    sim = Trace(pack(inp)+[enable], N)
    reg = [list(range(12*k,12*k+12)) for k in range(70)]
    front = old_adapter if legacy else preparation
    stages = {}
    stages['front'] = step(sim,reg,front,False)
    readback(sim,enable,data.common)
    stages['bridge'] = step(sim,reg,bridge,False)
    readback(sim,enable,data.common,data.result)
    if legacy:
        stages['close'] = step(sim,reg,old_adapter,True)
    out = readback(sim,enable,inp if legacy else data.common,data.result)
    fingerprints = fingerprint_by_set(out)
    old_port_sha = fingerprint_by_set(out[OLD_PORTS]) if legacy else None
    del out
    charge = sim.t_count()
    hmr = sim.next_mid
    mask = 0
    for bit in range(0,841,7):
        sim.z_ext(bit,sim.one)
        mask ^= sim.v[bit]
    assert mask == sim.phase and mask and mask!=sim.one
    returning = {}
    if legacy:
        returning['close'] = step(sim,reg,old_adapter,False)
        readback(sim,enable,data.common,data.result)
    returning['bridge'] = step(sim,reg,bridge,True)
    readback(sim,enable,data.common)
    returning['front'] = step(sim,reg,front,True)
    readback(sim,enable,inp)
    assert sim.phase==mask
    assert charge*2==sim.t_count() and hmr*2==sim.next_mid
    assert sim.peak<=889 and sim.hmr_checked_lanes==N*sim.next_mid
    for name in stages:
        for field in ('T','ledger','peak_Q','HMR'):
            assert stages[name][field]==returning[name][field], (name,field)
    return dict(rows=N,base_Q=841,peak_Q=sim.peak,forward_T=charge,return_T=sim.t_count()-charge,
                HMR_each=hmr,HMR_both=sim.next_mid,peak_pending_HMR=sim.pending_peak,
                HMR_checks=sim.hmr_checked_lanes,forward=stages,reverse=returning,
                in_sha256=fingerprint_by_set(inp),out_sha256=fingerprints,
                public37_out_sha256=old_port_sha,external_phase_ones=mask.bit_count(),
                value_errors=0,phase_errors=0,dirty_scratch=0)


# ----- Scope and model. These formulae do not simulate other physical cuts. -----

def bulk_price(t,n,clean):
    """Fixed family: first clean positions, remaining dirty with two shears."""
    assert 0<=clean<=t and n>0
    dirty = t-clean
    tri = lambda z:band(z,z)[0]
    raw = 2*t-1+tri(t)
    cond = 2*tri(n)+2*t+n-1
    if dirty:
        raw += 2*t-1+3*tri(dirty)
        cond += dirty+n-1
    return dict(clean_Y=clean,borrowed=dirty,raw_products=raw,controlled_products=cond,
                T=42*raw+54*cond,peak_Q=841+12*(clean+1))


def front_price(m,t):
    p = t-1
    r = m-p
    assert r>=p
    return (156+42*r+54*band(r,p)[0]+54*m+12*m+
            54*(2*band(t,t)[0]+2*p))


def scenario(z):
    return dict(total_replacement_T=z,whole_B=j.whole3(z,889),
                gap={str(g):dict(excess_T=z-j.budget3(889,g),
                                 products_per_direction_to_cut=max(0,int(np.floor((z-j.budget3(889,g))/84))+1))
                     for g in (300,290)})


def screen(real, same):
    variants = [bulk_price(5,8,k) for k in range(6)]
    best = min((v for v in variants if v['peak_Q']<=889),key=lambda a:a['T'])
    assert best['T']==real['forward']['bridge']['T']==same['forward']['bridge']['T']
    assert front_price(18,5)==real['forward']['front']['T']
    assert best['peak_Q']==real['peak_Q']==same['peak_Q']
    detail = []
    m = 18
    for i,k in enumerate(LIMITS[:-1]):
        t = k-m
        n = 2*(LIMITS[i+1]-k)
        assert 2*t+n<=m+2
        opt = min((bulk_price(t,n,l) for l in range(min(t,3)+1)),key=lambda v:v['T'])
        detail.append(dict(m=m,t=t,n=n,prep=front_price(m,t),bridge=opt['T'],clean=opt['clean_Y']))
        m = k
    partial = 2*sum(v['prep']+v['bridge'] for v in detail)
    # Reprice *alternatives*. Do not add a tariff already displaced by the prototype.
    old = 84*(sum(2*i-1 for i in range(18,35))+3*17+299)
    credit_bulk = 84*(j.tri(24,18)+j.tri(24,23))
    credit_rows = 84*sum(2*i-1+3 for i in range(18,23))
    assert (old,credit_bulk,credit_rows)==(102228,7140,17640)
    return dict(build=False,net_saving=None,complete_T=None,complete_Q=None,new_score=None,
        global_Q_for_screen=889,goals={str(k):j.budget3(889,k) for k in (300,290)},
        fixed_clean_prefix_family=variants,band_rank_14_radius_4=band(14,4)[0],
        old_normal=scenario(old),full_first_tail_credit=credit_bulk,
        all_first_five_row_and_scale_credit=credit_rows,
        same_layout_with_full_first_tail_credit=scenario(old-credit_bulk+2*same['forward_T']),
        compact_with_generous_row_and_tail_credit=scenario(old-credit_bulk-credit_rows+2*real['forward_T']),
        repeat_normal_without_last_step=dict(per_direction=detail,subtotal_T_both=partial,
            description="Only compact preparations and next prefixes. No tariff mixed in."),
        missing=dict(compact_solver_T=None,branch_alignment_and_erasure_T=None,
                     cofactor_B_T=None,remaining_16_T=None,other_jump_gates_T=None,final_Q_to_N_T=None))


def bind(inputs,legacy):
    old = j.receipt('bridge')['VERIFIED']
    assert np.min(inputs.reason)>=0
    res = {}
    for name,ids in COHORTS.items():
        ref = old['cohorts'][name]
        hist = np.bincount(inputs.reason[ids],minlength=4)
        counts = dict(zip(('active','different_m','delay','short'),map(int,hist)))
        port_input = j.fingerprint(inputs.old[OLD_PORTS,ids])
        port_output = legacy['public37_out_sha256'][name]
        assert port_input==ref['input_sha'] and port_output==ref['output_sha']
        assert j.sha(inputs.enable[ids])==ref['flag_sha']
        assert counts['active']==ref['active']==j.pop(inputs.enable[ids])
        assert ref['forward_T']==ref['return_T']==11850
        res[name] = dict(rows=int(hist.sum()),counts=counts,flag_sha=ref['flag_sha'],
                         common_sha256=j.fingerprint(inputs.common[:,ids]),
                         public37_in_sha256=port_input,public37_out_sha256=port_output)
    return res


def store(name,obj):
    data = json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)
    (ROOT/name).write_text(data+'\n',encoding='utf-8',newline='\n')


def main():
    before = time.process_time()
    src = j.source()
    directed = j.extras()
    reference = j.receipt('sweep')['VERIFIED']
    inputs = Inputs()
    proofs = {}
    for k,data,offset in [('designed',directed,102414),('local',src,0)]:
        proofs[k] = words(data,offset,inputs,reference[k])
        print("Words", k, proofs[k], "CPU",round(time.process_time()-before,3),flush=True)
    assert set(np.unique(inputs.enable))=={0,1}
    cases = int(inputs.enable.sum())
    print("Fixed circuit input lanes", N, "active", cases, flush=True)
    real = replay(inputs,False)
    print("Compact",real['forward_T'],real['peak_Q'],real['HMR_checks'],real['forward'],
          "CPU",round(time.process_time()-before,3),flush=True)
    legacy = replay(inputs,True)
    print("Old layout",legacy['forward_T'],legacy['peak_Q'],legacy['HMR_checks'],
          "CPU",round(time.process_time()-before,3),flush=True)
    assert real['forward']['bridge']==legacy['forward']['bridge']
    refs = bind(inputs,legacy)
    projected = screen(real,legacy)
    verified = dict(scope="Fixed DQI. Word proofs on six cuts. Exact reversible circuits at m=18,t=5,s=0 only, one supplied bit. Inactive inputs pass unchanged.",
        sizes={name:r['rows'] for name,r in refs.items()},cuts=LIMITS,words=proofs,
        weighted_sha256=j.sha(src[:102400]),historical_sha256=j.sha(src[102400:]),
        directed_sha256=j.sha(directed),cohorts=refs,active=cases,bypass=N-cases,
        hash_format="SHA256, cases first, increasing powers, little endian uint16",
        compact_to_mirror=real,old_to_old=legacy,old_cost_each=11850,
        old_layout_local_reduction_T_each=11850-legacy['forward_T'],
        HMR_checks_both_experiments=real['HMR_checks']+legacy['HMR_checks'],
        HMR_note="Independent per measurement and lane. Overlapping experiments are not extra cases.")
    hand = dict(track='astra_wires',input="D[1:19],Q[:4],v[1:6],Q[4:18],u[:5],T[:24], c",
        output="D[1:19],Q[:4],A[1:20],X[:5],V[:8],T[8:24], c (bypass identical)",
        compatible_with=["compact.py packed u,v plus D,Q and tail, fixed public permutation",
            "exchange.py via the opening.py adapter, independently tested old-to-old",
            "next 23 to 27 residual prefix only, requires adjacent B and remaining A"],
        forward_T=real['forward_T'],return_T=real['return_T'],peak_Q=real['peak_Q'],
        HMR=dict(each=real['HMR_each'],checks=real['HMR_checks']),
        scope=verified['scope'],verified=dict(rows=N,active=cases,
            core_T_each=real['forward']['bridge']['T'],prep_T_each=real['forward']['front']['T'],
            legacy_layout_T_each=legacy['forward_T'],legacy_layout_peak_Q=legacy['peak_Q'],
            value_errors=0,phase_errors=0,dirty_scratch=0),
        projected=projected['compact_with_generous_row_and_tail_credit'],
        missing=projected['missing'],net_saving=None,build=False)
    store('receipt.json',dict(VERIFIED=verified,PROJECTED=projected))
    store('handoff.json',hand)
    print("PROJECTED",projected,flush=True)
    print("VERIFIED",hand,flush=True)


if __name__=='__main__':
    main()

