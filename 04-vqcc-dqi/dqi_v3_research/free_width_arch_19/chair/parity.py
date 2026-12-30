# SPDX-License-Identifier: Apache-2.0
"""Only parity is needed for the nonzero-point phase. Adapted from
R16/max_pullback (scan and product) and R16/chair/right.py (zero extension).
"""
from pathlib import Path
import numpy as np
import sys,importlib.util,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT.parent
R16=LAB/'free_width_arch_16'
sys.path.insert(0,str(R16/'chair'))
import right as base
from chart import bitpack
def load():
    folder=R16/'max_pullback'
    row=base.read(R16/'COUNCIL.json')['max_pullback']
    assert row['replayed'] and row['script_sha256']==base.digest(folder/'check.py')
    assert row['receipt_sha256']==base.digest(folder/'receipt.json')
    spec=importlib.util.spec_from_file_location('dqi_pullback',folder/'check.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
p0=load()
g,j,R13,N=p0.g,p0.j,p0.R13,p0.N
select,compressed,scan=p0.select,p0.compressed,p0.scan
wires_hash,independent_u=p0.wires_hash,p0.independent_u

def right(s,regs):
    start=len(s.hmr_targets);t=s.t_count()
    e=s.alloc(12);s.x(e[0])
    # Clock 1 maps (1,0) to (d0,1) by relabelling only.
    B=regs[:2];G=[e];debt=[]
    for m in range(1,35):
        d=regs[2*m:2*m+2]
        h=base.advance(s,d,B,G)
        debt.append((d,B,G,h));B,G=d+G,B
        assert s.live==853 and not any(s.v[i] for i in s.spare)
    assert len(B)==36 and len(G)==35
    assert len(s.hmr_targets)==start+34*24
    assert s.t_count()-t==42*sum(m+2 for m in range(1,35))
    return B+G,(e,debt)


def unright(s,book):
    t=s.t_count();e,debt=book
    for d,B,G,h in reversed(debt):
        base.retreat(s,d,B,G,h);assert s.live==853 and not any(s.v[i] for i in s.spare)
    s.x(e[0]);s.release(e)
    assert s.t_count()-t==sum(42*m+372 for m in range(1,35))

def parity(s,regs,mask):
    for i in range(35):base.zero(s,regs[2*i]+regs[2*i+1],mask)

def bit_input(t2, d2, small):
    # Read-only fixture, in slices. Only the first 70 words enter the circuit.
    # X^(h%2) Q^floor(h/2) D and h are retained outside as independent assertions, never gate inputs.
    path = R13/'tmp'/'placed.bin'
    info = j.read(R13/'receipts'/'placed.json')['VERIFIED']
    sha = j.digest(path)
    assert sha == info['fixture']
    data = np.memmap(path, mode='r', dtype='<u2', shape=(102944, 180))
    assert np.array_equal(data[:544, :70].T, small)
    inputs, want, hbits = [0]*840, [0]*432, [0]*6
    want_u = [0]*420
    pol = hashlib.sha256()
    usha = hashlib.sha256()
    tape_digest = hashlib.sha256()
    n = 0
    degree_hist = np.zeros(36, np.int64)
    def append(a, d):
        nonlocal n
        h = j.first(d)
        assert d[-1].all() and (h <= 35).all()
        live = a[::2] | a[1::2]
        assert np.array_equal(live != 0, np.arange(35)[:, None] < 35-h)
        degree_hist[:] += np.bincount(35-h, minlength=36)
        u = independent_u(a.astype(np.int32))
        usha.update(np.ascontiguousarray(u.T, dtype='<u2').tobytes())
        # Derive the new locator independently from the old reference.
        loc=np.empty_like(d)
        for width in np.unique(h):
            take=h==width;k=int(width)//2
            assert not d[:2*k,take].any()
            loc[:,take]=base.br.timesq(d[2*k:,take].astype(np.int32),k)
        assert np.array_equal(loc[0]==0,h%2==1)
        for group, block in ((inputs, j.pack(a)), (want, j.pack(loc)), (want_u, j.pack(u)), (hbits, bitpack(h)[:6])):
            for i, v in enumerate(block):
                group[i] |= v << n
        tape_digest.update(np.ascontiguousarray(a.T, dtype='<u2').tobytes())
        pol.update(np.ascontiguousarray(loc.T, dtype='<u2').tobytes())
        n += a.shape[1]
    for lo in range(0, len(data), 4096):
        block = data[lo:lo+4096, :106].copy().T
        append(block[:70], block[70:])
    append(t2, d2)
    assert n == 107038
    return inputs, want, want_u, hbits, n, dict(fixture_sha256=sha, tape_sha256=tape_digest.hexdigest(), U_sha256=usha.hexdigest(),
                                        equivalent_locator_sha256=pol.hexdigest(), degrees=degree_hist.tolist())


def gates(prepared, oracle):
    inputs, expected, expected_u, hbits, n, pin = prepared
    s = g.ExactGateSim(inputs[:], n, 255, 840)
    initial = s.v.copy()
    regs = [list(range(12*i,12*(i+1))) for i in range(70)]
    ledger = {}
    def charge(name, fn, *args):
        t, m, ops0 = s.t_count(), s.next_mid, s.ops.copy()
        value = fn(*args)
        ledger[name] = dict(T=s.t_count()-t, HMR=s.next_mid-m, end_live_Q=s.live,
                            pending_HMR=len(s.hmr_targets), ops=dict(s.ops-ops0))
        return value
    h=[s.alloc(1)]
    charge('parity',parity,s,regs,h[0])
    assert s.v[h[0]]==hbits[0]
    fg,stash=charge('right_sweep',right,s,regs)
    f,p=fg[:36],fg[36:]
    pad=s.alloc(12);companion=[pad]+p
    charge('choose_locator',select,s,f,p,h,pad)
    charge('clear_parity',base.zero,s,f[0],h[0])
    s.release(h[0])
    w=charge('compressed_product',compressed,s,f,companion)
    assert [s.v[i] for word in f for i in word]==expected
    assert [s.v[i] for word in w for i in word]==expected_u
    physical=f+companion[::2]+w
    assert len({i for word in physical for i in word}) == s.live
    cut = wires_hash(s, physical)
    assert len(s.hmr_targets) == 816 and s.live == 1068
    print('CUT',n, s.t_count(), s.live, s.peak, flush=True)
    stats = charge('phase', scan, s, f,w,oracle)
    assert cut == wires_hash(s, physical)
    phase = s.phase
    charge('undo_compressed_product', compressed, s,f,companion,w)
    h=[s.alloc(1)]
    charge('restore_parity',base.zero,s,f[0],h[0])
    assert s.v[h[0]]==hbits[0]
    charge('undo_choose_locator', select, s,f,p,h,pad)
    s.release(pad)
    charge('undo_right_sweep',unright,s,stash)
    charge('undo_parity',parity,s,regs,h[0]);s.release(h[0])
    assert s.phase == phase and s.v == initial and s.live == 840
    s.check_clean()
    assert not s.hmr_targets and not s.hmr_paid
    assert s.hmr_checked_lanes == n*s.next_mid
    assert s.t_count() == sum(p['T'] for p in ledger.values())
    return dict(rows=n, total_T=s.t_count(), peak_Q=s.peak, operations=dict(s.ops),
                cost_unit='CCX + CCZ in the isolated simulator', ledger=ledger,
                HMR=s.next_mid, sign_lane_pairs=s.hmr_checked_lanes,
                pending_HMR_at_scan=816, final_pending_HMR=0, failed_reversals=0,
                initial_live_Q=840, final_live_Q=s.live, unclean_ancilla=0, cut_sha256=cut,
                reference=pin, scan=stats)


def main():
    t,d,x,e,ob=p0.obstruction()
    oracle,small,exceptional,witness=p0.label_table((x,e))
    prepared=bit_input(t,d,small)
    print('PORT',prepared[-1],flush=True)
    r=gates(prepared,oracle)
    prev=base.read(R16/'max_pullback'/'receipt.json')['VERIFIED']['physical']
    for k in ('rows','initial_live_Q','final_live_Q','pending_HMR_at_scan','scan'):
        assert r[k]==prev[k],k
    for k in ('fixture_sha256','tape_sha256','U_sha256','degrees'):assert r['reference'][k]==prev['reference'][k]
    assert r['total_T']==283644 and r['peak_Q']==1095
    report=dict(VERIFIED=dict(physical=r,weighted_support_witness_sha256=witness,
        scope='Simple q tape to the nonzero-point phase and back. The polynomial itself differs from D-star, the computed support and amplitudes do not.',
        local_T_drop=prev['total_T']-r['total_T'],local_Q_drop=prev['peak_Q']-r['peak_Q']),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
        missing=['35-digit input preparation','coherent odd jumps','remove 17 companion registers','global accounting and qualification']))
    dest=ROOT/'receipts'/'parity.json'
    if '--replay' in sys.argv:assert base.read(dest)==json.loads(json.dumps(report))
    else:dest.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',r['rows'],r['peak_Q'],r['total_T'],r['sign_lane_pairs'],base.digest(dest),flush=True)
if __name__=='__main__':main()
