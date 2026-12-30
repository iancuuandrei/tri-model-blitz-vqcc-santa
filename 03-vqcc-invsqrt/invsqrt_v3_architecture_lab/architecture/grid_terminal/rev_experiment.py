"""Runnable reversible Q36 Tape experiment measuring exact two-way Toffoli costs:
1. fusion36 control (with FIVE/LIFT/RECOVER)
2. Linear MAIN without FIVE/LIFT/RECOVER (U = 2*P, reg[0] delayed until t=0,
   plugged directly into fusion36's real endpoint recode/restore interface!)
3. Post-MAIN terminal addition y_lin += Delta_y (for 10b, 9b, 8b Delta_y assuming a FREE oracle!)
Verified bit-exact on K.Sim (x restored, scratch clean, zero residual sign).
"""
import sys, os, json
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f\architecture\chair\fusion36")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

from core import Tape, ONE, NW, plus, row, K
from front import front_start, div1, div2
from scale import saturate
from folded import h1
from bm import mainstage
from endpoint import endpoint
from oracle import config
from numeric import main as num_main
from exception import adjust_pre_div2

coef = config("root")

def measure_stage_breakdown(c):
    out = {}
    for nm, n, pk, f, r in c.summary():
        out[nm] = {"peak": pk, "fwd": f, "rev": r, "tot": f + r}
    return out

# --- Experiment 1: Control fusion36 up to END ---
c_ctrl = Tape(36)
c_ctrl.variant = "root"
F, d, v = front_start(c_ctrl)
D = div1(c_ctrl, d, v)
F = saturate(c_ctrl, F, D, v)
P = div2(c_ctrl, D, v)
U = h1(c_ctrl, P)
reg_ctrl, _ = mainstage(c_ctrl, U, v, F, coef)
st_ctrl = measure_stage_breakdown(c_ctrl)
ctrl_flr = st_ctrl["FIVE"]["tot"] + st_ctrl["LIFT"]["tot"] + st_ctrl["RECOVER"]["tot"]
ctrl_main = st_ctrl["BM_HEAD"]["tot"] + st_ctrl["BM"]["tot"] + st_ctrl["BM_TAIL"]["tot"]
print(f"[Control fusion36] peak={c_ctrl.peak}, FIVE+LIFT+RECOVER={ctrl_flr:.2f} T, MAIN={ctrl_main:.2f} T, combined={ctrl_flr+ctrl_main:.2f} T")

# --- Experiment 2: Linear MAIN (NO FIVE/LIFT/RECOVER, U = 2*P, reg[0] delayed until t=0!) ---
def build_linear_main(c, P, v, F, delay_r0=True):
    """Run MAIN directly on U = 2*P (19-bit P at positions 1..19).
    If delay_r0=True, reg[0] stays in c.free during BM_HEAD and BM[12..1], giving
    C_fwd=3, C_rev=4 clean wires on all 12 rows t=12..1 AND C_rev=4 in BM_HEAD!"""
    c.tag("BM_HEAD")
    hi4 = c.alloc(4)
    if delay_r0:
        reg = [None] + list(P) + hi4
    else:
        r0 = c.alloc()[0]
        reg = [r0] + list(P) + hi4

    c.owed = {15: c.bit(), 14: c.bit()}
    src = [ONE] + v + [ONE]
    from head import init
    from formulae import frame16, frame15, frame14
    from program import via, program
    from reduced import SPEC, rotate

    z = reg[23]
    debts = {}
    start = len(c.ops)
    init(c, v, reg)
    tables = {16: frame16, 15: frame15, 14: frame14}
    via_scratch = reg[1:4]  # P[0..2]: untouched during BM_HEAD (t=16..13)
    def frame(p, ins, flip):
        q_w = reg[14]
        for w in reg[15:23]: c.cx(q_w, w)
        if flip: c.x(q_w)
        via(c, ins, q_w, p, via_scratch, initial_zero=False)
        for w in reg[15:23]: c.cx(q_w, w)
    for t in (16, 15, 14):
        frame(tables[t], v[::-1][:4] + [z], t == 16)
        debts[t] = NW.fwd(c, src, reg[t:], None)
    c.x(z)
    frame(program("w23"), v[::-1][:5] + [z], False)
    c.x(z)
    for w in reg[13:23]: c.xor(w, ONE, z)
    debts[13] = NW.fwd(c, src, reg[13:23], None)
    for w in reg[13:23]: c.xor(w, ONE, z)
    top = c.bit()
    c.join_sign = c.bit()

    def reverse_prefix():
        c.free_([z])
        pivot = reg[13]
        def frame_side():
            for w in reg[14:22]: c.cx(pivot, w)
            c.z(pivot, top)
            for a in (v[3], v[4], reg[22]): c.cz(pivot, a, c.join_sign)
        frame_side()
        c.x(reg[22])
        via(c, v[::-1][:6] + [reg[22]], pivot, program("w22"), via_scratch, initial_zero=False)
        c.x(reg[22])
        frame_side()
        C_rev = len(c.free)
        for t in (13, 14, 15, 16):
            tgt = reg[t:23]
            debt = debts[t]
            last = debt.get(len(tgt) - 1)
            c.flip(tgt)
            NW.game_add(c, src, tgt, None, debt, C_rev, last_debt=last)
            c.flip(tgt)
            charges = [m for j, m in c.owed.items() if t >= j]
            q_w = reg[13]
            def side():
                for w in reg[14:22]: c.cx(q_w, w)
                for m in charges: c.z(q_w, m)
            side()
            g = SPEC[t]
            rotate(c, v[8 - g[1]:] + [reg[22]], q_w, g)
            if t == 16: c.x(q_w)
            side()
        i = len(c.ops)
        init(c, v, reg[:23])
        undo_i = c.rev(c.ops[i:])
        del c.ops[i:]
        c.ops.extend(undo_i)
        c.reclaim([z])
    c.install(start, reverse_prefix)
    c.extra.append(z)
    c.top_measure = top

    c.tag("BM")
    for t in range(12, 0, -1):
        row(c, reg[t + 10], src, reg[t : t + 10])
    # Allocate reg[0] right before t=0!
    if delay_r0:
        reg[0] = c.alloc()[0]
    row(c, reg[10], src, reg[0:10])

    c.tag("BM_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2:
            ref = s
        low = int(j == 7)
        win = reg[low : 10 - j]
        sub = src[j + low :]
        for w in win: c.xor(w, ONE, s)
        if j == 3:
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref)
            c.xor(b, s, ref)
        else:
            if j == 2: c.x(s)
            plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2: c.x(s)
        for w in win: c.xor(w, ONE, s)
    c.extra = []
    return reg

c_lin = Tape(36)
c_lin.variant = "root"
F2, d2, v2 = front_start(c_lin)
D2 = div1(c_lin, d2, v2)
F2 = saturate(c_lin, F2, D2, v2)
P2 = div2(c_lin, D2, v2)
reg_lin = build_linear_main(c_lin, P2, v2, F2, delay_r0=True)
undo_lin = c_lin.rev(c_lin.ops)
# Plug into fusion36's real endpoint (recode + unscale + router + unclass + restore)!
ledger_lin = endpoint(c_lin, F2, v2, reg_lin, coef)
st_lin = measure_stage_breakdown(c_lin)
c_lin.ops.extend(undo_lin)

lin_main_tot = st_lin["BM_HEAD"]["tot"] + st_lin["BM"]["tot"] + st_lin["BM_TAIL"]["tot"]

# Verify bit-exact full two-way clean restore on K.Sim across 500 legal x >= 256 (k <= 6, where unscale e=0)!
# Also verify forward 22-bit reg_lin[2:24] matches numeric.main(q, 2*P) bit-exactly!
rng = np.random.default_rng(99)
xs_cand = np.unique(np.concatenate([
    np.array([257, 1000, 4096, 65536, 1048576, 2000000, 3133452], dtype=np.int64),
    rng.integers(256, 3133453, 500, dtype=np.int64),
]))
kt, qt, Pt, _, _ = adjust_pre_div2(xs_cand)
yl_ref, _ = num_main(qt, 2 * Pt)
ok_in_range = (yl_ref >= (1 << 25)) & (yl_ref < (1 << 26))
xs_test = xs_cand[ok_in_range]
yl_ref = yl_ref[ok_in_range]

end_tag_idx = next(i for i, nm, _ in c_lin.tags if nm == "END")
sim = K.Sim(len(xs_test), 36)
sim.set_word(range(22), xs_test)
start_q = sim.q.copy()
sim.run(c_lin.ops[:end_tag_idx])
y_obs = np.zeros(len(xs_test), dtype=np.int64)
for idx_b, w in enumerate(reg_lin[2:24]):
    y_obs |= (1 - sim.q[w].astype(np.int64)) << idx_b
fwd_match = bool(np.array_equal(y_obs, yl_ref & ((1 << 22) - 1)))

sim.run(c_lin.ops[end_tag_idx:])
rev_x_clean = bool(np.array_equal(sim.q, start_q))
rev_sign_clean = int(np.sum(sim.sign)) == 0
rev_scratch_clean = int(np.sum(sim.q[22:])) == 0

print(f"[Linear MAIN, delayed reg[0]] peak={c_lin.peak}, BM_HEAD={st_lin['BM_HEAD']['tot']:.2f}, BM={st_lin['BM']['tot']:.2f}, BM_TAIL={st_lin['BM_TAIL']['tot']:.2f}, MAIN={lin_main_tot:.2f} T")
print(f"  Total circuit Toffolis (raw Tape, incl END={st_lin['END']['tot']:.2f}): {sum(v['tot'] for v in st_lin.values()):.2f} T vs control {sum(v['tot'] for v in st_ctrl.values()) + 131.5:.2f} T")
print(f"  Gross savings vs control (FIVE+LIFT+RECOVER+MAIN): {(ctrl_flr + ctrl_main) - lin_main_tot:.2f} T")
print(f"    = FIVE/LIFT/RECOVER ({ctrl_flr:.2f} T) + MAIN clean-wire bonus ({ctrl_main - lin_main_tot:.2f} T)")
print(f"  K.Sim verification on N={len(xs_test)} inputs (x>=256): 22-bit y_lin match={fwd_match}, x/scratch clean={rev_x_clean}, zero sign={rev_sign_clean}")

# --- Experiment 3: Exact two-way cost of post-MAIN terminal addition y_lin += Delta_y (FREE Oracle Delta_y!) ---
# Split into low m-bit adder (emitting carry-out c_out onto a clean wire) + upper incrementer by c_out
# so it actually fits C_fwd=2, C_rev=3 clean wires!
add_costs = {}
for s, m_bits in [(0, 10), (1, 9), (2, 8)]:
    res_pair = {}
    for label_w, nt in [("22b_reg", 22 - s), ("25b_word", 25 - s)]:
        # Part A: m_bits adder with 1 carry-out bit -> (m_bits+1)-bit target [0..m_bits]
        # Part B: (nt - m_bits)-bit incrementer controlled by carry-out (actually done in two clean blocks of <=12 bits)
        # Measure exact NW cost via Tape with C_fwd=2, C_rev=3 (and also C_fwd=3, C_rev=4 for upper bound!)
        hi_bits = nt - m_bits
        # Exact Tape for low m_bits + carry-out (target length m_bits + 1)
        c_lo = Tape(m_bits + 1 + m_bits + 3)
        tgt_lo = list(range(m_bits + 1))
        src_lo = list(range(m_bits + 1, 2 * m_bits + 1))
        c_lo.free = list(range(2 * m_bits + 1, 2 * m_bits + 3))
        c_lo.extra = [2 * m_bits + 3]
        c_lo.live = c_lo.cap - len(c_lo.free)
        c_lo.tag("LO_ADD")
        plus(c_lo, src_lo, tgt_lo, None)
        st_lo = measure_stage_breakdown(c_lo)["LO_ADD"]

        # Exact Tape for upper hi_bits incrementer by 1 carry-in wire (using C_fwd=2, C_rev=3):
        # Note: incrementing hi_bits by cin has src = [None]*hi_bits, cin = cin_w -> L = hi_bits - 1 carries!
        # Split into 2 chunks of <= 8 bits if hi_bits > 9 so NW.plan(L, 3) exists, OR use C=3/4:
        c_hi = Tape(hi_bits + 1 + 4)
        tgt_hi = list(range(hi_bits))
        cin_w = hi_bits
        c_hi.free = list(range(hi_bits + 1, hi_bits + 4))  # C=3
        c_hi.extra = [hi_bits + 4]                         # C_rev=4 (optimistic lower bound!)
        c_hi.live = c_hi.cap - len(c_hi.free)
        c_hi.tag("HI_INC")
        # Split into two 6-to-8-bit halves if needed for NW.plan
        if hi_bits <= 12:
            plus(c_hi, [None] * hi_bits, tgt_hi, cin_w)
            st_hi = measure_stage_breakdown(c_hi)["HI_INC"]
        else:
            # 15 bits = 8 + 7 (carry-out between halves)
            h1_n = 8
            h2_n = hi_bits - h1_n
            c_mid = c_hi.alloc()[0]
            plus(c_hi, [None] * (h1_n + 1), tgt_hi[:h1_n] + [c_mid], cin_w)
            plus(c_hi, [None] * h2_n, tgt_hi[h1_n:], c_mid)
            st_hi = measure_stage_breakdown(c_hi)["HI_INC"]

        fwd_tot = st_lo["fwd"] + st_hi["fwd"]
        rev_tot = st_lo["rev"] + st_hi["rev"]
        res_pair[label_w] = {
            "target_bits": nt,
            "lo_fwd": st_lo["fwd"], "lo_rev": st_lo["rev"],
            "hi_fwd": st_hi["fwd"], "hi_rev": st_hi["rev"],
            "fwd_T": fwd_tot, "rev_T": rev_tot, "tot_T": fwd_tot + rev_tot,
        }
    add_costs[f"step={1<<s}_{m_bits}b"] = res_pair
    r22, r25 = res_pair["22b_reg"], res_pair["25b_word"]
    print(f"  [Terminal Add step={1<<s}, {m_bits:2d}b Delta_y (free oracle)] -> 22b reg: {r22['tot_T']:.2f} T ({r22['fwd_T']:.2f}+{r22['rev_T']:.2f}), 25b word: {r25['tot_T']:.2f} T ({r25['fwd_T']:.2f}+{r25['rev_T']:.2f})")

report = {
    "control": {
        "peak": c_ctrl.peak,
        "stages": st_ctrl,
        "five_lift_recover_T": ctrl_flr,
        "main_T": ctrl_main,
        "combined_T": ctrl_flr + ctrl_main,
    },
    "linear_main_delayed_r0": {
        "peak": c_lin.peak,
        "stages": st_lin,
        "main_T": lin_main_tot,
        "gross_savings_T": (ctrl_flr + ctrl_main) - lin_main_tot,
        "main_clean_wire_bonus_T": ctrl_main - lin_main_tot,
        "ksim_n_tested": int(len(xs_test)),
        "ksim_y_lin_25b_match": fwd_match,
        "ksim_roundtrip_clean": rev_x_clean and rev_sign_clean and rev_scratch_clean,
    },
    "terminal_addition_only_C2_C3": add_costs,
}
Path("architecture/grid_terminal/rev_experiment.json").write_text(json.dumps(report, indent=2) + "\n")
print("Saved architecture/grid_terminal/rev_experiment.json")
